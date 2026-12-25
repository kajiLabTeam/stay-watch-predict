// Command backtest compares prediction methods on past data.
//
// For every open day d in [-from, -to] it predicts with each method using
// only data before d, and compares with what actually happened:
//
//   - presence: each person, every 10 minutes, in the room or not
//   - activity_start / activity_end: each activity and group, every hour,
//     a session starts (ends) in the hour or not
//   - activity_ongoing: each activity and group, every hour, going on for
//     20 minutes in a row within the hour or not
//   - noshow: each person not arrived by H:00, arrives later or not
//   - temporary_exit: each exit, comes back the same day or not
//   - success_start / success_ongoing: each activity and group with
//     interested members, every hour, the success score for the day ahead
//     (P(enough interested members present) × the chance it starts / goes
//     on ≥ 20 minutes) and whether it started / went on
//
// It writes predictions.csv (one row per prediction, people anonymised,
// with the weeks of history and the daily rate r used), summary.csv
// (Brier score, log loss and calibration per method, quantity and scope)
// and times.csv (each representative visit / departure time against the
// actual one, on days the person came) to -out. The scope of an activity is "individual"
// and that of a group is its name; people are "all".
//
// It reads personal data. Run it by hand on the lab machine against a copy
// of the databases; do not run it in CI.
package main

import (
	"database/sql"
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/go-sql-driver/mysql"

	"github.com/kajiLabTeam/stay-watch-predict/cmd/backtest/internal/eval"
	"github.com/kajiLabTeam/stay-watch-predict/cmd/backtest/internal/metrics"
	"github.com/kajiLabTeam/stay-watch-predict/days"
	"github.com/kajiLabTeam/stay-watch-predict/rate"
	"github.com/kajiLabTeam/stay-watch-predict/session"
)

var jst = time.FixedZone("Asia/Tokyo", 9*60*60)

func main() {
	var (
		backendDSN  = flag.String("backend-dsn", "", "backend DB DSN, e.g. user:pass@tcp(host:3306)/app (required)")
		slackbotDSN = flag.String("slackbot-dsn", "", "slackbot DB DSN; activities are skipped when empty")
		from        = flag.String("from", "", "first evaluation date YYYY-MM-DD (required)")
		to          = flag.String("to", "", "last evaluation date YYYY-MM-DD (default: yesterday)")
		methods     = flag.String("methods", strings.Join(eval.AllMethods, ","), "methods to compare")
		trainWeeks  = flag.Int("train-weeks", 0, "use only the last K weeks of history (0: all)")
		activeWeeks = flag.Int("active-weeks", 8, "evaluate a person only if they came in the last K weeks")
		weighting   = flag.String("weighting", "halflife", "recency weighting for layer 1: halflife, window or uniform")
		halfLife    = flag.Float64("half-life", days.DefaultHalfLifeWeeks, "half-life τ in weeks (weighting=halflife)")
		windowWeeks = flag.Int("window-weeks", 15, "window K in weeks (weighting=window)")
		alpha       = flag.Float64("alpha", rate.DefaultPrior.Alpha, "Beta prior α")
		beta        = flag.Float64("beta", rate.DefaultPrior.Beta, "Beta prior β")
		groupAlpha  = flag.Float64("group-alpha", -1, "Beta prior α for groups (default: -alpha)")
		groupBeta   = flag.Float64("group-beta", -1, "Beta prior β for groups (default: -beta)")
		fromHour    = flag.Int("from-hour", 8, "first evaluated hour")
		toHour      = flag.Int("to-hour", 22, "evaluated hours end before this hour")
		out         = flag.String("out", "out", "output directory")
	)
	flag.Parse()
	if *backendDSN == "" || *from == "" {
		flag.Usage()
		os.Exit(2)
	}

	cfg := eval.Config{
		Methods:     strings.Split(*methods, ","),
		TrainWeeks:  *trainWeeks,
		ActiveWeeks: *activeWeeks,
		Prior:       rate.Prior{Alpha: *alpha, Beta: *beta},
		FromHour:    *fromHour,
		ToHour:      *toHour,
	}
	if *groupAlpha >= 0 || *groupBeta >= 0 {
		gp := cfg.Prior
		if *groupAlpha >= 0 {
			gp.Alpha = *groupAlpha
		}
		if *groupBeta >= 0 {
			gp.Beta = *groupBeta
		}
		cfg.GroupPrior = &gp
	}
	var err error
	if cfg.From, err = time.ParseInLocation(time.DateOnly, *from, jst); err != nil {
		log.Fatalf("-from: %v", err)
	}
	cfg.From = days.Of(cfg.From)
	cfg.To = days.Of(time.Now().In(jst)).AddDate(0, 0, -1)
	if *to != "" {
		t, err := time.ParseInLocation(time.DateOnly, *to, jst)
		if err != nil {
			log.Fatalf("-to: %v", err)
		}
		cfg.To = days.Of(t)
	}
	switch *weighting {
	case "halflife":
		cfg.Weighting = days.HalfLife{Weeks: *halfLife}
	case "window":
		cfg.Weighting = days.Window{Weeks: *windowWeeks}
	case "uniform":
		cfg.Weighting = days.Uniform{}
	default:
		log.Fatalf("-weighting: unknown %q", *weighting)
	}

	var ds eval.Dataset
	bdb := open(*backendDSN)
	defer bdb.Close()
	if ds.Stays, err = loadStays(bdb); err != nil {
		log.Fatalf("load stays: %v", err)
	}
	if ds.Closed, err = loadClosedDays(bdb); err != nil {
		log.Fatalf("load closed days: %v", err)
	}
	if *slackbotDSN != "" {
		sdb := open(*slackbotDSN)
		defer sdb.Close()
		if ds.Activities, err = loadActivities(sdb); err != nil {
			log.Fatalf("load activities: %v", err)
		}
		if ds.Groups, err = loadGroups(sdb); err != nil {
			log.Fatalf("load groups: %v", err)
		}
		if ds.Interest, ds.MinNumber, err = loadInterest(sdb); err != nil {
			log.Fatalf("load interest: %v", err)
		}
	}
	nInterest := 0
	for _, us := range ds.Interest {
		nInterest += len(us)
	}
	log.Printf("stays=%d closed=%d activity logs=%d groups=%d interests=%d", len(ds.Stays), len(ds.Closed), len(ds.Activities), len(ds.Groups), nInterest)

	if err := run(ds, cfg, *out); err != nil {
		log.Fatal(err)
	}
}

// run evaluates and writes predictions.csv, summary.csv and times.csv to dir.
func run(ds eval.Dataset, cfg eval.Config, dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tf, err := os.Create(filepath.Join(dir, "times.csv"))
	if err != nil {
		return err
	}
	defer tf.Close()
	tw := csv.NewWriter(tf)
	if err := tw.Write([]string{"subject", "date", "kind", "predicted_min", "actual_min"}); err != nil {
		return err
	}
	var timeErr error
	cfg.Times = func(t eval.TimeRecord) {
		if timeErr == nil {
			timeErr = tw.Write([]string{t.Subject, t.Date.Format(time.DateOnly), t.Kind,
				strconv.FormatFloat(t.Pred, 'f', 1, 64), strconv.FormatFloat(t.Actual, 'f', 1, 64)})
		}
	}
	pf, err := os.Create(filepath.Join(dir, "predictions.csv"))
	if err != nil {
		return err
	}
	defer pf.Close()
	pw := csv.NewWriter(pf)
	if err := pw.Write([]string{"method", "quantity", "scope", "subject", "date", "time", "predicted", "actual", "history_weeks", "rate"}); err != nil {
		return err
	}
	sum := metrics.New()
	var writeErr error
	err = eval.Run(ds, cfg, func(r eval.Record) {
		sum.Add(metrics.Key{Method: r.Method, Quantity: r.Quantity, Scope: r.Scope}, r.Pred, r.Actual)
		if writeErr == nil {
			writeErr = pw.Write([]string{
				r.Method, r.Quantity, r.Scope, r.Subject, r.Date.Format(time.DateOnly),
				fmt.Sprintf("%02d:%02d", r.Minute/60, r.Minute%60),
				strconv.FormatFloat(r.Pred, 'f', 6, 64), boolStr(r.Actual),
				strconv.Itoa(r.HistoryWeeks), strconv.FormatFloat(r.Rate, 'f', 4, 64),
			})
		}
	})
	if err != nil {
		return err
	}
	if writeErr != nil {
		return writeErr
	}
	pw.Flush()
	if err := pw.Error(); err != nil {
		return err
	}
	if timeErr != nil {
		return timeErr
	}
	tw.Flush()
	if err := tw.Error(); err != nil {
		return err
	}

	sf, err := os.Create(filepath.Join(dir, "summary.csv"))
	if err != nil {
		return err
	}
	defer sf.Close()
	sw := csv.NewWriter(sf)
	if err := sw.Write([]string{"method", "quantity", "scope", "metric", "bin", "value"}); err != nil {
		return err
	}
	for _, row := range sum.Rows() {
		if err := sw.Write([]string{row.Method, row.Quantity, row.Scope, row.Metric, row.Bin, strconv.FormatFloat(row.Value, 'f', 6, 64)}); err != nil {
			return err
		}
	}
	sw.Flush()
	return sw.Error()
}

func boolStr(b bool) string {
	if b {
		return "1"
	}
	return "0"
}

// open connects with parseTime and the JST location forced on.
func open(dsn string) *sql.DB {
	cfg, err := mysql.ParseDSN(dsn)
	if err != nil {
		log.Fatalf("DSN: %v", err)
	}
	cfg.ParseTime = true
	cfg.Loc = jst
	db, err := sql.Open("mysql", cfg.FormatDSN())
	if err != nil {
		log.Fatal(err)
	}
	if err := db.Ping(); err != nil {
		log.Fatalf("connect: %v", err)
	}
	return db
}

func loadStays(db *sql.DB) ([]eval.Stay, error) {
	rows, err := db.Query(`SELECT user_id, start_at, end_at FROM logs WHERE deleted_at IS NULL AND end_at > start_at`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []eval.Stay
	for rows.Next() {
		var s eval.Stay
		if err := rows.Scan(&s.User, &s.Start, &s.End); err != nil {
			return nil, err
		}
		s.Start, s.End = s.Start.In(jst), s.End.In(jst)
		out = append(out, s)
	}
	return out, rows.Err()
}

// loadClosedDays reads closed_days; a database without the table has none.
func loadClosedDays(db *sql.DB) (days.Set, error) {
	set := days.Set{}
	if ok, err := tableExists(db, "closed_days"); err != nil || !ok {
		return set, err
	}
	rows, err := db.Query(`SELECT date FROM closed_days`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var d time.Time
		if err := rows.Scan(&d); err != nil {
			return nil, err
		}
		set.Add(d.In(jst))
	}
	return set, rows.Err()
}

func loadActivities(db *sql.DB) ([]eval.ActivityLog, error) {
	rows, err := db.Query(`
		SELECT l.event_id, l.event_time, s.name
		FROM logs l JOIN statuses s ON s.id = l.status_id
		WHERE l.deleted_at IS NULL`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []eval.ActivityLog
	for rows.Next() {
		var l eval.ActivityLog
		var status string
		if err := rows.Scan(&l.Event, &l.Time, &status); err != nil {
			return nil, err
		}
		switch status {
		case "start":
			l.Status = session.Start
		case "end":
			l.Status = session.End
		default:
			l.Status = session.Pose
		}
		l.Time = l.Time.In(jst)
		out = append(out, l)
	}
	return out, rows.Err()
}

// loadGroups reads activity_groups, or falls back to the initial groups
// built from game types when the table does not exist yet.
func loadGroups(db *sql.DB) ([]eval.Group, error) {
	ok, err := tableExists(db, "activity_groups")
	if err != nil {
		return nil, err
	}
	query := `
		SELECT g.name, ge.event_id
		FROM activity_groups g JOIN activity_group_events ge ON ge.activity_group_id = g.id
		WHERE g.deleted_at IS NULL ORDER BY g.sort_order, g.id`
	if !ok {
		query = `
			SELECT CASE gt.name WHEN 'analog' THEN 'ボドゲ' ELSE 'Switch' END, e.id
			FROM events e JOIN game_types gt ON gt.id = e.game_type_id
			WHERE e.deleted_at IS NULL
			UNION ALL
			SELECT '遊び', e.id FROM events e WHERE e.deleted_at IS NULL AND e.game_type_id IS NOT NULL`
	}
	rows, err := db.Query(query)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []eval.Group
	idx := map[string]int{}
	for rows.Next() {
		var name string
		var ev uint
		if err := rows.Scan(&name, &ev); err != nil {
			return nil, err
		}
		i, seen := idx[name]
		if !seen {
			i = len(out)
			idx[name] = i
			out = append(out, eval.Group{Name: name})
		}
		out[i].Events = append(out[i].Events, ev)
	}
	return out, rows.Err()
}

// loadInterest reads, per event, the backend user IDs (stay_watch_id) of
// the members interested in it, and each event's minimum number.
func loadInterest(db *sql.DB) (map[uint][]int64, map[uint]int, error) {
	interest := map[uint][]int64{}
	rows, err := db.Query(`
		SELECT eu.event_id, u.stay_watch_id
		FROM event_users eu JOIN users u ON u.id = eu.user_id
		WHERE eu.deleted_at IS NULL AND u.deleted_at IS NULL
		  AND eu.event_id IS NOT NULL AND u.stay_watch_id IS NOT NULL AND u.stay_watch_id > 0`)
	if err != nil {
		return nil, nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var ev uint
		var u int64
		if err := rows.Scan(&ev, &u); err != nil {
			return nil, nil, err
		}
		interest[ev] = append(interest[ev], u)
	}
	if err := rows.Err(); err != nil {
		return nil, nil, err
	}
	minNumber := map[uint]int{}
	mrows, err := db.Query(`SELECT id, COALESCE(min_number, 2) FROM events WHERE deleted_at IS NULL`)
	if err != nil {
		return nil, nil, err
	}
	defer mrows.Close()
	for mrows.Next() {
		var ev uint
		var m int
		if err := mrows.Scan(&ev, &m); err != nil {
			return nil, nil, err
		}
		minNumber[ev] = m
	}
	return interest, minNumber, mrows.Err()
}

func tableExists(db *sql.DB, name string) (bool, error) {
	var n int
	err := db.QueryRow(`SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = DATABASE() AND table_name = ?`, name).Scan(&n)
	return n > 0, err
}
