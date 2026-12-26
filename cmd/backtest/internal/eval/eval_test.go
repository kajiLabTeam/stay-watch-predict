package eval

import (
	"math"
	"testing"
	"time"

	"github.com/kajiLabTeam/stay-watch-predict/days"
	"github.com/kajiLabTeam/stay-watch-predict/rate"
	"github.com/kajiLabTeam/stay-watch-predict/session"
)

var jst = time.FixedZone("JST", 9*60*60)

func at(d time.Time, h, m int) time.Time {
	return time.Date(d.Year(), d.Month(), d.Day(), h, m, 0, 0, jst)
}

// synthetic: user 1 comes every Monday 10:00–18:00 (a 30-minute lunch
// break), user 2 every other Monday 13:00–15:00; event 7 runs Mondays
// 14:00–15:00.
func synthetic() Dataset {
	var ds Dataset
	start := days.Date(2026, 9, 7) // Monday
	for w := 0; w < 12; w++ {
		d := start.AddDate(0, 0, 7*w)
		ds.Stays = append(ds.Stays,
			Stay{User: 1, Start: at(d, 10, 0), End: at(d, 12, 0)},
			Stay{User: 1, Start: at(d, 12, 30), End: at(d, 18, 0)},
		)
		if w%2 == 0 {
			ds.Stays = append(ds.Stays, Stay{User: 2, Start: at(d, 13, 0), End: at(d, 15, 0)})
		}
		ds.Activities = append(ds.Activities,
			ActivityLog{Event: 7, Time: at(d, 14, 0), Status: session.Start},
			ActivityLog{Event: 7, Time: at(d, 15, 0), Status: session.End},
		)
	}
	ds.Closed = days.NewSet(start.AddDate(0, 0, 7*10))
	ds.Groups = []Group{{Name: "遊び", Events: []uint{7}}}
	return ds
}

func config() Config {
	return Config{
		From:        days.Date(2026, 10, 5),
		To:          days.Date(2026, 11, 30),
		Methods:     AllMethods,
		ActiveWeeks: 8,
		Weighting:   days.HalfLife{Weeks: 8},
		Prior:       rate.DefaultPrior,
		MinStd:      15, // the checks below are worked out for σ = 15 minutes
		FromHour:    8,
		ToHour:      22,
	}
}

func TestRunProducesAllQuantities(t *testing.T) {
	count := map[[2]string]int{}
	var bad []Record
	err := Run(synthetic(), config(), func(r Record) {
		count[[2]string{r.Method, r.Quantity}]++
		if r.Pred < 0 || r.Pred > 1 || math.IsNaN(r.Pred) {
			bad = append(bad, r)
		}
		if r.Date.Equal(days.Date(2026, 11, 16)) {
			t.Errorf("closed day evaluated: %+v", r)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(bad) > 0 {
		t.Fatalf("predictions out of [0,1]: %+v", bad[0])
	}
	for _, m := range AllMethods {
		if count[[2]string{m, Presence}] == 0 || count[[2]string{m, ActivityStart}] == 0 {
			t.Errorf("%s: missing presence or activity_start records: %v", m, count)
		}
		if m == Legacy {
			continue
		}
		if count[[2]string{m, ActivityEnd}] == 0 || count[[2]string{m, ActivityOngoing}] == 0 {
			t.Errorf("%s: missing activity_end or activity_ongoing records: %v", m, count)
		}
	}
	if count[[2]string{Legacy, ActivityEnd}] != 0 || count[[2]string{Legacy, ActivityOngoing}] != 0 {
		t.Errorf("legacy has no end or ongoing: %v", count)
	}
	if count[[2]string{Layer12, NoShow}] == 0 || count[[2]string{Layer12, TemporaryExit}] == 0 {
		t.Errorf("missing noshow or temporary_exit: %v", count)
	}
}

func TestLayer12LearnsRegularPerson(t *testing.T) {
	var at11, at20 []float64
	_ = Run(synthetic(), config(), func(r Record) {
		if r.Method != Layer12 || r.Quantity != Presence || r.Subject != "u001" {
			return
		}
		switch r.Minute {
		case 11 * 60:
			at11 = append(at11, r.Pred)
		case 20 * 60:
			at20 = append(at20, r.Pred)
		}
	})
	// The prior (mean 0.2 worth 2.5 days) keeps r below 0.8 with 11
	// half-life-weighted Mondays.
	if len(at11) == 0 || at11[len(at11)-1] < 0.7 {
		t.Errorf("11:00 presence of a regular: %v", at11)
	}
	if len(at20) == 0 || at20[len(at20)-1] > 0.05 {
		t.Errorf("20:00 presence of a regular: %v", at20)
	}
}

func TestOnlyPastDataIsUsed(t *testing.T) {
	ds := synthetic()
	cfg := config()
	cfg.From, cfg.To = days.Date(2026, 9, 7), days.Date(2026, 9, 7)
	n := 0
	_ = Run(ds, cfg, func(Record) { n++ })
	if n != 0 {
		t.Fatalf("the first day has no history; got %d records", n)
	}
}

func TestActivityQuantitiesAndScopes(t *testing.T) {
	ds := synthetic()
	// Event 8 runs Mondays 14:10–14:25: it starts and ends in 14 時台
	// but never goes on for 20 minutes.
	start := days.Date(2026, 9, 7)
	for w := 0; w < 12; w++ {
		d := start.AddDate(0, 0, 7*w)
		ds.Activities = append(ds.Activities,
			ActivityLog{Event: 8, Time: at(d, 14, 10), Status: session.Start},
			ActivityLog{Event: 8, Time: at(d, 14, 25), Status: session.End},
		)
	}
	ds.Groups = append(ds.Groups, Group{Name: "ボドゲ", Events: []uint{8}})
	cfg := config()
	cfg.Methods = []string{Layer12}

	type key struct{ q, subject string }
	actual := map[key]bool{}
	pred := map[key]float64{}
	scopes := map[string]string{}
	day := days.Date(2026, 11, 23)
	_ = Run(ds, cfg, func(r Record) {
		if r.Quantity == Presence || r.Quantity == NoShow || r.Quantity == TemporaryExit {
			if r.Scope != ScopeAll {
				t.Errorf("person record scope %q", r.Scope)
			}
			return
		}
		scopes[r.Subject] = r.Scope
		if r.Date.Equal(day) && r.Minute == 14*60 {
			actual[key{r.Quantity, r.Subject}] = r.Actual
			pred[key{r.Quantity, r.Subject}] = r.Pred
		}
	})
	if scopes["e7"] != ScopeIndividual || scopes["g:遊び"] != "遊び" || scopes["g:ボドゲ"] != "ボドゲ" {
		t.Errorf("scopes: %v", scopes)
	}
	for _, c := range []struct {
		q, subject string
		want       bool
	}{
		{ActivityStart, "e7", true}, {ActivityEnd, "e7", false}, {ActivityOngoing, "e7", true},
		{ActivityStart, "e8", true}, {ActivityEnd, "e8", true}, {ActivityOngoing, "e8", false},
	} {
		if got := actual[key{c.q, c.subject}]; got != c.want {
			t.Errorf("%s %s at 14h: actual %v, want %v", c.subject, c.q, got, c.want)
		}
	}
	if p := pred[key{ActivityOngoing, "e8"}]; p > 0.05 {
		t.Errorf("e8 never goes on 20 minutes; predicted %v", p)
	}
	if p := pred[key{ActivityOngoing, "e7"}]; p < 0.6 {
		t.Errorf("e7 goes on all of 14 時台; predicted %v", p)
	}
}

func TestActualIgnoresLogsAfterPeriod(t *testing.T) {
	// A start on the last day without an end is filled in with the
	// median duration; logs after To must not change it.
	ds := synthetic()
	last := days.Date(2026, 11, 30)
	ds.Activities = append(ds.Activities, ActivityLog{Event: 9, Time: at(last.AddDate(0, 0, -7), 10, 0), Status: session.Start},
		ActivityLog{Event: 9, Time: at(last, 10, 0), Status: session.Start})
	collect := func(ds Dataset) []Record {
		var out []Record
		_ = Run(ds, config(), func(r Record) {
			if r.Subject == "e9" {
				out = append(out, r)
			}
		})
		return out
	}
	before := collect(ds)
	later := last.AddDate(0, 0, 3)
	for i := 0; i < 5; i++ {
		ds.Activities = append(ds.Activities,
			ActivityLog{Event: 9, Time: at(later, 10+2*i, 0), Status: session.Start},
			ActivityLog{Event: 9, Time: at(later, 10+2*i, 5), Status: session.End})
	}
	after := collect(ds)
	if len(before) == 0 || len(before) != len(after) {
		t.Fatalf("records: %d vs %d", len(before), len(after))
	}
	for i := range before {
		if before[i] != after[i] {
			t.Fatalf("changed by later logs: %+v vs %+v", before[i], after[i])
		}
	}
}

func TestBoardScoreAndTimes(t *testing.T) {
	ds := synthetic()
	// Users 1 and 2 like event 7 (14:00–15:00 every Monday); 2 players needed.
	ds.Interest = map[uint][]int64{7: {1, 2}}
	ds.MinNumber = map[uint]int{7: 2}
	cfg := config()
	cfg.Methods = []string{Layer12}
	var times []TimeRecord
	cfg.Times = func(r TimeRecord) { times = append(times, r) }

	both := days.Date(2026, 11, 2)   // user 2 comes (even week)
	alone := days.Date(2026, 11, 23) // user 2 does not come (odd week)
	got := map[time.Time]map[string]Record{both: {}, alone: {}}
	_ = Run(ds, cfg, func(r Record) {
		if m, ok := got[r.Date]; ok && r.Minute == 14*60 && r.Subject == "e7" {
			m[r.Quantity] = r
		}
		if r.Quantity == Presence && r.HistoryWeeks <= 0 {
			t.Fatalf("presence without history weeks: %+v", r)
		}
	})
	// Both in the room at 14:00: more likely than usual, so the score is
	// above the activity's own probability.
	b, a := got[both], got[alone]
	if !b[BoardOngoing].Actual || b[BoardOngoing].Pred <= b[ActivityOngoing].Pred {
		t.Errorf("both here: board %+v vs activity %v", b[BoardOngoing], b[ActivityOngoing].Pred)
	}
	// User 2 has not come by 14:00 (usually 13:00): less likely than usual.
	if a[BoardOngoing].Pred >= a[ActivityOngoing].Pred {
		t.Errorf("user 2 missing: board %v vs activity %v", a[BoardOngoing].Pred, a[ActivityOngoing].Pred)
	}
	if b[BoardStart].Rate <= 0 || b[BoardStart].HistoryWeeks < 7 {
		t.Errorf("rate %v, history weeks %d", b[BoardStart].Rate, b[BoardStart].HistoryWeeks)
	}

	var visit *TimeRecord
	for i, r := range times {
		if r.Subject == "u001" && r.Date.Equal(alone) && r.Kind == "visit" {
			visit = &times[i]
		}
	}
	if visit == nil || visit.Actual != 600 || visit.Pred < 590 || visit.Pred > 610 {
		t.Fatalf("representative visit of u001 on %v: %+v", alone, visit)
	}
	if !(visit.Lo < visit.Pred && visit.Pred < visit.Hi) {
		t.Errorf("range [%v, %v] should contain %v", visit.Lo, visit.Hi, visit.Pred)
	}
}

func TestNoBoardWithoutInterest(t *testing.T) {
	cfg := config()
	cfg.Methods = []string{Layer12}
	_ = Run(synthetic(), cfg, func(r Record) {
		if r.Quantity == BoardStart || r.Quantity == BoardOngoing {
			t.Fatalf("no interest data, but got %+v", r)
		}
	})
}

func TestTemporaryExitEveryTenMinutes(t *testing.T) {
	// User 1 leaves at 12:00 and is back at 12:30, then leaves for good
	// at 18:00, every Monday.
	cfg := config()
	cfg.Methods = []string{Layer12}
	day := days.Date(2026, 11, 23)
	var lunch, home []Record
	_ = Run(synthetic(), cfg, func(r Record) {
		if r.Quantity == TemporaryExit && r.Subject == "u001" && r.Date.Equal(day) {
			if r.Minute < 18*60 {
				lunch = append(lunch, r)
			} else {
				home = append(home, r)
			}
		}
	})
	// 12:00, 12:10, 12:20 while away; back at 12:30.
	if len(lunch) != 3 || !lunch[0].Actual || lunch[0].Minute != 12*60 {
		t.Fatalf("lunch exit: %+v", lunch)
	}
	// 18:00 … 23:50, never back.
	if len(home) != 36 || home[0].Actual {
		t.Fatalf("final exit: %d records, first %+v", len(home), home[0])
	}
	// Lunch time is when this person comes back, 18:00 when they go home;
	// once away for longer than any comeback (30 minutes), none.
	if lunch[0].Pred < 0.9 || home[0].Pred > 0.1 {
		t.Errorf("right after leaving: lunch %v, home %v", lunch[0].Pred, home[0].Pred)
	}
	if home[4].Pred != 0 {
		t.Errorf("away 40 minutes: %v, want 0", home[4].Pred)
	}
}

func TestMinStdIsShared(t *testing.T) {
	collect := func(cfg Config) map[string]float64 {
		out := map[string]float64{}
		_ = Run(synthetic(), cfg, func(r Record) {
			if r.Quantity == ActivityStart && r.Minute == 12*60 && r.Date.Equal(days.Date(2026, 11, 23)) {
				out[r.Subject] = r.Pred
			}
			if r.Quantity == Presence && r.Subject == "u001" && r.Minute == 9*60+40 && r.Date.Equal(days.Date(2026, 11, 23)) {
				out["u001"] = r.Pred
			}
		})
		return out
	}
	cfg := config()
	cfg.Methods = []string{Layer12}
	narrow := collect(cfg)
	cfg.MinStd = 45
	wide := collect(cfg)
	// A wider floor spreads the 14:00 start into 12 時 and the 10:00
	// arrival before 9:40, for activities, groups and people alike.
	for _, k := range []string{"e7", "g:遊び", "u001"} {
		if wide[k] <= narrow[k] {
			t.Errorf("%s: %v → %v, want higher", k, narrow[k], wide[k])
		}
	}
}
