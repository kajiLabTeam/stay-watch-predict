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
	if len(at11) == 0 || at11[len(at11)-1] < 0.8 {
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

func TestTemporaryExitActual(t *testing.T) {
	var recs []Record
	_ = Run(synthetic(), config(), func(r Record) {
		if r.Quantity == TemporaryExit && r.Subject == "u001" && r.Date.Equal(days.Date(2026, 10, 5)) {
			recs = append(recs, r)
		}
	})
	if len(recs) != 2 {
		t.Fatalf("got %+v", recs)
	}
	if !recs[0].Actual || recs[1].Actual {
		t.Errorf("12:00 exit comes back, 18:00 exit does not: %+v", recs)
	}
	if recs[0].Pred < 0.9 || recs[1].Pred > 0.6 {
		t.Errorf("predicted temporary: 12:00 %v, 18:00 %v", recs[0].Pred, recs[1].Pred)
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

func TestSuccessScoreAndTimes(t *testing.T) {
	ds := synthetic()
	// Users 1 and 2 like event 7 (14:00–15:00 every Monday); 2 players needed.
	ds.Interest = map[uint][]int64{7: {1, 2}}
	ds.MinNumber = map[uint]int{7: 2}
	cfg := config()
	cfg.Methods = []string{Layer12}
	var times []TimeRecord
	cfg.Times = func(r TimeRecord) { times = append(times, r) }

	day := days.Date(2026, 11, 23) // Monday with data for both users
	got := map[string]Record{}
	_ = Run(ds, cfg, func(r Record) {
		if r.Date.Equal(day) && r.Minute == 14*60 && r.Subject == "e7" {
			got[r.Quantity] = r
		}
		if r.Quantity == Presence && r.HistoryWeeks <= 0 {
			t.Fatalf("presence without history weeks: %+v", r)
		}
	})
	st, on := got[SuccessStart], got[SuccessOngoing]
	if !st.Actual || !on.Actual {
		t.Errorf("event 7 started and went on at 14 時: %+v %+v", st, on)
	}
	// User 2 comes every other week, so two players are far from certain:
	// the score is below the ongoing probability itself.
	if on.Pred <= 0 || on.Pred >= got[ActivityOngoing].Pred {
		t.Errorf("success ongoing %v vs activity ongoing %v", on.Pred, got[ActivityOngoing].Pred)
	}
	if st.Rate <= 0 || st.HistoryWeeks < 8 {
		t.Errorf("rate %v, history weeks %d", st.Rate, st.HistoryWeeks)
	}

	var visit *TimeRecord
	for i, r := range times {
		if r.Subject == "u001" && r.Date.Equal(day) && r.Kind == "visit" {
			visit = &times[i]
		}
	}
	if visit == nil || visit.Actual != 600 || visit.Pred < 590 || visit.Pred > 610 {
		t.Errorf("representative visit of u001 on %v: %+v", day, visit)
	}
}

func TestNoSuccessWithoutInterest(t *testing.T) {
	cfg := config()
	cfg.Methods = []string{Layer12}
	_ = Run(synthetic(), cfg, func(r Record) {
		if r.Quantity == SuccessStart || r.Quantity == SuccessOngoing {
			t.Fatalf("no interest data, but got %+v", r)
		}
	})
}

func TestGroupPrior(t *testing.T) {
	collect := func(cfg Config) map[string]float64 {
		out := map[string]float64{}
		_ = Run(synthetic(), cfg, func(r Record) {
			if r.Quantity == ActivityOngoing && r.Minute == 14*60 && r.Date.Equal(days.Date(2026, 11, 23)) {
				out[r.Subject] = r.Rate
			}
		})
		return out
	}
	cfg := config()
	cfg.Methods = []string{Layer12}
	base := collect(cfg)
	gp := rate.Prior{Alpha: 0.1, Beta: 10}
	cfg.GroupPrior = &gp
	withGroup := collect(cfg)
	if withGroup["e7"] != base["e7"] {
		t.Errorf("individual rate changed: %v → %v", base["e7"], withGroup["e7"])
	}
	if withGroup["g:遊び"] >= base["g:遊び"] {
		t.Errorf("group prior not applied: %v → %v", base["g:遊び"], withGroup["g:遊び"])
	}
}
