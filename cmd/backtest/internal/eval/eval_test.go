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
		if count[[2]string{m, Presence}] == 0 || count[[2]string{m, Activity}] == 0 {
			t.Errorf("%s: missing presence or activity records: %v", m, count)
		}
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
