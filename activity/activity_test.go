package activity

import (
	"math"
	"testing"
	"time"

	"github.com/kajiLabTeam/stay-watch-predict/days"
	"github.com/kajiLabTeam/stay-watch-predict/session"
)

var jst = time.FixedZone("JST", 9*60*60)

func at(d time.Time, h, m int) time.Time {
	return time.Date(d.Year(), d.Month(), d.Day(), h, m, 0, 0, jst)
}

func mondays(n int) []time.Time {
	start := days.Date(2026, 9, 7) // Monday
	out := make([]time.Time, n)
	for i := range out {
		out[i] = start.AddDate(0, 0, 7*i)
	}
	return out
}

// logs returns start/end logs for each [h1:m1, h2:m2) on each day.
func logs(ds []time.Time, spans ...[4]int) []session.Log {
	var out []session.Log
	for _, d := range ds {
		for _, s := range spans {
			out = append(out,
				session.Log{Time: at(d, s[0], s[1]), Status: session.Start},
				session.Log{Time: at(d, s[2], s[3]), Status: session.End})
		}
	}
	return out
}

func forecast(t *testing.T, ls ...[]session.Log) Day {
	t.Helper()
	ds := mondays(12)
	today := ds[len(ds)-1].AddDate(0, 0, 7)
	opt := DefaultOptions
	opt.Weighting = days.Uniform{}
	// The checks below are worked out for σ = 15 minutes.
	opt.MinStd = 15
	return Forecast(ls, nil, today, time.Monday, opt)
}

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func TestOneSessionADay(t *testing.T) {
	// Every Monday 14:00–15:00: r = (12+0.5)/(12+2.5).
	d := forecast(t, logs(mondays(12), [4]int{14, 0, 15, 0}))
	r := 12.5 / 14.5
	if !near(d.Occurrence, r, 1e-9) {
		t.Fatalf("r = %v", d.Occurrence)
	}
	// The start (end) distribution is centred on 14:00 (15:00) with
	// σ = 15 min, so about half of it falls in each neighbouring hour.
	if !near(d.Start[14]+d.Start[13], r, 0.01) || d.Start[16] > 0.01 {
		t.Errorf("start: 13h %v 14h %v 16h %v", d.Start[13], d.Start[14], d.Start[16])
	}
	if !near(d.End[15]+d.End[14], r, 0.01) || d.End[12] > 0.01 {
		t.Errorf("end: 14h %v 15h %v 12h %v", d.End[14], d.End[15], d.End[12])
	}
	// 14 時台 is covered for most of the hour; 12 時台 and 17 時台 are not.
	if d.Ongoing[14] < 0.6 || d.Ongoing[12] > 0.01 || d.Ongoing[17] > 0.01 {
		t.Errorf("ongoing: 12h %v 14h %v 17h %v", d.Ongoing[12], d.Ongoing[14], d.Ongoing[17])
	}
}

func TestShortSessionIsNotOngoing(t *testing.T) {
	// 10 minutes is shorter than MinOngoing, so it never counts as going on.
	d := forecast(t, logs(mondays(12), [4]int{14, 20, 14, 30}))
	for h, p := range d.Ongoing {
		if p > 0.05 {
			t.Errorf("ongoing[%d] = %v for a 10-minute session", h, p)
		}
	}
	if d.Start[14] < 0.5 {
		t.Errorf("start[14] = %v", d.Start[14])
	}
}

func TestSeveralSessionsADay(t *testing.T) {
	// Twice every Monday: 10:30–11:30 and 16:30–17:30. Each start hour
	// gets about r·½·… of the day's two starts; together with the second
	// session the chance of a start in 10 時台 or 16 時台 is much more than
	// the one-session-a-day value would give.
	two := forecast(t, logs(mondays(12), [4]int{10, 30, 11, 30}, [4]int{16, 30, 17, 30}))
	if two.Start[10] < 0.4 || two.Start[16] < 0.4 {
		t.Errorf("two sessions: start 10h %v 16h %v", two.Start[10], two.Start[16])
	}
	if two.Ongoing[11] < 0.4 || two.Ongoing[17] < 0.4 || two.Ongoing[14] > 0.05 {
		t.Errorf("two sessions: ongoing 11h %v 14h %v 17h %v", two.Ongoing[11], two.Ongoing[14], two.Ongoing[17])
	}
	// The same start times split over two activities of a group give the
	// same day.
	grp := forecast(t, logs(mondays(12), [4]int{10, 30, 11, 30}), logs(mondays(12), [4]int{16, 30, 17, 30}))
	for h := range Hours {
		if !near(grp.Start[h], two.Start[h], 1e-9) || !near(grp.Ongoing[h], two.Ongoing[h], 1e-9) {
			t.Fatalf("hour %d: group %v/%v vs one activity %v/%v", h, grp.Start[h], grp.Ongoing[h], two.Start[h], two.Ongoing[h])
		}
	}
}

func TestMidnightIsNotAStartOrEnd(t *testing.T) {
	// Every Monday 23:00 to Tuesday 01:00. On Mondays the session starts
	// at 23:00 and is cut at 24:00, which is not an end.
	var ls []session.Log
	for _, d := range mondays(12) {
		ls = append(ls,
			session.Log{Time: at(d, 23, 0), Status: session.Start},
			session.Log{Time: at(d.AddDate(0, 0, 1), 1, 0), Status: session.End})
	}
	mon := forecast(t, ls)
	for h, p := range mon.End {
		if p > 1e-9 {
			t.Errorf("Monday end[%d] = %v; 24:00 is not an end", h, p)
		}
	}
	if mon.Start[23] < 0.4 || mon.Ongoing[23] < 0.4 {
		t.Errorf("Monday 23h: start %v ongoing %v", mon.Start[23], mon.Ongoing[23])
	}
	ds := mondays(12)
	tue := Forecast([][]session.Log{ls}, nil, ds[11].AddDate(0, 0, 8), time.Tuesday, Options{Weighting: days.Uniform{}, Prior: DefaultOptions.Prior})
	for h, p := range tue.Start {
		if p > 1e-9 {
			t.Errorf("Tuesday start[%d] = %v; 0:00 is not a start", h, p)
		}
	}
	if tue.End[0]+tue.End[1] < 0.5 || tue.Ongoing[0] < 0.5 {
		t.Errorf("Tuesday: end 0h %v 1h %v ongoing 0h %v", tue.End[0], tue.End[1], tue.Ongoing[0])
	}
}

func TestNoHistory(t *testing.T) {
	d := Forecast(nil, nil, days.Date(2026, 12, 1), time.Monday, DefaultOptions)
	if d.Occurrence != 0 || len(d.Start) != Hours || d.Start[10] != 0 || d.Ongoing[10] != 0 {
		t.Fatalf("got %+v", d)
	}
}

func TestOnlyDaysBeforeTodayAreUsed(t *testing.T) {
	ds := mondays(12)
	ls := logs(ds, [4]int{14, 0, 15, 0})
	today := ds[6]
	a := Forecast([][]session.Log{ls}, nil, today, time.Monday, DefaultOptions)
	b := Forecast([][]session.Log{logs(ds[:6], [4]int{14, 0, 15, 0})}, nil, today, time.Monday, DefaultOptions)
	if a.Occurrence != b.Occurrence || a.Ongoing[14] != b.Ongoing[14] || len(a.Intervals) != 6 {
		t.Fatalf("today and later leaked: %v %v %d", a.Occurrence, b.Occurrence, len(a.Intervals))
	}
}
