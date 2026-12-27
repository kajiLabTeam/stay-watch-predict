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
	// The checks below are on the share as counted; TestSmooth covers
	// the smoothing.
	opt.Smooth = false
	return Forecast(ls, nil, today, time.Monday, opt)
}

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func TestOneSessionADay(t *testing.T) {
	// Every Monday 14:00–15:00: r = (12+0.5)/(12+2.5), and every day it
	// happened it started in 14 時台, ended in 15 時台 and went on in 14 時台.
	d := forecast(t, logs(mondays(12), [4]int{14, 0, 15, 0}))
	r := 12.5 / 14.5
	if !near(d.Occurrence, r, 1e-9) {
		t.Fatalf("r = %v", d.Occurrence)
	}
	for h := range Hours {
		want := func(on bool) float64 {
			if on {
				return r
			}
			return 0
		}
		if !near(d.Start[h], want(h == 14), 1e-9) || !near(d.End[h], want(h == 15), 1e-9) || !near(d.Ongoing[h], want(h == 14), 1e-9) {
			t.Errorf("%d 時台: start %v end %v ongoing %v", h, d.Start[h], d.End[h], d.Ongoing[h])
		}
	}
}

func TestHalfOfTheDays(t *testing.T) {
	// 6 Mondays at 10:00–11:00 and 6 at 16:00–17:00: half of the days each.
	ds := mondays(12)
	d := forecast(t, logs(ds[:6], [4]int{10, 0, 11, 0}), logs(ds[6:], [4]int{16, 0, 17, 0}))
	r := 12.5 / 14.5
	if !near(d.Start[10], r/2, 1e-9) || !near(d.Ongoing[16], r/2, 1e-9) || d.Ongoing[13] != 0 {
		t.Errorf("start 10h %v ongoing 16h %v 13h %v", d.Start[10], d.Ongoing[16], d.Ongoing[13])
	}
}

func TestShortSessionIsNotOngoing(t *testing.T) {
	// 10 minutes is shorter than MinOngoing, so it never counts as going on.
	d := forecast(t, logs(mondays(12), [4]int{14, 20, 14, 30}))
	for h, p := range d.Ongoing {
		if p != 0 {
			t.Errorf("ongoing[%d] = %v for a 10-minute session", h, p)
		}
	}
	if d.Start[14] < 0.8 {
		t.Errorf("start[14] = %v", d.Start[14])
	}
}

func TestSeveralSessionsADay(t *testing.T) {
	// Twice every Monday: 10:30–11:30 and 16:30–17:30. Both happen on
	// every day it happened, so both hours get the full r.
	r := 12.5 / 14.5
	two := forecast(t, logs(mondays(12), [4]int{10, 30, 11, 30}, [4]int{16, 30, 17, 30}))
	if !near(two.Start[10], r, 1e-9) || !near(two.Start[16], r, 1e-9) {
		t.Errorf("two sessions: start 10h %v 16h %v", two.Start[10], two.Start[16])
	}
	// 10:30–11:30 covers 30 minutes of 10 時台 and of 11 時台.
	if !near(two.Ongoing[10], r, 1e-9) || !near(two.Ongoing[11], r, 1e-9) || two.Ongoing[14] != 0 {
		t.Errorf("two sessions: ongoing 10h %v 11h %v 14h %v", two.Ongoing[10], two.Ongoing[11], two.Ongoing[14])
	}
	// The same sessions split over two activities of a group give the
	// same day.
	grp := forecast(t, logs(mondays(12), [4]int{10, 30, 11, 30}), logs(mondays(12), [4]int{16, 30, 17, 30}))
	for h := range Hours {
		if !near(grp.Start[h], two.Start[h], 1e-9) || !near(grp.Ongoing[h], two.Ongoing[h], 1e-9) {
			t.Fatalf("hour %d: group %v/%v vs one activity %v/%v", h, grp.Start[h], grp.Ongoing[h], two.Start[h], two.Ongoing[h])
		}
	}
}

func TestOngoingIn(t *testing.T) {
	iv := func(a, b float64) []session.Interval { return []session.Interval{{Start: a, End: b}} }
	if !OngoingIn(iv(14*60+40, 15*60), 14) || OngoingIn(iv(14*60+41, 15*60), 14) {
		t.Error("20 minutes counts, 19 does not")
	}
	if !OngoingIn(iv(13*60, 16*60), 14) {
		t.Error("a session over the whole hour counts")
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
	if mon.Start[23] < 0.8 || mon.Ongoing[23] < 0.8 {
		t.Errorf("Monday 23h: start %v ongoing %v", mon.Start[23], mon.Ongoing[23])
	}
	ds := mondays(12)
	tue := Forecast([][]session.Log{ls}, nil, ds[11].AddDate(0, 0, 8), time.Tuesday, Options{Weighting: days.Uniform{}, Prior: DefaultOptions.Prior})
	for h, p := range tue.Start {
		if p > 1e-9 {
			t.Errorf("Tuesday start[%d] = %v; 0:00 is not a start", h, p)
		}
	}
	if tue.End[1] < 0.8 || tue.Ongoing[0] < 0.8 {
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

func TestSmooth(t *testing.T) {
	ds := mondays(12)
	today := ds[len(ds)-1].AddDate(0, 0, 7)
	opt := Options{Weighting: days.Uniform{}, Prior: DefaultOptions.Prior, Smooth: true, MinStd: 30}
	// Every Monday 14:00–15:00: one start hour a day, spread around 14:30.
	d := Forecast([][]session.Log{logs(ds, [4]int{14, 0, 15, 0})}, nil, today, time.Monday, opt)
	r := d.Occurrence
	var sum float64
	for _, p := range d.Start {
		sum += p
	}
	// The day's one start hour is spread, not lost: Σ_H P[H] = r × 1.
	if !near(sum, r, 1e-6) {
		t.Errorf("Σ start = %v, want r = %v", sum, r)
	}
	// Most of it stays in 14 時台, some goes to 13 時台 and 15 時台.
	if d.Start[14] < 0.5*r || d.Start[14] >= r || d.Start[13] <= 0 || !near(d.Start[13], d.Start[15], 1e-9) {
		t.Errorf("start 13h %v 14h %v 15h %v (r %v)", d.Start[13], d.Start[14], d.Start[15], r)
	}
	// Without Smooth the share is as counted.
	opt.Smooth = false
	c := Forecast([][]session.Log{logs(ds, [4]int{14, 0, 15, 0})}, nil, today, time.Monday, opt)
	if !near(c.Start[14], r, 1e-9) || c.Start[13] != 0 {
		t.Errorf("counted: 13h %v 14h %v", c.Start[13], c.Start[14])
	}
}
