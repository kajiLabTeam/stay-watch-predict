// Package activity computes the hourly probabilities of an activity (or
// an activity group) on a weekday, from its past sessions:
//
//   - Start[H]: at least one session starts in [H:00, H+1:00);
//   - End[H]: at least one session ends in [H:00, H+1:00);
//   - Ongoing[H]: the activity goes on without a break for at least
//     MinOngoing minutes within [H:00, H+1:00), whether it started
//     before the hour or ends after it.
//
// An activity can happen several times a day. Given that the activity
// happens that day (rate r, layer 1), the number of sessions k follows
// its past distribution on the weekday, each session's start and end
// follow GMMs fitted to past sessions (layer 2), and its duration follows
// the past durations themselves. The duration is not a GMM because the
// GMM's floor on σ (gmm.MinStd), meant for clock times,
// would stretch a 10-minute session past MinOngoing. Sessions
// are taken as independent, so for a quantity whose chance per session
// is q,
//
//	P = r · Σ_k π_k · (1 − (1 − q)^k)
//
// With one session a day this is r·q. The 0:00 and 24:00 of a session
// cut at midnight are not counted as a start or an end.
package activity

import (
	"math"
	"slices"
	"time"

	"github.com/kajiLabTeam/stay-watch-predict/days"
	"github.com/kajiLabTeam/stay-watch-predict/gmm"
	"github.com/kajiLabTeam/stay-watch-predict/rate"
	"github.com/kajiLabTeam/stay-watch-predict/session"
)

const (
	// Hours is the number of hourly windows in a day.
	Hours = 24
	// MinOngoing is the continuous length, in minutes, for which the
	// activity must go on within an hour to count as going on then.
	MinOngoing = 20.0
)

// Options are the settings. They are the same for every activity and
// group, and the same as for people.
type Options struct {
	Weighting days.Weighting
	Prior     rate.Prior
	// MinStd is the floor on the standard deviation of the start and end
	// time distributions (gmm.MinStd when 0).
	MinStd float64
}

// DefaultOptions are the shared defaults: half-life days.DefaultHalfLifeWeeks, the shared
// prior rate.DefaultPrior and the floor gmm.MinStd.
var DefaultOptions = Options{
	Weighting: days.HalfLife{Weeks: days.DefaultHalfLifeWeeks},
	Prior:     rate.DefaultPrior,
	MinStd:    gmm.MinStd,
}

// Day is the forecast of an activity for one weekday.
type Day struct {
	// Occurrence is r, the probability that the activity happens at all
	// that day (one session or more).
	Occurrence float64
	// Start, End and Ongoing have Hours entries; see the package comment.
	Start, End, Ongoing []float64
	// Intervals are the past per-day sessions used (merged for a group).
	Intervals []session.Interval
}

// OpenDays reports whether the room was open on a day. Nil means every
// day was open.
type OpenDays func(day time.Time) bool

// Forecast builds sessions from logs (one slice per activity; a group
// passes those of all its members), merges them, and forecasts weekday
// using only days before today.
func Forecast(logs [][]session.Log, open OpenDays, today time.Time, weekday time.Weekday, opt Options) Day {
	today = days.Of(today)
	var all []session.Interval
	var first time.Time
	for _, ls := range logs {
		var past []session.Log
		for _, l := range ls {
			if d := days.Of(l.Time); d.Before(today) {
				past = append(past, l)
				if first.IsZero() || d.Before(first) {
					first = d
				}
			}
		}
		all = append(all, session.Split(session.Build(past))...)
	}
	var ivs []session.Interval
	for _, iv := range session.Merge(all) {
		if iv.Day.Before(today) {
			ivs = append(ivs, iv)
		}
	}
	if first.IsZero() {
		return empty(nil)
	}
	closed := days.Set{}
	if open != nil {
		for d := first; d.Before(today); d = d.AddDate(0, 0, 1) {
			if !open(d) {
				closed.Add(d)
			}
		}
	}
	return FromIntervals(ivs, days.OnWeekday(days.Open(first, today, closed), weekday), today, opt)
}

// FromIntervals forecasts from past per-day intervals (already merged
// for a group). openDays are the open days of the weekday before today;
// intervals on other days are ignored.
func FromIntervals(ivs []session.Interval, openDays []time.Time, today time.Time, opt Options) Day {
	isOpen := days.NewSet(openDays...)
	var used []session.Interval
	byDay := map[time.Time][]session.Interval{}
	for _, iv := range ivs {
		if isOpen.Has(iv.Day) {
			used = append(used, iv)
			byDay[iv.Day] = append(byDay[iv.Day], iv)
		}
	}
	res := empty(used)

	occurred := days.Set{}
	var starts, ends []float64
	var durations weighted
	var nStart, nEnd, nAll counts
	keys := make([]time.Time, 0, len(byDay))
	for d := range byDay {
		keys = append(keys, d)
	}
	slices.SortFunc(keys, func(a, b time.Time) int { return a.Compare(b) })
	for _, d := range keys {
		day := byDay[d]
		occurred.Add(d)
		w := opt.Weighting.Weight(d, today)
		ks, ke := 0, 0
		for _, iv := range day {
			if !iv.FromPrevDay {
				starts = append(starts, iv.Start)
				ks++
			}
			if !iv.ToNextDay {
				ends = append(ends, iv.End)
				ke++
			}
			durations.add(iv.End-iv.Start, w)
		}
		nStart.add(ks, w)
		nEnd.add(ke, w)
		nAll.add(len(day), w)
	}
	r := rate.Rate(rate.Observe(openDays, occurred, today, opt.Weighting), opt.Prior)
	res.Occurrence = r

	if fs, err := gmm.FitFloor(starts, opt.MinStd); err == nil {
		for h := range Hours {
			res.Start[h] = clamp01(r * nStart.atLeastOne(window(fs, h)))
		}
	}
	if fe, err := gmm.FitFloor(ends, opt.MinStd); err == nil {
		for h := range Hours {
			res.End[h] = clamp01(r * nEnd.atLeastOne(window(fe, h)))
		}
	}
	var begins []float64
	for _, iv := range used {
		begins = append(begins, iv.Start)
	}
	if fb, err := gmm.FitFloor(begins, opt.MinStd); err == nil {
		q := ongoingPerSession(fb, durations)
		for h := range Hours {
			res.Ongoing[h] = clamp01(r * nAll.atLeastOne(q[h]))
		}
	}
	return res
}

func empty(ivs []session.Interval) Day {
	return Day{
		Start:     make([]float64, Hours),
		End:       make([]float64, Hours),
		Ongoing:   make([]float64, Hours),
		Intervals: ivs,
	}
}

// window is the share of the distribution in [H:00, H+1:00).
func window(m *gmm.Model, h int) float64 {
	return clamp01(m.CDF(float64(h*60+60)) - m.CDF(float64(h*60)))
}

// ongoingPerSession returns, per hour, the chance that one session goes
// on for MinOngoing minutes or more within the hour. A session starting
// at s with duration u covers [s, s+u); the overlap with [H, H+60) is at
// least MinOngoing when s ≤ H+60−MinOngoing and u ≥ max(MinOngoing,
// H+MinOngoing−s). Start s is integrated over the day minute by minute.
func ongoingPerSession(start *gmm.Model, dur weighted) []float64 {
	// Start density per minute, restricted to the day.
	f := make([]float64, 1440)
	total := start.CDF(1440) - start.CDF(0)
	if total > 0 {
		for s := range 1440 {
			f[s] = (start.CDF(float64(s+1)) - start.CDF(float64(s))) / total
		}
	}
	// Survival of the duration on a half-minute grid: every u used below
	// is a multiple of ½.
	tab := dur.atLeastTable(2 * 1440)
	surv := func(u float64) float64 {
		i := int(math.Round(2 * u))
		if i < 0 {
			i = 0
		}
		if i >= len(tab) {
			return 0
		}
		return tab[i]
	}
	q := make([]float64, Hours)
	for h := range Hours {
		lo := float64(h * 60)
		var p float64
		for s := 0; s < 1440; s++ {
			mid := float64(s) + 0.5
			if mid > lo+60-MinOngoing {
				break
			}
			p += f[s] * surv(math.Max(MinOngoing, lo+MinOngoing-mid))
		}
		q[h] = clamp01(p)
	}
	return q
}

// weighted is a weighted sample of durations.
type weighted struct {
	x, w []float64
	sum  float64
}

func (s *weighted) add(x, w float64) {
	s.x = append(s.x, x)
	s.w = append(s.w, w)
	s.sum += w
}

// atLeastTable returns t[i] = weighted share of the sample ≥ i/2, for
// i in [0, n].
func (s weighted) atLeastTable(n int) []float64 {
	t := make([]float64, n+1)
	if s.sum <= 0 {
		return t
	}
	// Add each weight to the largest index i with i/2 ≤ x, then sum from
	// the top down.
	for j, x := range s.x {
		i := int(math.Floor(2 * x))
		if i < 0 {
			continue
		}
		if i > n {
			i = n
		}
		t[i] += s.w[j]
	}
	for i := n - 1; i >= 0; i-- {
		t[i] += t[i+1]
	}
	for i := range t {
		t[i] = clamp01(t[i] / s.sum)
	}
	return t
}

// counts is the weighted distribution of the number of sessions (or
// starts, or ends) on the days the activity happened.
type counts struct {
	w   map[int]float64
	sum float64
}

func (c *counts) add(k int, w float64) {
	if c.w == nil {
		c.w = map[int]float64{}
	}
	c.w[k] += w
	c.sum += w
}

// atLeastOne is Σ_k π_k (1 − (1 − q)^k).
func (c *counts) atLeastOne(q float64) float64 {
	if c.sum <= 0 {
		return 0
	}
	var p float64
	for k, w := range c.w {
		p += w / c.sum * (1 - math.Pow(1-q, float64(k)))
	}
	return p
}

func clamp01(x float64) float64 { return math.Min(1, math.Max(0, x)) }
