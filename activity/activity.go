// Package activity computes the hourly probabilities of an activity (or
// an activity group) on a weekday, from its past sessions:
//
//   - Start[H]: at least one session starts in [H:00, H+1:00);
//   - End[H]: at least one session ends in [H:00, H+1:00);
//   - Ongoing[H]: the activity goes on without a break for at least
//     MinOngoing minutes within [H:00, H+1:00), whether it started
//     before the hour or ends after it.
//
// Each is r × the share of past days on which the activity happened that
// had it in hour H:
//
//	P[H] = r · Σ_d w_d·[it happened in H on day d] / Σ_d w_d
//
// where d runs over the past days of the weekday on which the activity
// happened and w_d is the shared recency weight.
//
// With Options.Smooth (the default) the share is smoothed over neighbouring hours: a
// GMM (gmm.FitFloor, the shared floor MinStd) is fitted to the hours that
// had it (at H:30, one point per day and hour), and
//
//	P[H] = r · m · ∫_H f
//
// where m is the weighted mean number of such hours per day and ∫_H f the
// share of the GMM in [H:00, H+1:00). Without it the share is used as
// counted. r (layer 1) is the same
// as for people. The share is counted directly from the days, with the
// same definitions as the outcome (StartIn, EndIn, OngoingIn), so a day
// with several sessions counts the hours they actually covered. The 0:00
// and 24:00 of a session cut at midnight are not counted as a start or
// an end.
package activity

import (
	"math"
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
	// Smooth smooths the hourly share with a GMM; MinStd is its floor on
	// σ (gmm.MinStd when 0). See the package comment.
	Smooth bool
	MinStd float64
}

// DefaultOptions are the shared defaults: half-life
// days.DefaultHalfLifeWeeks, the prior rate.DefaultPrior, and the hourly
// share smoothed with a GMM with the floor gmm.MinStd. Smoothing was
// chosen on the selection period (2026-06 to 09) with sweep.py: 0.8–2.3%
// lower Brier for every activity quantity than the share as counted.
var DefaultOptions = Options{
	Weighting: days.HalfLife{Weeks: days.DefaultHalfLifeWeeks},
	Prior:     rate.DefaultPrior,
	Smooth:    true,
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
	var start, end, ongoing [Hours]float64
	var total float64
	for d, day := range byDay {
		occurred.Add(d)
		w := opt.Weighting.Weight(d, today)
		total += w
		for h := range Hours {
			if StartIn(day, h) {
				start[h] += w
			}
			if EndIn(day, h) {
				end[h] += w
			}
			if OngoingIn(day, h) {
				ongoing[h] += w
			}
		}
	}
	r := rate.Rate(rate.Observe(openDays, occurred, today, opt.Weighting), opt.Prior)
	res.Occurrence = r
	if total <= 0 {
		return res
	}
	if opt.Smooth {
		res.Start = smooth(byDay, StartIn, r, total, start, opt.MinStd)
		res.End = smooth(byDay, EndIn, r, total, end, opt.MinStd)
		res.Ongoing = smooth(byDay, OngoingIn, r, total, ongoing, opt.MinStd)
		return res
	}
	for h := range Hours {
		res.Start[h] = clamp01(r * start[h] / total)
		res.End[h] = clamp01(r * end[h] / total)
		res.Ongoing[h] = clamp01(r * ongoing[h] / total)
	}
	return res
}

// smooth fits a GMM to the hours (at H:30) that had the quantity and
// spreads r × the weighted mean number of such hours per day over the
// day by it. counted holds Σ w_d per hour.
func smooth(byDay map[time.Time][]session.Interval, in func([]session.Interval, int) bool, r, total float64, counted [Hours]float64, minStd float64) []float64 {
	out := make([]float64, Hours)
	var points []float64
	var hours float64
	for _, day := range byDay {
		for h := range Hours {
			if in(day, h) {
				points = append(points, float64(h*60+30))
			}
		}
	}
	for _, c := range counted {
		hours += c
	}
	m, err := gmm.FitFloor(points, minStd)
	if err != nil {
		return out
	}
	mean := hours / total
	for h := range Hours {
		out[h] = clamp01(r * mean * (m.CDF(float64(h*60+60)) - m.CDF(float64(h*60))))
	}
	return out
}

// StartIn reports whether a session of the day starts in hour h (not the
// 0:00 of one carried over from the previous day).
func StartIn(day []session.Interval, h int) bool {
	lo, hi := float64(h*60), float64(h*60+60)
	for _, iv := range day {
		if !iv.FromPrevDay && lo <= iv.Start && iv.Start < hi {
			return true
		}
	}
	return false
}

// EndIn reports whether a session of the day ends in hour h (not the
// 24:00 of one that goes on into the next day).
func EndIn(day []session.Interval, h int) bool {
	lo, hi := float64(h*60), float64(h*60+60)
	for _, iv := range day {
		if !iv.ToNextDay && lo <= iv.End && iv.End < hi {
			return true
		}
	}
	return false
}

// OngoingIn reports whether some interval of the day covers MinOngoing
// minutes in a row within hour h. Intervals are merged, so back-to-back
// sessions (and, for a group, back-to-back activities) count as one
// stretch.
func OngoingIn(day []session.Interval, h int) bool {
	lo, hi := float64(h*60), float64(h*60+60)
	for _, iv := range day {
		if math.Min(iv.End, hi)-math.Max(iv.Start, lo) >= MinOngoing {
			return true
		}
	}
	return false
}

func empty(ivs []session.Interval) Day {
	return Day{
		Start:     make([]float64, Hours),
		End:       make([]float64, Hours),
		Ongoing:   make([]float64, Hours),
		Intervals: ivs,
	}
}

func clamp01(x float64) float64 { return math.Min(1, math.Max(0, x)) }
