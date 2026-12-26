// Package days decides which calendar days count as observations
// (open days) and how much each one weighs (recency weighting).
//
// A day is represented as a time.Time at midnight UTC holding the
// calendar date. Use Of to convert a timestamp to its calendar date in
// the timestamp's own location, and Date to build one directly.
package days

import (
	"math"
	"sort"
	"time"
)

// DefaultHalfLifeWeeks is the half-life τ of the recency weight, shared by
// every prediction. 15 weeks was chosen on the selection period (2026-06
// to 09) from 4, 8 and 15 weeks with sweep.py, after activities switched
// to counting past days (they gain from more days, people lose about 2%).
const DefaultHalfLifeWeeks = 15.0

// Date returns the calendar date year-month-day.
func Date(year int, month time.Month, day int) time.Time {
	return time.Date(year, month, day, 0, 0, 0, 0, time.UTC)
}

// Of returns the calendar date of t in t's own location.
func Of(t time.Time) time.Time {
	y, m, d := t.Date()
	return Date(y, m, d)
}

// Between returns the number of days from a to b (b − a), both dates.
func Between(a, b time.Time) int {
	return int(math.Round(Of(b).Sub(Of(a)).Hours() / 24))
}

// Set is a set of calendar dates.
type Set map[time.Time]struct{}

// NewSet returns a set holding the calendar dates of ts.
func NewSet(ts ...time.Time) Set {
	s := make(Set, len(ts))
	for _, t := range ts {
		s.Add(t)
	}
	return s
}

// Add adds the calendar date of t.
func (s Set) Add(t time.Time) { s[Of(t)] = struct{}{} }

// Has reports whether the calendar date of t is in the set.
func (s Set) Has(t time.Time) bool {
	_, ok := s[Of(t)]
	return ok
}

// Sorted returns the dates in ascending order.
func (s Set) Sorted() []time.Time {
	out := make([]time.Time, 0, len(s))
	for d := range s {
		out = append(out, d)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Before(out[j]) })
	return out
}

// Open returns the open days from first up to, but not including, today:
// every date in [first, today) that is not in closed. Today is excluded
// because its data is incomplete until the day ends; counting it would
// treat people who have not arrived yet as absent.
func Open(first, today time.Time, closed Set) []time.Time {
	first, today = Of(first), Of(today)
	var out []time.Time
	for d := first; d.Before(today); d = d.AddDate(0, 0, 1) {
		if !closed.Has(d) {
			out = append(out, d)
		}
	}
	return out
}

// OnWeekday returns the days in ds that fall on weekday.
func OnWeekday(ds []time.Time, weekday time.Weekday) []time.Time {
	var out []time.Time
	for _, d := range ds {
		if d.Weekday() == weekday {
			out = append(out, d)
		}
	}
	return out
}

// Weighting gives each past day a weight relative to today.
type Weighting interface {
	Weight(day, today time.Time) float64
}

// Uniform weighs every day 1.
type Uniform struct{}

// Weight implements Weighting.
func (Uniform) Weight(day, today time.Time) float64 { return 1 }

// HalfLife halves the weight every Weeks weeks:
// w_d = 0.5^((today − d) / (7·Weeks)).
type HalfLife struct {
	Weeks float64
}

// Weight implements Weighting.
func (h HalfLife) Weight(day, today time.Time) float64 {
	age := float64(Between(day, today))
	return math.Pow(0.5, age/(7*h.Weeks))
}

// Window weighs days from the last Weeks weeks 1 and older days 0.
type Window struct {
	Weeks int
}

// Weight implements Weighting.
func (w Window) Weight(day, today time.Time) float64 {
	if Between(day, today) <= 7*w.Weeks {
		return 1
	}
	return 0
}
