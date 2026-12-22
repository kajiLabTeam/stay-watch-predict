// Package score computes the success score of an activity: the
// probability that enough interested members are in the room during an
// hour, times the probability that the activity is going on then. The
// per-member presence probability p_i(H) is corrected with today's actual
// state (in the room, stepped out, not arrived yet, written off).
//
// Time-of-day distributions are passed in as functions, so this package
// does not depend on how they were fitted.
package score

import (
	"math"
	"slices"
	"sort"
	"time"
)

const (
	// DefaultAbsentThreshold is θ_absent: a member whose probability of
	// still arriving today falls below it is treated as not coming.
	DefaultAbsentThreshold = 0.1
	// DefaultGrace is D for members with too few recorded temporary exits.
	DefaultGrace = 60.0
	// MinGaps is the number of temporary exits needed to estimate D.
	MinGaps = 5
	// LikelyThreshold is the p_i(H) from which a member is listed as
	// likely to take part.
	LikelyThreshold = 0.5
)

// CDF is a conditional time-of-day CDF over minutes since midnight
// (0 → 1 over the day, given that the event happens).
type CDF func(t float64) float64

// State is a member's situation today.
type State int

const (
	// InRoom: in the room now.
	InRoom State = iota
	// SteppedOut: came today, has left, and has not come back yet.
	SteppedOut
	// NotArrived: has not come today yet.
	NotArrived
	// NotComing: judged not to come today; p = 0.
	NotComing
	// Tomorrow: a later day, used for notifications; no live data.
	Tomorrow
)

// Member holds what is known about one member for p_i(H).
type Member struct {
	State State
	// R is the daily visit rate on this weekday (layer 1).
	R float64
	// Visit and Depart are the conditional CDFs of arrival and departure
	// times (layer 2). Nil when there is no data for this weekday.
	Visit, Depart CDF
	// LeftAt is when the member stepped out (SteppedOut only).
	LeftAt float64
	// Grace is D in minutes (SteppedOut only); see Grace.
	Grace float64
}

// HourWindow returns the six evaluation points of hour H: H:00, H:10, …,
// H:50, i.e. the window [H:00, H+1:00) in 10-minute steps.
func HourWindow(hour int) []float64 {
	pts := make([]float64, 6)
	for i := range pts {
		pts[i] = float64(hour*60 + i*10)
	}
	return pts
}

// Presence returns p_i(H) for the member at hour H, now being the current
// time in minutes. For Tomorrow, now is ignored.
func Presence(m Member, hour int, now float64) float64 {
	nowHour := int(now) / 60
	switch m.State {
	case NotComing:
		return 0
	case InRoom:
		if hour == nowHour {
			return 1
		}
	case SteppedOut:
		if now-m.LeftAt >= m.Grace {
			return 0
		}
	}
	if m.State != Tomorrow && hour < nowHour {
		return 0
	}
	var sum float64
	for _, t := range HourWindow(hour) {
		sum += presenceAt(m, t, now)
	}
	return clamp01(sum / 6)
}

func presenceAt(m Member, t, now float64) float64 {
	switch m.State {
	case InRoom:
		// Still here: probability of not having gone home by t, given not
		// gone home by now.
		if m.Depart == nil || t <= now {
			return 1
		}
		return ratio(1-m.Depart(t), 1-m.Depart(now))
	case SteppedOut:
		// Treated as in the room until going home; the share of usual
		// days on which the member has not gone home by t.
		if m.Depart == nil {
			return 1
		}
		return 1 - m.Depart(t)
	case NotArrived:
		if m.Visit == nil || m.Depart == nil || t < now {
			return 0
		}
		// Will still come × share of such days present at t. Arrival and
		// departure are both conditioned on being after now.
		arrived := ratio(m.Visit(t)-m.Visit(now), 1-m.Visit(now))
		left := ratio(m.Depart(t)-m.Depart(now), 1-m.Depart(now))
		return Remaining(m.R, m.Visit, now) * math.Max(0, arrived-left)
	case Tomorrow:
		if m.Visit == nil || m.Depart == nil {
			return 0
		}
		return math.Max(0, m.R*(m.Visit(t)-m.Depart(t)))
	}
	return 0
}

// Remaining is the probability of still arriving today given no arrival
// by t: r(1 − F(t)) / (1 − r·F(t)). Without arrival data it is r.
func Remaining(r float64, visit CDF, t float64) float64 {
	if visit == nil {
		return r
	}
	f := visit(t)
	den := 1 - r*f
	if den <= 0 {
		return 0
	}
	return clamp01(r * (1 - f) / den)
}

// IsNotComing reports whether a member who has not arrived by t is judged
// not to come today (Remaining < threshold).
func IsNotComing(r float64, visit CDF, t, threshold float64) bool {
	return Remaining(r, visit, t) < threshold
}

// Stay is one stay in the room on one day, in minutes since midnight.
type Stay struct {
	Day        time.Time
	Start, End float64
}

// Gaps returns the lengths of same-day temporary exits: the time from
// leaving to coming back on the same day.
func Gaps(stays []Stay) []float64 {
	sorted := append([]Stay(nil), stays...)
	sort.Slice(sorted, func(i, j int) bool {
		if !sorted[i].Day.Equal(sorted[j].Day) {
			return sorted[i].Day.Before(sorted[j].Day)
		}
		return sorted[i].Start < sorted[j].Start
	})
	var out []float64
	for i := 1; i < len(sorted); i++ {
		a, b := sorted[i-1], sorted[i]
		if a.Day.Equal(b.Day) && b.Start > a.End {
			out = append(out, b.Start-a.End)
		}
	}
	return out
}

// Grace returns D: the 95th percentile of the member's temporary exits,
// or DefaultGrace with fewer than MinGaps of them.
func Grace(gaps []float64) float64 {
	if len(gaps) < MinGaps {
		return DefaultGrace
	}
	s := slices.Clone(gaps)
	slices.Sort(s)
	pos := 0.95 * float64(len(s)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	return s[lo] + (s[hi]-s[lo])*(pos-float64(lo))
}

// AtLeast returns P(Σ X_i ≥ m) for independent Bernoulli X_i with success
// probabilities ps (Poisson binomial), in O(len(ps)·m).
func AtLeast(ps []float64, m int) float64 {
	if m <= 0 {
		return 1
	}
	// q[k] = P(exactly k so far) for k < m; reached accumulates P(≥ m).
	q := make([]float64, m)
	q[0] = 1
	var reached float64
	for _, p := range ps {
		p = clamp01(p)
		reached += q[m-1] * p
		for k := m - 1; k >= 1; k-- {
			q[k] = q[k]*(1-p) + q[k-1]*p
		}
		q[0] *= 1 - p
	}
	return clamp01(reached)
}

// Score is P(at least min of the members present) × P(activity going on).
func Score(presence []float64, min int, ongoing float64) float64 {
	return AtLeast(presence, min) * clamp01(ongoing)
}

func ratio(num, den float64) float64 {
	if den <= 1e-12 {
		return 0
	}
	return clamp01(num / den)
}

func clamp01(x float64) float64 {
	return math.Min(1, math.Max(0, x))
}
