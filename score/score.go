// Package score computes the success score of an activity in an hour:
// the probability that the activity takes place then, corrected by how
// much more (or less) likely than usual it is that enough interested
// members are in the room today (see Score). The per-member presence
// probability p_i(H) is corrected with today's actual state (in the room,
// stepped out, not arrived yet, written off).
//
// Time-of-day distributions are passed in as functions, so this package
// does not depend on how they were fitted.
package score

import (
	"math"
	"sort"
	"time"

	"github.com/kajiLabTeam/stay-watch-predict/days"
	"github.com/kajiLabTeam/stay-watch-predict/gmm"
	"github.com/kajiLabTeam/stay-watch-predict/rate"
)

const (
	// DefaultAbsentThreshold is θ_absent: a member whose probability of
	// still arriving today falls below it is treated as not coming. 0.2
	// was chosen in the evaluation (wrong in 4.5% of the cases).
	DefaultAbsentThreshold = 0.2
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
	// Return is the probability of coming back today given that the
	// member is still away now (SteppedOut only); see ReturnModel.
	Return float64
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
		// Comes back × has not gone home by t (share of usual days).
		if m.Depart == nil {
			return clamp01(m.Return)
		}
		return clamp01(m.Return) * (1 - m.Depart(t))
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

// Exit is one time a member left the room before 24:00: when, whether
// they came back the same day, and if so after how many minutes.
type Exit struct {
	Day  time.Time
	Left float64
	Back bool
	Away float64
}

// Exits lists every exit in stays (the last one of a day too, which is
// not a coming back). Stays ending at 24:00 or later are not exits.
func Exits(stays []Stay) []Exit {
	sorted := append([]Stay(nil), stays...)
	sort.Slice(sorted, func(i, j int) bool {
		if !sorted[i].Day.Equal(sorted[j].Day) {
			return sorted[i].Day.Before(sorted[j].Day)
		}
		return sorted[i].Start < sorted[j].Start
	})
	var out []Exit
	for i, a := range sorted {
		if a.End >= 1440 {
			continue
		}
		e := Exit{Day: a.Day, Left: a.End}
		for _, b := range sorted[i+1:] {
			if !b.Day.Equal(a.Day) {
				break
			}
			if b.Start >= a.End {
				e.Back, e.Away = true, b.Start-a.End
				break
			}
		}
		out = append(out, e)
	}
	return out
}

// ReturnModel estimates whether a member who left comes back today,
// from their past exits (all weekdays, days before today, weighted by w):
//
//	p     share of exits followed by coming back (rate.Rate, shared prior)
//	f_b   time-of-day distribution of exits followed by coming back (GMM)
//	f_h   time-of-day distribution of exits not followed by one (going home)
//	S(g)  share of comebacks with an absence longer than g minutes
//
// For a member who left at t and has been away for g minutes,
//
//	P = p·f_b(t)·S(g) / (p·f_b(t)·S(g) + (1 − p)·f_h(t))
//
// so leaving at the usual home time counts as going home, and the longer
// the absence, the less likely a comeback. It has no settings of its own:
// the weighting, prior and GMM floor are the shared ones.
type ReturnModel struct {
	p            float64
	back, home   *gmm.Model
	away, weight []float64
	sum          float64
}

// NewReturnModel fits the model to exits before today.
func NewReturnModel(exits []Exit, today time.Time, w days.Weighting, prior rate.Prior, minStd float64) ReturnModel {
	today = days.Of(today)
	var m ReturnModel
	var obs []rate.Observation
	var backAt, homeAt []float64
	for _, e := range exits {
		if !days.Of(e.Day).Before(today) {
			continue
		}
		wt := w.Weight(days.Of(e.Day), today)
		obs = append(obs, rate.Observation{Weight: wt, Occurred: e.Back})
		if e.Back {
			backAt = append(backAt, e.Left)
			m.away = append(m.away, e.Away)
			m.weight = append(m.weight, wt)
			m.sum += wt
		} else {
			homeAt = append(homeAt, e.Left)
		}
	}
	m.p = rate.Rate(obs, prior)
	m.back, _ = gmm.FitFloor(backAt, minStd)
	m.home, _ = gmm.FitFloor(homeAt, minStd)
	return m
}

// P is the probability of coming back today after leaving at left and
// being away for away minutes.
func (m ReturnModel) P(left, away float64) float64 {
	if m.sum <= 0 {
		// No comeback seen yet: only the prior says anything.
		if away > 0 {
			return 0
		}
		return m.p
	}
	var longer float64
	for i, a := range m.away {
		if a > away {
			longer += m.weight[i]
		}
	}
	b, h := m.p*longer/m.sum, 1-m.p
	// Time of day: with both kinds of exit seen, weigh by how typical
	// leaving at this time is for each.
	if m.back != nil && m.home != nil {
		b *= m.back.PDF(left)
		h *= m.home.PDF(left)
	}
	if b+h <= 0 {
		return 0
	}
	return clamp01(b / (b + h))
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

// Score is the success score of an activity in an hour:
//
//	P(activity) × P_today(N ≥ min) / P_usual(N ≥ min)
//
// P(activity) is the activity's own probability for the hour (it starts,
// or goes on), from its past days. Those days already had the usual
// turnout, so P(activity) already holds "enough people came" once; the
// presence of the members must not be multiplied in again. Instead it is
// scaled by how much more likely than usual it is today that at least min
// interested members are in the room: today uses today's state, usual the
// same members as State Tomorrow. For a later day today = usual and the
// score is P(activity). The result is capped at 1; with usual = 0 the
// ratio is undefined and P(activity) is returned.
func Score(today, usual []float64, min int, activity float64) float64 {
	u := AtLeast(usual, min)
	if u <= 0 {
		return clamp01(activity)
	}
	return clamp01(activity * AtLeast(today, min) / u)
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
