// Package rate computes layer 1 of the prediction: the probability that
// something (a visit, an activity) happens on a given day, as the
// posterior mean of a Beta prior updated with weighted open days.
package rate

import (
	"time"

	"github.com/kajiLabTeam/stay-watch-predict/days"
)

// Prior is a Beta(Alpha, Beta) prior on the daily rate.
type Prior struct {
	Alpha, Beta float64
}

// DefaultPrior is the prior used for every rate (visits, activities,
// groups, coming back from a temporary exit): a prior mean of 0.2 worth
// 2.5 days. It was chosen on the selection period (2026-06 to 09) over
// α = β = 1, because most people and activities are absent on most days.
var DefaultPrior = Prior{Alpha: 0.5, Beta: 2}

// Observation is one open day: its weight and whether the event happened.
type Observation struct {
	Weight   float64
	Occurred bool
}

// Rate returns (Σ_{occurred} w + α) / (Σ w + α + β). It never fails: with
// no observations it returns the prior mean α / (α + β).
func Rate(obs []Observation, p Prior) float64 {
	var hit, all float64
	for _, o := range obs {
		all += o.Weight
		if o.Occurred {
			hit += o.Weight
		}
	}
	return (hit + p.Alpha) / (all + p.Alpha + p.Beta)
}

// Observe builds observations from open days: day d is weighted by w and
// counts as occurred when it is in occurred.
func Observe(open []time.Time, occurred days.Set, today time.Time, w days.Weighting) []Observation {
	obs := make([]Observation, len(open))
	for i, d := range open {
		obs[i] = Observation{Weight: w.Weight(d, today), Occurred: occurred.Has(d)}
	}
	return obs
}

// Daily is the usual entry point: the rate on weekday given the first day
// of data, today, closed days and the dates on which the event happened.
// Only open days in [first, today) on weekday are counted.
func Daily(first, today time.Time, weekday time.Weekday, closed, occurred days.Set, w days.Weighting, p Prior) float64 {
	open := days.OnWeekday(days.Open(first, today, closed), weekday)
	return Rate(Observe(open, occurred, today, w), p)
}
