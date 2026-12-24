// Package metrics aggregates prediction records into Brier score, log
// loss and calibration bins.
package metrics

import (
	"fmt"
	"math"
	"sort"
)

// Bins is the number of calibration bins over [0, 1].
const Bins = 10

// Eps clips probabilities for the log loss so a confident miss (for
// example a 0/1 baseline) gives a large but finite loss.
const Eps = 1e-3

// Key groups records: one method on one quantity.
type Key struct {
	Method, Quantity, Scope string
}

type acc struct {
	n                int
	brier, logloss   float64
	binN             [Bins]int
	binPred, binObsd [Bins]float64
}

// Summary accumulates records.
type Summary struct {
	m map[Key]*acc
}

// New returns an empty summary.
func New() *Summary { return &Summary{m: map[Key]*acc{}} }

// Add adds one prediction and its outcome.
func (s *Summary) Add(k Key, pred float64, actual bool) {
	a := s.m[k]
	if a == nil {
		a = &acc{}
		s.m[k] = a
	}
	y := 0.0
	if actual {
		y = 1
	}
	p := math.Min(1, math.Max(0, pred))
	a.n++
	a.brier += (p - y) * (p - y)
	pc := math.Min(1-Eps, math.Max(Eps, p))
	a.logloss += -(y*math.Log(pc) + (1-y)*math.Log(1-pc))
	b := min(int(p*Bins), Bins-1)
	a.binN[b]++
	a.binPred[b] += p
	a.binObsd[b] += y
}

// Row is one line of summary.csv.
type Row struct {
	Method, Quantity, Scope, Metric, Bin string
	Value                                float64
}

// Rows returns the summary in long form, sorted by method and quantity:
// n, brier and logloss per key, then per non-empty calibration bin the
// count, the mean prediction and the observed rate.
func (s *Summary) Rows() []Row {
	keys := make([]Key, 0, len(s.m))
	for k := range s.m {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].Quantity != keys[j].Quantity {
			return keys[i].Quantity < keys[j].Quantity
		}
		if keys[i].Scope != keys[j].Scope {
			return keys[i].Scope < keys[j].Scope
		}
		return keys[i].Method < keys[j].Method
	})
	var out []Row
	for _, k := range keys {
		a := s.m[k]
		n := float64(a.n)
		out = append(out,
			Row{k.Method, k.Quantity, k.Scope, "n", "", n},
			Row{k.Method, k.Quantity, k.Scope, "brier", "", a.brier / n},
			Row{k.Method, k.Quantity, k.Scope, "logloss", "", a.logloss / n},
		)
		for b := range Bins {
			if a.binN[b] == 0 {
				continue
			}
			bin := fmt.Sprintf("%.1f-%.1f", float64(b)/Bins, float64(b+1)/Bins)
			bn := float64(a.binN[b])
			out = append(out,
				Row{k.Method, k.Quantity, k.Scope, "calibration_n", bin, bn},
				Row{k.Method, k.Quantity, k.Scope, "calibration_mean_pred", bin, a.binPred[b] / bn},
				Row{k.Method, k.Quantity, k.Scope, "calibration_observed", bin, a.binObsd[b] / bn},
			)
		}
	}
	return out
}
