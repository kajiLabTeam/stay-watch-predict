// Package gmm computes layer 2 of the prediction: the time-of-day
// distribution on days when the event happens, as a 1-D Gaussian mixture
// whose number of components (1..4) is chosen by BIC.
//
// The fit is the one the backend used (EM from a deterministic quantile
// initialization, hard assignment to the most likely component), with
// three changes from the integrated plan:
//   - times are not rounded to 30 minutes;
//   - the variance floor is MinStd² (45 min)², so repeated identical times no
//     longer produce zero-width components;
//   - the representative time is the centre of the heaviest component,
//     not the weighted mean of the centres.
//
// The CDF is conditional on the event happening that day: it rises from
// 0 to 1. Multiply it by the daily rate r (package rate) to get
// unconditional probabilities; see Person.
package gmm

import (
	"errors"
	"math"
	"sort"
	"time"
)

const (
	maxComponents = 4
	maxEMIters    = 100
	emTolerance   = 1e-6
	// MinStd is the lower bound on a component's standard deviation, in
	// minutes, shared by people, activities and groups. It also absorbs
	// detection delay. 45 minutes was chosen on the selection period
	// (2026-06 to 09) from 15, 30 and 45 minutes with sweep.py.
	MinStd = 45.0
)

// ErrNoData is returned when fitting zero points.
var ErrNoData = errors.New("gmm: no data")

// Minutes returns the minutes since midnight of t's clock time, without
// rounding.
func Minutes(t time.Time) float64 {
	h, m, s := t.Clock()
	return float64(h*60+m) + float64(s)/60
}

// Component is one cluster of the fitted mixture.
type Component struct {
	// Center is the fitted mean of the component, in minutes.
	Center float64
	// Std is the standard deviation of the points assigned to the
	// component, floored at MinStd.
	Std float64
	// N is the number of points assigned to the component.
	N int
}

// Model is a fitted time-of-day distribution.
type Model struct {
	Components []Component
	n          int
	single     float64 // the only point, when n == 1
}

// Fit fits the mixture to times (minutes since midnight) with the floor
// MinStd. Each element is one occurrence, for example the first entry of
// one day.
func Fit(times []float64) (*Model, error) { return FitFloor(times, MinStd) }

// FitFloor is Fit with minStd as the lower bound on each component's
// standard deviation (MinStd when minStd ≤ 0). The same floor is used for
// people and activities.
func FitFloor(times []float64, minStd float64) (*Model, error) {
	if minStd <= 0 {
		minStd = MinStd
	}
	floor := minStd * minStd
	n := len(times)
	if n == 0 {
		return nil, ErrNoData
	}
	if n == 1 {
		return &Model{
			Components: []Component{{Center: times[0], Std: minStd, N: 1}},
			n:          1,
			single:     times[0],
		}, nil
	}

	upper := min(maxComponents, n)
	var best []gaussian
	bestBIC := math.Inf(1)
	for k := 1; k <= upper; k++ {
		comps, ll := fitEM(times, k, floor)
		if b := bic(ll, k, n); b < bestBIC {
			bestBIC = b
			best = comps
		}
	}
	return &Model{Components: assign(times, best, minStd), n: n}, nil
}

// N returns the number of points the model was fitted to.
func (m *Model) N() int { return m.n }

// CDF returns the share of occurrences at or before t (minutes), given
// that the event happens that day. It rises from 0 to 1. A model fitted
// to a single point is a step at that point.
func (m *Model) CDF(t float64) float64 {
	if m.n == 1 {
		if t >= m.single {
			return 1
		}
		return 0
	}
	var p float64
	for _, c := range m.Components {
		p += NormalCDF(t, c.Center, c.Std) * float64(c.N) / float64(m.n)
	}
	return clamp01(p)
}

// Representative returns the centre of the heaviest component, in
// minutes. Ties go to the earlier component.
func (m *Model) Representative() float64 {
	best := m.Components[0]
	for _, c := range m.Components[1:] {
		if c.N > best.N {
			best = c
		}
	}
	return best.Center
}

// PDF returns the density of the mixture at t (per minute). A model
// fitted to a single point is a normal of width MinStd (or the floor
// used) around it.
func (m *Model) PDF(t float64) float64 {
	var p float64
	for _, c := range m.Components {
		p += normalPDF(t, c.Center, c.Std) * float64(c.N) / float64(m.n)
	}
	return p
}

// Quantile returns the time t at which CDF(t) = q, for q in (0, 1), found
// by bisection over [−1440, 2880] minutes. A model fitted to a single
// point returns that point. The range [Quantile(0.25), Quantile(0.75)] is
// the middle half of the days: "on half of the days it happens, it happens
// in this range".
func (m *Model) Quantile(q float64) float64 {
	if m.n == 1 {
		return m.single
	}
	lo, hi := -1440.0, 2880.0
	for range 60 {
		mid := (lo + hi) / 2
		if m.CDF(mid) < q {
			lo = mid
		} else {
			hi = mid
		}
	}
	return (lo + hi) / 2
}

// Person combines the daily rate r (layer 1) with the conditional time
// distributions of arrival and departure (layer 2). Visit or Depart is nil
// when there is no data for that weekday; every time-dependent quantity
// is then 0.
type Person struct {
	R      float64
	Visit  *Model
	Depart *Model
}

// Visited is the probability of having arrived by t: r·F_visit(t).
func (p Person) Visited(t float64) float64 {
	if p.Visit == nil {
		return 0
	}
	return p.R * p.Visit.CDF(t)
}

// Departed is the probability of having left by t: r·F_depart(t).
func (p Person) Departed(t float64) float64 {
	if p.Depart == nil {
		return 0
	}
	return p.R * p.Depart.CDF(t)
}

// Present is the probability of being in the room at t:
// r·(F_visit(t) − F_depart(t)), floored at 0.
func (p Person) Present(t float64) float64 {
	if p.Visit == nil || p.Depart == nil {
		return 0
	}
	return math.Max(0, p.R*(p.Visit.CDF(t)-p.Depart.CDF(t)))
}

// Remaining is the probability of still arriving today, given no arrival
// by t: r(1 − F(t)) / (1 − r·F(t)). With no arrival data it is r.
func (p Person) Remaining(t float64) float64 {
	if p.Visit == nil {
		return p.R
	}
	f := p.Visit.CDF(t)
	den := 1 - p.R*f
	if den <= 0 {
		return 0
	}
	return clamp01(p.R * (1 - f) / den)
}

// NormalCDF is the CDF of N(mean, std²) at x.
func NormalCDF(x, mean, std float64) float64 {
	return 0.5 * math.Erfc(-(x-mean)/(std*math.Sqrt2))
}

func normalPDF(x, mean, std float64) float64 {
	z := (x - mean) / std
	return math.Exp(-0.5*z*z) / (std * math.Sqrt(2*math.Pi))
}

func clamp01(x float64) float64 {
	return math.Min(1, math.Max(0, x))
}

type gaussian struct {
	weight, mean, variance float64
}

// fitEM fits k components by EM from a quantile initialization and
// returns them with their log-likelihood.
func fitEM(data []float64, k int, varianceFloor float64) ([]gaussian, float64) {
	comps := initQuantiles(data, k, varianceFloor)
	n := len(data)
	resp := make([][]float64, n)
	for i := range resp {
		resp[i] = make([]float64, k)
	}
	dens := make([]float64, k)
	prev := math.Inf(-1)
	for range maxEMIters {
		ll := 0.0
		for i, x := range data {
			total := 0.0
			for c, g := range comps {
				dens[c] = g.weight * normalPDF(x, g.mean, math.Sqrt(g.variance))
				total += dens[c]
			}
			if total == 0 {
				for c := range comps {
					resp[i][c] = 1 / float64(k)
				}
				continue
			}
			for c := range comps {
				resp[i][c] = dens[c] / total
			}
			ll += math.Log(total)
		}
		for c := range comps {
			sumR := 0.0
			for i := range data {
				sumR += resp[i][c]
			}
			if sumR == 0 {
				comps[c].weight = 0
				continue
			}
			mean := 0.0
			for i, x := range data {
				mean += resp[i][c] * x
			}
			mean /= sumR
			variance := 0.0
			for i, x := range data {
				d := x - mean
				variance += resp[i][c] * d * d
			}
			variance = math.Max(variance/sumR, varianceFloor)
			comps[c] = gaussian{weight: sumR / float64(n), mean: mean, variance: variance}
		}
		converged := math.Abs(ll-prev) < emTolerance
		prev = ll
		if converged {
			break
		}
	}
	return comps, logLikelihood(data, comps)
}

func logLikelihood(data []float64, comps []gaussian) float64 {
	ll := 0.0
	for _, x := range data {
		total := 0.0
		for _, g := range comps {
			total += g.weight * normalPDF(x, g.mean, math.Sqrt(g.variance))
		}
		if total > 0 {
			ll += math.Log(total)
		}
	}
	return ll
}

func initQuantiles(data []float64, k int, varianceFloor float64) []gaussian {
	sorted := append([]float64(nil), data...)
	sort.Float64s(sorted)
	n := len(sorted)
	comps := make([]gaussian, k)
	for c := range k {
		start, end := c*n/k, (c+1)*n/k
		if end <= start {
			end = start + 1
		}
		if end > n {
			end = n
		}
		bucket := sorted[start:end]
		mean, variance := meanVar(bucket)
		comps[c] = gaussian{
			weight:   float64(len(bucket)) / float64(n),
			mean:     mean,
			variance: math.Max(variance, varianceFloor),
		}
	}
	return comps
}

// assign hard-assigns each point to its most likely component and
// returns the non-empty components in order of their centres.
func assign(data []float64, comps []gaussian, minStd float64) []Component {
	buckets := make([][]float64, len(comps))
	for _, x := range data {
		best, bestD := 0, math.Inf(-1)
		for c, g := range comps {
			if d := g.weight * normalPDF(x, g.mean, math.Sqrt(g.variance)); d > bestD {
				best, bestD = c, d
			}
		}
		buckets[best] = append(buckets[best], x)
	}
	var out []Component
	for c, b := range buckets {
		if len(b) == 0 {
			continue
		}
		_, variance := meanVar(b)
		out = append(out, Component{
			Center: comps[c].mean,
			Std:    math.Max(math.Sqrt(variance), minStd),
			N:      len(b),
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Center < out[j].Center })
	return out
}

// meanVar returns the mean and population variance of xs.
func meanVar(xs []float64) (float64, float64) {
	mean := 0.0
	for _, v := range xs {
		mean += v
	}
	mean /= float64(len(xs))
	variance := 0.0
	for _, v := range xs {
		d := v - mean
		variance += d * d
	}
	return mean, variance / float64(len(xs))
}

// bic is −2·logL + (3k − 1)·log n.
func bic(ll float64, k, n int) float64 {
	return -2*ll + float64(3*k-1)*math.Log(float64(n))
}
