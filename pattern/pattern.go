// Package pattern computes layer 3 of the prediction (prototype): a
// person's kinds of day. Each visited day is one point (arrival time,
// length of stay); a full-covariance 2-D Gaussian mixture over all
// weekdays groups the days into patterns such as "morning to evening".
// How often each pattern occurs is counted per weekday and, for weekdays
// with few days, pulled towards the person's overall mix (Smooth).
//
// Unlike layer 2 this keeps arrival and departure together, so "here the
// whole hour" can be predicted, and each pattern can be shown to the user.
// Whether it beats layer 2 is for the backtest to decide.
package pattern

import (
	"errors"
	"math"
	"math/rand"
	"time"
)

const (
	maxComponents = 4
	// MinDaysForMixture: with fewer days a single component is used.
	MinDaysForMixture = 20
	// MinStd is the floor of each axis' standard deviation, in minutes.
	MinStd    = 15.0
	restarts  = 10
	maxIters  = 200
	tolerance = 1e-6
	// Samples is the number of simulated days per component for the
	// occupancy curve.
	Samples = 2000
	// Points is the number of 10-minute points in a day.
	Points = 144
	// Seed makes fitting and sampling reproducible.
	Seed = 1
)

// ErrNoData is returned when there are no days to fit.
var ErrNoData = errors.New("pattern: no data")

// Day is one visited day.
type Day struct {
	Date time.Time
	// Visit is the arrival time and Stay the time until leaving, in minutes.
	Visit, Stay float64
	// Weight is the recency weight of the day (1 if unweighted).
	Weight float64
}

// Component is one pattern.
type Component struct {
	// Weight is the mixture weight.
	Weight float64
	// Mean is (arrival, stay) in minutes.
	Mean [2]float64
	// Cov is the 2×2 covariance.
	Cov [2][2]float64
	// Occupancy[i] is the share of this pattern's days in the room at
	// i×10 minutes.
	Occupancy [Points]float64
}

// Pattern is a fitted set of patterns with per-weekday counts.
type Pattern struct {
	Components []Component
	// Counts[w][k] is c_{w,k}: the summed weight of weekday-w days
	// assigned to component k.
	Counts [7][]float64
	// Overall[k] is π_k: component k's share of all weighted days.
	Overall []float64
}

// Fit fits the patterns to days.
func Fit(ds []Day) (*Pattern, error) {
	if len(ds) == 0 {
		return nil, ErrNoData
	}
	xs := make([][2]float64, len(ds))
	for i, d := range ds {
		xs[i] = [2]float64{d.Visit, d.Stay}
	}
	upper := 1
	if len(ds) >= MinDaysForMixture {
		upper = min(maxComponents, len(ds))
	}
	rng := rand.New(rand.NewSource(Seed))
	var best []gauss
	bestBIC := math.Inf(1)
	for k := 1; k <= upper; k++ {
		var fit []gauss
		bestLL := math.Inf(-1)
		for range restarts {
			g, ll := em(xs, initPlusPlus(xs, k, rng))
			if ll > bestLL {
				bestLL, fit = ll, g
			}
		}
		// Parameters: k·(2 means + 3 covariances) + (k − 1) weights.
		bic := -2*bestLL + float64(6*k-1)*math.Log(float64(len(xs)))
		if bic < bestBIC {
			bestBIC, best = bic, fit
		}
	}

	p := &Pattern{Overall: make([]float64, len(best))}
	for w := range p.Counts {
		p.Counts[w] = make([]float64, len(best))
	}
	var total float64
	for i, x := range xs {
		k := argmax(resp(x, best))
		w := ds[i].Weight
		p.Counts[ds[i].Date.Weekday()][k] += w
		p.Overall[k] += w
		total += w
	}
	if total > 0 {
		for k := range p.Overall {
			p.Overall[k] /= total
		}
	}
	srng := rand.New(rand.NewSource(Seed))
	for _, g := range best {
		p.Components = append(p.Components, Component{
			Weight:    g.w,
			Mean:      g.mu,
			Cov:       g.cov,
			Occupancy: occupancy(g, srng),
		})
	}
	return p, nil
}

// Smooth returns P(k | w) = (c_{w,k} + λ·π_k) / (Σ_k c_{w,k} + λ): the
// weekday's mix pulled towards the overall mix by λ pseudo-days.
func (p *Pattern) Smooth(w time.Weekday, lambda float64) []float64 {
	c := p.Counts[w]
	var sum float64
	for _, v := range c {
		sum += v
	}
	out := make([]float64, len(c))
	den := sum + lambda
	for k := range c {
		if den <= 0 {
			out[k] = p.Overall[k]
			continue
		}
		out[k] = (c[k] + lambda*p.Overall[k]) / den
	}
	return out
}

// Presence returns r·Σ_k P(k | w)·Occupancy_k at each 10-minute point.
func (p *Pattern) Presence(w time.Weekday, lambda, r float64) [Points]float64 {
	var out [Points]float64
	mix := p.Smooth(w, lambda)
	for k, c := range p.Components {
		for i := range out {
			out[i] += r * mix[k] * c.Occupancy[i]
		}
	}
	return out
}

type gauss struct {
	w   float64
	mu  [2]float64
	cov [2][2]float64
}

func occupancy(g gauss, rng *rand.Rand) [Points]float64 {
	l := cholesky(g.cov)
	var occ [Points]float64
	for range Samples {
		z0, z1 := rng.NormFloat64(), rng.NormFloat64()
		visit := g.mu[0] + l[0][0]*z0
		stay := math.Max(0, g.mu[1]+l[1][0]*z0+l[1][1]*z1)
		for i := range occ {
			t := float64(i * 10)
			if visit <= t && t < visit+stay {
				occ[i]++
			}
		}
	}
	for i := range occ {
		occ[i] /= Samples
	}
	return occ
}

// initPlusPlus picks k centres by k-means++ and starts with equal weights
// and the floor covariance widened to the data's spread.
func initPlusPlus(xs [][2]float64, k int, rng *rand.Rand) []gauss {
	centres := [][2]float64{xs[rng.Intn(len(xs))]}
	for len(centres) < k {
		d := make([]float64, len(xs))
		var sum float64
		for i, x := range xs {
			best := math.Inf(1)
			for _, c := range centres {
				best = math.Min(best, sq(x[0]-c[0])+sq(x[1]-c[1]))
			}
			d[i] = best
			sum += best
		}
		if sum == 0 {
			centres = append(centres, xs[rng.Intn(len(xs))])
			continue
		}
		u := rng.Float64() * sum
		for i := range xs {
			u -= d[i]
			if u <= 0 {
				centres = append(centres, xs[i])
				break
			}
		}
		if u > 0 {
			centres = append(centres, xs[len(xs)-1])
		}
	}
	cov := sampleCov(xs)
	floorCov(&cov)
	gs := make([]gauss, k)
	for i, c := range centres {
		gs[i] = gauss{w: 1 / float64(k), mu: c, cov: cov}
	}
	return gs
}

func em(xs [][2]float64, gs []gauss) ([]gauss, float64) {
	k := len(gs)
	r := make([][]float64, len(xs))
	prev := math.Inf(-1)
	var ll float64
	for range maxIters {
		ll = 0
		for i, x := range xs {
			dens := make([]float64, k)
			var tot float64
			for j, g := range gs {
				dens[j] = g.w * pdf(x, g)
				tot += dens[j]
			}
			if tot == 0 {
				for j := range dens {
					dens[j] = 1 / float64(k)
				}
			} else {
				for j := range dens {
					dens[j] /= tot
				}
				ll += math.Log(tot)
			}
			r[i] = dens
		}
		for j := range gs {
			var n float64
			var mu [2]float64
			for i, x := range xs {
				n += r[i][j]
				mu[0] += r[i][j] * x[0]
				mu[1] += r[i][j] * x[1]
			}
			if n < 1e-9 {
				gs[j].w = 0
				continue
			}
			mu[0] /= n
			mu[1] /= n
			var cov [2][2]float64
			for i, x := range xs {
				d0, d1 := x[0]-mu[0], x[1]-mu[1]
				cov[0][0] += r[i][j] * d0 * d0
				cov[0][1] += r[i][j] * d0 * d1
				cov[1][1] += r[i][j] * d1 * d1
			}
			cov[0][0] /= n
			cov[0][1] /= n
			cov[1][1] /= n
			cov[1][0] = cov[0][1]
			floorCov(&cov)
			gs[j] = gauss{w: n / float64(len(xs)), mu: mu, cov: cov}
		}
		if math.Abs(ll-prev) < tolerance {
			break
		}
		prev = ll
	}
	return gs, ll
}

func resp(x [2]float64, gs []gauss) []float64 {
	out := make([]float64, len(gs))
	for j, g := range gs {
		out[j] = g.w * pdf(x, g)
	}
	return out
}

func argmax(v []float64) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func pdf(x [2]float64, g gauss) float64 {
	det := g.cov[0][0]*g.cov[1][1] - g.cov[0][1]*g.cov[1][0]
	if det <= 0 {
		return 0
	}
	d0, d1 := x[0]-g.mu[0], x[1]-g.mu[1]
	q := (g.cov[1][1]*d0*d0 - 2*g.cov[0][1]*d0*d1 + g.cov[0][0]*d1*d1) / det
	return math.Exp(-0.5*q) / (2 * math.Pi * math.Sqrt(det))
}

// floorCov raises each variance to at least MinStd² and keeps the
// correlation below 0.99 so the matrix stays positive definite.
func floorCov(c *[2][2]float64) {
	f := MinStd * MinStd
	c[0][0] = math.Max(c[0][0], f)
	c[1][1] = math.Max(c[1][1], f)
	lim := 0.99 * math.Sqrt(c[0][0]*c[1][1])
	c[0][1] = math.Max(-lim, math.Min(lim, c[0][1]))
	c[1][0] = c[0][1]
}

func sampleCov(xs [][2]float64) [2][2]float64 {
	var mu [2]float64
	for _, x := range xs {
		mu[0] += x[0]
		mu[1] += x[1]
	}
	n := float64(len(xs))
	mu[0] /= n
	mu[1] /= n
	var c [2][2]float64
	for _, x := range xs {
		d0, d1 := x[0]-mu[0], x[1]-mu[1]
		c[0][0] += d0 * d0
		c[0][1] += d0 * d1
		c[1][1] += d1 * d1
	}
	c[0][0] /= n
	c[0][1] /= n
	c[1][1] /= n
	c[1][0] = c[0][1]
	return c
}

func cholesky(c [2][2]float64) [2][2]float64 {
	var l [2][2]float64
	l[0][0] = math.Sqrt(c[0][0])
	l[1][0] = c[1][0] / l[0][0]
	l[1][1] = math.Sqrt(math.Max(0, c[1][1]-l[1][0]*l[1][0]))
	return l
}

func sq(x float64) float64 { return x * x }
