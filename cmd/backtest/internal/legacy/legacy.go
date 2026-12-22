// Package legacy reproduces the current (pre-plan) prediction so the
// backtest can compare against it: counts divided by weeks, multiplied by
// a GMM CDF fitted to (for people) 30-minute-rounded times.
//
// The clustering is the backend's deterministic EM with a variance floor
// of 1e-6. The slackbot's own GMM uses random k-means++ starts and the
// n−1 standard deviation; the formula is the same, so this stands in for
// both.
package legacy

import (
	"math"
	"sort"
	"time"
)

const (
	maxComponents = 4
	maxEMIters    = 100
	emTolerance   = 1e-6
	varianceFloor = 1e-6
)

// Weeks is the backend's and slackbot's week count: whole weeks from the
// first log's date to today, plus one.
func Weeks(first, today time.Time) int {
	days := int(today.Sub(first).Hours() / 24)
	return days/7 + 1
}

// Round30 rounds minutes to the nearest 30, as the backend does.
func Round30(m float64) float64 { return math.Round(m/30) * 30 }

type cluster struct {
	data   []float64
	center float64
}

// Model is the cumulative count function P(t) = Σ_c (n_c / weeks)·Φ.
type Model struct {
	clusters []cluster
	n        int
	weeks    int
}

// Fit fits the legacy model. Times are minutes since midnight.
func Fit(times []float64, weeks int) *Model {
	m := &Model{n: len(times), weeks: weeks}
	if len(times) == 0 || weeks <= 0 {
		return m
	}
	if len(times) == 1 {
		m.clusters = []cluster{{data: times, center: times[0]}}
		return m
	}
	m.clusters = clustering(times)
	return m
}

// P is the expected number of occurrences by t per day (the old
// "probability"), not clamped.
func (m *Model) P(t float64) float64 {
	if m.n == 0 || m.weeks <= 0 {
		return 0
	}
	w := float64(m.weeks)
	var p float64
	for _, c := range m.clusters {
		if len(c.data) == 1 {
			if t >= c.data[0] {
				p += 1 / w
			}
			continue
		}
		sd := popStd(c.data)
		if sd == 0 {
			if t >= c.center {
				p += float64(len(c.data)) / w
			}
			continue
		}
		p += normalCDF(t, c.center, sd) * float64(len(c.data)) / w
	}
	return p
}

// Total is N / weeks.
func (m *Model) Total() float64 {
	if m.weeks <= 0 {
		return 0
	}
	return float64(m.n) / float64(m.weeks)
}

func clustering(data []float64) []cluster {
	upper := min(maxComponents, len(data))
	var best []gaussian
	bestBIC := math.Inf(1)
	for k := 1; k <= upper; k++ {
		comps, ll := fitEM(data, k)
		if b := -2*ll + float64(3*k-1)*math.Log(float64(len(data))); b < bestBIC {
			bestBIC, best = b, comps
		}
	}
	buckets := make([][]float64, len(best))
	for _, x := range data {
		bi, bd := 0, math.Inf(-1)
		for c, g := range best {
			if d := g.w * pdf(x, g.mu, math.Sqrt(g.v)); d > bd {
				bi, bd = c, d
			}
		}
		buckets[bi] = append(buckets[bi], x)
	}
	var out []cluster
	for c, b := range buckets {
		if len(b) > 0 {
			out = append(out, cluster{data: b, center: best[c].mu})
		}
	}
	return out
}

type gaussian struct{ w, mu, v float64 }

func fitEM(data []float64, k int) ([]gaussian, float64) {
	sorted := append([]float64(nil), data...)
	sort.Float64s(sorted)
	n := len(sorted)
	comps := make([]gaussian, k)
	for c := range k {
		s, e := c*n/k, (c+1)*n/k
		if e <= s {
			e = s + 1
		}
		e = min(e, n)
		mu, v := meanVar(sorted[s:e])
		comps[c] = gaussian{w: float64(e-s) / float64(n), mu: mu, v: math.Max(v, varianceFloor)}
	}
	resp := make([][]float64, n)
	for i := range resp {
		resp[i] = make([]float64, k)
	}
	prev := math.Inf(-1)
	for range maxEMIters {
		ll := 0.0
		for i, x := range data {
			tot := 0.0
			for c, g := range comps {
				resp[i][c] = g.w * pdf(x, g.mu, math.Sqrt(g.v))
				tot += resp[i][c]
			}
			if tot == 0 {
				for c := range comps {
					resp[i][c] = 1 / float64(k)
				}
				continue
			}
			for c := range comps {
				resp[i][c] /= tot
			}
			ll += math.Log(tot)
		}
		for c := range comps {
			sr := 0.0
			for i := range data {
				sr += resp[i][c]
			}
			if sr == 0 {
				comps[c].w = 0
				continue
			}
			mu := 0.0
			for i, x := range data {
				mu += resp[i][c] * x
			}
			mu /= sr
			v := 0.0
			for i, x := range data {
				v += resp[i][c] * (x - mu) * (x - mu)
			}
			comps[c] = gaussian{w: sr / float64(n), mu: mu, v: math.Max(v/sr, varianceFloor)}
		}
		done := math.Abs(ll-prev) < emTolerance
		prev = ll
		if done {
			break
		}
	}
	ll := 0.0
	for _, x := range data {
		tot := 0.0
		for _, g := range comps {
			tot += g.w * pdf(x, g.mu, math.Sqrt(g.v))
		}
		if tot > 0 {
			ll += math.Log(tot)
		}
	}
	return comps, ll
}

func meanVar(xs []float64) (float64, float64) {
	mu := 0.0
	for _, x := range xs {
		mu += x
	}
	mu /= float64(len(xs))
	v := 0.0
	for _, x := range xs {
		v += (x - mu) * (x - mu)
	}
	return mu, v / float64(len(xs))
}

func popStd(xs []float64) float64 {
	_, v := meanVar(xs)
	return math.Sqrt(v)
}

func pdf(x, mu, sd float64) float64 {
	z := (x - mu) / sd
	return math.Exp(-0.5*z*z) / (sd * math.Sqrt(2*math.Pi))
}

func normalCDF(x, mu, sd float64) float64 {
	return 0.5 * math.Erfc(-(x-mu)/(sd*math.Sqrt2))
}
