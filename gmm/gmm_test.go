package gmm

import (
	"math"
	"testing"
	"time"
)

func hm(h, m int) float64 { return float64(h*60 + m) }

func repeat(v float64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = v
	}
	return out
}

func TestFitEmpty(t *testing.T) {
	if _, err := Fit(nil); err != ErrNoData {
		t.Fatalf("err = %v, want ErrNoData", err)
	}
}

func TestSinglePointIsStep(t *testing.T) {
	m, _ := Fit([]float64{hm(9, 0)})
	if m.CDF(hm(8, 59)) != 0 || m.CDF(hm(9, 0)) != 1 {
		t.Fatal("single point should be a step at that point")
	}
	if m.Representative() != hm(9, 0) {
		t.Fatal("representative of one point is that point")
	}
}

// Repeated identical times used to give a zero-width component and a
// step-shaped CDF; with the floor MinStd the CDF is smooth.
func TestIdenticalTimesAreSmooth(t *testing.T) {
	m, _ := Fit(repeat(hm(9, 0), 5))
	if got := m.CDF(hm(9, 0)); math.Abs(got-0.5) > 1e-9 {
		t.Fatalf("CDF at the point = %v, want 0.5", got)
	}
	if got := m.CDF(hm(9, 0) + MinStd); math.Abs(got-NormalCDF(1, 0, 1)) > 1e-9 {
		t.Fatalf("CDF one floor-std later = %v", got)
	}
}

func TestCDFMonotoneInUnitInterval(t *testing.T) {
	data := []float64{hm(8, 50), hm(9, 5), hm(9, 20), hm(13, 0), hm(13, 40), hm(17, 55), hm(18, 10)}
	m, _ := Fit(data)
	prev := -1.0
	for x := 0.0; x <= 1440; x += 5 {
		p := m.CDF(x)
		if p < 0 || p > 1 || p+1e-12 < prev {
			t.Fatalf("CDF(%v) = %v after %v", x, p, prev)
		}
		prev = p
	}
	if m.CDF(0) > 1e-6 || m.CDF(1439) < 1-1e-6 {
		t.Fatal("CDF should go from 0 to 1 over the day")
	}
}

// The old representative (weighted mean of centres) returned 11:20 for a
// person who comes at 8:00 four times and 18:00 twice. The heaviest
// component's centre stays on the morning peak.
func TestRepresentativeIsHeaviestComponent(t *testing.T) {
	data := append(repeat(hm(8, 0), 4), repeat(hm(18, 0), 2)...)
	m, _ := Fit(data)
	if len(m.Components) != 2 {
		t.Fatalf("components = %d, want 2", len(m.Components))
	}
	if got := m.Representative(); math.Abs(got-hm(8, 0)) > 1 {
		t.Fatalf("representative = %v, want about 08:00", got)
	}
}

func TestFitIsDeterministic(t *testing.T) {
	data := []float64{hm(9, 3), hm(9, 41), hm(10, 2), hm(12, 30), hm(13, 11), hm(16, 45)}
	a, _ := Fit(data)
	b, _ := Fit(data)
	if len(a.Components) != len(b.Components) {
		t.Fatal("fit differs between runs")
	}
	for i := range a.Components {
		if a.Components[i] != b.Components[i] {
			t.Fatal("fit differs between runs")
		}
	}
}

func TestMinutesKeepsSeconds(t *testing.T) {
	ts := time.Date(2026, 1, 1, 9, 7, 30, 0, time.UTC)
	if got := Minutes(ts); got != 547.5 {
		t.Fatalf("Minutes = %v, want 547.5", got)
	}
}

func TestPersonQuantities(t *testing.T) {
	// σ = 15 minutes, so "20 minutes late" is clearly late.
	visit, _ := FitFloor(repeat(hm(10, 0), 10), 15)
	depart, _ := FitFloor(repeat(hm(18, 0), 10), 15)
	p := Person{R: 0.8, Visit: visit, Depart: depart}

	if got := p.Visited(hm(23, 59)); math.Abs(got-0.8) > 1e-6 {
		t.Errorf("Visited(end of day) = %v, want r", got)
	}
	if got := p.Present(hm(14, 0)); math.Abs(got-0.8) > 1e-6 {
		t.Errorf("Present(14:00) = %v, want r", got)
	}
	if got := p.Present(hm(5, 0)); got > 1e-9 {
		t.Errorf("Present(05:00) = %v, want 0", got)
	}
	// Remaining at t with F(t)=0.5: 0.8·0.5 / (1 − 0.4) = 2/3.
	if got := p.Remaining(hm(10, 0)); math.Abs(got-2.0/3) > 1e-9 {
		t.Errorf("Remaining(10:00) = %v, want 2/3", got)
	}
	// A frequent visitor who is a little late is not written off. The
	// unconditional "will still visit" would be r·(1−F) ≈ 0.08 here.
	freq := Person{R: 0.9, Visit: visit}
	late := hm(10, 20)
	uncond := freq.R * (1 - visit.CDF(late))
	if cond := freq.Remaining(late); cond < 0.4 || uncond > 0.1 {
		t.Errorf("Remaining = %v (unconditional %v)", cond, uncond)
	}
}

func TestPersonWithoutData(t *testing.T) {
	p := Person{R: 0.3}
	if p.Visited(hm(12, 0)) != 0 || p.Present(hm(12, 0)) != 0 || p.Departed(hm(12, 0)) != 0 {
		t.Error("time-dependent quantities should be 0 without data")
	}
	if p.Remaining(hm(12, 0)) != 0.3 {
		t.Error("Remaining without data should be r")
	}
}

func TestQuantile(t *testing.T) {
	m, err := Fit([]float64{600, 610, 620, 630, 640, 650, 660, 670, 680, 690})
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []float64{0.25, 0.5, 0.75} {
		if got := m.CDF(m.Quantile(q)); math.Abs(got-q) > 1e-6 {
			t.Errorf("CDF(Quantile(%v)) = %v", q, got)
		}
	}
	if lo, hi := m.Quantile(0.25), m.Quantile(0.75); !(lo < 645 && 645 < hi) {
		t.Errorf("middle half [%v, %v] should contain the centre", lo, hi)
	}
}

func TestFitFloor(t *testing.T) {
	m, err := FitFloor([]float64{600, 600, 600, 600}, 45)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range m.Components {
		if c.Std < 45 {
			t.Errorf("std %v below the floor 45", c.Std)
		}
	}
	d, _ := Fit([]float64{600, 600, 600, 600})
	if d.Components[0].Std != MinStd {
		t.Errorf("default floor: %v", d.Components[0].Std)
	}
}

func TestPDFIntegratesToOne(t *testing.T) {
	m, _ := Fit([]float64{600, 620, 900, 910, 930})
	var sum float64
	for x := 0.0; x < 1440; x += 0.5 {
		sum += m.PDF(x) * 0.5
	}
	if math.Abs(sum-1) > 1e-3 {
		t.Errorf("∫PDF = %v", sum)
	}
}
