package score

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func normal(mean, std float64) CDF {
	return func(t float64) float64 { return 0.5 * math.Erfc(-(t-mean)/(std*math.Sqrt2)) }
}

func hm(h, m int) float64 { return float64(h*60 + m) }

// enumerate computes P(Σ X_i ≥ m) by listing all outcomes.
func enumerate(ps []float64, m int) float64 {
	var total float64
	for mask := 0; mask < 1<<len(ps); mask++ {
		pr, k := 1.0, 0
		for i, p := range ps {
			if mask&(1<<i) != 0 {
				pr *= p
				k++
			} else {
				pr *= 1 - p
			}
		}
		if k >= m {
			total += pr
		}
	}
	return total
}

func TestAtLeastMatchesEnumeration(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for trial := 0; trial < 200; trial++ {
		n := rng.Intn(9)
		ps := make([]float64, n)
		for i := range ps {
			ps[i] = rng.Float64()
		}
		for m := 0; m <= n+1; m++ {
			got, want := AtLeast(ps, m), enumerate(ps, m)
			if math.Abs(got-want) > 1e-12 {
				t.Fatalf("ps=%v m=%d: got %v want %v", ps, m, got, want)
			}
		}
	}
}

func TestScore(t *testing.T) {
	got := Score([]float64{1, 1, 0.5}, 3, 0.4)
	if math.Abs(got-0.2) > 1e-12 {
		t.Fatalf("got %v, want 0.5·0.4", got)
	}
}

// A member who usually goes home around 18:30.
var leaves1830 = Member{R: 0.9, Visit: normal(hm(10, 0), 30), Depart: normal(hm(18, 30), 15)}

func TestSteppedOutMidday(t *testing.T) {
	m := leaves1830
	m.State, m.LeftAt, m.Grace = SteppedOut, hm(13, 0), 60
	if p := Presence(m, 13, hm(13, 30)); p < 0.95 {
		t.Errorf("13:00 out, now 13:30: %v, want about 1", p)
	}
	if p := Presence(m, 14, hm(13, 30)); p < 0.95 {
		t.Errorf("an hour later: %v, want about 1", p)
	}
	if p := Presence(m, 14, hm(14, 10)); p != 0 {
		t.Errorf("past D: %v, want 0", p)
	}
}

func TestSteppedOutAtUsualHomeTime(t *testing.T) {
	m := leaves1830
	m.State, m.LeftAt, m.Grace = SteppedOut, hm(18, 30), 60
	p := Presence(m, 18, hm(18, 40))
	if p < 0.1 || p > 0.6 {
		t.Errorf("18:30 out, now 18:40: %v, want well below 1", p)
	}
	if later := Presence(m, 19, hm(18, 40)); later >= p {
		t.Errorf("next hour %v should be lower than %v", later, p)
	}
}

func TestInRoom(t *testing.T) {
	m := leaves1830
	m.State = InRoom
	if p := Presence(m, 15, hm(15, 20)); p != 1 {
		t.Errorf("current hour: %v, want 1", p)
	}
	if p := Presence(m, 16, hm(15, 20)); p < 0.99 {
		t.Errorf("next hour: %v, want about 1", p)
	}
	if p := Presence(m, 19, hm(18, 20)); p > 0.5 {
		t.Errorf("19:00 for someone who leaves at 18:30: %v", p)
	}
}

func TestNotArrivedAndNotComing(t *testing.T) {
	m := leaves1830
	m.State = NotArrived
	early := Presence(m, 12, hm(9, 0))
	if early < 0.8 {
		t.Errorf("not arrived at 9:00, presence at noon: %v", early)
	}
	late := Presence(m, 12, hm(11, 30))
	if late >= early {
		t.Errorf("being late should lower the value: %v >= %v", late, early)
	}
	m.State = NotComing
	if Presence(m, 12, hm(11, 30)) != 0 {
		t.Error("NotComing must be 0")
	}
}

func TestPastHourIsZeroExceptTomorrow(t *testing.T) {
	m := leaves1830
	m.State = NotArrived
	if Presence(m, 10, hm(12, 0)) != 0 {
		t.Error("past hour should be 0")
	}
	m.State = Tomorrow
	if p := Presence(m, 14, hm(20, 0)); math.Abs(p-0.9) > 0.01 {
		t.Errorf("tomorrow 14:00: %v, want about r", p)
	}
}

func TestNotComingUsesConditionalProbability(t *testing.T) {
	visit := normal(hm(10, 0), 15)
	if IsNotComing(0.9, visit, hm(10, 20), DefaultAbsentThreshold) {
		t.Error("a frequent visitor 20 minutes late should not be written off")
	}
	if !IsNotComing(0.9, visit, hm(12, 0), DefaultAbsentThreshold) {
		t.Error("two hours late should be written off")
	}
	if Remaining(0.4, nil, hm(12, 0)) != 0.4 {
		t.Error("no arrival data: remaining is r")
	}
}

func TestGapsAndGrace(t *testing.T) {
	d := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	stays := []Stay{
		{Day: d, Start: hm(13, 0), End: hm(18, 0)},
		{Day: d, Start: hm(10, 0), End: hm(12, 0)},
		{Day: d.AddDate(0, 0, 1), Start: hm(9, 0), End: hm(10, 0)},
	}
	gaps := Gaps(stays)
	if len(gaps) != 1 || gaps[0] != 60 {
		t.Fatalf("gaps = %v, want [60]", gaps)
	}
	if Grace(gaps) != DefaultGrace {
		t.Error("fewer than 5 gaps: default D")
	}
	g := Grace([]float64{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210})
	if math.Abs(g-200) > 1e-9 {
		t.Errorf("95th percentile = %v, want 200", g)
	}
}

func TestHourWindow(t *testing.T) {
	w := HourWindow(13)
	if len(w) != 6 || w[0] != hm(13, 0) || w[5] != hm(13, 50) {
		t.Fatalf("window = %v", w)
	}
}
