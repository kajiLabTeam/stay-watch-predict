package score

import (
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/kajiLabTeam/stay-watch-predict/days"
	"github.com/kajiLabTeam/stay-watch-predict/rate"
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
	usual := []float64{0.5, 0.5}
	// A later day: today = usual, the score is the activity's probability.
	if got := Score(usual, usual, 2, 0.4); math.Abs(got-0.4) > 1e-12 {
		t.Fatalf("same turnout: got %v, want 0.4", got)
	}
	// Both in the room: P_today = 1, P_usual = 0.25, so 0.1 × 4.
	if got := Score([]float64{1, 1}, usual, 2, 0.1); math.Abs(got-0.4) > 1e-12 {
		t.Fatalf("both here: got %v, want 0.4", got)
	}
	// One not coming: no game.
	if got := Score([]float64{1, 0}, usual, 2, 0.4); got != 0 {
		t.Fatalf("one missing: got %v, want 0", got)
	}
	if got := Score([]float64{1, 1}, usual, 2, 0.5); got != 1 {
		t.Fatalf("cap: got %v, want 1", got)
	}
	if got := Score([]float64{1, 1}, []float64{0, 0}, 2, 0.3); got != 0.3 {
		t.Fatalf("usual 0: got %v, want 0.3", got)
	}
}

// A member who usually goes home around 18:30.
var leaves1830 = Member{R: 0.9, Visit: normal(hm(10, 0), 30), Depart: normal(hm(18, 30), 15)}

func TestSteppedOutMidday(t *testing.T) {
	m := leaves1830
	m.State, m.Return = SteppedOut, 0.8
	if p := Presence(m, 14, hm(13, 30)); math.Abs(p-0.8) > 0.01 {
		t.Errorf("out at midday: %v, want about Return", p)
	}
	m.Return = 0
	if p := Presence(m, 14, hm(13, 30)); p != 0 {
		t.Errorf("not coming back: %v, want 0", p)
	}
}

func TestSteppedOutAtUsualHomeTime(t *testing.T) {
	m := leaves1830
	m.State, m.Return = SteppedOut, 0.8
	p := Presence(m, 18, hm(18, 40))
	if p < 0.1 || p > 0.6 {
		t.Errorf("out around 18:30: %v, want well below Return", p)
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

func TestExits(t *testing.T) {
	d := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	stays := []Stay{
		{Day: d, Start: hm(13, 0), End: hm(18, 0)},
		{Day: d, Start: hm(10, 0), End: hm(12, 0)},
		{Day: d.AddDate(0, 0, 1), Start: hm(9, 0), End: 1440},
	}
	got := Exits(stays)
	want := []Exit{{Day: d, Left: hm(12, 0), Back: true, Away: 60}, {Day: d, Left: hm(18, 0)}}
	if len(got) != len(want) {
		t.Fatalf("exits = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("exits = %v, want %v", got, want)
		}
	}
}

func TestReturnModel(t *testing.T) {
	today := time.Date(2026, 12, 10, 0, 0, 0, 0, time.UTC)
	var exits []Exit
	// Every day: lunch at about 12:00 for 10–80 minutes, home at about 18:00.
	for i := range 8 {
		d := today.AddDate(0, 0, -1-i)
		exits = append(exits,
			Exit{Day: d, Left: 715 + float64(i)*2, Back: true, Away: float64(10 * (i + 1))},
			Exit{Day: d, Left: 1075 + float64(i)*2})
	}
	// A future exit must not be used.
	exits = append(exits, Exit{Day: today, Left: 1080, Back: true, Away: 500})
	m := NewReturnModel(exits, today, days.Uniform{}, rate.DefaultPrior, 0)
	if p := m.P(720, 0); p < 0.99 {
		t.Errorf("leaving at noon: %v, want about 1", p)
	}
	if p := m.P(1080, 0); p > 0.01 {
		t.Errorf("leaving at 18:00: %v, want about 0", p)
	}
	// Away 40 at noon: 4 of 8 lunches were longer, still likely.
	if p := m.P(720, 40); p < 0.9 {
		t.Errorf("noon, 40 minutes: %v", p)
	}
	if p := m.P(720, 90); p != 0 {
		t.Errorf("longer than any comeback: %v, want 0", p)
	}
	// Midway between the two, the share p decides (8.5 / 18.5 with the prior).
	if p := NewReturnModel(nil, today, days.Uniform{}, rate.DefaultPrior, 0).P(720, 0); math.Abs(p-0.2) > 1e-12 {
		t.Errorf("no data: %v, want the prior mean", p)
	}
}

func TestHourWindow(t *testing.T) {
	w := HourWindow(13)
	if len(w) != 6 || w[0] != hm(13, 0) || w[5] != hm(13, 50) {
		t.Fatalf("window = %v", w)
	}
}
