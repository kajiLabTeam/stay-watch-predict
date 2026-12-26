package rate

import (
	"math"
	"testing"
	"time"

	"github.com/kajiLabTeam/stay-watch-predict/days"
)

func uniform(n, hits int) []Observation {
	obs := make([]Observation, n)
	for i := range obs {
		obs[i] = Observation{Weight: 1, Occurred: i < hits}
	}
	return obs
}

// With uniform weights the rate equals (n + α) / (weeks + α + β), the
// formula of the earlier instruction document (PR 1).
func TestRateMatchesUnweightedBeta(t *testing.T) {
	cases := []struct {
		hits, n int
		want    float64
	}{
		{0, 1, 1.0 / 3},
		{1, 1, 2.0 / 3},
		{1, 4, 2.0 / 6},
		{16, 20, 17.0 / 22},
	}
	for _, c := range cases {
		got := Rate(uniform(c.n, c.hits), Prior{Alpha: 1, Beta: 1})
		if math.Abs(got-c.want) > 1e-12 {
			t.Errorf("(%d,%d): got %v, want %v", c.hits, c.n, got, c.want)
		}
	}
}

func TestDefaultPriorMean(t *testing.T) {
	if got := Rate(nil, DefaultPrior); math.Abs(got-0.2) > 1e-12 {
		t.Fatalf("got %v, want 0.2", got)
	}
}

func TestRateNoObservationsIsPriorMean(t *testing.T) {
	if got := Rate(nil, Prior{Alpha: 1, Beta: 3}); got != 0.25 {
		t.Fatalf("got %v, want 0.25", got)
	}
}

func TestRateInUnitInterval(t *testing.T) {
	for n := 0; n <= 30; n++ {
		for h := 0; h <= n; h++ {
			r := Rate(uniform(n, h), DefaultPrior)
			if r <= 0 || r >= 1 {
				t.Fatalf("(%d,%d): %v not in (0,1)", h, n, r)
			}
		}
	}
}

func TestDailyCountsOnlyOpenWeekdaysBeforeToday(t *testing.T) {
	first := days.Date(2026, 11, 2)  // Monday
	today := days.Date(2026, 11, 30) // Monday, excluded
	closed := days.NewSet(days.Date(2026, 11, 16))
	occurred := days.NewSet(days.Date(2026, 11, 2), days.Date(2026, 11, 9), days.Date(2026, 11, 30))
	// Open Mondays: 11/2, 11/9, 11/23 (11/16 closed, 11/30 is today).
	got := Daily(first, today, time.Monday, closed, occurred, days.Uniform{}, DefaultPrior)
	if want := (2.0 + 0.5) / (3 + 2.5); math.Abs(got-want) > 1e-12 {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestDailyRecencyFavoursRecentDays(t *testing.T) {
	first := days.Date(2026, 1, 5)
	today := days.Date(2026, 12, 21)
	var recent []time.Time
	for d := days.Date(2026, 10, 26); d.Before(today); d = d.AddDate(0, 0, 7) {
		recent = append(recent, d)
	}
	occurred := days.NewSet(recent...)
	uni := Daily(first, today, time.Monday, nil, occurred, days.Uniform{}, DefaultPrior)
	hl := Daily(first, today, time.Monday, nil, occurred, days.HalfLife{Weeks: days.DefaultHalfLifeWeeks}, DefaultPrior)
	if hl <= uni {
		t.Fatalf("half-life rate %v should exceed uniform %v when only recent weeks have visits", hl, uni)
	}
}
