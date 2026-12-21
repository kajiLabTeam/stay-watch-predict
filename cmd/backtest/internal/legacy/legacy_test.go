package legacy

import (
	"math"
	"testing"
	"time"
)

// Values of the backend's stat.GetProbability before the plan.
func TestMatchesBackend(t *testing.T) {
	m := Fit([]float64{540}, 4)
	if got := m.P(600); got != 0.25 {
		t.Errorf("single log, weeks=4, t=10:00: %v, want 0.25", got)
	}
	if got := m.P(480); got != 0 {
		t.Errorf("before the log: %v, want 0", got)
	}
	z := Fit([]float64{540, 540, 540}, 3)
	if got := z.P(600); got != 1 {
		t.Errorf("zero-variance cluster: %v, want 1", got)
	}
}

func TestExpectedCountsCanExceedOne(t *testing.T) {
	m := Fit([]float64{600, 610, 900, 905, 620, 910}, 3) // two per day
	if m.Total() != 2 {
		t.Fatalf("total = %v, want 2", m.Total())
	}
	if got := m.P(1439); math.Abs(got-2) > 1e-6 {
		t.Errorf("P(end of day) = %v, want 2 (not a probability)", got)
	}
}

func TestWeeks(t *testing.T) {
	a := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	if Weeks(a, a) != 1 || Weeks(a, a.AddDate(0, 0, 13)) != 2 || Weeks(a, a.AddDate(0, 0, 14)) != 3 {
		t.Error("weeks are whole weeks plus one")
	}
}

func TestRound30(t *testing.T) {
	if Round30(9*60+14) != 540 || Round30(9*60+15) != 570 {
		t.Error("rounds to the nearest 30 minutes")
	}
}
