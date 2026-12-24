package metrics

import (
	"math"
	"testing"
)

func value(rows []Row, metric, bin string) float64 {
	for _, r := range rows {
		if r.Metric == metric && r.Bin == bin {
			return r.Value
		}
	}
	return math.NaN()
}

func TestBrierLoglossCalibration(t *testing.T) {
	s := New()
	k := Key{"m", "q", "all"}
	s.Add(k, 0.8, true)
	s.Add(k, 0.8, false)
	s.Add(k, 0.0, false)
	rows := s.Rows()
	if got, want := value(rows, "brier", ""), (0.04+0.64+0)/3; math.Abs(got-want) > 1e-12 {
		t.Errorf("brier = %v, want %v", got, want)
	}
	wantLL := (-math.Log(0.8) - math.Log(0.2) - math.Log(1-Eps)) / 3
	if got := value(rows, "logloss", ""); math.Abs(got-wantLL) > 1e-12 {
		t.Errorf("logloss = %v, want %v", got, wantLL)
	}
	if got := value(rows, "calibration_observed", "0.8-0.9"); got != 0.5 {
		t.Errorf("observed in 0.8-0.9 = %v, want 0.5", got)
	}
	if got := value(rows, "calibration_n", "0.0-0.1"); got != 1 {
		t.Errorf("n in 0.0-0.1 = %v, want 1", got)
	}
}

func TestOneGoesToLastBin(t *testing.T) {
	s := New()
	s.Add(Key{"m", "q", "all"}, 1, true)
	if got := value(s.Rows(), "calibration_n", "0.9-1.0"); got != 1 {
		t.Errorf("p=1 should be in the last bin, got %v", got)
	}
}
