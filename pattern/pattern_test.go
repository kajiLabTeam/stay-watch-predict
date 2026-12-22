package pattern

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

// Two kinds of day: 9:00 for 4 hours (Mondays and Wednesdays) and 13:00
// for 6 hours (Tuesdays and Thursdays), 60 days with a little noise.
func twoKinds() []Day {
	rng := rand.New(rand.NewSource(7))
	start := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC) // Monday
	var ds []Day
	for i := 0; len(ds) < 60; i++ {
		d := start.AddDate(0, 0, i)
		var v, s float64
		switch d.Weekday() {
		case time.Monday, time.Wednesday:
			v, s = 540, 240
		case time.Tuesday, time.Thursday:
			v, s = 780, 360
		default:
			continue
		}
		ds = append(ds, Day{Date: d, Visit: v + rng.NormFloat64()*10, Stay: s + rng.NormFloat64()*10, Weight: 1})
	}
	return ds
}

func TestFindsTwoPatterns(t *testing.T) {
	p, err := Fit(twoKinds())
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Components) != 2 {
		t.Fatalf("components = %d, want 2", len(p.Components))
	}
	mon := p.Smooth(time.Monday, 0)
	tue := p.Smooth(time.Tuesday, 0)
	km, kt := argmax(mon), argmax(tue)
	if km == kt || mon[km] < 0.99 || tue[kt] < 0.99 {
		t.Fatalf("Monday %v, Tuesday %v", mon, tue)
	}
	if m := p.Components[km].Mean; math.Abs(m[0]-540) > 10 || math.Abs(m[1]-240) > 10 {
		t.Errorf("Monday pattern mean %v", m)
	}
}

// Occupancy keeps arrival and departure together: a Monday person is in
// at 11:00 and gone at 15:00, a Tuesday person the other way round.
func TestPresenceKeepsJointPattern(t *testing.T) {
	p, _ := Fit(twoKinds())
	mon := p.Presence(time.Monday, 0, 1)
	tue := p.Presence(time.Tuesday, 0, 1)
	at := func(h int) int { return h * 6 }
	if mon[at(11)] < 0.95 || mon[at(15)] > 0.05 {
		t.Errorf("Monday 11:00 %v, 15:00 %v", mon[at(11)], mon[at(15)])
	}
	if tue[at(11)] > 0.05 || tue[at(15)] < 0.95 {
		t.Errorf("Tuesday 11:00 %v, 15:00 %v", tue[at(11)], tue[at(15)])
	}
}

// A weekday with no days of its own falls back to the overall mix.
func TestSmoothingWithoutDays(t *testing.T) {
	p, _ := Fit(twoKinds())
	sat := p.Smooth(time.Saturday, 5)
	for k := range sat {
		if math.Abs(sat[k]-p.Overall[k]) > 1e-12 {
			t.Fatalf("Saturday %v, overall %v", sat, p.Overall)
		}
	}
	// λ pulls a weekday towards the overall mix.
	if p.Smooth(time.Monday, 20)[argmax(p.Smooth(time.Monday, 0))] >= p.Smooth(time.Monday, 0)[argmax(p.Smooth(time.Monday, 0))] {
		t.Error("smoothing should lower the weekday's own dominant share")
	}
}

func TestFewDaysUseOneComponent(t *testing.T) {
	p, _ := Fit(twoKinds()[:MinDaysForMixture-1])
	if len(p.Components) != 1 {
		t.Fatalf("components = %d, want 1", len(p.Components))
	}
}

func TestDeterministic(t *testing.T) {
	a, _ := Fit(twoKinds())
	b, _ := Fit(twoKinds())
	if len(a.Components) != len(b.Components) || a.Components[0].Mean != b.Components[0].Mean || a.Components[0].Occupancy != b.Components[0].Occupancy {
		t.Fatal("fit is not reproducible")
	}
}

func TestIdenticalDaysStayFinite(t *testing.T) {
	var ds []Day
	for i := range 25 {
		ds = append(ds, Day{Date: time.Date(2026, 6, 1+i, 0, 0, 0, 0, time.UTC), Visit: 600, Stay: 300, Weight: 1})
	}
	p, err := Fit(ds)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range p.Components {
		if math.IsNaN(c.Mean[0]) || c.Cov[0][0] < MinStd*MinStd-1e-9 {
			t.Fatalf("component %+v", c)
		}
	}
	if _, err := Fit(nil); err != ErrNoData {
		t.Errorf("err = %v", err)
	}
}
