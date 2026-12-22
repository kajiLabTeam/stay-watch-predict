package days

import (
	"math"
	"testing"
	"time"
)

func TestOfUsesOwnLocation(t *testing.T) {
	jst := time.FixedZone("JST", 9*60*60)
	ts := time.Date(2026, 12, 22, 1, 30, 0, 0, jst) // 2026-12-21 16:30 UTC
	if got, want := Of(ts), Date(2026, 12, 22); !got.Equal(want) {
		t.Fatalf("Of = %v, want %v", got, want)
	}
}

func TestOpenExcludesTodayAndClosed(t *testing.T) {
	first := Date(2026, 12, 1)
	today := Date(2026, 12, 8)
	closed := NewSet(Date(2026, 12, 3))
	got := Open(first, today, closed)
	if len(got) != 6 {
		t.Fatalf("len = %d, want 6 (7 days minus 1 closed): %v", len(got), got)
	}
	for _, d := range got {
		if d.Equal(today) {
			t.Fatal("today must be excluded")
		}
		if d.Equal(Date(2026, 12, 3)) {
			t.Fatal("closed day must be excluded")
		}
	}
}

func TestOnWeekday(t *testing.T) {
	all := Open(Date(2026, 11, 1), Date(2026, 12, 1), nil)
	tue := OnWeekday(all, time.Tuesday)
	if len(tue) != 4 {
		t.Fatalf("Tuesdays in Nov 2026 = %d, want 4", len(tue))
	}
}

func TestHalfLife(t *testing.T) {
	today := Date(2026, 12, 22)
	h := HalfLife{Weeks: 8}
	cases := []struct {
		age  int
		want float64
	}{{0, 1}, {56, 0.5}, {112, 0.25}}
	for _, c := range cases {
		got := h.Weight(today.AddDate(0, 0, -c.age), today)
		if math.Abs(got-c.want) > 1e-12 {
			t.Errorf("age %d: got %v, want %v", c.age, got, c.want)
		}
	}
}

func TestWindow(t *testing.T) {
	today := Date(2026, 12, 22)
	w := Window{Weeks: 2}
	if w.Weight(today.AddDate(0, 0, -14), today) != 1 {
		t.Error("2 weeks ago should be inside a 2-week window")
	}
	if w.Weight(today.AddDate(0, 0, -15), today) != 0 {
		t.Error("15 days ago should be outside a 2-week window")
	}
}

func TestBetweenAcrossDST(t *testing.T) {
	ny, err := time.LoadLocation("America/New_York")
	if err != nil {
		t.Skip("no tzdata")
	}
	a := time.Date(2026, 3, 7, 12, 0, 0, 0, ny)
	b := time.Date(2026, 3, 9, 12, 0, 0, 0, ny)
	if got := Between(a, b); got != 2 {
		t.Fatalf("Between = %d, want 2", got)
	}
}
