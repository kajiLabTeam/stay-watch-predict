package session

import (
	"testing"
	"time"
)

var jst = time.FixedZone("JST", 9*60*60)

func at(day, h, m int) time.Time { return time.Date(2026, 12, day, h, m, 0, 0, jst) }

func lg(t time.Time, s Status) Log { return Log{Time: t, Status: s} }

func TestPairsStartWithFirstEnd(t *testing.T) {
	ss := Build([]Log{
		lg(at(1, 15, 0), End),
		lg(at(1, 13, 0), Start),
		lg(at(1, 14, 0), Pose),
	})
	if len(ss) != 1 || ss[0].Imputed {
		t.Fatalf("got %+v", ss)
	}
	if !ss[0].Start.Equal(at(1, 13, 0)) || !ss[0].End.Equal(at(1, 15, 0)) {
		t.Fatalf("got %+v", ss[0])
	}
}

func TestMissingEndUsesDefaultWithFewComplete(t *testing.T) {
	ss := Build([]Log{lg(at(1, 13, 0), Start), lg(at(1, 14, 0), Start), lg(at(1, 14, 30), End)})
	if len(ss) != 2 {
		t.Fatalf("got %d sessions", len(ss))
	}
	if !ss[0].Imputed || !ss[0].End.Equal(at(1, 14, 0)) {
		t.Fatalf("first start should end after 60 min (imputed): %+v", ss[0])
	}
	if ss[1].Imputed {
		t.Fatal("second session is complete")
	}
}

func TestMedianFromCompleteSessions(t *testing.T) {
	logs := []Log{
		lg(at(1, 10, 0), Start), lg(at(1, 10, 30), End),
		lg(at(2, 10, 0), Start), lg(at(2, 10, 40), End),
		lg(at(3, 10, 0), Start), lg(at(3, 12, 0), End),
		lg(at(4, 16, 0), End),  // no start
		lg(at(5, 9, 0), Start), // no end
	}
	ss := Build(logs)
	var imputed []Session
	for _, s := range ss {
		if s.Imputed {
			imputed = append(imputed, s)
		}
	}
	if len(imputed) != 2 {
		t.Fatalf("imputed = %d, want 2", len(imputed))
	}
	// Median of 30, 40, 120 minutes is 40.
	if !imputed[0].Start.Equal(at(4, 15, 20)) {
		t.Errorf("end without start: %+v", imputed[0])
	}
	if !imputed[1].End.Equal(at(5, 9, 40)) {
		t.Errorf("start without end: %+v", imputed[1])
	}
}

func TestSplitAtMidnight(t *testing.T) {
	ivs := Split([]Session{{Start: at(1, 23, 30), End: at(2, 0, 30), Imputed: true}})
	if len(ivs) != 2 {
		t.Fatalf("got %+v", ivs)
	}
	if ivs[0].Start != 23*60+30 || ivs[0].End != 1440 {
		t.Errorf("first part %+v", ivs[0])
	}
	if ivs[1].Start != 0 || ivs[1].End != 30 || !ivs[1].Imputed {
		t.Errorf("second part %+v", ivs[1])
	}
	if !ivs[1].Day.Equal(time.Date(2026, 12, 2, 0, 0, 0, 0, time.UTC)) {
		t.Errorf("second day %v", ivs[1].Day)
	}
}

func TestSplitEndingAtMidnight(t *testing.T) {
	ivs := Split([]Session{{Start: at(1, 23, 0), End: at(2, 0, 0)}})
	if len(ivs) != 1 || ivs[0].End != 1440 {
		t.Fatalf("got %+v", ivs)
	}
}

// Two activities in a group on the same day count as one day, and their
// overlapping sessions become one interval.
func TestMergeGroup(t *testing.T) {
	a := Split([]Session{{Start: at(1, 13, 0), End: at(1, 15, 0)}})
	b := Split([]Session{{Start: at(1, 14, 0), End: at(1, 16, 0), Imputed: true}, {Start: at(1, 18, 0), End: at(1, 19, 0)}})
	m := Merge(append(a, b...))
	if len(m) != 2 {
		t.Fatalf("got %+v", m)
	}
	if m[0].Start != 13*60 || m[0].End != 16*60 || !m[0].Imputed {
		t.Errorf("merged %+v", m[0])
	}
	if got := Days(m); len(got) != 1 {
		t.Errorf("days = %v, want one day", got)
	}
}
