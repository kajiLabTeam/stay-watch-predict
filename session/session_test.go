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

// A session that really runs past midnight is paired as one complete
// session and split at midnight, not imputed from the median.
func TestBuildPairsAcrossMidnight(t *testing.T) {
	jst := time.FixedZone("JST", 9*3600)
	at := func(day, h, m int) time.Time { return time.Date(2026, 12, day, h, m, 0, 0, jst) }
	logs := []Log{
		// Three complete 30-minute sessions make the median 30 minutes,
		// so imputation would give a visibly different result.
		{Time: at(1, 10, 0), Status: Start}, {Time: at(1, 10, 30), Status: End},
		{Time: at(2, 10, 0), Status: Start}, {Time: at(2, 10, 30), Status: End},
		{Time: at(3, 10, 0), Status: Start}, {Time: at(3, 10, 30), Status: End},
		{Time: at(4, 23, 0), Status: Start}, {Time: at(5, 1, 0), Status: End},
	}
	ss := Build(logs)
	if len(ss) != 4 {
		t.Fatalf("got %d sessions, want 4: %+v", len(ss), ss)
	}
	last := ss[3]
	if last.Imputed || !last.Start.Equal(at(4, 23, 0)) || !last.End.Equal(at(5, 1, 0)) {
		t.Fatalf("crossing session = %+v, want 23:00-01:00 not imputed", last)
	}
	ivs := Split(ss[3:])
	if len(ivs) != 2 {
		t.Fatalf("got %d intervals, want 2: %+v", len(ivs), ivs)
	}
	if ivs[0].Start != 1380 || ivs[0].End != 1440 || ivs[1].Start != 0 || ivs[1].End != 60 {
		t.Fatalf("intervals = %+v, want 1380-1440 and 0-60", ivs)
	}
	if ivs[0].Imputed || ivs[1].Imputed {
		t.Fatalf("intervals marked imputed: %+v", ivs)
	}
}

func TestSplitMarksMidnight(t *testing.T) {
	loc := time.FixedZone("JST", 9*60*60)
	ivs := Split([]Session{{
		Start: time.Date(2026, 10, 5, 23, 0, 0, 0, loc),
		End:   time.Date(2026, 10, 6, 1, 0, 0, 0, loc),
	}})
	if len(ivs) != 2 {
		t.Fatalf("got %+v", ivs)
	}
	if ivs[0].FromPrevDay || !ivs[0].ToNextDay {
		t.Errorf("23:00–24:00 piece: %+v", ivs[0])
	}
	if !ivs[1].FromPrevDay || ivs[1].ToNextDay {
		t.Errorf("0:00–1:00 piece: %+v", ivs[1])
	}
	// A session ending exactly at midnight is not cut.
	end := Split([]Session{{
		Start: time.Date(2026, 10, 5, 23, 0, 0, 0, loc),
		End:   time.Date(2026, 10, 6, 0, 0, 0, 0, loc),
	}})
	if len(end) != 1 || end[0].End != 1440 || end[0].ToNextDay {
		t.Errorf("ends at 24:00: %+v", end)
	}
}

func TestMergeKeepsMidnightFlags(t *testing.T) {
	d := time.Date(2026, 10, 6, 0, 0, 0, 0, time.UTC)
	got := Merge([]Interval{
		{Day: d, Start: 0, End: 60, FromPrevDay: true},
		{Day: d, Start: 30, End: 90},
		{Day: d, Start: 1380, End: 1440, ToNextDay: true},
		{Day: d, Start: 1400, End: 1420},
	})
	if len(got) != 2 {
		t.Fatalf("got %+v", got)
	}
	if !got[0].FromPrevDay || got[0].ToNextDay || got[0].End != 90 {
		t.Errorf("morning: %+v", got[0])
	}
	if got[1].FromPrevDay || !got[1].ToNextDay {
		t.Errorf("night: %+v", got[1])
	}
}
