// Package session turns an activity's start/end/pose logs into sessions
// (intervals during which the activity was going on), split by calendar
// day, and merges the sessions of several activities into a group.
//
// Pairing follows the implementation notes of the integrated plan:
//  1. In time order (across days), each start is paired with the first
//     end before the next start.
//  2. A start without an end ends after the activity's median duration.
//  3. An end without a start begins the median duration earlier.
//  4. Pose logs are ignored: a pause stays part of the session.
//  5. A session that crosses midnight is split into two days.
//
// The median is taken over the activity's complete sessions; with fewer
// than MinComplete of them it is DefaultDuration. Imputed sessions are
// marked so the effect of imputation can be checked.
package session

import (
	"slices"
	"sort"
	"time"
)

const (
	// DefaultDuration is used when an activity has too few complete
	// sessions to take a median.
	DefaultDuration = 60 * time.Minute
	// MinComplete is the number of complete sessions needed for the
	// median duration.
	MinComplete = 3
)

// Status is the kind of an activity log.
type Status int

const (
	Start Status = iota
	End
	Pose
)

// Log is one activity log. Time should be in the location whose calendar
// days are counted (JST).
type Log struct {
	Time   time.Time
	Status Status
}

// Session is one occurrence of the activity.
type Session struct {
	Start, End time.Time
	// Imputed is true when Start or End was filled in from the median.
	Imputed bool
}

// Interval is the part of a session within one calendar day, in minutes
// since midnight. End may be 1440 for a session cut at midnight.
type Interval struct {
	// Day is the calendar date at midnight UTC (as package days uses).
	Day        time.Time
	Start, End float64
	Imputed    bool
	// FromPrevDay is true when Start is 0:00 only because the session
	// began the day before; Start is then not a real start.
	FromPrevDay bool
	// ToNextDay is true when End is 24:00 only because the session goes
	// on into the next day; End is then not a real end.
	ToNextDay bool
}

// Build pairs logs into sessions. Logs may be in any order.
//
// Logs are paired in time order across days, so a session that runs past
// midnight (start 23:00, end 01:00) is one complete session; Split then
// cuts it at midnight.
func Build(logs []Log) []Session {
	var ls []Log
	for _, l := range logs {
		if l.Status != Pose {
			ls = append(ls, l)
		}
	}
	sort.SliceStable(ls, func(i, j int) bool { return ls[i].Time.Before(ls[j].Time) })

	type pending struct {
		t       time.Time
		isStart bool // false: an end without a start
	}
	var complete []Session
	var open []pending
	var cur *time.Time
	for _, l := range ls {
		switch l.Status {
		case Start:
			if cur != nil {
				open = append(open, pending{t: *cur, isStart: true})
			}
			t := l.Time
			cur = &t
		case End:
			if cur != nil {
				complete = append(complete, Session{Start: *cur, End: l.Time})
				cur = nil
			} else {
				open = append(open, pending{t: l.Time})
			}
		}
	}
	if cur != nil {
		open = append(open, pending{t: *cur, isStart: true})
	}

	dur := MedianDuration(complete)
	out := complete
	for _, p := range open {
		if p.isStart {
			out = append(out, Session{Start: p.t, End: p.t.Add(dur), Imputed: true})
		} else {
			out = append(out, Session{Start: p.t.Add(-dur), End: p.t, Imputed: true})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Start.Before(out[j].Start) })
	return out
}

// MedianDuration is the median length of the given sessions, or
// DefaultDuration when there are fewer than MinComplete.
func MedianDuration(complete []Session) time.Duration {
	if len(complete) < MinComplete {
		return DefaultDuration
	}
	ds := make([]time.Duration, len(complete))
	for i, s := range complete {
		ds[i] = s.End.Sub(s.Start)
	}
	slices.Sort(ds)
	n := len(ds)
	if n%2 == 1 {
		return ds[n/2]
	}
	return (ds[n/2-1] + ds[n/2]) / 2
}

// Split cuts sessions at midnight into per-day intervals.
func Split(ss []Session) []Interval {
	var out []Interval
	for _, s := range ss {
		start, end := s.Start, s.End
		cont := false
		for {
			day := dateOf(start)
			next := time.Date(start.Year(), start.Month(), start.Day()+1, 0, 0, 0, 0, start.Location())
			if !end.After(next) {
				out = append(out, Interval{Day: day, Start: minutes(start), End: minutesEnd(end, next), Imputed: s.Imputed, FromPrevDay: cont})
				break
			}
			out = append(out, Interval{Day: day, Start: minutes(start), End: 1440, Imputed: s.Imputed, FromPrevDay: cont, ToNextDay: true})
			start = next
			cont = true
		}
	}
	return out
}

// Merge joins overlapping or touching intervals on the same day, as for
// an activity group: two activities on the same day count as one day.
// A merged interval is imputed if any part of it was.
func Merge(ivs []Interval) []Interval {
	sorted := append([]Interval(nil), ivs...)
	sort.Slice(sorted, func(i, j int) bool {
		if !sorted[i].Day.Equal(sorted[j].Day) {
			return sorted[i].Day.Before(sorted[j].Day)
		}
		return sorted[i].Start < sorted[j].Start
	})
	var out []Interval
	for _, iv := range sorted {
		if n := len(out); n > 0 && out[n-1].Day.Equal(iv.Day) && iv.Start <= out[n-1].End {
			last := &out[n-1]
			if iv.Start == last.Start {
				last.FromPrevDay = last.FromPrevDay || iv.FromPrevDay
			}
			switch {
			case iv.End > last.End:
				last.End = iv.End
				last.ToNextDay = iv.ToNextDay
			case iv.End == last.End:
				last.ToNextDay = last.ToNextDay || iv.ToNextDay
			}
			out[n-1].Imputed = out[n-1].Imputed || iv.Imputed
			continue
		}
		out = append(out, iv)
	}
	return out
}

// Days returns the distinct days that have at least one interval, in
// ascending order.
func Days(ivs []Interval) []time.Time {
	seen := map[time.Time]bool{}
	var out []time.Time
	for _, iv := range ivs {
		if !seen[iv.Day] {
			seen[iv.Day] = true
			out = append(out, iv.Day)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Before(out[j]) })
	return out
}

// Starts and Ends return the start and end minutes of all intervals, for
// fitting the time-of-day distributions. They include the 0:00 and 24:00
// of sessions cut at midnight; see FromPrevDay and ToNextDay.
func Starts(ivs []Interval) []float64 {
	out := make([]float64, len(ivs))
	for i, iv := range ivs {
		out[i] = iv.Start
	}
	return out
}

// Ends returns the end minutes of all intervals.
func Ends(ivs []Interval) []float64 {
	out := make([]float64, len(ivs))
	for i, iv := range ivs {
		out[i] = iv.End
	}
	return out
}

func dateOf(t time.Time) time.Time {
	y, m, d := t.Date()
	return time.Date(y, m, d, 0, 0, 0, 0, time.UTC)
}

func minutes(t time.Time) float64 {
	h, m, s := t.Clock()
	return float64(h*60+m) + float64(s)/60
}

// minutesEnd is minutes(end), except that an end exactly at the next
// midnight is 1440 rather than 0.
func minutesEnd(end, nextMidnight time.Time) float64 {
	if end.Equal(nextMidnight) {
		return 1440
	}
	return minutes(end)
}
