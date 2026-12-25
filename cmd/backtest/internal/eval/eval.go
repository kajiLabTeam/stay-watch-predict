// Package eval runs the walk-forward backtest: for each open day d in the
// evaluation period it predicts with each method using only data before
// d, and emits one record per prediction with the actual outcome.
package eval

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"time"

	"github.com/kajiLabTeam/stay-watch-predict/activity"
	"github.com/kajiLabTeam/stay-watch-predict/cmd/backtest/internal/legacy"
	"github.com/kajiLabTeam/stay-watch-predict/days"
	"github.com/kajiLabTeam/stay-watch-predict/gmm"
	"github.com/kajiLabTeam/stay-watch-predict/rate"
	"github.com/kajiLabTeam/stay-watch-predict/score"
	"github.com/kajiLabTeam/stay-watch-predict/session"
)

// Method names.
const (
	Legacy      = "legacy"       // current system: counts ÷ weeks × GMM
	Layer12     = "layer12"      // plan: rate (layer 1) × GMM (layer 2)
	WeekdayMean = "weekday-mean" // share of past open same-weekday days
	LastWeek    = "last-week"    // same as the most recent open same weekday
)

// AllMethods lists every method.
var AllMethods = []string{Legacy, Layer12, WeekdayMean, LastWeek}

// Quantity names.
const (
	Presence        = "presence"         // person × 10 min: in the room at t
	ActivityStart   = "activity_start"   // activity/group × hour: a session starts in [H, H+1)
	ActivityEnd     = "activity_end"     // activity/group × hour: a session ends in [H, H+1)
	ActivityOngoing = "activity_ongoing" // activity/group × hour: goes on ≥ 20 min in a row within [H, H+1)
	NoShow          = "noshow"           // person not arrived by H:00: will still arrive
	TemporaryExit   = "temporary_exit"   // each exit: comes back the same day
	// SuccessStart and SuccessOngoing are the success score of an
	// activity or group for the next day (no live state): P(enough
	// interested members present) × the chance it starts (goes on ≥ 20
	// minutes) in the hour. The outcome is that it started (went on).
	SuccessStart   = "success_start"
	SuccessOngoing = "success_ongoing"
)

// ActivityQuantities lists the activity quantities.
var ActivityQuantities = []string{ActivityStart, ActivityEnd, ActivityOngoing}

// Scopes. People are always ScopeAll; an activity is ScopeIndividual and
// a group is scoped by its name (for example "遊び").
const (
	ScopeAll        = "all"
	ScopeIndividual = "individual"
)

// Stay is one stay from the backend's logs (start_at, end_at), in JST.
type Stay struct {
	User       int64
	Start, End time.Time
}

// ActivityLog is one activity log from the slackbot, in JST.
type ActivityLog struct {
	Event  uint
	Time   time.Time
	Status session.Status
}

// Group is an activity group.
type Group struct {
	Name   string
	Events []uint
}

// Dataset is everything the backtest reads.
type Dataset struct {
	Stays      []Stay
	Closed     days.Set
	Activities []ActivityLog
	Groups     []Group
	// Interest lists, per event, the backend user IDs of the members
	// interested in it; MinNumber is each event's minimum number of
	// players. Both are needed for the success score and may be nil.
	Interest  map[uint][]int64
	MinNumber map[uint]int
}

// Config controls a run.
type Config struct {
	// From and To are the first and last evaluation dates (inclusive).
	From, To time.Time
	Methods  []string
	// TrainWeeks limits the history to the last K weeks before d; 0 uses
	// everything.
	TrainWeeks int
	// ActiveWeeks: a person is evaluated on d only if they stayed at least
	// once in the ActiveWeeks weeks before d.
	ActiveWeeks int
	Weighting   days.Weighting
	Prior       rate.Prior
	// GroupPrior, when set, is the prior for groups (Prior is then used
	// for people and individual activities only).
	GroupPrior *rate.Prior
	// Times, when set, receives each representative-time prediction.
	Times func(TimeRecord)
	// FromHour and ToHour bound the evaluated hours: [FromHour, ToHour).
	FromHour, ToHour int
}

// Record is one prediction with its outcome.
type Record struct {
	Method, Quantity, Scope, Subject string
	Date                             time.Time
	Minute                           int
	Pred                             float64
	Actual                           bool
	// HistoryWeeks is how many weeks of history the prediction had;
	// Rate is the layer-12 daily rate r of the subject that day.
	HistoryWeeks int
	Rate         float64
}

// TimeRecord is a representative time of a day the person came: the
// predicted visit (departure) time and the actual first visit (last
// departure), in minutes.
type TimeRecord struct {
	Subject      string
	Date         time.Time
	Kind         string // "visit" or "departure"
	Pred, Actual float64
}

// Run evaluates every open day in [cfg.From, cfg.To] and calls emit for
// each record.
func Run(ds Dataset, cfg Config, emit func(Record)) error {
	if cfg.ToHour <= cfg.FromHour {
		return fmt.Errorf("eval: empty hour range %d-%d", cfg.FromHour, cfg.ToHour)
	}
	people := groupStays(ds.Stays)
	// The actual sessions are built from logs up to To only, so that the
	// median used to fill in a missing start or end, and so the result,
	// does not change with logs added after the evaluation period.
	var acts []ActivityLog
	for _, l := range ds.Activities {
		if !days.Of(l.Time).After(days.Of(cfg.To)) {
			acts = append(acts, l)
		}
	}
	subjects := buildSubjects(acts, ds.Groups, ds.Interest, ds.MinNumber)
	for _, d := range days.Open(cfg.From, days.Of(cfg.To).AddDate(0, 0, 1), ds.Closed) {
		models := map[int64]gmm.Person{}
		for _, p := range people {
			if p.first.Before(d) {
				models[p.user] = personModel(p, d, ds.Closed, cfg).model
			}
			evalPerson(p, d, ds.Closed, cfg, emit)
		}
		for _, s := range subjects {
			evalSubject(s, d, ds.Closed, cfg, models, emit)
		}
	}
	return nil
}

func weeksBetween(lo, d time.Time) int { return int(d.Sub(lo).Hours() / 24 / 7) }

func has(methods []string, m string) bool { return slices.Contains(methods, m) }

// ---- people ----

type interval struct{ start, end float64 }

type personDay struct {
	ivs           []interval // sorted by start, cut at 24:00
	visit, depart float64
}

type person struct {
	id    string
	user  int64
	first time.Time
	byDay map[time.Time]*personDay
	dates []time.Time // sorted
}

func groupStays(stays []Stay) []*person {
	byUser := map[int64]*person{}
	for _, s := range stays {
		p := byUser[s.User]
		if p == nil {
			p = &person{byDay: map[time.Time]*personDay{}}
			byUser[s.User] = p
		}
		d := days.Of(s.Start)
		pd := p.byDay[d]
		if pd == nil {
			pd = &personDay{}
			p.byDay[d] = pd
		}
		start := gmm.Minutes(s.Start)
		end := 1440.0
		if days.Of(s.End).Equal(d) {
			end = gmm.Minutes(s.End)
		}
		pd.ivs = append(pd.ivs, interval{start, math.Max(start, end)})
	}
	ids := make([]int64, 0, len(byUser))
	for id := range byUser {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	out := make([]*person, 0, len(ids))
	for i, id := range ids {
		p := byUser[id]
		p.id = fmt.Sprintf("u%03d", i+1)
		p.user = id
		for d, pd := range p.byDay {
			sort.Slice(pd.ivs, func(a, b int) bool { return pd.ivs[a].start < pd.ivs[b].start })
			pd.visit = pd.ivs[0].start
			pd.depart = pd.ivs[0].end
			for _, iv := range pd.ivs {
				pd.depart = math.Max(pd.depart, iv.end)
			}
			p.dates = append(p.dates, d)
		}
		slices.SortFunc(p.dates, func(a, b time.Time) int { return a.Compare(b) })
		p.first = p.dates[0]
		out = append(out, p)
	}
	return out
}

func (pd *personDay) presentAt(t float64) bool {
	if pd == nil {
		return false
	}
	for _, iv := range pd.ivs {
		if iv.start <= t && t < iv.end {
			return true
		}
	}
	return false
}

func historyStart(first, d time.Time, trainWeeks int) time.Time {
	if trainWeeks > 0 {
		if lo := d.AddDate(0, 0, -7*trainWeeks); lo.After(first) {
			return lo
		}
	}
	return first
}

func evalPerson(p *person, d time.Time, closed days.Set, cfg Config, emit func(Record)) {
	if !p.first.Before(d) {
		return
	}
	if cfg.ActiveWeeks > 0 {
		lo := d.AddDate(0, 0, -7*cfg.ActiveWeeks)
		active := false
		for _, x := range p.dates {
			if !x.Before(lo) && x.Before(d) {
				active = true
				break
			}
		}
		if !active {
			return
		}
	}
	pm := personModel(p, d, closed, cfg)
	lo, open, pr, r := pm.lo, pm.open, pm.model, pm.model.R
	today := p.byDay[d]
	hw := weeksBetween(lo, d)
	if cfg.Times != nil && today != nil {
		if pr.Visit != nil {
			cfg.Times(TimeRecord{Subject: p.id, Date: d, Kind: "visit", Pred: pr.Visit.Representative(), Actual: today.visit})
		}
		if pr.Depart != nil {
			cfg.Times(TimeRecord{Subject: p.id, Date: d, Kind: "departure", Pred: pr.Depart.Representative(), Actual: today.depart})
		}
	}

	// Legacy: every history day on the weekday (it has no closed days),
	// rounded to 30 minutes, divided by weeks since the first log.
	var lv, ld []float64
	for _, x := range p.dates {
		if !x.Before(lo) && x.Before(d) && x.Weekday() == d.Weekday() {
			lv = append(lv, legacy.Round30(p.byDay[x].visit))
			ld = append(ld, legacy.Round30(p.byDay[x].depart))
		}
	}
	weeks := legacy.Weeks(lo, d)
	legV, legD := legacy.Fit(lv, weeks), legacy.Fit(ld, weeks)

	var last *personDay
	if len(open) > 0 {
		last = p.byDay[open[len(open)-1]]
	}

	for t := cfg.FromHour * 60; t < cfg.ToHour*60; t += 10 {
		tf := float64(t)
		actual := today.presentAt(tf)
		rec := func(m string, pred float64) {
			emit(Record{Method: m, Quantity: Presence, Scope: ScopeAll, Subject: p.id, Date: d, Minute: t, Pred: pred, Actual: actual, HistoryWeeks: hw, Rate: r})
		}
		if has(cfg.Methods, Layer12) {
			rec(Layer12, pr.Present(tf))
		}
		if has(cfg.Methods, Legacy) {
			rec(Legacy, clamp01(legV.P(legacy.Round30(tf))-legD.P(legacy.Round30(tf))))
		}
		if has(cfg.Methods, WeekdayMean) {
			n := 0
			for _, x := range open {
				if p.byDay[x].presentAt(tf) {
					n++
				}
			}
			rec(WeekdayMean, ratio(n, len(open)))
		}
		if has(cfg.Methods, LastWeek) {
			rec(LastWeek, b2f(last.presentAt(tf)))
		}
	}

	if !has(cfg.Methods, Layer12) {
		return
	}
	// "Will still arrive" at each H:00 while not arrived yet.
	for h := cfg.FromHour; h < cfg.ToHour; h++ {
		t := float64(h * 60)
		if today != nil && today.visit <= t {
			break
		}
		emit(Record{Method: Layer12, Quantity: NoShow, Scope: ScopeAll, Subject: p.id, Date: d, Minute: h * 60,
			Pred: pr.Remaining(t), Actual: today != nil, HistoryWeeks: hw, Rate: r})
	}
	// Each exit: predicted chance it is temporary vs. coming back.
	if today != nil && pr.Depart != nil {
		for i, iv := range today.ivs {
			if iv.end >= 1440 {
				continue
			}
			back := i+1 < len(today.ivs)
			emit(Record{Method: Layer12, Quantity: TemporaryExit, Scope: ScopeAll, Subject: p.id, Date: d, Minute: int(iv.end),
				Pred: 1 - pr.Depart.CDF(iv.end), Actual: back, HistoryWeeks: hw, Rate: r})
		}
	}
}

// personFit is a person's layer-1 × layer-2 model for day d.
type personFit struct {
	lo    time.Time
	open  []time.Time
	model gmm.Person
}

func personModel(p *person, d time.Time, closed days.Set, cfg Config) personFit {
	lo := historyStart(p.first, d, cfg.TrainWeeks)
	open := days.OnWeekday(days.Open(lo, d, closed), d.Weekday())
	occurred := days.Set{}
	var visits, departs []float64
	for _, x := range open {
		if pd := p.byDay[x]; pd != nil {
			occurred.Add(x)
			visits = append(visits, pd.visit)
			departs = append(departs, pd.depart)
		}
	}
	pr := gmm.Person{R: rate.Rate(rate.Observe(open, occurred, d, cfg.Weighting), cfg.Prior)}
	pr.Visit, _ = gmm.Fit(visits)
	pr.Depart, _ = gmm.Fit(departs)
	return personFit{lo: lo, open: open, model: pr}
}

// ---- activities and groups ----

type subject struct {
	id     string
	scope  string
	events []uint
	isGrp  bool
	logs   map[uint][]session.Log // logs per member event
	starts []time.Time            // start logs, for the legacy method
	first  time.Time
	// interested are the backend user IDs of the members interested in
	// the subject (any member event for a group); minNumber is the
	// minimum number of players (the smallest of the member events).
	interested []int64
	minNumber  int
	actual     map[time.Time][]session.Interval
}

func buildSubjects(logs []ActivityLog, groups []Group, interest map[uint][]int64, minNumber map[uint]int) []*subject {
	byEvent := map[uint][]ActivityLog{}
	for _, l := range logs {
		byEvent[l.Event] = append(byEvent[l.Event], l)
	}
	ids := make([]uint, 0, len(byEvent))
	for id := range byEvent {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	var out []*subject
	for _, id := range ids {
		out = append(out, newSubject(fmt.Sprintf("e%d", id), ScopeIndividual, []uint{id}, false, byEvent))
	}
	for _, g := range groups {
		if s := newSubject("g:"+g.Name, g.Name, g.Events, true, byEvent); s != nil {
			out = append(out, s)
		}
	}
	for _, s := range out {
		seen := map[int64]bool{}
		for i, e := range s.events {
			for _, u := range interest[e] {
				if !seen[u] {
					seen[u] = true
					s.interested = append(s.interested, u)
				}
			}
			if m, ok := minNumber[e]; ok && (i == 0 || s.minNumber == 0 || m < s.minNumber) {
				s.minNumber = m
			}
		}
		slices.Sort(s.interested)
	}
	return out
}

func newSubject(id, scope string, events []uint, isGrp bool, byEvent map[uint][]ActivityLog) *subject {
	s := &subject{id: id, scope: scope, events: events, isGrp: isGrp, logs: map[uint][]session.Log{}, actual: map[time.Time][]session.Interval{}}
	var all []session.Interval
	for _, e := range events {
		var ls []session.Log
		for _, l := range byEvent[e] {
			ls = append(ls, session.Log{Time: l.Time, Status: l.Status})
			if l.Status == session.Start {
				s.starts = append(s.starts, l.Time)
			}
		}
		if len(ls) == 0 {
			continue
		}
		s.logs[e] = ls
		all = append(all, session.Split(session.Build(ls))...)
		for _, l := range ls {
			if d := days.Of(l.Time); s.first.IsZero() || d.Before(s.first) {
				s.first = d
			}
		}
	}
	if len(s.logs) == 0 {
		return nil
	}
	for _, iv := range session.Merge(all) {
		s.actual[iv.Day] = append(s.actual[iv.Day], iv)
	}
	return s
}

// history builds the subject's per-day intervals from logs in [lo, d)
// only, so imputation uses no data from d onward. Each member event is
// sessionised on its own and the results are merged.
func (s *subject) history(lo, d time.Time) map[time.Time][]session.Interval {
	var all []session.Interval
	for _, logs := range s.logs {
		var ls []session.Log
		for _, l := range logs {
			if day := days.Of(l.Time); !day.Before(lo) && day.Before(d) {
				ls = append(ls, l)
			}
		}
		all = append(all, session.Split(session.Build(ls))...)
	}
	out := map[time.Time][]session.Interval{}
	for _, iv := range session.Merge(all) {
		if iv.Day.Before(d) {
			out[iv.Day] = append(out[iv.Day], iv)
		}
	}
	return out
}

// startIn, endIn and ongoingIn are the actual outcomes in hour h of a
// day's intervals. The 0:00 and 24:00 of a session cut at midnight are
// not a start or an end.
func startIn(ivs []session.Interval, h int) bool {
	lo, hi := float64(h*60), float64(h*60+60)
	for _, iv := range ivs {
		if !iv.FromPrevDay && lo <= iv.Start && iv.Start < hi {
			return true
		}
	}
	return false
}

func endIn(ivs []session.Interval, h int) bool {
	lo, hi := float64(h*60), float64(h*60+60)
	for _, iv := range ivs {
		if !iv.ToNextDay && lo <= iv.End && iv.End < hi {
			return true
		}
	}
	return false
}

// ongoingIn: some interval covers activity.MinOngoing minutes in a row
// within the hour. Intervals are merged, so back-to-back sessions (and,
// for a group, back-to-back activities) count as one stretch.
func ongoingIn(ivs []session.Interval, h int) bool {
	lo, hi := float64(h*60), float64(h*60+60)
	for _, iv := range ivs {
		if math.Min(iv.End, hi)-math.Max(iv.Start, lo) >= activity.MinOngoing {
			return true
		}
	}
	return false
}

var outcome = map[string]func([]session.Interval, int) bool{
	ActivityStart:   startIn,
	ActivityEnd:     endIn,
	ActivityOngoing: ongoingIn,
}

func evalSubject(s *subject, d time.Time, closed days.Set, cfg Config, models map[int64]gmm.Person, emit func(Record)) {
	if !s.first.Before(d) {
		return
	}
	lo := historyStart(s.first, d, cfg.TrainWeeks)
	open := days.OnWeekday(days.Open(lo, d, closed), d.Weekday())
	hist := s.history(lo, d)

	var past []session.Interval
	for _, x := range open {
		past = append(past, hist[x]...)
	}
	prior := cfg.Prior
	if s.isGrp && cfg.GroupPrior != nil {
		prior = *cfg.GroupPrior
	}
	fc := activity.FromIntervals(past, open, d, activity.Options{Weighting: cfg.Weighting, Prior: prior})
	hw := weeksBetween(lo, d)
	layer := map[string][]float64{ActivityStart: fc.Start, ActivityEnd: fc.End, ActivityOngoing: fc.Ongoing}

	// Legacy predicts starts only, and not for groups. Its window is put
	// on [H, H+1) like the others (the current system centres it on H:00).
	var legM *legacy.Model
	if !s.isGrp {
		var xs []float64
		for _, t := range s.starts {
			if day := days.Of(t); !day.Before(lo) && day.Before(d) && day.Weekday() == d.Weekday() {
				xs = append(xs, gmm.Minutes(t))
			}
		}
		legM = legacy.Fit(xs, legacy.Weeks(lo, d))
	}

	for _, q := range ActivityQuantities {
		happened := outcome[q]
		for h := cfg.FromHour; h < cfg.ToHour; h++ {
			actual := happened(s.actual[d], h)
			rec := func(m string, pred float64) {
				emit(Record{Method: m, Quantity: q, Scope: s.scope, Subject: s.id, Date: d, Minute: h * 60, Pred: pred, Actual: actual,
					HistoryWeeks: hw, Rate: fc.Occurrence})
			}
			if has(cfg.Methods, Layer12) {
				rec(Layer12, layer[q][h])
			}
			if has(cfg.Methods, Legacy) && legM != nil && q == ActivityStart {
				rec(Legacy, clamp01(legM.P(float64(h*60+60))-legM.P(float64(h*60))))
			}
			if has(cfg.Methods, WeekdayMean) {
				n := 0
				for _, x := range open {
					if happened(hist[x], h) {
						n++
					}
				}
				rec(WeekdayMean, ratio(n, len(open)))
			}
			if has(cfg.Methods, LastWeek) {
				rec(LastWeek, b2f(len(open) > 0 && happened(hist[open[len(open)-1]], h)))
			}
		}
	}
	if !has(cfg.Methods, Layer12) || len(s.interested) == 0 {
		return
	}
	// Success score for the day ahead: each interested member's presence
	// from their day-d model without today's state (score.Tomorrow).
	members := make([]score.Member, len(s.interested))
	for i, u := range s.interested {
		m := models[u]
		members[i] = score.Member{State: score.Tomorrow, R: m.R}
		if m.Visit != nil {
			members[i].Visit = m.Visit.CDF
		}
		if m.Depart != nil {
			members[i].Depart = m.Depart.CDF
		}
	}
	for h := cfg.FromHour; h < cfg.ToHour; h++ {
		ps := make([]float64, len(members))
		for i, m := range members {
			ps[i] = score.Presence(m, h, 0)
		}
		for _, c := range []struct {
			q    string
			prob float64
			act  bool
		}{
			{SuccessStart, fc.Start[h], startIn(s.actual[d], h)},
			{SuccessOngoing, fc.Ongoing[h], ongoingIn(s.actual[d], h)},
		} {
			emit(Record{Method: Layer12, Quantity: c.q, Scope: s.scope, Subject: s.id, Date: d, Minute: h * 60,
				Pred: score.Score(ps, s.minNumber, c.prob), Actual: c.act, HistoryWeeks: hw, Rate: fc.Occurrence})
		}
	}
}

func clamp01(x float64) float64 { return math.Min(1, math.Max(0, x)) }

func ratio(n, d int) float64 {
	if d == 0 {
		return 0
	}
	return float64(n) / float64(d)
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}
