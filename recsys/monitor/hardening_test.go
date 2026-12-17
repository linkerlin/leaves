package monitor

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/linkerlin/leaves/v2/recsys/contract"
	"github.com/linkerlin/leaves/v2/recsys/ledger"
)

func TestOrphanFeedbackFilteredByWindowAndZeroTrafficCTR(t *testing.T) {
	l, err := ledger.Open(filepath.Join(t.TempDir(), "ledger.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	d := contract.DecisionEvent{
		DecisionID: "d1", RequestID: "r1", SubjectID: "u1",
		OccurredAt: at, ModelVersion: "m-1", FeatureSchemaHash: schemaHash,
		CandidateSetID: "cs-1", PolicyVersion: "p-1",
		Items: []contract.DecisionItem{{ItemID: "i1", Rank: 1, Reason: contract.ReasonOK}},
	}
	if err := l.AppendDecision(d); err != nil {
		t.Fatal(err)
	}
	// Historical orphan feedback OUTSIDE [11:00, 12:00) window.
	if err := l.AppendFeedback(contract.FeedbackEvent{
		EventID: "f-old-orphan", DecisionID: "d1",
		OccurredAt: at.Add(time.Minute), EventType: contract.EventClick, Value: 1,
	}); err != nil {
		t.Fatal(err)
	}

	winStart := utc("2026-08-20T11:00:00Z")
	winEnd := utc("2026-08-20T12:00:00Z")
	th := []Threshold{
		{Layer: "deal", Name: "ctr", Min: minF(0.05), Level: contract.StatusBlock},
		{Layer: "data", Name: "orphan_feedback_rate", Max: maxF(0.0), Level: contract.StatusBlock},
	}
	rep := BuildReport(l, winStart, winEnd, nil, 0, 0, 0, th)
	if rep.Metrics["orphan_feedback_rate"] != 0 {
		t.Fatalf("old orphan feedback leaked into future window: %v", rep.Metrics["orphan_feedback_rate"])
	}
	if rep.Overall != contract.StatusBlock {
		t.Fatalf("zero-traffic idle window with missing ctr must fail closed (metric_not_computed), got overall=%s states=%+v", rep.Overall, rep.States)
	}
}

func TestEvaluateBlocksNaNAndTriggerWorstWinsAndPersists(t *testing.T) {
	th := []Threshold{
		{Layer: "deal", Name: "ctr", Min: minF(0.1), Level: contract.StatusBlock},
	}
	st := Evaluate(map[string]float64{"ctr": math.NaN(), "shown_count": 10}, th)
	if len(st) != 1 || st[0].Status != contract.StatusBlock {
		t.Fatalf("NaN metric must block, got %+v", st)
	}

	// Multiple states for same metric: worst status (block) must survive even if warn appears later.
	ts, err := NewTriggerSet([]Trigger{
		{Name: "ctr-blk", Metric: "ctr", Level: contract.StatusBlock, Consecutive: 2, Action: ActionRollback},
	})
	if err != nil {
		t.Fatal(err)
	}
	rep := &Report{
		States: []State{
			{Name: "ctr", Status: contract.StatusBlock, Reason: "critical"},
			{Name: "ctr", Status: contract.StatusWarn, Reason: "mild"},
		},
	}
	t0 := utc("2026-08-20T10:00:00Z")
	if fired := ts.Evaluate(rep, t0); len(fired) != 0 {
		t.Fatalf("streak=1 should not fire yet: %+v", fired)
	}

	statePath := filepath.Join(t.TempDir(), "trigger_state.json")
	if err := ts.SaveState(statePath); err != nil {
		t.Fatal(err)
	}

	// Simulate fresh process loading persisted streak=1 and firing on window 2.
	ts2, err := NewTriggerSet([]Trigger{
		{Name: "ctr-blk", Metric: "ctr", Level: contract.StatusBlock, Consecutive: 2, Action: ActionRollback},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := ts2.LoadState(statePath); err != nil {
		t.Fatal(err)
	}
	fired := ts2.Evaluate(rep, t0.Add(time.Hour))
	if len(fired) != 1 || fired[0].Action != ActionRollback || fired[0].Streak != 2 {
		t.Fatalf("expected persisted trigger to fire at streak 2, got %+v", fired)
	}
}

func TestTriggerSetNilReportAndClockSkewRecovery(t *testing.T) {
	ts, err := NewTriggerSet([]Trigger{
		{Name: "ctr-blk", Metric: "ctr", Level: contract.StatusBlock, Consecutive: 1, Action: ActionRollback, Cooldown: time.Minute},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := ts.Evaluate(nil, time.Now()); len(got) != 0 {
		t.Fatalf("expected empty result on nil report, got %+v", got)
	}
	rep := &Report{States: []State{{Name: "ctr", Status: contract.StatusBlock, Reason: "drop"}}}
	tFuture := time.Date(2026, 8, 20, 12, 0, 0, 0, time.UTC)
	if got := ts.Evaluate(rep, tFuture); len(got) != 1 {
		t.Fatalf("expected initial trigger fire, got %+v", got)
	}
	// Earlier timestamp (clock skew backward) must recover rather than locking cooldown forever.
	if got := ts.Evaluate(rep, tFuture.Add(-time.Hour)); len(got) != 1 {
		t.Fatalf("expected clock-skew recovery fire, got %+v", got)
	}
}

func TestMonitorWriteReportNonFiniteAndIdempotentWindow(t *testing.T) {
	dir := t.TempDir()
	nanRep := &Report{
		SchemaVersion: contract.SchemaVersion,
		WindowStart:   utc("2026-08-20T10:00:00Z"),
		WindowEnd:     utc("2026-08-20T11:00:00Z"),
		Metrics:       map[string]float64{"ctr": math.NaN(), "shown_count": 0},
		States:        []State{{Name: "ctr", Value: math.NaN(), Status: contract.StatusBlock, Reason: "non_finite"}},
		Overall:       contract.StatusBlock,
	}
	if err := WriteReport(filepath.Join(dir, "monitor_report.json"), nanRep); err != nil {
		t.Fatalf("WriteReport with NaN must succeed so alert persists: %v", err)
	}

	if err := ValidateThresholds([]Threshold{{Name: "ctr", Min: minF(0.5), Max: minF(0.1)}}); err == nil {
		t.Fatal("expected ValidateThresholds to reject min > max")
	}

	ts, err := NewTriggerSet([]Trigger{{Name: "r", Metric: "ctr", Level: contract.StatusBlock, Consecutive: 2, Action: ActionRetrain}})
	if err != nil {
		t.Fatal(err)
	}
	w1 := &Report{WindowEnd: utc("2026-08-20T11:00:00Z"), States: []State{{Name: "ctr", Status: contract.StatusBlock}}}
	_ = ts.Evaluate(w1, utc("2026-08-20T11:00:00Z"))
	// Replaying the exact same WindowEnd must be idempotent and NOT advance streak to 2.
	if fired := ts.Evaluate(w1, utc("2026-08-20T11:05:00Z")); len(fired) != 0 {
		t.Fatalf("replayed WindowEnd fired spuriously: %+v", fired)
	}

	zeroVer := filepath.Join(dir, "zero_ver.json")
	if err := os.WriteFile(zeroVer, []byte(`{"schema_version":0,"states":{}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := ts.LoadState(zeroVer); err == nil {
		t.Fatal("expected LoadState to reject schema_version=0")
	}
}
