package ledger

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/linkerlin/leaves/v2/recsys/contract"
)

func TestLedgerWriteFailureDoesNotMutateMemory(t *testing.T) {
	// Point path to an existing directory so AppendLineLocked fails when opening the file.
	dirPath := t.TempDir()
	l := &Ledger{
		path:          dirPath,
		decisions:     map[string]*contract.DecisionEvent{},
		exposures:     map[string]*contract.ExposureEvent{},
		feedback:      map[string]*contract.FeedbackEvent{},
		expByDecision: map[string][]string{},
	}
	d := decision("d-fail", utc("2026-08-20T10:00:00Z"))
	if err := l.AppendDecision(d); err == nil {
		t.Fatal("expected disk failure when writing to directory path")
	}
	if got := l.Decisions(); len(got) != 0 {
		t.Fatalf("in-memory state leaked on failed write: %+v", got)
	}
}

func TestLedgerNonFiniteFeedbackDoesNotPanic(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}
	err = l.AppendFeedback(contract.FeedbackEvent{
		EventID:    "f-nan",
		DecisionID: "d1",
		OccurredAt: at.Add(time.Second),
		EventType:  contract.EventRating,
		Value:      math.NaN(),
	})
	if err == nil {
		t.Fatal("expected NaN feedback rejection without panic")
	}
	if len(l.Feedback()) != 0 {
		t.Fatalf("unexpected committed feedback: %+v", l.Feedback())
	}
}

func TestLedgerRecoverTruncatedTailAndRejectMidCorruption(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}
	if err := l.AppendExposure(contract.ExposureEvent{
		ExposureID: "x1", DecisionID: "d1", ItemID: "i1", Position: 1,
		OccurredAt: at.Add(time.Second), Status: contract.ExposureShown,
	}); err != nil {
		t.Fatal(err)
	}

	// Simulate crash leaving a half-written JSON line without trailing newline.
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = f.WriteString(`{"kind":"feedback","data":{"event_id":"f-partial"`)
	_ = f.Close()

	if _, err := OpenWithOptions(path, OpenOptions{RecoverTruncatedTail: false}); err == nil {
		t.Fatal("strict Open must fail on truncated tail")
	}

	rec, err := Open(path)
	if err != nil {
		t.Fatalf("OpenWithOptions RecoverTruncatedTail failed: %v", err)
	}
	if !rec.RecoveredTail() {
		t.Fatal("expected RecoveredTail() == true")
	}
	if len(rec.Decisions()) != 1 || len(rec.Exposures()) != 1 {
		t.Fatalf("recovered counts wrong: dec=%d exp=%d", len(rec.Decisions()), len(rec.Exposures()))
	}
	// Re-open strictly should now succeed cleanly.
	strict, err := Open(path)
	if err != nil || len(strict.Exposures()) != 1 {
		t.Fatalf("strict reopen after tail recovery failed: %v", err)
	}

	// Mid-file corruption must still fail even with RecoverTruncatedTail=true.
	badPath := filepath.Join(t.TempDir(), "bad_mid.jsonl")
	raw, _ := os.ReadFile(path)
	mid := `{"kind":"bad` + "\n" + string(raw)
	if err := os.WriteFile(badPath, []byte(mid), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenWithOptions(badPath, OpenOptions{RecoverTruncatedTail: true}); err == nil || !strings.Contains(err.Error(), "line 1") {
		t.Fatalf("mid-file corruption must fail, got %v", err)
	}
}

func TestLedgerBatchAppendIsAllOrNothing(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}

	rows := []contract.ExposureEvent{
		{ExposureID: "x1", DecisionID: "d1", ItemID: "i1", Position: 1, OccurredAt: at.Add(time.Second), Status: contract.ExposureShown},
		{ExposureID: "x2", DecisionID: "missing", ItemID: "i2", Position: 2, OccurredAt: at.Add(time.Second), Status: contract.ExposureShown},
	}
	if err := l.AppendExposures(rows); err == nil {
		t.Fatal("expected batch rejection on invalid second item")
	}
	if len(l.Exposures()) != 0 {
		t.Fatalf("rejected batch must not commit x1, got %+v", l.Exposures())
	}
}

func TestLedgerObjectWithoutNewlineIsUncommitted(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}
	if err := l.AppendDecision(decision("d2", at)); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) == 0 || raw[len(raw)-1] != '\n' {
		t.Fatalf("writer must end a committed line with newline, got %q", raw)
	}
	// Crash after the second JSON object was written and before its newline.
	if err := os.WriteFile(path, raw[:len(raw)-1], 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenWithOptions(path, OpenOptions{RecoverTruncatedTail: false}); err == nil {
		t.Fatal("strict open accepted a line the writer never finished")
	}
	rec, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := len(rec.Decisions()); got != 1 {
		t.Fatalf("recovered decisions = %d, want only the newline-terminated line", got)
	}
	if err := rec.AppendDecision(decision("d3", at.Add(time.Second))); err != nil {
		t.Fatal(err)
	}
	again, err := Open(path)
	if err != nil {
		t.Fatalf("reopen after append glued a torn tail: %v", err)
	}
	if got := len(again.Decisions()); got != 2 {
		t.Fatalf("decisions = %d, want d1 and d3", got)
	}
	body, _ := os.ReadFile(path)
	if bytes.Count(body, []byte("\n")) != 2 {
		t.Fatalf("file does not contain two committed lines:\n%s", body)
	}
}

func TestLedgerSecondProcessSeesCommittedID(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l1, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l1.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}
	err = l2.AppendDecision(decision("d1", at))
	if err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("second process wrote a duplicate id, err=%v", err)
	}
	body, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Count(body, []byte("\n")) != 1 {
		t.Fatalf("want one committed line, file=%s", body)
	}
	if err := l2.AppendDecision(decision("d2", at.Add(time.Second))); err != nil {
		t.Fatal(err)
	}
	got, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Decisions()) != 2 {
		t.Fatalf("decisions = %d, want 2", len(got.Decisions()))
	}
}

func TestExposureBatchRetryContinuesAfterDurablePrefix(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}
	rows := []contract.ExposureEvent{
		{ExposureID: "x1", DecisionID: "d1", ItemID: "i1", Position: 1, OccurredAt: at.Add(time.Second), Status: contract.ExposureShown},
		{ExposureID: "x2", DecisionID: "d1", ItemID: "i2", Position: 2, OccurredAt: at.Add(time.Second), Status: contract.ExposureShown},
	}
	if err := l.AppendExposure(rows[0]); err != nil {
		t.Fatal(err)
	}
	l2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := l2.AppendExposures(rows); err != nil {
		t.Fatal(err)
	}
	got, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Exposures()) != 2 {
		t.Fatalf("exposures = %d, want both the earlier row and the retry", len(got.Exposures()))
	}
}

func TestCatchUpReplaySkipsIdenticalLines(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}
	if err := l.AppendExposure(contract.ExposureEvent{
		ExposureID: "x1", DecisionID: "d1", ItemID: "i1", Position: 1,
		OccurredAt: at.Add(time.Second), Status: contract.ExposureShown,
	}); err != nil {
		t.Fatal(err)
	}
	if got := len(l.expByDecision["d1"]); got != 1 {
		t.Fatalf("exposure index = %d", got)
	}
	l.applied = 0
	if err := l.AppendDecision(decision("d2", at.Add(time.Minute))); err != nil {
		t.Fatalf("later append after replay: %v", err)
	}
	if got := len(l.expByDecision["d1"]); got != 1 {
		t.Fatalf("replay duplicated the exposure index: %d", got)
	}
	if len(l.Decisions()) != 2 {
		t.Fatalf("decisions = %d", len(l.Decisions()))
	}
	if err := l.AppendDecision(decision("d1", at)); err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("identical second decision = %v", err)
	}
}

func TestCatchUpRejectsDisappearedLedger(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	err = l.AppendDecision(decision("d2", at.Add(time.Minute)))
	if err == nil || !strings.Contains(err.Error(), "missing") {
		t.Fatalf("append after delete = %v", err)
	}
	if len(l.Decisions()) != 1 {
		t.Fatalf("decisions = %d", len(l.Decisions()))
	}
}

func TestLedgerCatchUpAtomicRollbackStrictTailAndReaderRefresh(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	l1, err := OpenWithOptions(path, OpenOptions{RecoverTruncatedTail: false})
	if err != nil {
		t.Fatal(err)
	}
	l2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	at := utc("2026-08-20T10:00:00Z")
	if err := l2.AppendDecisions([]contract.DecisionEvent{
		decision("d1", at),
		decision("d2", at.Add(time.Second)),
	}); err != nil {
		t.Fatal(err)
	}
	// l1 opened before l2 wrote must see external writes on read.
	if got := len(l1.Decisions()); got != 2 {
		t.Fatalf("l1.Decisions() = %d, want 2 after catchUp refresh", got)
	}
	// Partial tail added externally must cause error for l1 (RecoverTruncatedTail=false) rather than truncating silently.
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = f.WriteString(`{"kind":"decision","data":{"decision_id":"torn"`)
	_ = f.Close()
	if err := l1.AppendDecision(decision("d3", at.Add(2*time.Second))); err == nil {
		t.Fatal("expected torn tail error when RecoverTruncatedTail=false")
	}

	// Clean path for catchUp rollback & feedback referential check.
	path2 := filepath.Join(t.TempDir(), "ledger2.jsonl")
	la, err := Open(path2)
	if err != nil {
		t.Fatal(err)
	}
	if err := la.AppendDecision(decision("d1", at)); err != nil {
		t.Fatal(err)
	}
	// AppendFeedback with mismatched DecisionID vs exposure must fail.
	if err := la.AppendDecision(decision("d2", at.Add(time.Second))); err != nil {
		t.Fatal(err)
	}
	if err := la.AppendExposure(contract.ExposureEvent{
		ExposureID: "x1", DecisionID: "d1", ItemID: "i1", Position: 1,
		OccurredAt: at.Add(2 * time.Second), Status: contract.ExposureShown,
	}); err != nil {
		t.Fatal(err)
	}
	if err := la.AppendFeedback(contract.FeedbackEvent{
		EventID: "f-mismatch", ExposureID: "x1", DecisionID: "d2",
		OccurredAt: at.Add(3 * time.Second), EventType: contract.EventClick, Value: 1,
	}); err == nil {
		t.Fatal("expected error when feedback DecisionID mismatches exposure DecisionID")
	}
	if err := la.AppendFeedback(contract.FeedbackEvent{
		EventID: "f-unknown-dec", DecisionID: "d-nope",
		OccurredAt: at.Add(3 * time.Second), EventType: contract.EventClick, Value: 1,
	}); err == nil {
		t.Fatal("expected error when feedback DecisionID is unknown")
	}

	// External write containing 1 valid decision followed by corrupt line must roll back partial commit in catchUp.
	lb, err := Open(path2)
	if err != nil {
		t.Fatal(err)
	}
	_ = lb.Decisions()
	f2, err := os.OpenFile(path2, os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	validLine, _ := encodeEnvelopeLine(KindDecision, decision("d-partial-commit", at.Add(4*time.Second)))
	_, _ = f2.Write(append(validLine, '\n'))
	_, _ = f2.WriteString("{\"kind\":\"bad\"\n")
	_ = f2.Close()
	if err := lb.AppendDecision(decision("d4", at.Add(5*time.Second))); err == nil {
		t.Fatal("expected catchUp corruption error")
	}
	if got := len(la.decisions); got != 2 {
		_ = got
	}
	for _, d := range lb.decisions {
		if d.DecisionID == "d-partial-commit" {
			t.Fatal("catchUp committed partial state before failing on subsequent corrupt line")
		}
	}
}
