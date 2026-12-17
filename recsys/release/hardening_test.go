package release

import (
	"testing"

	"github.com/linkerlin/leaves/v2/recsys/contract"
)

func TestAutoApproveRejectsBlockedGate(t *testing.T) {
	mp, mh := modelFile(t)
	m := NewMachine("rel-blk")
	if err := m.ToCandidate(evidence("rel-blk", mh, fullGates()), mp, utc("2026-08-20T01:00:00Z")); err != nil {
		t.Fatal(err)
	}
	// Inject a StatusBlock into exported evidence snapshot or construct directly via FromState check:
	// First check direct AutoApprove with a mutated internal gate on test machine.
	m.evidence.Gates[0].Status = contract.StatusBlock
	m.evidence.Gates[0].Reason = "corrupted"
	err := m.AutoApprove(AutoApprovePolicy{Label: "auto-p", MaxWarnGates: 5}, utc("2026-08-20T02:00:00Z"))
	if err == nil {
		t.Fatal("AutoApprove must reject StatusBlock even with MaxWarnGates=5")
	}
	if m.State() != StateCandidate {
		t.Fatalf("state changed after rejected AutoApprove: %s", m.State())
	}
}

func TestFromStateRejectsTamperedStates(t *testing.T) {
	mp, mh := modelFile(t)
	m := NewMachine("rel-tamper")
	_ = m.SetLastKnownGood("rel-0")
	if err := m.ToCandidate(evidence("rel-tamper", mh, fullGates()), mp, utc("2026-08-20T01:00:00Z")); err != nil {
		t.Fatal(err)
	}
	if err := m.Approve("alice", utc("2026-08-20T02:00:00Z")); err != nil {
		t.Fatal(err)
	}
	valid := m.Export()
	if _, err := FromState(valid); err != nil {
		t.Fatalf("valid state rejected: %v", err)
	}

	// Missing approver for approved state.
	noApprover := m.Export()
	evNoApp := *noApprover.Evidence
	evNoApp.ApprovedBy = ""
	noApprover.Evidence = &evNoApp
	if _, err := FromState(noApprover); err == nil {
		t.Fatal("FromState must reject approved state without ApprovedBy")
	}

	// Blocked gate in evidence.
	blocked := m.Export()
	evBlk := *blocked.Evidence
	evBlk.Gates = append([]contract.GateResult(nil), evBlk.Gates...)
	evBlk.Gates[1].Status = contract.StatusBlock
	blocked.Evidence = &evBlk
	if _, err := FromState(blocked); err == nil {
		t.Fatal("FromState must reject blocked gate")
	}

	// Missing gate layer.
	missingLayer := m.Export()
	evMiss := *missingLayer.Evidence
	evMiss.Gates = evMiss.Gates[:2]
	missingLayer.Evidence = &evMiss
	if _, err := FromState(missingLayer); err == nil {
		t.Fatal("FromState must reject missing gate layer")
	}

	// Illegal transition jump in history.
	illegal := m.Export()
	illegal.History = []Transition{
		{From: StateExploratory, To: StateApproved, At: utc("2026-08-20T01:00:00Z"), ReleaseID: "rel-tamper"},
	}
	if _, err := FromState(illegal); err == nil {
		t.Fatal("FromState must reject illegal transition exploratory->approved")
	}

	// RollbackRequested without external LastKnownGood.
	rb := m.Export()
	rb.State = StateRollbackRequested
	rb.LastKnownGood = rb.ReleaseID
	rb.History = append(append([]Transition(nil), rb.History...),
		Transition{From: StateApproved, To: StatePromoted, At: utc("2026-08-20T03:00:00Z"), ReleaseID: "rel-tamper"},
		Transition{From: StatePromoted, To: StateObserving, At: utc("2026-08-20T04:00:00Z"), ReleaseID: "rel-tamper"},
		Transition{From: StateObserving, To: StateRollbackRequested, At: utc("2026-08-20T05:00:00Z"), ReleaseID: "rel-tamper"},
	)
	if _, err := FromState(rb); err == nil {
		t.Fatal("FromState must reject RollbackRequested with self LastKnownGood")
	}
}

func TestFromStateRejectsUnknownGateStatusAndMutations(t *testing.T) {
	_, mh := modelFile(t)
	badGates := fullGates()
	badGates[0].Status = "unknown_status"
	ev := evidence("rel-unk", mh, badGates)
	ev.ApprovedBy = "alice"
	st := MachineState{
		ReleaseID: "rel-unk",
		State:     StateCandidate,
		Evidence:  &ev,
		History: []Transition{
			{From: StateExploratory, To: StateCandidate, At: utc("2026-08-20T01:00:00Z")},
		},
	}
	if _, err := FromState(st); err == nil {
		t.Fatal("expected FromState to reject unknown gate status")
	}
}

func TestApproveRejectsWhitespaceAndToCandidateClearsApprovedBy(t *testing.T) {
	mp, mh := modelFile(t)
	ev := evidence("rel-ws", mh, fullGates())
	ev.ApprovedBy = "stale-approver"
	m := NewMachine("rel-ws")
	if err := m.ToCandidate(ev, mp, utc("2026-08-20T01:00:00Z")); err != nil {
		t.Fatalf("ToCandidate: %v", err)
	}
	if err := m.Approve("   \t\n ", utc("2026-08-20T02:00:00Z")); err == nil {
		t.Fatal("expected Approve to reject whitespace-only approver")
	}
	st := m.Export()
	if st.Evidence == nil || st.Evidence.ApprovedBy != "" {
		t.Fatalf("expected ToCandidate to clear stale ApprovedBy, got %#v", st.Evidence)
	}
}

func TestReleaseRetrainRollbackRetireAndMonotonicTimestamps(t *testing.T) {
	mp, mh := modelFile(t)
	m := NewMachine("rel-new")
	if err := m.SetLastKnownGood("rel@bad"); err == nil {
		t.Fatal("SetLastKnownGood must reject '@'")
	}
	if err := m.SetLastKnownGood("  rel-prev  "); err != nil {
		t.Fatal(err)
	}
	if got := m.LastKnownGood(); got != "rel-prev" {
		t.Fatalf("LastKnownGood = %q, want trimmed rel-prev", got)
	}

	if err := m.ToCandidate(evidence("rel-new", mh, fullGates()), mp, utc("2026-08-20T10:00:00Z")); err != nil {
		t.Fatal(err)
	}
	// Earlier timestamp must be rejected
	if err := m.Approve("alice", utc("2026-08-20T09:00:00Z")); err == nil {
		t.Fatal("expected non-monotonic timestamp rejection")
	}
	// Candidate can retire directly
	candRetire := NewMachine("rel-cand-retire")
	if err := candRetire.ToCandidate(evidence("rel-cand-retire", mh, fullGates()), mp, utc("2026-08-20T10:00:00Z")); err != nil {
		t.Fatal(err)
	}
	if err := candRetire.Retire("bad calibration", utc("2026-08-20T10:05:00Z")); err != nil {
		t.Fatal(err)
	}
	if _, err := FromState(candRetire.Export()); err != nil {
		t.Fatalf("FromState on retired candidate failed: %v", err)
	}

	// RetrainRequested -> RollbackRequested
	if err := m.Approve("alice", utc("2026-08-20T10:05:00Z")); err != nil {
		t.Fatal(err)
	}
	if err := m.ConfirmPromoted(utc("2026-08-20T10:10:00Z")); err != nil {
		t.Fatal(err)
	}
	if err := m.Observe(utc("2026-08-20T10:15:00Z")); err != nil {
		t.Fatal(err)
	}
	if err := m.RequestRetrain("drift", utc("2026-08-20T10:20:00Z")); err != nil {
		t.Fatal(err)
	}
	if _, err := m.RequestRollback("emergency", utc("2026-08-20T10:25:00Z")); err != nil {
		t.Fatalf("RetrainRequested -> RollbackRequested failed: %v", err)
	}
}
