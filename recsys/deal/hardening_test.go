package deal_test

import (
	"strings"
	"testing"
	"time"

	"github.com/linkerlin/leaves/v2/recsys"
	"github.com/linkerlin/leaves/v2/recsys/contract"
	"github.com/linkerlin/leaves/v2/recsys/deal"
	"github.com/linkerlin/leaves/v2/recsys/ledger"
)

func TestDealAfterTagFilterAndOverflowDecisionMapping(t *testing.T) {
	// 4 candidates share tag "a", MaxSameTag=2, DeckSize=4:
	// Initial pass picks 2 items; fillOverflow adds the remaining 2 items.
	// AfterTagFilter must be 2 (NOT 4), so ranks 3 and 4 get ReasonTagOverflow.
	scored := []recsys.ManifestRow{
		{User: "u1", Item: "i2", Tag: "a", Score: 0.9},
		{User: "u1", Item: "i1", Tag: "a", Score: 0.9}, // tie-break i1 < i2
		{User: "u1", Item: "i3", Tag: "a", Score: 0.5},
		{User: "u1", Item: "i4", Tag: "a", Score: 0.4},
	}
	deck, logs, err := deal.Run(scored, nil, deal.Config{DeckSize: 4, MaxSameTag: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(deck) != 4 || len(logs) != 1 {
		t.Fatalf("unexpected deal result: deck=%d logs=%d", len(deck), len(logs))
	}
	if deck[0].Item != "i1" || deck[1].Item != "i2" {
		t.Fatalf("expected deterministic item tie-break [i1, i2], got [%s, %s]", deck[0].Item, deck[1].Item)
	}
	if !logs[0].Overflow || logs[0].AfterTagFilter != 2 {
		t.Fatalf("expected Overflow=true AfterTagFilter=2, got %+v", logs[0])
	}

	ev, err := ledger.DecisionFromDeal("u1", deck, logs[0], ledger.DecisionMeta{
		DecisionID:        "dec-1",
		RequestID:         "req-1",
		SubjectID:         "u1",
		OccurredAt:        time.Date(2026, 8, 20, 10, 0, 0, 0, time.UTC),
		ModelVersion:      "m1",
		FeatureSchemaHash: strings.Repeat("a", 64),
		CandidateSetID:    "cs1",
		PolicyVersion:     "p1",
	})
	if err != nil {
		t.Fatal(err)
	}
	if ev.Items[0].Reason != contract.ReasonOK || ev.Items[1].Reason != contract.ReasonOK ||
		ev.Items[2].Reason != contract.ReasonTagOverflow || ev.Items[3].Reason != contract.ReasonTagOverflow {
		t.Fatalf("expected overflow reasons on ranks 3..4, got %+v", ev.Items)
	}
}

func TestDealRunDedupesAndValidateRejectsBadRank(t *testing.T) {
	scored := []recsys.ManifestRow{
		{User: "u1", Item: "i1", Tag: "a", Score: 0.3},
		{User: "u1", Item: "i1", Tag: "a", Score: 0.9},
		{User: "u1", Item: "i2", Tag: "b", Score: 0.5},
	}
	deck, _, err := deal.Run(scored, nil, deal.Config{DeckSize: 5, MaxSameTag: 3})
	if err != nil {
		t.Fatal(err)
	}
	if len(deck) != 2 || deck[0].Item != "i1" || deck[0].Score != 0.9 {
		t.Fatalf("expected deduped i1 (0.9) first, got %+v", deck)
	}
	if err := deal.Validate([]recsys.DealRow{{User: "u1", Item: "i1", Rank: 0, Score: 1}}, nil, 3, 5); err == nil {
		t.Fatal("expected Validate to reject rank 0")
	}
	if err := deal.Validate([]recsys.DealRow{
		{User: "u1", Item: "i1", Rank: 1, Score: 1},
		{User: "u1", Item: "i2", Rank: 1, Score: 0.5},
	}, nil, 3, 5); err == nil {
		t.Fatal("expected Validate to reject duplicate rank")
	}
}
