package io

import (
	"math"
	"testing"
)

func TestONNXTreeDepthDAGAndLeafFeatureAndBaseValues(t *testing.T) {
	// Chain-of-diamonds DAG of depth 32 would take O(2^32) without memoization;
	// 3-color memoized computeONNXTreeDepth finishes instantaneously.
	const levels = 32
	a := treeEnsembleAttrs{
		nodesTreeids:      make([]int64, levels+1),
		nodesNodeids:      make([]int64, levels+1),
		nodesFeatureids:   make([]int64, levels+1),
		nodesValues:       make([]float64, levels+1),
		nodesModes:        make([]string, levels+1),
		nodesTruenodeids:  make([]int64, levels+1),
		nodesFalsenodeids: make([]int64, levels+1),
		targetTreeids:     []int64{0},
		targetNodeids:     []int64{int64(levels)},
		targetIds:         []int64{0},
		targetWeights:     []float64{2.5},
		nTargets:          1,
		aggregate:         "SUM",
		postTransform:     "NONE",
	}
	for l := 0; l < levels; l++ {
		a.nodesNodeids[l] = int64(l)
		a.nodesModes[l] = "BRANCH_LEQ"
		a.nodesTruenodeids[l] = int64(l + 1)
		a.nodesFalsenodeids[l] = int64(l + 1)
	}
	a.nodesNodeids[levels] = int64(levels)
	a.nodesModes[levels] = "LEAF"
	a.nodesFeatureids[levels] = 999 // placeholder feature on LEAF must NOT inflate NumFeatures!

	f, err := forestFromTreeEnsemble(a)
	if err != nil {
		t.Fatalf("forestFromTreeEnsemble diamond DAG: %v", err)
	}
	if f.NumFeatures != 1 {
		t.Fatalf("NumFeatures=%d, want 1 (LEAF placeholder feat must be ignored)", f.NumFeatures)
	}
	if f.Trees[0].MaxDepth != levels {
		t.Fatalf("MaxDepth=%d, want %d", f.Trees[0].MaxDepth, levels)
	}

	badBase := a
	badBase.baseValues = []float64{math.NaN()}
	if _, err := forestFromTreeEnsemble(badBase); err == nil {
		t.Fatal("expected error for NaN base_values")
	}

	badLen := a
	badLen.nTargets = 3
	badLen.baseValues = []float64{0.1, 0.2}
	if _, err := forestFromTreeEnsemble(badLen); err == nil {
		t.Fatal("expected error for mismatched base_values length")
	}

	dupTgt := a
	dupTgt.targetTreeids = []int64{0, 0}
	dupTgt.targetNodeids = []int64{int64(levels), int64(levels)}
	dupTgt.targetIds = []int64{0, 0}
	dupTgt.targetWeights = []float64{1.0, 2.0}
	if _, err := forestFromTreeEnsemble(dupTgt); err == nil {
		t.Fatal("expected error for duplicate target entry")
	}

	// Out-of-range target_id on nTargets=1 must be rejected.
	badTargetID := a
	badTargetID.targetIds = []int64{3}
	if _, err := forestFromTreeEnsemble(badTargetID); err == nil {
		t.Fatal("expected error for out-of-range target_id when n_targets=1")
	}

	// Target referencing a branch or nonexistent node must be rejected.
	orphanTarget := a
	orphanTarget.targetNodeids = []int64{0} // node 0 is BRANCH_LEQ, not LEAF
	if _, err := forestFromTreeEnsemble(orphanTarget); err == nil {
		t.Fatal("expected error for target entry on non-LEAF node")
	}
}
