package evalcmp

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	leavesio "github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/tree"
)

func TestDefaultMetricSurvivalCox(t *testing.T) {
	if got := DefaultMetric("survival:cox"); got != "cox-nloglik" {
		t.Fatalf("DefaultMetric(survival:cox)=%q", got)
	}
	if MetricMaximize("cox-nloglik", 1, nil) {
		t.Fatal("cox-nloglik must be minimized")
	}
}

func TestComputeDiagnosticsRejectsNaNAndFixesRankingDenominator(t *testing.T) {
	if diag := ComputeRegressionDiagnostics([]float64{1, math.NaN()}, []float64{1, 2}); diag != nil {
		t.Fatalf("expected nil RegressionDiagnostics on NaN input, got %+v", diag)
	}
	if diag := ComputeBinaryDiagnostics([]float64{0, 1}, []float64{0.2, math.Inf(1)}); diag != nil {
		t.Fatalf("expected nil BinaryDiagnostics on Inf input, got %+v", diag)
	}

	// Query 1: relevant doc ranked #1 (rr=1.0).
	// Query 2: zero relevant docs -> must not dilute MRR or valid query stats.
	// Trailing group 0 -> truncated cleanly at 2 queries.
	labels := []float64{1, 0, 0, 0}
	preds := []float64{0.9, 0.1, 0.5, 0.2}
	groups := []int{2, 2, 0}
	rDiag := ComputeRankingDiagnostics(labels, preds, groups)
	if rDiag == nil {
		t.Fatal("expected non-nil RankingDiagnostics")
	}
	if rDiag.NQueries != 2 {
		t.Fatalf("NQueries=%d, want 2 processed groups", rDiag.NQueries)
	}
	if rDiag.ZeroRelevantQueries != 1 {
		t.Fatalf("ZeroRelevantQueries=%d, want 1", rDiag.ZeroRelevantQueries)
	}
	if rDiag.MRR != 1.0 {
		t.Fatalf("MRR=%v, want 1.0 over relevant queries", rDiag.MRR)
	}
}

func saveScalarModel(t *testing.T, path string, feats []string, splitIdx int, nOutput int) {
	t.Helper()
	t0 := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: uint32(splitIdx), Threshold: 0.5, Flags: 1<<1 | 1<<2 | 1<<3 | 1<<5, Left: 0, Right: 1},
	}, []float64{-1.0, 1.0}, nil, nil, 0)
	var trees []tree.TreeIR
	for g := 0; g < nOutput; g++ {
		trees = append(trees, *t0)
	}
	obj := "reg:squarederror"
	if nOutput >= 2 {
		obj = "multi:softprob"
	}
	ir := &model.ModelIR{
		Kind:             model.KindGBTree,
		NumFeatures:      len(feats),
		NRawOutputGroups: nOutput,
		NOutputGroups:    nOutput,
		FeatureNames:     feats,
		Forest: &tree.ForestIR{
			NumFeatures:     len(feats),
			NumOutputGroups: nOutput,
			Trees:           trees,
		},
	}
	if err := leavesio.SaveLeavesJSONFile(path, ir, obj); err != nil {
		t.Fatal(err)
	}
}

func TestComparePerModelSchemaAndOutputGroupMismatch(t *testing.T) {
	dir := t.TempDir()
	csvPath := filepath.Join(dir, "d.csv")
	if err := os.WriteFile(csvPath, []byte("a,b,y\n0,1,0\n1,0,1\n0,1,0\n1,0,1\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	mA := filepath.Join(dir, "a.leaves.json")
	mB := filepath.Join(dir, "b.leaves.json")
	mMulti := filepath.Join(dir, "multi.leaves.json")
	// Model A uses [a, b] splitting on feature 0 ("a").
	// Model B declares reversed [b, a] splitting on feature 1 ("a"), so both models should predict identically!
	saveScalarModel(t, mA, []string{"a", "b"}, 0, 1)
	saveScalarModel(t, mB, []string{"b", "a"}, 1, 1)
	saveScalarModel(t, mMulti, []string{"a", "b"}, 0, 2)

	rep, err := Compare(CompareOptions{
		ModelPaths: []string{mA, mB},
		DataPath:   csvPath,
		LabelCol:   "y",
	})
	if err != nil {
		t.Fatalf("Compare heterogeneous feature order: %v", err)
	}
	entries := rep["models"].([]CompareModelEntry)
	if math.Abs(entries[0].Value-entries[1].Value) > 1e-9 {
		t.Fatalf("per-model schema alignment failed: m0=%v m1=%v", entries[0].Value, entries[1].Value)
	}

	if _, err := Compare(CompareOptions{
		ModelPaths: []string{mA, mMulti},
		DataPath:   csvPath,
		LabelCol:   "y",
	}); err == nil {
		t.Fatal("expected error comparing models with mismatched output groups")
	}
}
