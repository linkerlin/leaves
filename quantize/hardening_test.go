package quantize_test

import (
	"math"
	"testing"

	"github.com/linkerlin/leaves/v2/quantize"
	"github.com/linkerlin/leaves/v2/tree"
)

func TestQuantizeExtremeSpanNoNaN(t *testing.T) {
	tr := tree.TreeIR{
		NumNodes:       3,
		NumLeaves:      4,
		MaxDepth:       2,
		SplitFeature:   []int32{0, 0, 0},
		SplitThreshold: []float64{0, -1e308, 1e308},
		DefaultLeft:    []bool{true, true, true},
		LeftChild:      []int32{1, -1, -3},
		RightChild:     []int32{2, -2, -4},
		LeafValue:      []float64{1, 2, 3, 4},
		OutputDim:      1,
	}
	f := &tree.ForestIR{
		NumFeatures:     1,
		NumOutputGroups: 1,
		Trees:           []tree.TreeIR{tr},
	}
	qf, err := quantize.QuantizeForest(f, quantize.Config{})
	if err != nil {
		t.Fatalf("QuantizeForest: %v", err)
	}
	if err := qf.Forest.Trees[0].NumNodes; err == 0 {
		t.Fatal("unexpected zero nodes")
	}
	if span := qf.FeatureSpan[0]; math.IsInf(span, 0) || math.IsNaN(span) {
		t.Fatalf("non-finite feature span: %v", span)
	}
	if qf.Quantized[0][0] {
		t.Fatal("expected extreme overflow span node to fall back to unquantized float64")
	}
	eng, err := quantize.NewEngine(qf, nil, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range [][]float64{{-1e308}, {0}, {1e308}} {
		got := eng.PredictSingle(x, 0)
		want := tree.ForestMargin(f, x, 0)
		if math.IsNaN(got) || got != want {
			t.Fatalf("x=%v: got=%v want=%v", x, got, want)
		}
	}
}

func TestParityPassRejectsNonFiniteAndUncheckedDirectPass(t *testing.T) {
	if (quantize.ParityResult{Samples: 10, MaxMarginDiff: math.NaN()}).Pass(quantize.DefaultGate()) {
		t.Fatal("Pass must reject NaN MaxMarginDiff")
	}
	if (quantize.ParityResult{Samples: 10, MeanMarginDiff: math.Inf(1)}).Pass(quantize.DefaultGate()) {
		t.Fatal("Pass must reject Inf MeanMarginDiff")
	}
	if (quantize.ParityResult{Samples: 10, MaxThresholdErr: math.NaN()}).Pass(quantize.DefaultGate()) {
		t.Fatal("Pass must reject NaN MaxThresholdErr")
	}

	tr1 := tree.BuildTreeIR(nil, []float64{0.0}, nil, nil, 0)
	tr2 := tree.BuildTreeIR(nil, []float64{5.0}, nil, nil, 0)
	f1 := &tree.ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []tree.TreeIR{*tr1}}
	f2 := &tree.ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []tree.TreeIR{*tr2}}
	qf2, err := quantize.QuantizeForest(f2, quantize.Config{})
	if err != nil {
		t.Fatal(err)
	}
	res := quantize.CheckParity(f1, qf2, [][]float64{{0}, {1}}, 0)
	if res.Pass(quantize.DefaultGate()) {
		t.Fatalf("CheckParity(...).Pass(DefaultGate()) falsely passed with MaxMarginDiff=%v", res.MaxMarginDiff)
	}
}

func TestQuantizeFromOverlayRejectsNonFinite(t *testing.T) {
	tr := tree.BuildTreeIR(nil, []float64{1.0}, nil, nil, 0)
	f := &tree.ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []tree.TreeIR{*tr}}
	ov := quantize.Overlay{
		Levels:      127,
		FeatureMin:  []float64{math.NaN()},
		FeatureSpan: []float64{1},
		QThreshold:  [][]int8{{}},
		Quantized:   [][]bool{{}},
	}
	if _, err := quantize.FromOverlay(f, ov); err == nil {
		t.Fatal("expected error for NaN FeatureMin")
	}
	ov.FeatureMin = []float64{0}
	ov.FeatureSpan = []float64{-1}
	if _, err := quantize.FromOverlay(f, ov); err == nil {
		t.Fatal("expected error for negative FeatureSpan")
	}
}

func TestQuantizedVectorLeafTreeDoesNotOutOfBounds(t *testing.T) {
	nodes := []tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: hFlagLeftLeaf | hFlagRightLeaf, Left: 0, Right: 1},
	}
	tir := tree.BuildTreeIR(nodes, []float64{1, 2, 3, 4}, nil, nil, 0)
	tir.OutputDim = 2
	f := &tree.ForestIR{
		NumFeatures:     1,
		NumOutputGroups: 2,
		IterationIndptr: []int{0, 1},
		Trees:           []tree.TreeIR{*tir},
	}
	qf, err := quantize.QuantizeForest(f, quantize.Config{})
	if err != nil {
		t.Fatal(err)
	}
	eng, err := quantize.NewEngine(qf, nil, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, 2)
	if err := eng.Predict([]float64{1.0}, 0, out); err != nil {
		t.Fatal(err)
	}
	if out[0] != 3 || out[1] != 4 {
		t.Fatalf("got %v, want [3 4]", out)
	}

	// Scalar prediction with truncated OutputDim=3 LeafValue (len=4 < (leafIdx+1)*3) must return 0 safely without panic.
	truncTree := tree.TreeIR{
		NumNodes:       1,
		NumLeaves:      2,
		SplitFeature:   []int32{0},
		SplitThreshold: []float64{0.5},
		DefaultLeft:    []bool{true},
		LeftChild:      []int32{-1},
		RightChild:     []int32{-2},
		LeafValue:      []float64{10, 20, 30, 40}, // leaf 1 needs index [3..5], index 3 is within bounds or truncated if len=3
		OutputDim:      3,
	}
	truncTree.LeafValue = truncTree.LeafValue[:3]
	truncForest := &tree.ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []tree.TreeIR{truncTree}}
	qft, err := quantize.QuantizeForest(truncForest, quantize.Config{})
	if err != nil {
		t.Fatal(err)
	}
	engT, err := quantize.NewEngine(qft, nil, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := engT.PredictSingle([]float64{1.0}, 0); got != 0 {
		t.Fatalf("truncated vector leaf scalar: got %v want 0", got)
	}
}

const (
	hFlagLeftLeaf  = 1 << 2
	hFlagRightLeaf = 1 << 3
)
