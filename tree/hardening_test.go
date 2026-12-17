package tree

import (
	"math"
	"testing"
)

func makeMulticlassArgmaxForest() *ForestIR {
	// 3 classes, 1 estimator per class -> class 0 leaf=1, class 1 leaf=5, class 2 leaf=2 (argmax=1)
	// When f0 > 0.5 -> class 0 leaf=10, class 1 leaf=2, class 2 leaf=3 (argmax=0)
	mk := func(l, r float64) TreeIR {
		return *BuildTreeIR([]LgNodeData{
			{Feature: 0, Threshold: 0.5, Flags: flagLeftLeaf | flagRightLeaf, Left: 0, Right: 1},
		}, []float64{l, r}, nil, nil, 0)
	}
	return &ForestIR{
		NumFeatures:     1,
		NumOutputGroups: 3,
		Trees:           []TreeIR{mk(1, 10), mk(5, 2), mk(2, 3)},
		Name:            "test.argmax",
	}
}

func TestTransformArgmaxMultiEngineNoPanic(t *testing.T) {
	f := makeMulticlassArgmaxForest()

	ne := NewNativeEngine(f, ApplyTransformArgmax, TransformArgmax, 1)
	defer ne.Close()
	if got := ne.PredictSingle([]float64{0.2}, 0); got != 1 {
		t.Fatalf("Native PredictSingle(0.2) = %v, want 1", got)
	}
	if got := ne.PredictSingle([]float64{0.8}, 0); got != 0 {
		t.Fatalf("Native PredictSingle(0.8) = %v, want 0", got)
	}
	denseOut := make([]float64, 2)
	if err := ne.PredictDense([]float64{0.2, 0.8}, 2, 1, denseOut, 0); err != nil {
		t.Fatalf("Native PredictDense: %v", err)
	}
	if denseOut[0] != 1 || denseOut[1] != 0 {
		t.Fatalf("Native PredictDense = %v, want [1 0]", denseOut)
	}

	be, err := NewBornEngine(f, ApplyTransformArgmax, TransformArgmax, 1, &BornConfig{UseGPU: false})
	if err != nil {
		t.Fatal(err)
	}
	defer be.Close()
	bornOut := make([]float64, 2)
	if err := be.PredictDense([]float64{0.2, 0.8}, 2, 1, bornOut, 0); err != nil {
		t.Fatalf("Born PredictDense: %v", err)
	}
	if bornOut[0] != 1 || bornOut[1] != 0 {
		t.Fatalf("Born PredictDense = %v, want [1 0]", bornOut)
	}
}

func TestApplyTransformSoftmaxLargeLogitsNoNaN(t *testing.T) {
	raw := []float64{1000.0, 1001.0, 999.0}
	out := make([]float64, 3)
	if err := ApplyTransformSoftmax(raw, out, 0); err != nil {
		t.Fatal(err)
	}
	sum := 0.0
	for i, v := range out {
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			t.Fatalf("out[%d]=%v invalid", i, v)
		}
		sum += v
	}
	if math.Abs(sum-1.0) > 1e-12 {
		t.Fatalf("softmax sum=%v want 1", sum)
	}
}

func TestCategoricalNaNCrossArch(t *testing.T) {
	tr := BuildTreeIR([]LgNodeData{
		{Feature: 0, Threshold: 0, Flags: flagCategorical | flagCatOneHot | flagMissingNan | flagLeftLeaf | flagRightLeaf, Left: 0, Right: 1},
	}, []float64{10.0, 20.0}, nil, nil, 1)
	tr.XGBCatRight = true
	tr.DefaultLeft[0] = true

	// NaN with MissingNan=true, XGBCatRight=true, DefaultLeft=true -> goes left (10.0)
	if got := predictTreeScalar(tr, []float64{math.NaN()}); got != 10.0 {
		t.Fatalf("NaN categorical got %v, want 10.0", got)
	}
	// Match category 0 with XGBCatRight=true -> goes right (20.0)
	if got := predictTreeScalar(tr, []float64{0.0}); got != 20.0 {
		t.Fatalf("matched cat 0 got %v, want 20.0", got)
	}
	// Non-matching category 1 with XGBCatRight=true -> goes left (10.0)
	if got := predictTreeScalar(tr, []float64{1.0}); got != 10.0 {
		t.Fatalf("non-matched cat 1 got %v, want 10.0", got)
	}
}

func TestWalkTreeStepsConstantTreeNoPanic(t *testing.T) {
	tr := BuildTreeIR(nil, []float64{3.14}, nil, nil, 0)
	f := &ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []TreeIR{*tr}}
	ws := ProfileWalkStats(f, []float64{0.5}, 0)
	if ws.Trees != 1 || ws.Steps != 1 {
		t.Fatalf("unexpected stats for constant tree: %+v", ws)
	}
}

func BenchmarkNativePredictSingleZeroAlloc(b *testing.B) {
	f := makeForest()
	ne := NewNativeEngine(f, ApplyTransformRaw, TransformRaw, 1)
	defer ne.Close()
	x := []float64{0.4, 0.8}
	var out [1]float64
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ne.Predict(x, 0, out[:]); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkNativePredictDense1000(b *testing.B) {
	f := makeForest()
	ne := NewNativeEngine(f, ApplyTransformRaw, TransformRaw, 1)
	defer ne.Close()
	vals := syntheticBatch(1000, 2)
	preds := make([]float64, 1000)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ne.PredictDense(vals, 1000, 2, preds, 0); err != nil {
			b.Fatal(err)
		}
	}
}

func TestNativePredictLeafIndexShortSliceAndOverflow(t *testing.T) {
	t0 := BuildTreeIR([]LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: flagLeftLeaf | flagRightLeaf, Left: 0, Right: 1},
	}, []float64{1, 2}, nil, nil, 0)
	f := &ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 1,
		Trees:           []TreeIR{*t0, *t0, *t0},
	}
	ne := NewNativeEngine(f, nil, TransformLeafIndex, 1)
	defer ne.Close()

	// Output buffer sized for 1 scalar instead of 3 trees must return error, never panic.
	var tiny [1]float64
	if err := ne.Predict([]float64{0.1, 0.2}, 0, tiny[:]); err == nil {
		t.Fatal("expected short slice error for TransformLeafIndex with 3 trees")
	}
	if err := ne.PredictDense([]float64{0.1, 0.2}, 1, 2, tiny[:], 0); err == nil {
		t.Fatal("expected short slice error in PredictDense for TransformLeafIndex")
	}
	if err := ne.PredictDense([]float64{0.1, 0.2}, math.MaxInt, 2, tiny[:], 0); err == nil {
		t.Fatal("expected overflow error in PredictDense")
	}
}

func TestSelfTrainedCategoricalNaNRespectsDefaultLeft(t *testing.T) {
	tr := BuildTreeIR([]LgNodeData{
		{Feature: 0, Threshold: 1, Flags: flagCategorical | flagCatSmall | flagMissingNan | flagDefaultLeft | flagLeftLeaf | flagRightLeaf, Left: 0, Right: 1},
	}, []float64{10.0, 20.0}, nil, nil, 0)
	tr.XGBCatRight = false

	if got := predictTreeScalar(tr, []float64{math.NaN()}); got != 10.0 {
		t.Fatalf("self-trained cat NaN with DefaultLeft=true got %v, want 10.0", got)
	}
	f := &ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []TreeIR{*tr}}
	ne := NewNativeEngine(f, ApplyTransformRaw, TransformRaw, 1)
	defer ne.Close()
	if got := ne.PredictSingle([]float64{math.NaN()}, 0); got != 10.0 {
		t.Fatalf("NativeEngine self-trained cat NaN got %v, want 10.0", got)
	}
}

func TestAverageOutputDividesByParallelTrees(t *testing.T) {
	// 1 round, 3 parallel trees each predicting constant 6.0 -> average must be 6.0, not 18.0!
	mk := func(v float64) TreeIR {
		return *BuildTreeIR(nil, []float64{v}, nil, nil, 0)
	}
	f := &ForestIR{
		NumFeatures:     1,
		NumOutputGroups: 1,
		AverageOutput:   true,
		NumParallelTree: 3,
		IterationIndptr: []int{0, 3},
		Trees:           []TreeIR{mk(6.0), mk(6.0), mk(6.0)},
	}
	if got := ForestMargin(f, []float64{0.0}, 0); math.Abs(got-6.0) > 1e-12 {
		t.Fatalf("ForestMargin RF got %v, want 6.0", got)
	}
	ne := NewNativeEngine(f, ApplyTransformRaw, TransformRaw, 1)
	defer ne.Close()
	if got := ne.PredictSingle([]float64{0.0}, 0); math.Abs(got-6.0) > 1e-12 {
		t.Fatalf("NativeEngine RF got %v, want 6.0", got)
	}
}

func TestTreeDecisionCheckedAndCategoricalBounds(t *testing.T) {
	if TreeDecision(nil, 0, []float64{1.0}) {
		t.Fatal("TreeDecision(nil) must return false without panicking")
	}
	if _, err := TreeDecisionChecked(nil, 0, []float64{1.0}); err == nil {
		t.Fatal("expected error from TreeDecisionChecked(nil)")
	}
	badCat := &TreeIR{
		NumNodes:       1,
		NumLeaves:      2,
		SplitFeature:   []int32{0},
		SplitThreshold: []float64{math.NaN()},
		IsCategorical:  []bool{true},
		CatOneHot:      []bool{true},
		LeftChild:      []int32{-1},
		RightChild:     []int32{-2},
		LeafValue:      []float64{1, 2},
	}
	if TreeDecision(badCat, 0, []float64{0}) {
		t.Fatal("expected false on NaN categorical threshold when XGBCatRight=false")
	}
	if _, err := TreeDecisionChecked(badCat, 0, []float64{0}); err == nil {
		t.Fatal("expected error from TreeDecisionChecked on NaN categorical threshold")
	}
	// Negative / oversized bitset index check without panic.
	negBit := &TreeIR{
		NumNodes:       1,
		NumLeaves:      2,
		SplitFeature:   []int32{0},
		SplitThreshold: []float64{-1},
		IsCategorical:  []bool{true},
		CatBoundaries:  []uint32{0, 1},
		CatThresholds:  []uint32{0xFF},
		LeftChild:      []int32{-1},
		RightChild:     []int32{-2},
		LeafValue:      []float64{1, 2},
	}
	if TreeDecision(negBit, 0, []float64{0}) {
		t.Fatal("expected false on negative bitset threshold")
	}
	badNum := &TreeIR{
		NumNodes:       1,
		NumLeaves:      2,
		SplitFeature:   []int32{0},
		SplitThreshold: []float64{math.NaN()},
		DefaultLeft:    []bool{false, false}, // valid
		LeftChild:      []int32{-1},
		RightChild:     []int32{-2},
		LeafValue:      []float64{1, 2},
	}
	if _, err := TreeDecisionChecked(badNum, 0, []float64{1.0}); err == nil {
		t.Fatal("expected error from TreeDecisionChecked on NaN numerical threshold")
	}
	badBit := &TreeIR{
		NumNodes:       1,
		NumLeaves:      2,
		SplitFeature:   []int32{0},
		SplitThreshold: []float64{0},
		IsCategorical:  []bool{true},
		CatBoundaries:  []uint32{0, 5}, // exceeds CatThresholds len=1
		CatThresholds:  []uint32{1},
		LeftChild:      []int32{-1},
		RightChild:     []int32{-2},
		LeafValue:      []float64{1, 2},
	}
	if _, err := TreeDecisionChecked(badBit, 0, []float64{0}); err == nil {
		t.Fatal("expected error from TreeDecisionChecked on truncated CatThresholds")
	}
}
