package explain_test

import (
	"math"
	"path/filepath"
	"sync"
	"testing"

	"github.com/linkerlin/leaves/v2/explain"
	"github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/tree"
)

const (
	hFlagLeftLeaf  = 1 << 2
	hFlagRightLeaf = 1 << 3
)

func TestTreeSHAPExactElementwiseMatchXGBoostGolden(t *testing.T) {
	modelPath := filepath.Join("..", "testdata", "xgboost_smoke.json")
	goldenPath := filepath.Join("..", "testdata", "shap_contribs_smoke.tsv")
	m, err := io.LoadFromFile(modelPath, &io.LoadOptions{LoadTransformation: false})
	if err != nil {
		t.Fatal(err)
	}
	samples, margins, gold := loadShapContribsGolden(t, goldenPath)
	exp := m.Explain()
	base := exp.ExpectedValue()

	// 验证 bias 与所有元素均已真 tree_path_dependent 对齐，非强塞残差。
	for si, x := range samples {
		phi, err := exp.TreeSHAP([][]float64{x})
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(base-gold[si][len(x)]) > 1e-3 {
			t.Fatalf("sample %d base=%f xgb_bias=%f", si, base, gold[si][len(x)])
		}
		sum := base
		for fi, v := range phi[0] {
			sum += v
			if math.Abs(v-gold[si][fi]) > 1e-2 {
				t.Errorf("sample %d feat %d: leaves=%f xgb=%f", si, fi, v, gold[si][fi])
			}
		}
		if math.Abs(sum-margins[si]) > 1e-4 {
			t.Errorf("sample %d sum=%f margin=%f", si, sum, margins[si])
		}
	}
}

func TestInteractionNoDoubleCountingXOR(t *testing.T) {
	// f0 <= 0.5 -> (f1 <= 0.5 ? +1 : -1) else (f1 <= 0.5 ? -1 : +1)
	// Pure XOR function over 2 features with equal node weights -> main effect = 0, total off-diagonal interaction matches symmetry & additivity.
	nodes := []tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: 0, Left: 1, Right: 2},
		{Feature: 1, Threshold: 0.5, Flags: hFlagLeftLeaf | hFlagRightLeaf, Left: 0, Right: 1},
		{Feature: 1, Threshold: 0.5, Flags: hFlagLeftLeaf | hFlagRightLeaf, Left: 2, Right: 3},
	}
	tir := tree.BuildTreeIR(nodes, []float64{1.0, -1.0, -1.0, 1.0}, nil, nil, 0)
	tir.SumHess = []float64{40.0, 20.0, 20.0}
	forest := &tree.ForestIR{NumFeatures: 3, NumOutputGroups: 1, Trees: []tree.TreeIR{*tir}}

	expl := explain.NewTreeExplainer(forest)
	if got := expl.ExpectedValue(); math.Abs(got) > 1e-12 {
		t.Fatalf("expected 0.0, got %f", got)
	}
	x := []float64{1.0, 1.0, 99.0} // f2 is dummy feature
	main, err := expl.ShapleyValues([][]float64{x})
	if err != nil {
		t.Fatal(err)
	}
	// Dummy axiom: f2 never appears in tree -> must be 0
	if main[0][2] != 0 {
		t.Fatalf("dummy feat 2 got non-zero SHAP %f", main[0][2])
	}
	intr, err := expl.InteractionValues([][]float64{x})
	if err != nil {
		t.Fatal(err)
	}
	// For XOR f(1,1)=+1 with symmetric +1/-1 weights:
	// phi[0]=0.5, phi[1]=0.5; total interaction matrix sums to 1.0; φ_0,1 = φ_1,0 = 0.5 (or symmetric non-doubled).
	if math.Abs(intr[0][0][1]-intr[0][1][0]) > 1e-12 {
		t.Fatalf("interaction not symmetric: [0][1]=%f [1][0]=%f", intr[0][0][1], intr[0][1][0])
	}
	total := expl.ExpectedValue()
	for fi := 0; fi < 3; fi++ {
		rowSum := 0.0
		for fj := 0; fj < 3; fj++ {
			rowSum += intr[0][fi][fj]
			total += intr[0][fi][fj]
		}
		if math.Abs(rowSum-main[0][fi]) > 1e-10 {
			t.Fatalf("row %d sum %f != main %f", fi, rowSum, main[0][fi])
		}
	}
	margin := tree.ForestMargin(forest, x, 0)
	if math.Abs(total-margin) > 1e-10 {
		t.Fatalf("total matrix sum %f != margin %f", total, margin)
	}
}

func TestSaabasAdditivityAndWeights(t *testing.T) {
	nodes := []tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: hFlagRightLeaf, Left: 1, Right: 2},
		{Feature: 1, Threshold: 0.5, Flags: hFlagLeftLeaf | hFlagRightLeaf, Left: 0, Right: 1},
	}
	tir := tree.BuildTreeIR(nodes, []float64{0.0, 4.0, 8.0}, nil, nil, 0)
	tir.SumHess = []float64{40.0, 20.0}
	forest := &tree.ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 1,
		BaseScore:       1.5,
		AverageOutput:   true,
		Trees:           []tree.TreeIR{*tir, *tir},
		WeightDrop:      []float64{0.5, 1.5},
	}
	expl := explain.NewTreeExplainer(forest)
	x := []float64{0.0, 1.0}
	margin := tree.ForestMargin(forest, x, 0)

	base := expl.ExpectedValue()
	shap, err := expl.ShapleyValues([][]float64{x})
	if err != nil {
		t.Fatal(err)
	}
	shapSum := base + shap[0][0] + shap[0][1]
	if math.Abs(shapSum-margin) > 1e-10 {
		t.Fatalf("TreeSHAP with WeightDrop+AverageOutput: %f != margin %f", shapSum, margin)
	}

	saabas, err := expl.ApproximateContributions([][]float64{x})
	if err != nil {
		t.Fatal(err)
	}
	saabasSum := base + saabas[0][0] + saabas[0][1]
	if math.Abs(saabasSum-margin) > 1e-10 {
		t.Fatalf("Saabas additivity: %f != margin %f", saabasSum, margin)
	}
}

func TestVectorLeafTreeSHAPAdditivity(t *testing.T) {
	nodes := []tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: hFlagLeftLeaf | hFlagRightLeaf, Left: 0, Right: 1},
	}
	tir := tree.BuildTreeIR(nodes, []float64{1.0, -2.0, 3.0, 4.0}, nil, nil, 0)
	tir.OutputDim = 2
	tir.SumHess = []float64{10.0}
	forest := &tree.ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 2,
		BaseScores:      []float64{0.5, -0.5},
		IterationIndptr: []int{0, 1},
		Trees:           []tree.TreeIR{*tir},
	}
	expl := explain.NewTreeExplainer(forest)
	x := []float64{1.0, 0.0}
	margins := tree.ForestMargins(forest, x, 0)
	bases := expl.ExpectedValues()
	phi, err := expl.ShapleyValuesMulticlass([][]float64{x})
	if err != nil {
		t.Fatal(err)
	}
	for k := 0; k < 2; k++ {
		sum := bases[k] + phi[0][k][0] + phi[0][k][1]
		if math.Abs(sum-margins[k]) > 1e-10 {
			t.Fatalf("vector leaf class %d: sum=%f != margin=%f", k, sum, margins[k])
		}
	}
}

func TestTreeExplainerConcurrentRace(t *testing.T) {
	path := filepath.Join("..", "testdata", "xgboost_smoke.json")
	m, err := io.LoadFromFile(path, &io.LoadOptions{LoadTransformation: false})
	if err != nil {
		t.Fatal(err)
	}
	expl := explain.NewTreeExplainer(m.Forest())
	x := make([]float64, m.NFeatures())
	x[1] = 0.7

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 10; i++ {
				if _, err := expl.ShapleyValues([][]float64{x}); err != nil {
					t.Error(err)
				}
			}
		}()
	}
	wg.Wait()
}

func TestTreeExplainerMalformedAndOutOfRangeFeatureNoPanic(t *testing.T) {
	// Malformed TreeIR (truncated LeftChild) must safely no-op rather than panicking.
	malformed := &tree.ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 1,
		Trees: []tree.TreeIR{
			{
				NumNodes:     2,
				NumLeaves:    2,
				SplitFeature: []int32{0, 1},
				LeftChild:    []int32{1}, // truncated
				RightChild:   []int32{-1, -2},
				LeafValue:    []float64{1, 2},
			},
		},
	}
	explBad := explain.NewTreeExplainer(malformed)
	if _, err := explBad.ShapleyValues([][]float64{{0.1, 0.2}}); err != nil {
		t.Fatalf("unexpected error on malformed tree guard: %v", err)
	}

	// Out-of-range split feature must fall back safely through DefaultLeft without panic.
	oobTree := &tree.ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 1,
		Trees: []tree.TreeIR{
			{
				NumNodes:       1,
				NumLeaves:      2,
				MaxDepth:       1,
				SplitFeature:   []int32{99}, // >= len(x)
				SplitThreshold: []float64{0.5},
				DefaultLeft:    []bool{true},
				LeftChild:      []int32{-1},
				RightChild:     []int32{-2},
				LeafValue:      []float64{1.5, -0.5},
				LeafSumHess:    []float64{3, 1},
				SumHess:        []float64{4},
				OutputDim:      1,
			},
		},
	}
	explOOB := explain.NewTreeExplainer(oobTree)
	phi, err := explOOB.ShapleyValues([][]float64{{0.1, 0.2}})
	if err != nil {
		t.Fatalf("ShapleyValues(OOB split feature): %v", err)
	}
	if len(phi) != 1 || len(phi[0]) != 2 {
		t.Fatalf("unexpected phi shape: %v", phi)
	}
}

func TestTreeSHAPEfficiencyMissingNanFalseAndCategorical(t *testing.T) {
	// Numerical node with MissingNan=false, MissingZero=true: NaN becomes 0.0 -> matches MissingZero -> DefaultLeft=true
	nodesNum := []tree.LgNodeData{
		{Feature: 0, Threshold: -1.0, Flags: 0x02 | 0x10 | hFlagLeftLeaf | hFlagRightLeaf, Left: 0, Right: 1},
		// 0x02=DefaultLeft, 0x10=MissingZero, MissingNan=false
	}
	tirNum := tree.BuildTreeIR(nodesNum, []float64{10.0, -3.0}, nil, nil, 0)
	tirNum.SumHess = []float64{20.0}
	tirNum.LeafSumHess = []float64{5.0, 15.0}
	forestNum := &tree.ForestIR{NumFeatures: 2, NumOutputGroups: 1, Trees: []tree.TreeIR{*tirNum}}
	explNum := explain.NewTreeExplainer(forestNum)
	xNaN := []float64{math.NaN(), 1.0}
	phiNum, err := explNum.ShapleyValues([][]float64{xNaN})
	if err != nil {
		t.Fatal(err)
	}
	marginNum := tree.ForestMargin(forestNum, xNaN, 0)
	sumNum := explNum.ExpectedValue() + phiNum[0][0] + phiNum[0][1]
	if math.Abs(sumNum-marginNum) > 1e-10 {
		t.Fatalf("MissingNan=false MissingZero=true NaN efficiency broken: base+sum=%v margin=%v", sumNum, marginNum)
	}

	// Categorical node with MissingNan=true, DefaultLeft=false, XGBCatRight=false (LightGBM style)
	catTree := tree.TreeIR{
		NumNodes:       1,
		NumLeaves:      2,
		MaxDepth:       1,
		SplitFeature:   []int32{0},
		SplitThreshold: []float64{1},
		DefaultLeft:    []bool{false},
		MissingNan:     []bool{true},
		IsCategorical:  []bool{true},
		CatOneHot:      []bool{true},
		LeftChild:      []int32{-1},
		RightChild:     []int32{-2},
		LeafValue:      []float64{7.0, -2.0},
		SumHess:        []float64{10.0},
		LeafSumHess:    []float64{4.0, 6.0},
		OutputDim:      1,
	}
	forestCat := &tree.ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []tree.TreeIR{catTree}}
	explCat := explain.NewTreeExplainer(forestCat)
	phiCat, err := explCat.ShapleyValues([][]float64{{math.NaN()}})
	if err != nil {
		t.Fatal(err)
	}
	marginCat := tree.ForestMargin(forestCat, []float64{math.NaN()}, 0)
	sumCat := explCat.ExpectedValue() + phiCat[0][0]
	if math.Abs(sumCat-marginCat) > 1e-10 {
		t.Fatalf("categorical NaN efficiency broken: base+sum=%v margin=%v", sumCat, marginCat)
	}
}

func TestShapleyValuesMulticlassTreeOutputDimExceedsGroups(t *testing.T) {
	nodes := []tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: hFlagLeftLeaf | hFlagRightLeaf, Left: 0, Right: 1},
	}
	tir := tree.BuildTreeIR(nodes, []float64{1, 2, 3, -1, -2, -3}, nil, nil, 0)
	tir.OutputDim = 3
	tir.SumHess = []float64{10.0}
	forest := &tree.ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 2, // intentionally < tree OutputDim=3
		IterationIndptr: []int{0, 1},
		Trees:           []tree.TreeIR{*tir},
	}
	expl := explain.NewTreeExplainer(forest)
	phi, err := expl.ShapleyValuesMulticlass([][]float64{{0.2, 0.4}})
	if err != nil {
		t.Fatal(err)
	}
	if len(phi) != 1 || len(phi[0]) != 2 {
		t.Fatalf("unexpected shape: %v", phi)
	}
}

func TestTreeExplainerDeepChainBoundedNoOOM(t *testing.T) {
	// Degenerate deep chain > maxTreeShapDepth (1024) must return error cleanly instead of allocating gigabytes.
	const depth = 1100
	nodes := make([]tree.LgNodeData, depth)
	for i := 0; i < depth; i++ {
		if i == depth-1 {
			nodes[i] = tree.LgNodeData{Feature: 0, Threshold: 0.5, Flags: hFlagLeftLeaf | hFlagRightLeaf, Left: uint32(i), Right: uint32(i + 1)}
		} else {
			nodes[i] = tree.LgNodeData{Feature: 0, Threshold: 0.5, Flags: hFlagLeftLeaf, Left: uint32(i), Right: uint32(i + 1)}
		}
	}
	leaves := make([]float64, depth+1)
	tir := tree.BuildTreeIR(nodes, leaves, nil, nil, 0)
	forest := &tree.ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []tree.TreeIR{*tir}}
	expl := explain.NewTreeExplainer(forest)
	if _, err := expl.ShapleyValues([][]float64{{0.1}}); err == nil {
		t.Fatal("expected error for degenerate tree depth > cap")
	}
}
