package treebuilder

import (
	"math"
	"testing"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/tree"
)

func TestBuildNaNDefaultDirectionExactAndHist(t *testing.T) {
	// 8 rows: negative values vs positive values, with NaN carrying strongly positive gradient.
	vals := []float64{
		0.0, 1.0, 2.0, 3.0,
		math.NaN(), math.NaN(),
	}
	labels := []float64{0, 0, 1, 1, 1, 1}
	dm, err := data.NewDense(vals, 6, 1, labels, nil)
	if err != nil {
		t.Fatal(err)
	}
	idx := []int{0, 1, 2, 3, 4, 5}
	grad := []float64{1.0, 1.0, -1.0, -1.0, -2.0, -2.0}
	hess := []float64{1, 1, 1, 1, 1, 1}

	for _, buildFn := range []func(data.Matrix, []int, []float64, []float64, Config) *tree.TreeIR{BuildExact, BuildHist} {
		tr := buildFn(dm, idx, grad, hess, Config{MaxDepth: 1, LearningRate: 1.0, Lambda: 1.0, MaxBin: 8})
		if tr == nil || tr.NumNodes == 0 {
			t.Fatalf("expected split tree, got %+v", tr)
		}
		if tr.DefaultLeft[0] {
			t.Fatalf("expected NaN routed RIGHT (with positive label group), got DefaultLeft=true")
		}
		if len(tr.SplitGain) != tr.NumNodes || len(tr.SumHess) != tr.NumNodes {
			t.Fatalf("expected SplitGain and SumHess len=%d, got (%d, %d)", tr.NumNodes, len(tr.SplitGain), len(tr.SumHess))
		}
		if tr.SplitGain[0] <= 0 || tr.SumHess[0] != 6.0 {
			t.Fatalf("unexpected node stats: SplitGain[0]=%v SumHess[0]=%v", tr.SplitGain[0], tr.SumHess[0])
		}
	}
}

func TestMaxLeavesTrueLossguidePriority(t *testing.T) {
	// Root splits along feat 0 into left (grad=-20..-20.1, negligible child gain)
	// and right (feat 1 splits +10 vs +30, high child gain). MaxLeaves=3 must expand RIGHT child.
	vals := []float64{
		0.0, 0.0,
		1.0, 1.0,
		2.0, 2.0,
		3.0, 3.0,
		10.0, 0.0,
		10.0, 1.0,
		10.0, 10.0,
		10.0, 11.0,
	}
	dm, err := data.NewDense(vals, 8, 2, make([]float64, 8), nil)
	if err != nil {
		t.Fatal(err)
	}
	idx := []int{0, 1, 2, 3, 4, 5, 6, 7}
	grad := []float64{
		-20.0, -20.1, -19.9, -20.0, // left group: near zero internal gain
		10.0, 10.0, 30.0, 30.0, // right group: high internal gain along feat 1
	}
	hess := []float64{1, 1, 1, 1, 1, 1, 1, 1}

	tr := BuildExact(dm, idx, grad, hess, Config{
		MaxDepth:     5,
		MaxLeaves:    3,
		LearningRate: 1.0,
		Lambda:       1.0,
	})
	if tr.NumLeaves != 3 {
		t.Fatalf("NumLeaves = %d, want 3", tr.NumLeaves)
	}
	// Root splits on f0 (~6.5); second split under lossguide must be on f1 (~5.5) in the RIGHT child.
	if tr.RightChild[0] < 0 {
		t.Fatalf("expected lossguide to split RIGHT child (higher gain), but RightChild[0]=%d (leaf)", tr.RightChild[0])
	}
	if tr.LeftChild[0] >= 0 {
		t.Fatalf("expected LEFT child to remain a leaf under MaxLeaves=3, got node %d", tr.LeftChild[0])
	}
}

func TestDeepTreeMonotoneIntervalInvariant(t *testing.T) {
	// 2 features: feat 0 has +1 monotone constraint, feat 1 has conflicting noisy gradients.
	// Across a 2D grid on any trained tree, predictions along feat 0 must never decrease.
	vals := make([]float64, 0, 32*2)
	grad := make([]float64, 0, 32)
	hess := make([]float64, 0, 32)
	for i := 0; i < 32; i++ {
		x0 := float64(i % 8)
		x1 := float64(i / 8)
		vals = append(vals, x0, x1)
		// Intentional strong local inversion in gradients that would violate monotonicity if unchecked across depth.
		g := -(x0 * 0.5)
		if i%3 == 0 {
			g += 6.0
		}
		grad = append(grad, g)
		hess = append(hess, 1.0)
	}
	dm, err := data.NewDense(vals, 32, 2, make([]float64, 32), nil)
	if err != nil {
		t.Fatal(err)
	}
	idx := make([]int, 32)
	for i := range idx {
		idx[i] = i
	}
	for _, fn := range []func(data.Matrix, []int, []float64, []float64, Config) *tree.TreeIR{BuildExact, BuildHist} {
		tr := fn(dm, idx, grad, hess, Config{
			MaxDepth:            5,
			LearningRate:        0.5,
			Lambda:              1.0,
			MaxBin:              8,
			MonotoneConstraints: []int{1, 0},
		})
		for x1 := 0.0; x1 <= 3.0; x1 += 0.5 {
			prev := math.Inf(-1)
			for x0 := 0.0; x0 <= 7.0; x0 += 0.5 {
				pred := evalScalarTree(tr, []float64{x0, x1})
				if pred+1e-9 < prev {
					t.Fatalf("monotonicity violated at x1=%v: f(%v)=%v < prev=%v", x1, x0, pred, prev)
				}
				prev = pred
			}
		}
	}
}

func TestZeroHessianGuardNoNaN(t *testing.T) {
	vals := []float64{0, 1, 2, 3}
	dm, _ := data.NewDense(vals, 4, 1, vals, nil)
	tr := BuildExact(dm, []int{0, 1, 2, 3}, []float64{1, 2, 3, 4}, []float64{0, 0, 0, 0}, Config{
		MaxDepth:     2,
		Lambda:       0,
		MinHessian:   0,
		LearningRate: 0.3,
	})
	for i, v := range tr.LeafValue {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("leaf[%d] = %v (expected finite)", i, v)
		}
	}
}

func evalScalarTree(tr *tree.TreeIR, x []float64) float64 {
	if tr.NumNodes == 0 {
		return tr.LeafValue[0]
	}
	idx := int32(0)
	for idx >= 0 {
		f := tr.SplitFeature[idx]
		v := x[f]
		if v <= tr.SplitThreshold[idx] {
			idx = tr.LeftChild[idx]
		} else {
			idx = tr.RightChild[idx]
		}
	}
	return tr.LeafValue[^idx]
}

func TestMinHessianEnforcedOnChildLeaves(t *testing.T) {
	vals := []float64{0, 1, 2, 3}
	dm, _ := data.NewDense(vals, 4, 1, vals, nil)
	grad := []float64{-10, -10, 10, 10}
	hess := []float64{1, 1, 1, 1}
	// Total hessian = 4.0 >= MinHessian(3.0), but any split produces a child with hess <= 3.0?
	// With MinHessian=2.5, left+right=4 -> at least one child has hess <= 2.0 < 2.5, so NO split is legal!
	for _, fn := range []func(data.Matrix, []int, []float64, []float64, Config) *tree.TreeIR{BuildExact, BuildHist} {
		tr := fn(dm, []int{0, 1, 2, 3}, grad, hess, Config{
			MaxDepth:   3,
			MinHessian: 2.5,
			Lambda:     1.0,
			MaxBin:     8,
		})
		if tr.NumNodes != 0 {
			t.Fatalf("expected no split when child hessian < MinHessian(2.5), got NumNodes=%d", tr.NumNodes)
		}
	}
}

func TestHistQuantileBinsHandleOutlierAndInf(t *testing.T) {
	vals := make([]float64, 101)
	for i := 0; i < 100; i++ {
		vals[i] = float64(i) * 0.1
	}
	vals[100] = 1e9 // extreme outlier
	cuts, numBins, _ := histCutPointsWithStats(vals, 8)
	if numBins < 2 || len(cuts) == 0 {
		t.Fatalf("expected valid bins, got numBins=%d", numBins)
	}
	// With quantile binning, bulk [0, 9.9] must not collapse into bin 0.
	if cuts[0] > 100 {
		t.Fatalf("equal-width collapse on outlier: cuts[0]=%v", cuts[0])
	}

	valsInf := []float64{math.Inf(-1), 1.0, 2.0, 3.0, math.Inf(1), math.NaN()}
	cutsInf, nbInf, _ := histCutPointsWithStats(valsInf, 8)
	for _, c := range cutsInf {
		if math.IsNaN(c) || math.IsInf(c, 0) {
			t.Fatalf("non-finite cut point %v in %v (nb=%d)", c, cutsInf, nbInf)
		}
	}
}
