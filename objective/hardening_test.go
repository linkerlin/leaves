package objective_test

import (
	"math"
	"testing"

	"github.com/linkerlin/leaves/v2/objective"
)

type mockDataset struct {
	labels  []float64
	weights []float64
}

func (m mockDataset) NumRow() int        { return len(m.labels) }
func (m mockDataset) Labels() []float64  { return m.labels }
func (m mockDataset) Weights() []float64 { return m.weights }

func TestCoxNaNPredsAndLabelsGuard(t *testing.T) {
	var cox objective.Cox
	preds := []float64{math.NaN(), 0.5, -0.2}
	labels := []float64{1.0, -2.0, 3.0}
	grad := make([]float64, 3)
	hess := make([]float64, 3)
	if err := cox.GradHessBatch(preds, labels, nil, grad, hess); err != nil {
		t.Fatalf("unexpected error on NaN pred: %v", err)
	}
	for i := range grad {
		if math.IsNaN(grad[i]) || math.IsInf(grad[i], 0) || math.IsNaN(hess[i]) || math.IsInf(hess[i], 0) {
			t.Fatalf("NaN/Inf leaked into cox grad/hess at %d: g=%v h=%v", i, grad[i], hess[i])
		}
	}

	// Non-finite label must error rather than corrupting sort order.
	badLabels := []float64{1.0, math.NaN(), 3.0}
	if err := cox.GradHessBatch([]float64{0, 0, 0}, badLabels, nil, grad, hess); err == nil {
		t.Fatal("expected error for NaN survival label")
	}
}

func TestGradHessRankingShortSliceAndPointerGroup(t *testing.T) {
	rp := &objective.RankPairwise{Opts: objective.RankOptions{BoostRound: 0}}
	dm := mockDataset{labels: []float64{1, 0, 1, 0}}
	short := make([]float64, 2)
	full := make([]float64, 4)

	if err := objective.GradHessRanking(rp, dm, []int{2, 2}, short, full, full); err == nil {
		t.Fatal("expected error for short preds slice in GradHessRanking")
	}

	grad := make([]float64, 4)
	hess := make([]float64, 4)
	if err := objective.GradHessRanking(rp, dm, []int{2, 2}, full, grad, hess); err != nil {
		t.Fatalf("unexpected error for pointer RankPairwise: %v", err)
	}
}

func TestCoxRejectsShortAndNegativeWeights(t *testing.T) {
	var cox objective.Cox
	preds := []float64{0, 0.2, -0.1}
	labels := []float64{1, -2, 3}
	grad := make([]float64, 3)
	hess := make([]float64, 3)
	if err := cox.GradHessBatch(preds, labels, []float64{1, 1}, grad, hess); err == nil {
		t.Fatal("expected error for short weight vector")
	}
	if err := cox.GradHessBatch(preds, labels, []float64{1, -1, 1}, grad, hess); err == nil {
		t.Fatal("expected error for negative weight")
	}
	if _, err := cox.PartialNLL(preds, labels, []float64{1, math.NaN(), 1}); err == nil {
		t.Fatal("expected error for NaN weight")
	}
	if err := cox.GradHessBatch(preds, labels, []float64{}, grad, hess); err == nil {
		t.Fatal("expected error for empty weight slice")
	}
	if _, err := cox.PartialNLL([]float64{math.NaN(), 0}, []float64{1, 2}, []float64{0, 1}); err == nil {
		t.Fatal("expected error for non-finite prediction on a zero-weight row")
	}
}

func TestCoxWeightedHessianParityAndScaling(t *testing.T) {
	var cox objective.Cox
	preds := []float64{0.3, -0.7, 1.1, 0.2}
	labels := []float64{1.0, 2.0, -3.0, 4.0}
	weights := []float64{1.2, 2.5, 0.7, 3.0}

	grad := make([]float64, len(preds))
	hess := make([]float64, len(preds))
	if err := cox.GradHessBatch(preds, labels, weights, grad, hess); err != nil {
		t.Fatalf("GradHessBatch: %v", err)
	}

	// Weighted Breslow Cox negative partial log-likelihood for verification.
	coxLoss := func(p []float64) float64 {
		loss := 0.0
		for i := range p {
			if labels[i] <= 0 {
				continue
			}
			ti := math.Abs(labels[i])
			risk := 0.0
			for j := range p {
				if math.Abs(labels[j]) >= ti {
					risk += weights[j] * math.Exp(p[j])
				}
			}
			loss -= weights[i] * (p[i] - math.Log(risk))
		}
		return loss
	}

	const eps = 1e-5
	gPlus := make([]float64, len(preds))
	gMinus := make([]float64, len(preds))
	hTmp := make([]float64, len(preds))
	for i := range preds {
		pPlus := append([]float64(nil), preds...)
		pMinus := append([]float64(nil), preds...)
		pPlus[i] += eps
		pMinus[i] -= eps
		fdGrad := (coxLoss(pPlus) - coxLoss(pMinus)) / (2 * eps)
		if math.Abs(grad[i]-fdGrad) > 1e-6 {
			t.Fatalf("cox grad[%d]=%.8f != finite diff %.8f", i, grad[i], fdGrad)
		}
		if err := cox.GradHessBatch(pPlus, labels, weights, gPlus, hTmp); err != nil {
			t.Fatalf("GradHessBatch(+): %v", err)
		}
		if err := cox.GradHessBatch(pMinus, labels, weights, gMinus, hTmp); err != nil {
			t.Fatalf("GradHessBatch(-): %v", err)
		}
		fdHess := (gPlus[i] - gMinus[i]) / (2 * eps)
		if math.Abs(hess[i]-fdHess) > 1e-7 {
			t.Fatalf("cox hess[%d]=%.8f != grad finite diff %.8f", i, hess[i], fdHess)
		}
	}

	// Uniform 5x weight scaling must scale both grad and hess by 5x.
	w5 := make([]float64, len(weights))
	for i, w := range weights {
		w5[i] = 5 * w
	}
	grad5 := make([]float64, len(preds))
	hess5 := make([]float64, len(preds))
	if err := cox.GradHessBatch(preds, labels, w5, grad5, hess5); err != nil {
		t.Fatalf("GradHessBatch(5x): %v", err)
	}
	for i := range preds {
		if math.Abs(grad5[i]-5*grad[i]) > 1e-10 || math.Abs(hess5[i]-5*hess[i]) > 1e-10 {
			t.Fatalf("5x scaling mismatch at %d: g5=%v vs 5g=%v; h5=%v vs 5h=%v", i, grad5[i], 5*grad[i], hess5[i], 5*hess[i])
		}
	}
}

func TestRankingNonFinitePredsAndPairwise(t *testing.T) {
	preds := []float64{math.NaN(), math.Inf(1), math.Inf(-1), 0.5}
	labels := []float64{3, 2, 1, 0}
	dm := mockDataset{labels: labels}

	for _, obj := range []objective.RankFunc{
		objective.RankPairwise{Opts: objective.RankOptions{PairMethod: objective.RankPairMean, NumPairPerSample: 2}},
		objective.RankNDCG{Opts: objective.RankOptions{PairMethod: objective.RankPairMean, NumPairPerSample: 2, NDCGK: 3}},
		objective.RankNDCG{Opts: objective.RankOptions{PairMethod: objective.RankPairFull, NDCGK: 3}},
	} {
		grad := make([]float64, len(preds))
		hess := make([]float64, len(preds))
		if err := objective.GradHessRanking(obj, dm, []int{4}, preds, grad, hess); err != nil {
			t.Fatalf("%s: %v", obj.Name(), err)
		}
		for i := range grad {
			if math.IsNaN(grad[i]) || math.IsInf(grad[i], 0) {
				t.Fatalf("%s leaked non-finite grad[%d]=%v", obj.Name(), i, grad[i])
			}
			if math.IsNaN(hess[i]) || math.IsInf(hess[i], 0) || hess[i] < 1e-16 {
				t.Fatalf("%s invalid hess[%d]=%v", obj.Name(), i, hess[i])
			}
		}
	}
}

func TestCoxWideDynamicRangeMatchesPartialLikelihood(t *testing.T) {
	var cox objective.Cox
	// Dynamic range > 30 (span=80) exposes the old clampExpArg(-30) distortion.
	preds := []float64{40.0, 5.0, -10.0, -40.0, -40.0}
	labels := []float64{1.0, 2.0, -3.0, 4.0, 4.0}
	weights := []float64{1.0, 1.5, 0.8, 2.0, 0.5}

	grad := make([]float64, len(preds))
	hess := make([]float64, len(preds))
	if err := cox.GradHessBatch(preds, labels, weights, grad, hess); err != nil {
		t.Fatalf("GradHessBatch: %v", err)
	}

	// Exact log-sum-exp Breslow partial likelihood (order-invariant).
	loss := func(p []float64) float64 {
		out := 0.0
		for i := range p {
			if labels[i] <= 0 {
				continue
			}
			ti := math.Abs(labels[i])
			maxP := math.Inf(-1)
			for j := range p {
				if math.Abs(labels[j]) >= ti && p[j] > maxP {
					maxP = p[j]
				}
			}
			sum := 0.0
			for j := range p {
				if math.Abs(labels[j]) >= ti {
					sum += weights[j] * math.Exp(p[j]-maxP)
				}
			}
			logRisk := maxP + math.Log(sum)
			out -= weights[i] * (p[i] - logRisk)
		}
		return out
	}

	const eps = 1e-5
	gPlus := make([]float64, len(preds))
	gMinus := make([]float64, len(preds))
	hTmp := make([]float64, len(preds))
	for i := range preds {
		pPlus := append([]float64(nil), preds...)
		pMinus := append([]float64(nil), preds...)
		pPlus[i] += eps
		pMinus[i] -= eps
		fd := (loss(pPlus) - loss(pMinus)) / (2 * eps)
		if math.Abs(grad[i]-fd) > 1e-6 {
			t.Fatalf("wide-range cox grad[%d]=%.10f != fd %.10f", i, grad[i], fd)
		}
		if err := cox.GradHessBatch(pPlus, labels, weights, gPlus, hTmp); err != nil {
			t.Fatal(err)
		}
		if err := cox.GradHessBatch(pMinus, labels, weights, gMinus, hTmp); err != nil {
			t.Fatal(err)
		}
		fdH := (gPlus[i] - gMinus[i]) / (2 * eps)
		if fdH > 1e-16 && math.Abs(hess[i]-fdH) > 1e-6 {
			t.Fatalf("wide-range cox hess[%d]=%.10f != fd %.10f", i, hess[i], fdH)
		}
	}
}

func TestCoxExtremeWeightScalingInvariance(t *testing.T) {
	var cox objective.Cox
	preds := []float64{1.0, -0.5, 0.2}
	labels := []float64{3.0, 2.0, -1.0}
	unitW := []float64{1.0, 2.0, 1.0}
	hugeW := []float64{1e300, 2e300, 1e300}

	nllU, err := cox.PartialNLL(preds, labels, unitW)
	if err != nil {
		t.Fatal(err)
	}
	nllH, err := cox.PartialNLL(preds, labels, hugeW)
	if err != nil || math.IsNaN(nllH) || math.IsInf(nllH, 0) {
		t.Fatalf("huge-weight PartialNLL failed: val=%v err=%v", nllH, err)
	}
	if math.Abs((nllH-nllU)-math.Log(1e300)) > 1e-10 {
		t.Fatalf("PartialNLL huge-weight offset mismatch: nllH=%v nllU=%v diff=%v want log(1e300)=%v",
			nllH, nllU, nllH-nllU, math.Log(1e300))
	}

	g := make([]float64, 3)
	h := make([]float64, 3)
	if err := cox.GradHessBatch(preds, labels, hugeW, g, h); err != nil {
		t.Fatal(err)
	}
	for i := range g {
		if math.IsNaN(g[i]) || math.IsInf(g[i], 0) || math.IsNaN(h[i]) || math.IsInf(h[i], 0) {
			t.Fatalf("non-finite huge-weight grad/hess at %d: g=%v h=%v", i, g[i], h[i])
		}
	}
}
