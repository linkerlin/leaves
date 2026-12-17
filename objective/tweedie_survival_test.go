package objective

import (
	"math"
	"testing"
)

func TestTweedieGradHess(t *testing.T) {
	tw := NewTweedie(1.5)
	g, h := tw.GradHess(0, 1, 1)
	if math.IsNaN(g) || math.IsNaN(h) || h <= 0 {
		t.Fatalf("grad=%v hess=%v", g, h)
	}
}

func TestCoxGradHessMatchesPartialLikelihood(t *testing.T) {
	// 含同时间删失与事件。逐行累加 hazard 时，删失样本的梯度会依赖桶内排序。
	preds := []float64{0, 0.1, 0.9, 1, 0, 0.1, 0.9, 1}
	labels := []float64{0, -2, -2, 2, 3, 5, -10, 100}
	weights := []float64{1, 1.5, 0.5, 2, 1, 0.8, 1.2, 1}
	assertCoxMatchesLikelihood(t, preds, labels, weights)
}

func TestCoxTiedEventsAreOrderInvariant(t *testing.T) {
	preds := []float64{0.2, -0.4, 0.7, 1.1}
	labels := []float64{4, 4, -4, 9}
	weights := []float64{1.2, 0.8, 2, 1}
	grad, hess := coxGrad(t, preds, labels, weights)

	revP := []float64{preds[1], preds[0], preds[2], preds[3]}
	revL := []float64{labels[1], labels[0], labels[2], labels[3]}
	revW := []float64{weights[1], weights[0], weights[2], weights[3]}
	gradR, hessR := coxGrad(t, revP, revL, revW)
	if math.Abs(grad[0]-gradR[1]) > 1e-12 || math.Abs(grad[1]-gradR[0]) > 1e-12 {
		t.Fatalf("tie order changed grad: %v vs swapped %v", grad, gradR)
	}
	if math.Abs(hess[0]-hessR[1]) > 1e-12 || math.Abs(hess[1]-hessR[0]) > 1e-12 {
		t.Fatalf("tie order changed hess: %v vs swapped %v", hess, hessR)
	}

	// 相同预测的并列事件梯度必须相同，且等于偏似然在该点的导数。
	tied := []float64{0, 0}
	tiedLab := []float64{3, 3}
	g, _ := coxGrad(t, tied, tiedLab, nil)
	if math.Abs(g[0]) > 1e-12 || math.Abs(g[0]-g[1]) > 1e-12 {
		t.Fatalf("symmetric tied events grad=%v", g)
	}
}

func coxGrad(t *testing.T, preds, labels, weights []float64) ([]float64, []float64) {
	t.Helper()
	grad := make([]float64, len(preds))
	hess := make([]float64, len(preds))
	if err := (Cox{}).GradHessBatch(preds, labels, weights, grad, hess); err != nil {
		t.Fatal(err)
	}
	return grad, hess
}

func assertCoxMatchesLikelihood(t *testing.T, preds, labels, weights []float64) {
	t.Helper()
	grad, hess := coxGrad(t, preds, labels, weights)
	loss := func(p []float64) float64 {
		nll, err := (Cox{}).PartialNLL(p, labels, weights)
		if err != nil {
			t.Fatalf("PartialNLL: %v", err)
		}
		eventW := 0.0
		for i := range labels {
			if labels[i] > 0 {
				w := 1.0
				if weights != nil {
					w = weights[i]
				}
				eventW += w
			}
		}
		return nll * eventW
	}
	const eps = 1e-6
	for i := range preds {
		pPlus := append([]float64(nil), preds...)
		pMinus := append([]float64(nil), preds...)
		pPlus[i] += eps
		pMinus[i] -= eps
		fd := (loss(pPlus) - loss(pMinus)) / (2 * eps)
		if math.Abs(grad[i]-fd) > 1e-6 {
			t.Fatalf("grad[%d]=%.10f finite diff %.10f", i, grad[i], fd)
		}
		gPlus, _ := coxGrad(t, pPlus, labels, weights)
		gMinus, _ := coxGrad(t, pMinus, labels, weights)
		fdH := (gPlus[i] - gMinus[i]) / (2 * eps)
		if math.Abs(hess[i]-fdH) > 2e-5 {
			t.Fatalf("hess[%d]=%.10f finite diff %.10f", i, hess[i], fdH)
		}
	}
}

func TestTweedieByName(t *testing.T) {
	obj, err := ByName("reg:tweedie")
	if err != nil {
		t.Fatal(err)
	}
	if obj.Name() != "reg:tweedie" {
		t.Fatalf("name=%q", obj.Name())
	}
}

func TestSurvivalCoxByName(t *testing.T) {
	obj, err := ByName("survival:cox")
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := IsSurvival(obj); !ok {
		t.Fatal("expected SurvivalFunc")
	}
}
