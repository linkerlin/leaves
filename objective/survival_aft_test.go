package objective

import (
	"math"
	"testing"

	"github.com/linkerlin/leaves/v2/data"
)

func TestAFTIntervalGradFinite(t *testing.T) {
	iv := data.AFTInterval{Lower: 1, Upper: 5}
	const eps = 1e-6
	p := 0.3
	g, _ := aftIntervalGradHess(p, 1, iv)
	f := func(x float64) float64 {
		mu := math.Exp(x)
		aL := math.Exp(-iv.Lower / mu)
		aU := math.Exp(-iv.Upper / mu)
		diff := aL - aU
		if diff < 1e-16 {
			diff = 1e-16
		}
		return -math.Log(diff)
	}
	num := (f(p+eps) - f(p-eps)) / (2 * eps)
	if math.Abs(g-num) > 1e-3 {
		t.Fatalf("interval grad analytic=%f numeric=%f", g, num)
	}
}

func TestAFTGradHessBatchMatchesScalar(t *testing.T) {
	aft := AFTNormal{}
	labels := []float64{2, -3}
	preds := []float64{0.1, -0.2}
	grad := make([]float64, 2)
	hess := make([]float64, 2)
	if err := aft.GradHessBatch(preds, labels, nil, grad, hess); err != nil {
		t.Fatal(err)
	}
	for i, y := range labels {
		g, h := aft.GradHess(preds[i], y, 1)
		if math.Abs(g-grad[i]) > 1e-12 || math.Abs(h-hess[i]) > 1e-12 {
			t.Fatalf("i=%d scalar (%f,%f) batch (%f,%f)", i, g, h, grad[i], hess[i])
		}
	}
}

func TestAFTAllCensoringModesGradAndHessMatchFD(t *testing.T) {
	cases := []struct {
		name string
		iv   data.AFTInterval
		pred float64
		w    float64
	}{
		{"exact", data.AFTInterval{Lower: 2.5, Upper: 2.5}, 0.4, 1.5},
		{"right_censored", data.AFTInterval{Lower: 3.0, Upper: math.Inf(1)}, 0.2, 2.0},
		{"left_censored", data.AFTInterval{Lower: 0, Upper: 2.0}, -0.3, 1.2},
		{"interval_censored", data.AFTInterval{Lower: 1.0, Upper: 5.0}, 0.3, 1.4},
		{"interval_large_r", data.AFTInterval{Lower: 50.0, Upper: 80.0}, -2.0, 1.0},
	}

	loss := func(p, w float64, iv data.AFTInterval) float64 {
		mu := math.Exp(p)
		L, U := iv.Lower, iv.Upper
		if math.IsInf(U, 1) {
			return w * (L / mu)
		}
		if L == U {
			return w * (p + L/mu)
		}
		if L == 0 {
			rU := U / mu
			return -w * math.Log(-math.Expm1(-rU))
		}
		rL := L / mu
		rU := U / mu
		return -w * (-rL + math.Log(-math.Expm1(-(rU - rL))))
	}

	const eps = 1e-6
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g, h := aftIntervalGradHess(tc.pred, tc.w, tc.iv)
			fdG := (loss(tc.pred+eps, tc.w, tc.iv) - loss(tc.pred-eps, tc.w, tc.iv)) / (2 * eps)
			if math.Abs(g-fdG) > 1e-5 {
				t.Fatalf("%s grad=%.10f fd=%.10f", tc.name, g, fdG)
			}
			gPlus, _ := aftIntervalGradHess(tc.pred+eps, tc.w, tc.iv)
			gMinus, _ := aftIntervalGradHess(tc.pred-eps, tc.w, tc.iv)
			fdH := (gPlus - gMinus) / (2 * eps)
			if math.Abs(h-fdH) > 1e-4 {
				t.Fatalf("%s hess=%.10f fd=%.10f", tc.name, h, fdH)
			}
		})
	}
}
