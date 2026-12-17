package objective

import (
	"fmt"
	"math"

	"github.com/linkerlin/leaves/v2/data"
)

// AFTNormal survival:aft（指数 AFT，μ=exp(pred)）。
// 标量标签：正=事件时间，负=-右删失时间；区间删失见 data.AFTIntervalMatrix。
type AFTNormal struct{}

func (AFTNormal) Name() string { return "survival:aft" }

func (AFTNormal) GradHess(pred, label, weight float64) (float64, float64) {
	iv := data.AFTIntervalFromScalarLabel(label)
	return aftIntervalGradHess(pred, weight, iv)
}

func (AFTNormal) InitialPred(labels []float64, weights []float64) float64 {
	mean := weightedMeanPositive(labels, weights)
	if mean <= 0 {
		return 0
	}
	return math.Log(mean)
}

func (AFTNormal) GradHessBatch(preds, labels, weights, grad, hess []float64) error {
	n := len(preds)
	if len(labels) != n || len(grad) != n || len(hess) != n {
		return fmt.Errorf("objective: aft length mismatch")
	}
	intervals := make([]data.AFTInterval, n)
	for i, y := range labels {
		intervals[i] = data.AFTIntervalFromScalarLabel(y)
	}
	return aftGradHessInterval(preds, weights, intervals, grad, hess)
}

// GradHessInterval 区间删失 batch 梯度。
func (AFTNormal) GradHessInterval(preds, weights []float64, intervals []data.AFTInterval, grad, hess []float64) error {
	return aftGradHessInterval(preds, weights, intervals, grad, hess)
}

func aftGradHessInterval(preds, weights []float64, intervals []data.AFTInterval, grad, hess []float64) error {
	n := len(preds)
	if len(intervals) != n || len(grad) != n || len(hess) != n {
		return fmt.Errorf("objective: aft interval length mismatch")
	}
	for i := 0; i < n; i++ {
		w := 1.0
		if weights != nil && i < len(weights) {
			w = weights[i]
		}
		g, h := aftIntervalGradHess(preds[i], w, intervals[i])
		grad[i] = g
		hess[i] = h
	}
	return nil
}

func aftIntervalGradHess(pred, w float64, iv data.AFTInterval) (float64, float64) {
	if w <= 0 || math.IsNaN(w) || math.IsInf(w, 0) {
		return 0, 0
	}
	if math.IsNaN(pred) || math.IsInf(pred, 0) {
		pred = 0
	}
	mu := math.Exp(clampExpArg(pred))
	L, U := iv.Lower, iv.Upper

	if math.IsInf(U, 1) {
		rL := L / mu
		g := -w * rL
		h := w * math.Max(rL, 1e-16)
		return g, h
	}
	if L == U {
		r := L / mu
		g := w * (1 - r)
		h := w * math.Max(r, 1e-16)
		return g, h
	}
	if L == 0 {
		rU := U / mu
		if rU <= 0 {
			return 0, w * 1e-16
		}
		if rU < 1e-6 {
			// Taylor 展开防止 0/0 舍入失真：g/w ≈ 1 - rU/2 + rU^2/12，h/w ≈ rU/2 - rU^2/6
			g := w * (1 - 0.5*rU + (rU*rU)/12.0)
			h := w * math.Max(0.5*rU-(rU*rU)/6.0, 1e-16)
			return g, h
		}
		aU := math.Exp(-rU)
		Q := -math.Expm1(-rU)
		if Q < 1e-300 {
			Q = 1e-300
		}
		g := w * (rU * aU) / Q
		rawH := rU * aU * (rU - Q) / (Q * Q)
		h := w * math.Max(rawH, 1e-16)
		return g, h
	}
	// 区间删失 0 < L < U < +Inf：在 log 空间消去 e^{-rL}，彻底避免大 r 下溢死区。
	rL := L / mu
	rU := U / mu
	d := rU - rL
	if d <= 0 {
		g := w * (1 - rL)
		h := w * math.Max(rL, 1e-16)
		return g, h
	}
	if d < 1e-6 {
		// 小区间长度极限同构于精确事件：g/w ≈ -rL + 1 - d/2，h/w ≈ rL + d/2
		g := w * (-rL + 1 - 0.5*d + (d*d)/12.0)
		h := w * math.Max(rL+0.5*d-(d*d)/6.0, 1e-16)
		return g, h
	}
	expNegD := math.Exp(-d)
	Q := -math.Expm1(-d)
	if Q < 1e-300 {
		Q = 1e-300
	}
	g := w * (-rL + (d*expNegD)/Q)
	rawH := rL + (d*expNegD*(d-Q))/(Q*Q)
	h := w * math.Max(rawH, 1e-16)
	return g, h
}

// IsAFT 判断是否为 AFT 目标。
func IsAFT(obj Func) (AFTNormal, bool) {
	a, ok := obj.(AFTNormal)
	return a, ok
}

func weightedMeanPositive(labels, weights []float64) float64 {
	var sw, sy float64
	for i, y := range labels {
		if y <= 0 {
			continue
		}
		w := 1.0
		if weights != nil && i < len(weights) {
			w = weights[i]
		}
		if w <= 0 || math.IsNaN(w) {
			continue
		}
		sw += w
		sy += w * y
	}
	if sw == 0 {
		return weightedMean(labels, weights)
	}
	return sy / sw
}
