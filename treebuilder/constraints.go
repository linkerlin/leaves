package treebuilder

import "math"

// monoInterval 约束子树中允许落入的标量叶值闭区间 [low, high]。
// 通过沿树路径传播区间而非仅在父节点处做单次左右叶比较，保证深树与交叉特征下仍全局满足单调约束。
type monoInterval struct {
	low  float64
	high float64
}

func unboundedInterval() monoInterval {
	return monoInterval{low: math.Inf(-1), high: math.Inf(1)}
}

func clampMono(val float64, b monoInterval) float64 {
	if math.IsNaN(val) {
		return 0
	}
	if val < b.low {
		return b.low
	}
	if val > b.high {
		return b.high
	}
	return val
}

// monotoneConstraint 返回特征 f 的单调约束：1 递增，-1 递减，0 无约束。
func monotoneConstraint(cfg Config, feat int) int {
	if feat < 0 || feat >= len(cfg.MonotoneConstraints) {
		return 0
	}
	return cfg.MonotoneConstraints[feat]
}

// splitRespectsMonotone 检查左右子叶权重是否满足单调约束（与 XGBoost 叶值检查一致）。
func splitRespectsMonotone(constraint int, leftVal, rightVal float64) bool {
	if constraint > 0 {
		return leftVal <= rightVal+1e-9
	}
	if constraint < 0 {
		return leftVal >= rightVal-1e-9
	}
	return true
}

func splitWithMonoInterval(
	cfg Config,
	feat int,
	bounds monoInterval,
	gl, hl, gr, hr []float64,
	k int,
) (leftBounds, rightBounds monoInterval, ok bool) {
	c := monotoneConstraint(cfg, feat)
	if c == 0 || k > 1 {
		return bounds, bounds, true
	}
	lr := cfg.LearningRate
	if lr <= 0 {
		lr = 0.3
	}
	lv := clampMono(leafScalar(gl[0], hl[0], cfg.Lambda, lr), bounds)
	rv := clampMono(leafScalar(gr[0], hr[0], cfg.Lambda, lr), bounds)
	if !splitRespectsMonotone(c, lv, rv) {
		return bounds, bounds, false
	}
	mid := clampMono(0.5*(lv+rv), bounds)
	if c > 0 {
		return monoInterval{low: bounds.low, high: mid}, monoInterval{low: mid, high: bounds.high}, true
	}
	return monoInterval{low: mid, high: bounds.high}, monoInterval{low: bounds.low, high: mid}, true
}

func leafScalar(g, h, lambda, lr float64) float64 {
	denom := h + lambda
	if denom <= 0 || math.IsNaN(denom) || math.IsInf(denom, 0) {
		return 0
	}
	v := -g / denom * lr
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return v
}

// constrainedNodeGain 返回单个节点在闭区间 bounds 截断下的二次目标收益 2 * (obj(0) - obj(w*))。
func constrainedNodeGain(g, h, lambda, lr float64, bounds monoInterval) float64 {
	denom := h + lambda
	if denom <= 0 || math.IsNaN(denom) || math.IsInf(denom, 0) {
		return 0
	}
	if lr <= 0 {
		lr = 1.0
	}
	w := -g / denom
	// bounds 处于乘以 lr 后的叶值空间，折算回牛顿权重空间比较。
	low := bounds.low / lr
	high := bounds.high / lr
	if w < low {
		w = low
	}
	if w > high {
		w = high
	}
	if math.IsNaN(w) || math.IsInf(w, 0) {
		return 0
	}
	// -2*(g*w + 0.5*(h+lambda)*w^2) = -(2*g*w + denom*w*w)；无截断时恰好等于 g^2/denom。
	score := -(2.0*g*w + denom*w*w)
	if math.IsNaN(score) || math.IsInf(score, 0) {
		return 0
	}
	return score
}

func constrainedSplitGain(
	cfg Config,
	feat int,
	bounds, leftBounds, rightBounds monoInterval,
	gl, hl, gr, hr, sumG, sumH []float64,
) float64 {
	if len(sumG) > 1 || monotoneConstraint(cfg, feat) == 0 {
		return splitGainMinH(gl, hl, gr, hr, sumG, sumH, cfg.Lambda, cfg.MinHessian)
	}
	if hl[0] <= 0 || hr[0] <= 0 {
		return 0
	}
	if cfg.MinHessian > 0 && (hl[0] < cfg.MinHessian || hr[0] < cfg.MinHessian) {
		return 0
	}
	if hl[0]+cfg.Lambda <= 0 || hr[0]+cfg.Lambda <= 0 || sumH[0]+cfg.Lambda <= 0 {
		return 0
	}
	lr := cfg.LearningRate
	if lr <= 0 {
		lr = 0.3
	}
	sL := constrainedNodeGain(gl[0], hl[0], cfg.Lambda, lr, leftBounds)
	sR := constrainedNodeGain(gr[0], hr[0], cfg.Lambda, lr, rightBounds)
	sP := constrainedNodeGain(sumG[0], sumH[0], cfg.Lambda, lr, bounds)
	gain := 0.5 * (sL + sR - sP)
	if !isFiniteGain(gain) {
		return 0
	}
	return gain
}
