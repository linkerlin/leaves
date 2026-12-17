package tree

import (
	"fmt"
	"math"
)

// TreeDecision 导出热路径节点路由（Born Native 与量化回退路径使用；zero-alloc）。
// 前置条件：树结构不变量已由 ValidateForestIR 在加载期校验。若需结构越界与损坏显式报错，
// 请调用 TreeDecisionChecked。
func TreeDecision(t *TreeIR, nodeIdx int, fvals []float64) bool {
	return treeDecision(t, nodeIdx, fvals)
}

// TreeDecisionChecked 是带完整结构与边界校验的节点路由入口（供诊断与严格推理调用）。
func TreeDecisionChecked(t *TreeIR, nodeIdx int, fvals []float64) (bool, error) {
	if t == nil {
		return false, fmt.Errorf("tree: nil TreeIR")
	}
	if nodeIdx < 0 || nodeIdx >= t.NumNodes {
		return false, fmt.Errorf("tree: node index %d out of [0, %d)", nodeIdx, t.NumNodes)
	}
	if nodeIdx >= len(t.SplitFeature) || nodeIdx >= len(t.SplitThreshold) {
		return false, fmt.Errorf("tree: truncated split arrays at node %d", nodeIdx)
	}
	if len(t.IsCategorical) > 0 && nodeIdx >= len(t.IsCategorical) {
		return false, fmt.Errorf("tree: truncated IsCategorical at node %d", nodeIdx)
	}
	if len(t.DefaultLeft) > 0 && nodeIdx >= len(t.DefaultLeft) {
		return false, fmt.Errorf("tree: truncated DefaultLeft at node %d", nodeIdx)
	}
	if len(t.MissingZero) > 0 && nodeIdx >= len(t.MissingZero) {
		return false, fmt.Errorf("tree: truncated MissingZero at node %d", nodeIdx)
	}
	if len(t.MissingNan) > 0 && nodeIdx >= len(t.MissingNan) {
		return false, fmt.Errorf("tree: truncated MissingNan at node %d", nodeIdx)
	}
	feat := t.SplitFeature[nodeIdx]
	if feat < 0 || int(feat) >= len(fvals) {
		return false, fmt.Errorf("tree: feature index %d out of [0, %d) at node %d", feat, len(fvals), nodeIdx)
	}
	fval := fvals[feat]
	if nodeIdx < len(t.IsCategorical) && t.IsCategorical[nodeIdx] {
		if len(t.CatOneHot) > 0 && nodeIdx >= len(t.CatOneHot) {
			return false, fmt.Errorf("tree: truncated CatOneHot at node %d", nodeIdx)
		}
		if len(t.CatSmall) > 0 && nodeIdx >= len(t.CatSmall) {
			return false, fmt.Errorf("tree: truncated CatSmall at node %d", nodeIdx)
		}
		thr := t.SplitThreshold[nodeIdx]
		if !validCatThreshold(t, nodeIdx, thr) {
			return false, fmt.Errorf("tree: invalid categorical threshold %v at node %d", thr, nodeIdx)
		}
		isOneHot := nodeIdx < len(t.CatOneHot) && t.CatOneHot[nodeIdx]
		isSmall := nodeIdx < len(t.CatSmall) && t.CatSmall[nodeIdx]
		if !isOneHot && !isSmall {
			catIdx := uint32(thr)
			if int64(catIdx)+1 >= int64(len(t.CatBoundaries)) {
				return false, fmt.Errorf("tree: catIdx %d out of CatBoundaries bounds (%d) at node %d", catIdx, len(t.CatBoundaries), nodeIdx)
			}
			idxS := t.CatBoundaries[catIdx]
			idxE := t.CatBoundaries[catIdx+1]
			if idxE < idxS || uint64(idxE) > uint64(len(t.CatThresholds)) {
				return false, fmt.Errorf("tree: invalid CatBoundaries range [%d, %d) (thresholds len=%d) at node %d", idxS, idxE, len(t.CatThresholds), nodeIdx)
			}
		}
		return categoricalDecision(t, nodeIdx, fval), nil
	}
	thr := t.SplitThreshold[nodeIdx]
	if math.IsNaN(thr) || math.IsInf(thr, 0) {
		return false, fmt.Errorf("tree: non-finite numerical split threshold %v at node %d", thr, nodeIdx)
	}
	return numericalDecision(t, nodeIdx, fval), nil
}

func treeDecision(t *TreeIR, nodeIdx int, fvals []float64) bool {
	if t == nil || nodeIdx < 0 || nodeIdx >= t.NumNodes {
		return false
	}
	if nodeIdx >= len(t.SplitFeature) || nodeIdx >= len(t.SplitThreshold) {
		return false
	}
	feat := t.SplitFeature[nodeIdx]
	if feat < 0 || int(feat) >= len(fvals) {
		return false
	}
	fval := fvals[feat]
	if nodeIdx < len(t.IsCategorical) && t.IsCategorical[nodeIdx] {
		return categoricalDecision(t, nodeIdx, fval)
	}
	return numericalDecision(t, nodeIdx, fval)
}

func numericalDecision(t *TreeIR, nodeIdx int, fval float64) bool {
	// LightGBM MissingType::Zero treats NaN as 0.0 when MissingNan is unset.
	if math.IsNaN(fval) && (nodeIdx >= len(t.MissingNan) || !t.MissingNan[nodeIdx]) {
		fval = 0.0
	}
	missingZero := nodeIdx < len(t.MissingZero) && t.MissingZero[nodeIdx]
	missingNan := nodeIdx < len(t.MissingNan) && t.MissingNan[nodeIdx]
	if (missingZero && isZeroFval(fval)) || (missingNan && math.IsNaN(fval)) {
		if nodeIdx < len(t.DefaultLeft) {
			return t.DefaultLeft[nodeIdx]
		}
		return false
	}
	if t.SplitStrictLess {
		return fval < t.SplitThreshold[nodeIdx]
	}
	return fval <= t.SplitThreshold[nodeIdx]
}

func validCatThreshold(t *TreeIR, nodeIdx int, thr float64) bool {
	if math.IsNaN(thr) || math.IsInf(thr, 0) || math.Trunc(thr) != thr {
		return false
	}
	if nodeIdx < len(t.CatOneHot) && t.CatOneHot[nodeIdx] {
		return thr >= float64(math.MinInt32) && thr <= float64(math.MaxInt32)
	}
	return thr >= 0 && thr <= float64(math.MaxUint32)
}

func categoricalDecision(t *TreeIR, nodeIdx int, fval float64) bool {
	// Check NaN BEFORE int32 conversion to guarantee identical behavior on x86-64 and ARM64.
	if math.IsNaN(fval) {
		if nodeIdx < len(t.MissingNan) && t.MissingNan[nodeIdx] {
			if nodeIdx < len(t.DefaultLeft) {
				return t.DefaultLeft[nodeIdx]
			}
			return false
		}
		// LightGBM MissingType::Zero maps NaN categorical inputs to category 0 when MissingNan is unset.
		fval = 0
	}
	if fval < 0 || fval > float64(math.MaxInt32) || math.Trunc(fval) != fval {
		return t.XGBCatRight
	}
	thr := t.SplitThreshold[nodeIdx]
	if !validCatThreshold(t, nodeIdx, thr) {
		return t.XGBCatRight
	}
	ifval := int32(fval)

	var matched bool
	switch {
	case nodeIdx < len(t.CatOneHot) && t.CatOneHot[nodeIdx]:
		matched = int32(thr) == ifval
	case nodeIdx < len(t.CatSmall) && t.CatSmall[nodeIdx]:
		matched = findInBitsetUint32(uint32(thr), uint32(ifval))
	default:
		matched = findInCatBitset(t, uint32(thr), uint32(ifval))
	}
	if t.XGBCatRight {
		return !matched
	}
	return matched
}

func findInCatBitset(t *TreeIR, catIdx uint32, pos uint32) bool {
	// Use 64-bit arithmetic to prevent signed 32-bit index wraparound on wasm/386.
	if int64(catIdx)+1 >= int64(len(t.CatBoundaries)) {
		return false
	}
	idxS := t.CatBoundaries[catIdx]
	idxE := t.CatBoundaries[catIdx+1]
	if idxE < idxS {
		return false
	}
	i1 := pos / 32
	if i1 >= (idxE - idxS) {
		return false
	}
	wordIdx := uint64(idxS) + uint64(i1)
	if wordIdx >= uint64(len(t.CatThresholds)) {
		return false
	}
	i2 := pos % 32
	return (t.CatThresholds[wordIdx]>>i2)&1 > 0
}

func findInBitsetUint32(bits uint32, pos uint32) bool {
	if pos >= 32 {
		return false
	}
	return (bits>>pos)&1 > 0
}

func isZeroFval(fval float64) bool {
	const zeroThreshold = 1e-35
	return fval >= -zeroThreshold && fval <= zeroThreshold
}
