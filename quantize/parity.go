package quantize

import (
	"fmt"
	"math"

	"github.com/linkerlin/leaves/v2/tree"
)

// Gate parity 门禁阈值。
type Gate struct {
	// MaxMarginDiff 单样本 margin 最大允许偏差；若 MaxFailRate > 0 则作为判定超限样本阈值，
	// 若 MaxFailRate == 0 则同时作为绝对上界。
	MaxMarginDiff float64
	// HardMaxMarginDiff 可选绝对硬上限（>0 时无论 MaxFailRate 如何，超限即拒绝）。
	HardMaxMarginDiff float64
	// MaxThresholdErr 数值阈值反量化最大误差上界；0 表示跳过此项。
	MaxThresholdErr float64
	// MaxFailRate 超过 MaxMarginDiff 的样本占比上界；0 表示不允许失败。
	MaxFailRate float64
}

// DefaultGate 默认门禁（smoke 级模型经验值）。
func DefaultGate() Gate {
	return Gate{
		MaxMarginDiff:   0.15,
		MaxThresholdErr: 0,
		MaxFailRate:     0.02,
	}
}

// ParityResult Native vs 量化 margin 对比结果。
type ParityResult struct {
	Samples         int
	MaxMarginDiff   float64
	MeanMarginDiff  float64
	MaxThresholdErr float64
	Failures        int

	hasFailureCounts  bool
	countedFailThresh float64
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// Pass 是否通过门禁。
func (r ParityResult) Pass(g Gate) bool {
	if r.Samples <= 0 {
		return false
	}
	if !isFinite(r.MaxMarginDiff) || !isFinite(r.MeanMarginDiff) || !isFinite(r.MaxThresholdErr) {
		return false
	}
	if math.IsNaN(g.MaxThresholdErr) || math.IsNaN(g.HardMaxMarginDiff) || math.IsNaN(g.MaxMarginDiff) || math.IsNaN(g.MaxFailRate) {
		return false
	}
	if g.MaxThresholdErr > 0 && r.MaxThresholdErr > g.MaxThresholdErr {
		return false
	}
	if g.HardMaxMarginDiff > 0 && r.MaxMarginDiff > g.HardMaxMarginDiff {
		return false
	}
	if g.MaxMarginDiff > 0 {
		if g.MaxFailRate <= 0 && r.MaxMarginDiff > g.MaxMarginDiff {
			return false
		}
		if g.MaxFailRate >= 0 {
			if (!r.hasFailureCounts || r.countedFailThresh != g.MaxMarginDiff) && r.MaxMarginDiff > g.MaxMarginDiff {
				return false
			}
			rate := float64(r.Failures) / float64(r.Samples)
			if rate > g.MaxFailRate {
				return false
			}
		}
	}
	return true
}

func checkParitySinglePass(orig *tree.ForestIR, qf *QuantizedForest, rows [][]float64, nEstimators int, failDiffThresh float64) ParityResult {
	var r ParityResult
	if failDiffThresh > 0 {
		r.hasFailureCounts = true
		r.countedFailThresh = failDiffThresh
	}
	if orig == nil || qf == nil {
		return r
	}
	r.MaxThresholdErr = qf.MaxThresholdQuantError()
	g := orig.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	nativeBuf := make([]float64, g)
	quantBuf := make([]float64, g)
	var sumDiff float64
	for _, fvals := range rows {
		if len(fvals) < orig.NumFeatures {
			continue
		}
		r.Samples++
		tree.ForestMarginsInto(orig, fvals, nEstimators, nativeBuf)
		forestMarginsQInto(qf, fvals, nEstimators, quantBuf)
		var rowMax float64
		for k := 0; k < g; k++ {
			d := math.Abs(nativeBuf[k] - quantBuf[k])
			if math.IsNaN(d) || d > rowMax {
				rowMax = d
			}
		}
		sumDiff += rowMax
		if math.IsNaN(rowMax) || rowMax > r.MaxMarginDiff {
			r.MaxMarginDiff = rowMax
		}
		if failDiffThresh > 0 && (math.IsNaN(rowMax) || rowMax > failDiffThresh) {
			r.Failures++
		}
	}
	if r.Samples > 0 {
		r.MeanMarginDiff = sumDiff / float64(r.Samples)
	}
	return r
}

// CheckParity 对比原始 Forest 与量化森林在样本上的 margin 差异。
func CheckParity(orig *tree.ForestIR, qf *QuantizedForest, rows [][]float64, nEstimators int) ParityResult {
	return checkParitySinglePass(orig, qf, rows, nEstimators, 0)
}

// CheckParityWithGate 运行单趟 parity 检查并在未通过时返回 error。
func CheckParityWithGate(orig *tree.ForestIR, qf *QuantizedForest, rows [][]float64, nEstimators int, g Gate) (ParityResult, error) {
	r := checkParitySinglePass(orig, qf, rows, nEstimators, g.MaxMarginDiff)
	if !r.Pass(g) {
		return r, fmt.Errorf("quantize: parity gate failed: max_margin_diff=%.6g mean=%.6g max_thresh_err=%.6g failures=%d/%d",
			r.MaxMarginDiff, r.MeanMarginDiff, r.MaxThresholdErr, r.Failures, r.Samples)
	}
	return r, nil
}
