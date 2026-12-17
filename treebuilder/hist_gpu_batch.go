package treebuilder

import (
	"github.com/linkerlin/leaves/v2/data"
)

const gpuHistBatchMaxFeats = 64

// gpuHistFullNodeMinRows 节点样本数达到此值时全部特征走 GPU；否则仅批处理前 gpuHistPartialMaxFeats 个。
const gpuHistFullNodeMinRows = 4096

const gpuHistPartialMaxFeats = 32

// gpuHistResult 预计算的 GPU/CPU 直方图；hasGain 时 splitIdx/gain 已在 GPU 上算好。
type gpuHistResult struct {
	histG, histH []float64
	splitIdx     int
	gain         float64
	hasGain      bool
	ok           bool
}

func gpuHistBatchEnabled(cfg Config) bool {
	if cfg.OutputDim > 1 {
		return false
	}
	if !cfg.UseGPUHist || effectiveAccelMode(cfg) != AccelModeWebGPU {
		return false
	}
	if histBinPolicy(cfg) != HistBinGlobal || cfg.GlobalBins == nil {
		return false
	}
	return true
}

func filterGPUHistFeats(dm data.Matrix, feats []int, idx []int, depth int, cfg Config) []int {
	minN := gpuHistMinSamplesForDepth(depth)
	if len(idx) < minN {
		return nil
	}
	out := make([]int, 0, len(feats))
	for _, f := range feats {
		if data.IsCategorical(dm, f) || monotoneConstraint(cfg, f) != 0 || cfg.GlobalBins.HasNaNFeature(f) {
			continue
		}
		_, numBins, ok := cfg.GlobalBins.Lookup(f)
		if ok && numBins >= bornHistMinBins && cfg.GlobalBins.RowBin(f) != nil {
			out = append(out, f)
		}
	}
	if capFeats := gpuHistFeatCap(len(idx)); capFeats > 0 && len(out) > capFeats {
		out = out[:capFeats]
	}
	return out
}

func gpuHistFeatCap(lenIdx int) int {
	if lenIdx >= gpuHistFullNodeMinRows {
		return 0
	}
	return gpuHistPartialMaxFeats
}

func histSplitFromFeat(
	dm data.Matrix,
	idx []int,
	feat int,
	grad, hess []float64,
	sumG, sumH []float64,
	row []float64,
	bounds monoInterval,
	cfg Config,
	prebuilt *gpuHistResult,
) histSplitPick {
	k := len(sumG)
	if k < 1 {
		k = 1
	}

	if data.IsCategorical(dm, feat) {
		gain, thr, defLeft, left, right, ok := bestCategoricalSplit(dm, idx, feat, grad, hess, sumG, sumH, k, row, cfg)
		if !ok || gain <= cfg.Gamma {
			return histSplitPick{}
		}
		return histSplitPick{
			feat:        feat,
			thr:         thr,
			gain:        gain,
			defaultLeft: defLeft,
			catSmall:    true,
			left:        left,
			right:       right,
			leftBounds:  bounds,
			rightBounds: bounds,
			ok:          true,
		}
	}

	var cuts []float64
	var numBins int
	var maxFinite float64
	var hasMaxFinite bool

	if histBinPolicy(cfg) == HistBinGlobal && cfg.GlobalBins != nil {
		fb, ok := cfg.GlobalBins.featureInfo(feat)
		if !ok {
			return histSplitPick{}
		}
		cuts, numBins = fb.Cuts, fb.NumBins
		maxFinite, hasMaxFinite = fb.MaxVal, fb.HasValid
	} else {
		vals := make([]float64, 0, len(idx))
		for _, i := range idx {
			_ = dm.Row(i, row)
			vals = append(vals, row[feat])
		}
		var st featStats
		cuts, numBins, st = histCutPointsWithStats(vals, cfg.MaxBin)
		maxFinite, hasMaxFinite = st.maxVal, st.hasValid
		if numBins <= 1 && (!st.hasNaN || !st.hasValid) {
			return histSplitPick{}
		}
	}

	hasMono := monotoneConstraint(cfg, feat) != 0 && k == 1
	featHasNaN := cfg.GlobalBins != nil && cfg.GlobalBins.HasNaNFeature(feat)

	// 无 NaN 且无单调约束且预计算有结果时使用加速路径。
	if prebuilt != nil && prebuilt.ok && !hasMono && !featHasNaN && len(cuts) > 0 {
		var splitIdx int
		var gain float64
		if prebuilt.hasGain {
			splitIdx, gain = prebuilt.splitIdx, prebuilt.gain
		} else {
			splitIdx, gain = scanHistGains(prebuilt.histG, prebuilt.histH, sumG, sumH, cfg.Lambda, cfg)
		}
		if splitIdx < 0 || splitIdx >= len(cuts) || gain <= cfg.Gamma {
			return histSplitPick{}
		}
		left, right := splitIndicesWithDefault(dm, idx, feat, cuts[splitIdx], true, row)
		if len(left) == 0 || len(right) == 0 {
			return histSplitPick{}
		}
		return histSplitPick{
			feat:        feat,
			thr:         cuts[splitIdx],
			gain:        gain,
			defaultLeft: true,
			left:        left,
			right:       right,
			leftBounds:  bounds,
			rightBounds: bounds,
			ok:          true,
		}
	}

	histG, histH, nanG, nanH, hasNaN := accumulateHistWithNaN(feat, idx, grad, hess, numBins, dm, row, cuts, cfg)
	if !hasNaN && len(cuts) == 0 {
		return histSplitPick{}
	}

	// 快速无 NaN 且无单调约束路径：保留 Born CPU / WebGPU scanHistGains。
	if !hasNaN && !hasMono && len(cuts) > 0 {
		splitIdx, gain := scanHistGains(histG, histH, sumG, sumH, cfg.Lambda, cfg)
		if splitIdx < 0 || splitIdx >= len(cuts) || gain <= cfg.Gamma {
			return histSplitPick{}
		}
		left, right := splitIndicesWithDefault(dm, idx, feat, cuts[splitIdx], true, row)
		if len(left) == 0 || len(right) == 0 {
			return histSplitPick{}
		}
		return histSplitPick{
			feat:        feat,
			thr:         cuts[splitIdx],
			gain:        gain,
			defaultLeft: true,
			left:        left,
			right:       right,
			leftBounds:  bounds,
			rightBounds: bounds,
			ok:          true,
		}
	}

	// 含 NaN 或含单调约束路径：在 CPU 扫描所有分裂候选（含 defaultLeft 方向与区间约束）。
	bestGain := cfg.Gamma
	var bestThr float64
	bestDefLeft := true
	var bestLB, bestRB monoInterval
	found := false

	gPref := make([]float64, k)
	hPref := make([]float64, k)
	gl := make([]float64, k)
	hl := make([]float64, k)
	gr := make([]float64, k)
	hr := make([]float64, k)

	evalThr := func(thr float64, defLeft bool) {
		for c := 0; c < k; c++ {
			lvG := gPref[c]
			lvH := hPref[c]
			if defLeft {
				lvG += nanG[c]
				lvH += nanH[c]
			}
			gl[c] = lvG
			hl[c] = lvH
			gr[c] = sumG[c] - lvG
			hr[c] = sumH[c] - lvH
		}
		lb, rb, monoOK := splitWithMonoInterval(cfg, feat, bounds, gl, hl, gr, hr, k)
		if !monoOK {
			return
		}
		g := constrainedSplitGain(cfg, feat, bounds, lb, rb, gl, hl, gr, hr, sumG, sumH)
		if g > bestGain {
			bestGain = g
			bestThr = thr
			bestDefLeft = defLeft
			bestLB = lb
			bestRB = rb
			found = true
		}
	}

	for s := 0; s < numBins; s++ {
		bk := s * k
		for c := 0; c < k; c++ {
			gPref[c] += histG[bk+c]
			hPref[c] += histH[bk+c]
		}
		if s < len(cuts) {
			evalThr(cuts[s], true)
			if hasNaN {
				evalThr(cuts[s], false)
			}
		} else if hasNaN {
			if !hasMaxFinite {
				maxFinite, hasMaxFinite = maxFiniteInIdx(dm, idx, feat, row)
			}
			if hasMaxFinite {
				evalThr(maxFinite, false)
			}
		}
	}

	if !found {
		return histSplitPick{}
	}
	left, right := splitIndicesWithDefault(dm, idx, feat, bestThr, bestDefLeft, row)
	if len(left) == 0 || len(right) == 0 {
		return histSplitPick{}
	}
	return histSplitPick{
		feat:        feat,
		thr:         bestThr,
		gain:        bestGain,
		defaultLeft: bestDefLeft,
		left:        left,
		right:       right,
		leftBounds:  bestLB,
		rightBounds: bestRB,
		ok:          true,
	}
}
