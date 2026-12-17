package treebuilder

import (
	"math"
	"sort"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/tree"
)

// BuildHist 直方图贪心建树（支持 NaN 默认方向搜索、lossguide MaxLeaves、区间单调约束与类别分裂）。
func BuildHist(dm data.Matrix, indices []int, grad, hess []float64, cfg Config) *tree.TreeIR {
	cfg = normalizeConfig(cfg)
	ensureGlobalBins(dm, &cfg)

	ncols := dm.NumCol()
	feats := featureList(cfg, ncols)
	row := make([]float64, ncols)

	finder := func(idx []int, sumG, sumH []float64, depth int, bounds monoInterval) splitCandidate {
		pick := findBestHistSplit(dm, idx, feats, grad, hess, sumG, sumH, row, depth, bounds, cfg)
		if !pick.ok {
			return splitCandidate{}
		}
		return splitCandidate{
			feat:        pick.feat,
			thr:         pick.thr,
			gain:        pick.gain,
			defaultLeft: pick.defaultLeft,
			catSmall:    pick.catSmall,
			left:        pick.left,
			right:       pick.right,
			leftBounds:  pick.leftBounds,
			rightBounds: pick.rightBounds,
			ok:          true,
		}
	}
	return growTree(dm, indices, grad, hess, cfg, finder)
}

func histCutPointsWithStats(vals []float64, maxBin int) (cuts []float64, numBins int, stats featStats) {
	if maxBin <= 0 {
		maxBin = 256
	}
	valid := make([]float64, 0, len(vals))
	var hasNegInf, hasPosInf bool
	for _, v := range vals {
		if math.IsNaN(v) {
			stats.hasNaN = true
			continue
		}
		if math.IsInf(v, -1) {
			hasNegInf = true
			continue
		}
		if math.IsInf(v, 1) {
			hasPosInf = true
			continue
		}
		valid = append(valid, v)
	}
	if len(valid) == 0 {
		if hasNegInf && hasPosInf {
			stats.hasValid = true
			return []float64{0}, 2, stats
		}
		if hasNegInf {
			stats.hasValid = true
			stats.maxVal = math.Inf(-1)
			return nil, 1, stats
		}
		if hasPosInf {
			stats.hasValid = true
			stats.maxVal = math.Inf(1)
			return nil, 1, stats
		}
		return nil, 0, stats
	}

	sortedValid := append([]float64(nil), valid...)
	sort.Float64s(sortedValid)
	uniq, counts := uniqueWithCountsSorted(sortedValid)
	stats.maxVal = uniq[len(uniq)-1]
	stats.hasValid = true

	if len(uniq) == 1 && !hasNegInf && !hasPosInf {
		return nil, 1, stats
	}

	if len(uniq) <= maxBin {
		for i := 0; i < len(uniq)-1; i++ {
			cuts = append(cuts, safeMidpoint(uniq[i], uniq[i+1]))
		}
	} else if maxBin >= 2 {
		// 工业级等频加权贪心分箱（LightGBM FindBin 算法）：
		// 高频唯一值独占单 bin，剩余 bin 按动态均值配额均匀覆盖尾部/稀疏区间。
		restSamples := len(sortedValid)
		restBins := maxBin
		meanBinSize := float64(restSamples) / float64(restBins)
		isBig := make([]bool, len(uniq))
		for i, c := range counts {
			if float64(c) >= meanBinSize {
				isBig[i] = true
			}
		}
		curCnt := 0
		for i := 0; i < len(uniq)-1; i++ {
			curCnt += counts[i]
			shouldCut := false
			if isBig[i] || float64(curCnt) >= meanBinSize ||
				(isBig[i+1] && curCnt > 0) ||
				(restBins > 1 && float64(curCnt)+0.5*float64(counts[i+1]) >= meanBinSize) {
				shouldCut = true
			}
			if shouldCut && restBins > 1 {
				cuts = append(cuts, safeMidpoint(uniq[i], uniq[i+1]))
				restSamples -= curCnt
				restBins--
				if restBins > 0 {
					meanBinSize = float64(restSamples) / float64(restBins)
				}
				curCnt = 0
			}
		}
	}

	if hasNegInf {
		minFinite := uniq[0]
		negCut := math.Nextafter(minFinite, math.Inf(-1))
		if !math.IsInf(negCut, -1) && (len(cuts) == 0 || negCut < cuts[0]) {
			cuts = append([]float64{negCut}, cuts...)
		}
	}
	if hasPosInf {
		maxFinite := uniq[len(uniq)-1]
		if len(cuts) == 0 || maxFinite > cuts[len(cuts)-1] {
			cuts = append(cuts, maxFinite)
		}
	}
	numBins = len(cuts) + 1
	return cuts, numBins, stats
}

type featStats struct {
	maxVal   float64
	hasValid bool
	hasNaN   bool
}

func uniqueWithCountsSorted(cp []float64) ([]float64, []int) {
	if len(cp) == 0 {
		return nil, nil
	}
	uniq := make([]float64, 0, len(cp))
	counts := make([]int, 0, len(cp))
	prev := cp[0]
	cnt := 1
	for i := 1; i < len(cp); i++ {
		if cp[i] == prev {
			cnt++
			continue
		}
		uniq = append(uniq, prev)
		counts = append(counts, cnt)
		prev = cp[i]
		cnt = 1
	}
	uniq = append(uniq, prev)
	counts = append(counts, cnt)
	return uniq, counts
}

func valueToBinCuts(v float64, cuts []float64) int {
	if math.IsNaN(v) {
		return -1
	}
	if len(cuts) == 0 {
		return 0
	}
	if math.IsInf(v, -1) {
		return 0
	}
	if math.IsInf(v, 1) {
		return len(cuts)
	}
	return sort.Search(len(cuts), func(i int) bool {
		return v <= cuts[i]
	})
}
