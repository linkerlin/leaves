package treebuilder

import (
	"math"
	"sort"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/tree"
)

// Config 树构建超参。
type Config struct {
	MaxDepth            int
	MaxLeaves           int // lossguide：单棵树最大叶子数；0=不限
	MinHessian          float64
	Lambda              float64
	Gamma               float64
	LearningRate        float64
	MaxBin              int
	FeatureIndices      []int
	NumThreads          int    // 0 = runtime.NumCPU()；T4 多线程 hist
	UseGPUHist          bool   // hist/gpu_hist：尝试 WebGPU 增益扫描，失败回退 Born CPU / 纯 CPU
	AccelMode           string // auto|webgpu|born_cpu|cpu；空则读 LEAVES_TRAIN_ACCEL
	HistBinPolicy       string // global（默认）| per_node
	GlobalBins          *GlobalHistBins
	MonotoneConstraints []int // 每特征 -1/0/1；长度可小于列数，不足视为 0
	OutputDim           int   // 向量叶维度 k（multi_output_tree）；0 或 1 = 标量叶
}

func normalizeConfig(cfg Config) Config {
	if cfg.MaxDepth <= 0 {
		cfg.MaxDepth = 6
	}
	if cfg.MinHessian <= 0 {
		cfg.MinHessian = 1e-3
	}
	if cfg.Lambda < 0 {
		cfg.Lambda = 1.0
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 0.3
	}
	if cfg.MaxBin <= 0 {
		cfg.MaxBin = 256
	}
	if cfg.OutputDim < 1 {
		cfg.OutputDim = 1
	}
	return cfg
}

func featureList(cfg Config, ncols int) []int {
	if len(cfg.FeatureIndices) > 0 {
		return cfg.FeatureIndices
	}
	out := make([]int, ncols)
	for i := range out {
		out[i] = i
	}
	return out
}

// BuildExact 精确贪心建树（O(F * N log N) 前缀扫描，支持 NaN 默认方向、lossguide MaxLeaves 与区间单调约束）。
func BuildExact(dm data.Matrix, indices []int, grad, hess []float64, cfg Config) *tree.TreeIR {
	cfg = normalizeConfig(cfg)
	ncols := dm.NumCol()
	feats := featureList(cfg, ncols)
	row := make([]float64, ncols)

	finder := func(idx []int, sumG, sumH []float64, _ int, bounds monoInterval) splitCandidate {
		return findBestExactSplit(dm, idx, feats, grad, hess, sumG, sumH, bounds, row, cfg)
	}
	return growTree(dm, indices, grad, hess, cfg, finder)
}

type node struct {
	feat        int
	threshold   float64
	defaultLeft bool
	splitGain   float64
	left        *node
	right       *node
	leaf        bool
	leafVal     []float64 // 长度 k；标量叶 k=1
	sumHess     float64   // 总 hessian（跨类求和），用于覆盖率与 TreeSHAP 权重
	catSmall    bool
}

type exactPair struct {
	val float64
	idx int
}

func findBestExactSplit(
	dm data.Matrix,
	idx []int,
	feats []int,
	grad, hess []float64,
	sumG, sumH []float64,
	bounds monoInterval,
	row []float64,
	cfg Config,
) splitCandidate {
	k := cfg.OutputDim
	if k < 1 {
		k = 1
	}
	best := splitCandidate{gain: cfg.Gamma, defaultLeft: true}

	nanG := make([]float64, k)
	nanH := make([]float64, k)
	gl := make([]float64, k)
	hl := make([]float64, k)
	gr := make([]float64, k)
	hr := make([]float64, k)
	gPref := make([]float64, k)
	hPref := make([]float64, k)

	for _, f := range feats {
		if data.IsCategorical(dm, f) {
			gain, thr, defLeft, left, right, ok := bestCategoricalSplit(dm, idx, f, grad, hess, sumG, sumH, k, row, cfg)
			if ok && gain > best.gain {
				best = splitCandidate{
					feat:        f,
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
			continue
		}

		var pairs []exactPair
		var nanCount int
		for c := 0; c < k; c++ {
			nanG[c] = 0
			nanH[c] = 0
			gPref[c] = 0
			hPref[c] = 0
		}

		for _, i := range idx {
			_ = dm.Row(i, row)
			v := row[f]
			if math.IsNaN(v) {
				nanCount++
				base := i * k
				for c := 0; c < k; c++ {
					nanG[c] += grad[base+c]
					nanH[c] += hess[base+c]
				}
				continue
			}
			pairs = append(pairs, exactPair{val: v, idx: i})
		}

		sort.Slice(pairs, func(a, b int) bool { return pairs[a].val < pairs[b].val })
		if len(pairs) == 0 {
			continue
		}

		featBestGain := best.gain
		var featBestThr float64
		var featBestDefLeft bool
		var featBestLB, featBestRB monoInterval
		featOK := false

		evalBoundary := func(thr float64, defLeft bool) {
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
			lb, rb, monoOK := splitWithMonoInterval(cfg, f, bounds, gl, hl, gr, hr, k)
			if !monoOK {
				return
			}
			gain := constrainedSplitGain(cfg, f, bounds, lb, rb, gl, hl, gr, hr, sumG, sumH)
			if gain > featBestGain {
				featBestGain = gain
				featBestThr = thr
				featBestDefLeft = defLeft
				featBestLB = lb
				featBestRB = rb
				featOK = true
			}
		}

		if nanCount > 0 && len(pairs) > 0 {
			// 测试 NaN 单独归左、全部非 NaN 值归右（thr < minValid）。
			thrLeftNaN := math.Nextafter(pairs[0].val, math.Inf(-1))
			if thrLeftNaN < pairs[0].val && !math.IsInf(thrLeftNaN, -1) {
				evalBoundary(thrLeftNaN, true)
			}
		}

		for pi := 0; pi < len(pairs); pi++ {
			base := pairs[pi].idx * k
			for c := 0; c < k; c++ {
				gPref[c] += grad[base+c]
				hPref[c] += hess[base+c]
			}
			if pi+1 < len(pairs) && pairs[pi].val == pairs[pi+1].val {
				continue
			}
			var thr float64
			if pi+1 < len(pairs) {
				thr = safeMidpoint(pairs[pi].val, pairs[pi+1].val)
				evalBoundary(thr, true)
				if nanCount > 0 {
					evalBoundary(thr, false)
				}
			} else if nanCount > 0 {
				// 全部非 NaN 值 <= maxValid，NaN 单独归右
				thr = pairs[pi].val
				evalBoundary(thr, false)
			}
		}

		if featOK && featBestGain > best.gain {
			left, right := splitIndicesWithDefault(dm, idx, f, featBestThr, featBestDefLeft, row)
			if len(left) > 0 && len(right) > 0 {
				best = splitCandidate{
					feat:        f,
					thr:         featBestThr,
					gain:        featBestGain,
					defaultLeft: featBestDefLeft,
					left:        left,
					right:       right,
					leftBounds:  featBestLB,
					rightBounds: featBestRB,
					ok:          true,
				}
			}
		}
	}

	return best
}

func splitIndicesWithDefault(dm data.Matrix, idx []int, feat int, thr float64, defaultLeft bool, row []float64) (left, right []int) {
	for _, i := range idx {
		_ = dm.Row(i, row)
		v := row[feat]
		if math.IsNaN(v) {
			if defaultLeft {
				left = append(left, i)
			} else {
				right = append(right, i)
			}
			continue
		}
		if v <= thr {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	return left, right
}

// sumGradHess 累加 idx 中各样本的逐类 grad/hess。grad/hess 布局为 [n*k] 行主序
// （grad[i*k+c]）；k=1 退化为标量（返回 len-1 切片）。
func sumGradHess(idx []int, grad, hess []float64, k int) (sumG, sumH []float64) {
	sumG = make([]float64, k)
	sumH = make([]float64, k)
	for _, i := range idx {
		base := i * k
		for c := 0; c < k; c++ {
			sumG[c] += grad[base+c]
			sumH[c] += hess[base+c]
		}
	}
	return sumG, sumH
}

// leafWeightFromSums 逐类叶权重 -g_c/(h_c+lambda)（已乘学习率），含零 Hessian 守卫。
func leafWeightFromSums(sumG, sumH []float64, lambda, lr float64) []float64 {
	w := make([]float64, len(sumG))
	for c := range sumG {
		w[c] = leafScalar(sumG[c], sumH[c], lambda, lr)
	}
	return w
}

func safeMidpoint(a, b float64) float64 {
	if math.IsInf(a, -1) && math.IsInf(b, 1) {
		return 0
	}
	if math.IsInf(a, -1) {
		return math.Nextafter(b, math.Inf(-1))
	}
	if math.IsInf(b, 1) {
		return a
	}
	mid := a + 0.5*(b-a)
	if math.IsInf(mid, 0) || math.IsNaN(mid) {
		mid = 0.5*a + 0.5*b
	}
	if mid >= b {
		mid = a
	}
	return mid
}

func splitGainMinH(gl, hl, gr, hr, sumG, sumH []float64, lambda, minHessian float64) float64 {
	if minHessian > 0 {
		var totL, totR float64
		for c := range sumG {
			totL += hl[c]
			totR += hr[c]
		}
		if totL < minHessian || totR < minHessian || math.IsNaN(totL) || math.IsNaN(totR) {
			return 0
		}
	}
	var gain float64
	var hasValid bool
	for c := range sumG {
		if hl[c] <= 0 || hr[c] <= 0 {
			continue
		}
		dL := hl[c] + lambda
		dR := hr[c] + lambda
		dT := sumH[c] + lambda
		if dL <= 0 || dR <= 0 || dT <= 0 {
			continue
		}
		left := gl[c] * gl[c] / dL
		right := gr[c] * gr[c] / dR
		total := sumG[c] * sumG[c] / dT
		term := 0.5 * (left + right - total)
		if isFiniteGain(term) {
			gain += term
			hasValid = true
		}
	}
	if !hasValid || !isFiniteGain(gain) {
		return 0
	}
	return gain
}

func flatten(n *node) ([]tree.LgNodeData, []float64, []float64, []float64, []float64) {
	if n == nil {
		return nil, nil, nil, nil, nil
	}
	if n.leaf {
		return nil, append([]float64(nil), n.leafVal...), nil, nil, []float64{n.sumHess}
	}
	var countInternal func(*node) int
	countInternal = func(cur *node) int {
		if cur.leaf {
			return 0
		}
		return 1 + countInternal(cur.left) + countInternal(cur.right)
	}
	nInternal := countInternal(n)
	nodes := make([]tree.LgNodeData, nInternal)
	splitGains := make([]float64, nInternal)
	sumHess := make([]float64, nInternal)
	var leaves []float64
	var leafSumHess []float64
	var leafCount uint32
	var nextInternal uint32
	var fill func(*node) uint32
	fill = func(cur *node) uint32 {
		if cur.leaf {
			idx := leafCount
			leafCount++
			leaves = append(leaves, cur.leafVal...)
			leafSumHess = append(leafSumHess, cur.sumHess)
			return idx
		}
		myIdx := nextInternal
		nextInternal++
		leftIdx := fill(cur.left)
		rightIdx := fill(cur.right)
		nd := tree.LgNodeData{
			Feature:   uint32(cur.feat),
			Threshold: cur.threshold,
			Flags:     flagMissingNan,
		}
		if cur.defaultLeft {
			nd.Flags |= flagDefaultLeft
		}
		if cur.catSmall {
			nd.Flags |= flagCategorical | flagCatSmall
			nd.Threshold = float64(uint32(1) << uint32(int(cur.threshold)))
		}
		if cur.left.leaf {
			nd.Flags |= flagLeftLeaf
		}
		nd.Left = leftIdx
		if cur.right.leaf {
			nd.Flags |= flagRightLeaf
		}
		nd.Right = rightIdx
		nodes[myIdx] = nd
		splitGains[myIdx] = cur.splitGain
		sumHess[myIdx] = cur.sumHess
		return myIdx
	}
	fill(n)
	return nodes, leaves, splitGains, sumHess, leafSumHess
}

const (
	flagCategorical = 1 << 0
	flagDefaultLeft = 1 << 1
	flagLeftLeaf    = 1 << 2
	flagRightLeaf   = 1 << 3
	flagMissingNan  = 1 << 5
	flagCatSmall    = 1 << 7
)
