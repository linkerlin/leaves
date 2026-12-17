package objective

import (
	"fmt"
	"math"
	"sort"

	"github.com/linkerlin/leaves/v2/util"
)

// RankFunc 排序目标：按 query group 计算 LambdaRank 梯度。
type RankFunc interface {
	Func
	// GradHessGroup 对单 query 写入 grad/hess（长度 = 组内样本数）。
	GradHessGroup(preds, labels, weights []float64, grad, hess []float64)
}

// RankScale 控制 Lambda 权重缩放（对标 XGBoost rank 目标族）。
type RankScale int

const (
	// RankScalePairwise rank:pairwise，|ΔZ|=1。
	RankScalePairwise RankScale = iota
	// RankScaleNDCG rank:ndcg，按 |ΔNDCG| 缩放。
	RankScaleNDCG
)

// RankOptions LambdaRank 超参。
type RankOptions struct {
	Scale       RankScale
	NDCGK       int  // 0 = 全量位置
	Norm        bool // lambdarank_norm（ndcg）：按 ideal_dcg 归一化
	MaxPosition int  // 0 = 不截断
	// 配对策略（对标 XGBoost 2.0+）
	PairMethod          RankPairMethod
	NumPairPerSample    int
	PairSeed            int64
	BoostRound          int
	GroupIdx            int
	LambdaNormalization bool
	ScoreNormalization  bool
}

// RankPairwise rank:pairwise（RankNet / LambdaMART，无 metric 缩放）。
type RankPairwise struct {
	Opts RankOptions
}

func (RankPairwise) Name() string { return "rank:pairwise" }

func (r RankPairwise) GradHess(pred, label, weight float64) (float64, float64) {
	_ = pred
	_ = label
	_ = weight
	return 0, 0
}

func (r RankPairwise) InitialPred(labels []float64, weights []float64) float64 {
	_ = labels
	_ = weights
	return 0
}

func (r RankPairwise) GradHessGroup(preds, labels, weights []float64, grad, hess []float64) {
	opts := r.Opts
	opts.Scale = RankScalePairwise
	computeLambdaRank(preds, labels, weights, grad, hess, opts, r.Opts.GroupIdx)
}

// RankNDCG rank:ndcg（LambdaMART + NDCG 缩放）。
type RankNDCG struct {
	Opts RankOptions
}

func (r RankNDCG) Name() string { return "rank:ndcg" }

func (r RankNDCG) GradHess(pred, label, weight float64) (float64, float64) {
	_ = pred
	_ = label
	_ = weight
	return 0, 0
}

func (r RankNDCG) InitialPred(labels []float64, weights []float64) float64 {
	_ = labels
	_ = weights
	return 0
}

func (r RankNDCG) GradHessGroup(preds, labels, weights []float64, grad, hess []float64) {
	opts := r.Opts
	opts.Scale = RankScaleNDCG
	computeLambdaRank(preds, labels, weights, grad, hess, opts, r.Opts.GroupIdx)
}

// IsRanking 判断是否为排序目标。
func IsRanking(obj Func) (RankFunc, bool) {
	rf, ok := obj.(RankFunc)
	return rf, ok
}

func computeLambdaRank(preds, labels, weights []float64, grad, hess []float64, opts RankOptions, groupIdx int) {
	n := len(preds)
	if n == 0 || len(labels) != n || len(grad) != n || len(hess) != n {
		return
	}
	for i := range grad {
		grad[i] = 0
		hess[i] = 0
	}
	preds = sanitizeFinitePreds(preds)
	labels = sanitizeFiniteLabels(labels)

	if opts.PairMethod == RankPairFull && !opts.ScoreNormalization && !opts.LambdaNormalization {
		computeLambdaRankFullClassic(preds, labels, weights, grad, hess, opts)
		finalizeRankGradHess(grad, hess)
		return
	}
	computeLambdaRankXGB(preds, labels, weights, grad, hess, opts, groupIdx)
	finalizeRankGradHess(grad, hess)
}

// sanitizeFinitePreds clamps non-finite predictions into a bounded finite range
// without allocating on clean finite slices so ranking sorts preserve strict weak ordering.
func sanitizeFinitePreds(preds []float64) []float64 {
	const maxRankScore = 1e100
	var cp []float64
	for i, v := range preds {
		if !math.IsNaN(v) && !math.IsInf(v, 0) {
			continue
		}
		if cp == nil {
			cp = make([]float64, len(preds))
			copy(cp, preds)
		}
		switch {
		case math.IsNaN(v):
			cp[i] = 0
		case v > 0:
			cp[i] = maxRankScore
		default:
			cp[i] = -maxRankScore
		}
	}
	if cp != nil {
		return cp
	}
	return preds
}

func sanitizeFiniteLabels(labels []float64) []float64 {
	var cp []float64
	for i, v := range labels {
		if !math.IsNaN(v) && !math.IsInf(v, 0) {
			continue
		}
		if cp == nil {
			cp = make([]float64, len(labels))
			copy(cp, labels)
		}
		cp[i] = 0
	}
	if cp != nil {
		return cp
	}
	return labels
}

func finalizeRankGradHess(grad, hess []float64) {
	const minHess = 1e-16
	for i := range grad {
		if math.IsNaN(grad[i]) || math.IsInf(grad[i], 0) {
			grad[i] = 0
		}
	}
	for i := range hess {
		if math.IsNaN(hess[i]) || math.IsInf(hess[i], 0) || hess[i] < minHess {
			hess[i] = minHess
		}
	}
}

// computeLambdaRankFullClassic leaves 经典全配对（与 golden 对齐）。
func computeLambdaRankFullClassic(preds, labels, weights []float64, grad, hess []float64, opts RankOptions) {
	n := len(preds)
	ranks := currentRanks(preds)
	ideal := idealDCG(labels, opts.NDCGK)
	if opts.Scale == RankScaleNDCG && opts.Norm && ideal <= 0 {
		clampMinHess(hess)
		return
	}

	for i := 0; i < n; i++ {
		wi := weightAt(weights, i)
		for j := 0; j < n; j++ {
			if labels[i] <= labels[j] {
				continue
			}
			w := 0.5 * (wi + weightAt(weights, j))
			rho := sigmoidRank(preds[i] - preds[j])
			pairHess := rho * (1 - rho)

			scale := 1.0
			if opts.Scale == RankScaleNDCG {
				scale = deltaNDCG(labels, ranks, i, j, ideal, opts.NDCGK, opts.MaxPosition)
				if scale <= 0 {
					continue
				}
			}

			lambda := (1 - rho) * scale * w
			grad[i] -= lambda
			grad[j] += lambda
			h := pairHess * scale * w
			hess[i] += h
			hess[j] += h
		}
	}
	clampMinHess(hess)
}

func computeLambdaRankXGB(preds, labels, weights []float64, grad, hess []float64, opts RankOptions, groupIdx int) {
	rankIdx := sortedByPredIndices(preds)
	ranks := currentRanks(preds)
	ideal := idealDCG(labels, opts.NDCGK)
	if opts.Scale == RankScaleNDCG && opts.Norm && ideal <= 0 {
		clampMinHess(hess)
		return
	}

	var sumLambda float64
	forEachRankPair(preds, labels, opts.PairMethod, opts.NumPairPerSample, opts.PairSeed, groupIdx, opts.BoostRound,
		func(rankHi, rankLo int) {
			if rankHi < 0 || rankLo < 0 || rankHi >= len(rankIdx) || rankLo >= len(rankIdx) {
				return
			}
			idxHi := rankIdx[rankHi]
			idxLo := rankIdx[rankLo]
			if labels[idxHi] < labels[idxLo] {
				idxHi, idxLo = idxLo, idxHi
				rankHi, rankLo = rankLo, rankHi
			}
			if labels[idxHi] <= labels[idxLo] {
				return
			}
			scale := 1.0
			if opts.Scale == RankScaleNDCG {
				scale = deltaNDCG(labels, ranks, idxHi, idxLo, ideal, opts.NDCGK, opts.MaxPosition)
				if scale <= 0 {
					return
				}
			}
			w := 0.5 * (weightAt(weights, idxHi) + weightAt(weights, idxLo))
			lam := applyLambdaPair(preds, labels, rankIdx, rankHi, rankLo, scale*w, opts.ScoreNormalization, grad, hess)
			sumLambda += lam
		})

	if opts.LambdaNormalization {
		normalizeLambdaGrad(grad, hess, sumLambda)
	}
	clampMinHess(hess)
}

func clampMinHess(hess []float64) {
	const minHess = 1e-16
	for i := range hess {
		if math.IsNaN(hess[i]) || math.IsInf(hess[i], 0) || hess[i] < minHess {
			hess[i] = minHess
		}
	}
}

func currentRanks(scores []float64) []int {
	n := len(scores)
	type pair struct {
		score float64
		idx   int
	}
	ps := make([]pair, n)
	for i, s := range scores {
		ps[i] = pair{s, i}
	}
	sort.Slice(ps, func(a, b int) bool {
		sa, sb := ps[a].score, ps[b].score
		na, nb := math.IsNaN(sa), math.IsNaN(sb)
		if na != nb {
			return !na
		}
		if sa == sb || (na && nb) {
			return ps[a].idx < ps[b].idx
		}
		return sa > sb
	})
	ranks := make([]int, n)
	for pos, p := range ps {
		ranks[p.idx] = pos
	}
	return ranks
}

func gain(rel float64) float64 {
	if rel <= 0 || math.IsNaN(rel) {
		return 0
	}
	if rel >= 500 {
		rel = 500
	}
	return math.Pow(2, rel) - 1
}

func discountAt(pos int) float64 {
	return 1.0 / math.Log2(float64(pos)+2.0)
}

func dcgAtRanks(labels []float64, ranks []int, k int) float64 {
	n := len(labels)
	type item struct {
		gain float64
		pos  int
	}
	items := make([]item, n)
	for i := range labels {
		items[i] = item{gain(labels[i]), ranks[i]}
	}
	sort.Slice(items, func(a, b int) bool { return items[a].pos < items[b].pos })
	limit := n
	if k > 0 && k < limit {
		limit = k
	}
	sum := 0.0
	for i := 0; i < limit; i++ {
		sum += items[i].gain * discountAt(i)
	}
	return sum
}

func idealDCG(labels []float64, k int) float64 {
	sorted := make([]float64, len(labels))
	copy(sorted, labels)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] > sorted[j] })
	ranks := make([]int, len(labels))
	for i := range ranks {
		ranks[i] = i
	}
	return dcgAtRanks(sorted, ranks, k)
}

func deltaNDCG(labels []float64, ranks []int, i, j int, ideal float64, k, maxPos int) float64 {
	if ideal <= 0 {
		return 0
	}
	posI, posJ := ranks[i], ranks[j]
	if maxPos > 0 && posI >= maxPos && posJ >= maxPos {
		return 0
	}
	if k > 0 && posI >= k && posJ >= k {
		return 0
	}
	di, dj := discountAt(posI), discountAt(posJ)
	if k > 0 {
		if posI >= k {
			di = 0
		}
		if posJ >= k {
			dj = 0
		}
	}
	gi, gj := gain(labels[i]), gain(labels[j])
	delta := math.Abs(gi*(dj-di)+gj*(di-dj)) / ideal
	return delta
}

func sigmoidRank(x float64) float64 {
	return util.Sigmoid(x)
}

// PairwiseLambda 单对 RankNet λ 分量（rank:pairwise，|ΔZ|=1）。
type PairwiseLambda struct {
	Rho      float64
	Lambda   float64
	HessPair float64
}

// PairwiseLambdaAt 计算组内 (hi, lo) 对的 λ 与 pair hess；labels[hi]>labels[lo] 时有效。
func PairwiseLambdaAt(preds, labels []float64, hi, lo int) PairwiseLambda {
	if hi < 0 || lo < 0 || hi >= len(preds) || lo >= len(labels) || labels[hi] <= labels[lo] {
		return PairwiseLambda{}
	}
	rho := sigmoidRank(preds[hi] - preds[lo])
	lam := 1 - rho
	h := rho * (1 - rho)
	return PairwiseLambda{Rho: rho, Lambda: lam, HessPair: h}
}

func weightAt(weights []float64, i int) float64 {
	if weights == nil || i >= len(weights) {
		return 1
	}
	w := weights[i]
	if w <= 0 || math.IsNaN(w) || math.IsInf(w, 0) {
		return 0
	}
	return w
}

// GradHessRanking 对完整数据集（多 group）计算 LambdaRank 梯度。
func GradHessRanking(obj RankFunc, dm interface {
	NumRow() int
	Labels() []float64
	Weights() []float64
}, groups []int, preds, grad, hess []float64) error {
	if len(groups) == 0 {
		return fmt.Errorf("objective: ranking requires groups")
	}
	n := dm.NumRow()
	totalGroups, err := sumGroupsSafe(groups)
	if err != nil {
		return err
	}
	if totalGroups != n {
		return fmt.Errorf("objective: groups sum %d != rows %d", totalGroups, n)
	}
	labels := dm.Labels()
	weights := dm.Weights()
	if len(preds) < n || len(labels) < n || len(grad) < n || len(hess) < n {
		return fmt.Errorf("objective: slice length mismatch for n=%d (preds=%d labels=%d grad=%d hess=%d)",
			n, len(preds), len(labels), len(grad), len(hess))
	}
	if weights != nil && len(weights) < n {
		return fmt.Errorf("objective: weights length %d < rows %d", len(weights), n)
	}
	start := 0
	bufG := make([]float64, 0, 64)
	bufH := make([]float64, 0, 64)
	for gIdx, gsz := range groups {
		if gsz <= 0 {
			return fmt.Errorf("objective: invalid group size %d", gsz)
		}
		end := start + gsz
		if cap(bufG) < gsz {
			bufG = make([]float64, gsz)
			bufH = make([]float64, gsz)
		} else {
			bufG = bufG[:gsz]
			bufH = bufH[:gsz]
		}
		for i := 0; i < gsz; i++ {
			bufG[i] = 0
			bufH[i] = 0
		}
		gradHessGroupAt(obj, gIdx, preds[start:end], labels[start:end], sliceOrNil(weights, start, end), bufG, bufH)
		copy(grad[start:end], bufG)
		copy(hess[start:end], bufH)
		start = end
	}
	return nil
}

func sumGroupsSafe(g []int) (int, error) {
	s := 0
	for _, v := range g {
		if v <= 0 {
			return 0, fmt.Errorf("objective: invalid group size %d", v)
		}
		if s > math.MaxInt-v {
			return 0, fmt.Errorf("objective: groups sum overflow")
		}
		s += v
	}
	return s, nil
}

func sliceOrNil(w []float64, start, end int) []float64 {
	if w == nil {
		return nil
	}
	return w[start:end]
}

func gradHessGroupAt(obj RankFunc, groupIdx int, preds, labels, weights, grad, hess []float64) {
	switch o := obj.(type) {
	case RankPairwise:
		o.Opts.GroupIdx = groupIdx
		o.GradHessGroup(preds, labels, weights, grad, hess)
	case *RankPairwise:
		oCopy := *o
		oCopy.Opts.GroupIdx = groupIdx
		oCopy.GradHessGroup(preds, labels, weights, grad, hess)
	case RankNDCG:
		o.Opts.GroupIdx = groupIdx
		o.GradHessGroup(preds, labels, weights, grad, hess)
	case *RankNDCG:
		oCopy := *o
		oCopy.Opts.GroupIdx = groupIdx
		oCopy.GradHessGroup(preds, labels, weights, grad, hess)
	default:
		obj.GradHessGroup(preds, labels, weights, grad, hess)
	}
}

// SetRankBoostRound 更新排序目标当前 boosting 轮次（mean 采样 RNG）。
func SetRankBoostRound(obj Func, round int) Func {
	switch o := obj.(type) {
	case RankPairwise:
		o.Opts.BoostRound = round
		return o
	case *RankPairwise:
		oCopy := *o
		oCopy.Opts.BoostRound = round
		return &oCopy
	case RankNDCG:
		o.Opts.BoostRound = round
		return o
	case *RankNDCG:
		oCopy := *o
		oCopy.Opts.BoostRound = round
		return &oCopy
	default:
		return obj
	}
}
