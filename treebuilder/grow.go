package treebuilder

import (
	"container/heap"
	"math"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/tree"
)

type splitCandidate struct {
	feat        int
	thr         float64
	gain        float64
	defaultLeft bool
	catSmall    bool
	left        []int
	right       []int
	leftBounds  monoInterval
	rightBounds monoInterval
	ok          bool
}

type splitFinder func(idx []int, sumG, sumH []float64, depth int, bounds monoInterval) splitCandidate

func makeLeafNode(sumG, sumH []float64, bounds monoInterval, cfg Config, k int) *node {
	totalH := 0.0
	for c := 0; c < k; c++ {
		if math.IsNaN(sumH[c]) || math.IsInf(sumH[c], 0) {
			totalH = 0
			break
		}
		totalH += sumH[c]
	}
	lv := leafWeightFromSums(sumG, sumH, cfg.Lambda, cfg.LearningRate)
	for c := range lv {
		if math.IsNaN(lv[c]) || math.IsInf(lv[c], 0) {
			lv[c] = 0
		}
	}
	if k == 1 && len(lv) > 0 {
		lv[0] = clampMono(lv[0], bounds)
	}
	return &node{
		leaf:    true,
		leafVal: lv,
		sumHess: totalH,
	}
}

func growTree(
	dm data.Matrix,
	indices []int,
	grad, hess []float64,
	cfg Config,
	findSplit splitFinder,
) *tree.TreeIR {
	k := cfg.OutputDim
	if k < 1 {
		k = 1
	}
	if len(indices) == 0 {
		w := make([]float64, k)
		t := tree.BuildTreeIR(nil, w, nil, nil, 0)
		t.OutputDim = k
		return t
	}
	var root *node
	if cfg.MaxLeaves > 0 {
		root = growBestFirst(indices, grad, hess, cfg, k, findSplit)
	} else {
		root = growDepthWise(indices, grad, hess, 0, unboundedInterval(), cfg, k, findSplit)
	}
	nodes, leaves, gains, hessians, leafHessians := flatten(root)
	t := tree.BuildTreeIR(nodes, leaves, nil, nil, 0)
	t.OutputDim = k
	if len(nodes) > 0 {
		t.SplitGain = gains
		t.SumHess = hessians
	}
	if len(leafHessians) > 0 {
		t.LeafSumHess = leafHessians
	}
	return t
}

func growDepthWise(
	idx []int,
	grad, hess []float64,
	depth int,
	bounds monoInterval,
	cfg Config,
	k int,
	findSplit splitFinder,
) *node {
	sumG, sumH := sumGradHess(idx, grad, hess, k)
	totalH := 0.0
	for c := 0; c < k; c++ {
		totalH += sumH[c]
	}
	if totalH < cfg.MinHessian || depth >= cfg.MaxDepth || len(idx) <= 1 {
		return makeLeafNode(sumG, sumH, bounds, cfg, k)
	}
	cand := findSplit(idx, sumG, sumH, depth, bounds)
	if !cand.ok || !isFiniteGain(cand.gain) || cand.gain <= cfg.Gamma || len(cand.left) == 0 || len(cand.right) == 0 {
		return makeLeafNode(sumG, sumH, bounds, cfg, k)
	}
	return &node{
		feat:        cand.feat,
		threshold:   cand.thr,
		defaultLeft: cand.defaultLeft,
		splitGain:   cand.gain,
		sumHess:     totalH,
		catSmall:    cand.catSmall,
		left:        growDepthWise(cand.left, grad, hess, depth+1, cand.leftBounds, cfg, k, findSplit),
		right:       growDepthWise(cand.right, grad, hess, depth+1, cand.rightBounds, cfg, k, findSplit),
	}
}

type pqEntry struct {
	target *node
	sumG   []float64
	sumH   []float64
	depth  int
	bounds monoInterval
	cand   splitCandidate
	seq    uint64
}

type bestFirstHeap []*pqEntry

func (h bestFirstHeap) Len() int { return len(h) }
func (h bestFirstHeap) Less(i, j int) bool {
	if h[i].cand.gain != h[j].cand.gain {
		return h[i].cand.gain > h[j].cand.gain
	}
	return h[i].seq < h[j].seq
}
func (h bestFirstHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *bestFirstHeap) Push(x any)   { *h = append(*h, x.(*pqEntry)) }
func (h *bestFirstHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	old[n-1] = nil
	*h = old[:n-1]
	return item
}

// growBestFirst lossguide 生长策略：按节点分裂增益大顶堆扩展至多 MaxLeaves 片叶子。
func growBestFirst(
	indices []int,
	grad, hess []float64,
	cfg Config,
	k int,
	findSplit splitFinder,
) *node {
	sumG, sumH := sumGradHess(indices, grad, hess, k)
	root := makeLeafNode(sumG, sumH, unboundedInterval(), cfg, k)
	if cfg.MaxLeaves <= 1 || cfg.MaxDepth <= 0 {
		return root
	}

	var seq uint64
	tryEnqueue := func(pq *bestFirstHeap, target *node, idx []int, sG, sH []float64, depth int, bounds monoInterval) {
		totalH := 0.0
		for c := 0; c < k; c++ {
			totalH += sH[c]
		}
		if totalH < cfg.MinHessian || depth >= cfg.MaxDepth || len(idx) <= 1 {
			return
		}
		cand := findSplit(idx, sG, sH, depth, bounds)
		if !cand.ok || !isFiniteGain(cand.gain) || cand.gain <= cfg.Gamma || len(cand.left) == 0 || len(cand.right) == 0 {
			return
		}
		seq++
		heap.Push(pq, &pqEntry{
			target: target,
			sumG:   sG,
			sumH:   sH,
			depth:  depth,
			bounds: bounds,
			cand:   cand,
			seq:    seq,
		})
	}

	pq := &bestFirstHeap{}
	heap.Init(pq)
	tryEnqueue(pq, root, indices, sumG, sumH, 0, unboundedInterval())

	numLeaves := 1
	for pq.Len() > 0 && numLeaves < cfg.MaxLeaves {
		entry := heap.Pop(pq).(*pqEntry)
		cand := entry.cand
		if !cand.ok || !isFiniteGain(cand.gain) || cand.gain <= cfg.Gamma {
			break
		}
		gl, hl := sumGradHess(cand.left, grad, hess, k)
		gr, hr := sumGradHess(cand.right, grad, hess, k)
		leftNode := makeLeafNode(gl, hl, cand.leftBounds, cfg, k)
		rightNode := makeLeafNode(gr, hr, cand.rightBounds, cfg, k)

		nd := entry.target
		nd.leaf = false
		nd.leafVal = nil
		nd.feat = cand.feat
		nd.threshold = cand.thr
		nd.defaultLeft = cand.defaultLeft
		nd.splitGain = cand.gain
		nd.catSmall = cand.catSmall
		nd.left = leftNode
		nd.right = rightNode
		numLeaves++

		if numLeaves < cfg.MaxLeaves {
			tryEnqueue(pq, leftNode, cand.left, gl, hl, entry.depth+1, cand.leftBounds)
			tryEnqueue(pq, rightNode, cand.right, gr, hr, entry.depth+1, cand.rightBounds)
		}
	}
	return root
}

func isFiniteGain(g float64) bool {
	return !math.IsNaN(g) && !math.IsInf(g, 0)
}
