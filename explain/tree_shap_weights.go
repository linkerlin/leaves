package explain

import "github.com/linkerlin/leaves/v2/tree"

// nodeSplitWeights 存储节点级覆盖权重以及每个内部分裂节点的守恒左右子权重。
type nodeSplitWeights struct {
	nodeW  []float64
	leftW  []float64
	rightW []float64
}

func leafCover(t *tree.TreeIR, leafNode int32) float64 {
	if leafNode >= 0 {
		return 0
	}
	leafIdx := int(^leafNode)
	if leafIdx >= 0 && leafIdx < len(t.LeafSumHess) && t.LeafSumHess[leafIdx] > 0 {
		return t.LeafSumHess[leafIdx]
	}
	return 0
}

func computeNodeSplitWeights(t *tree.TreeIR) nodeSplitWeights {
	if t == nil || t.NumNodes <= 0 || len(t.LeftChild) < t.NumNodes || len(t.RightChild) < t.NumNodes {
		return nodeSplitWeights{}
	}
	n := t.NumNodes
	sw := nodeSplitWeights{
		nodeW:  make([]float64, n),
		leftW:  make([]float64, n),
		rightW: make([]float64, n),
	}
	visited := make([]bool, n)

	var fill func(node int32) float64
	fill = func(node int32) float64 {
		if node < 0 {
			return 1.0
		}
		ni := int(node)
		if ni < 0 || ni >= n {
			return 1.0
		}
		if visited[ni] {
			return sw.nodeW[ni]
		}
		visited[ni] = true

		leftChild := t.LeftChild[ni]
		rightChild := t.RightChild[ni]

		var lw, rw float64
		if leftChild >= 0 {
			lw = fill(leftChild)
		} else {
			lw = leafCover(t, leftChild)
		}
		if rightChild >= 0 {
			rw = fill(rightChild)
		} else {
			rw = leafCover(t, rightChild)
		}

		parentHess := 0.0
		if ni < len(t.SumHess) && t.SumHess[ni] > 0 {
			parentHess = t.SumHess[ni]
		}

		if leftChild < 0 && lw <= 0 {
			if rightChild >= 0 && parentHess > rw {
				lw = parentHess - rw
			} else if rightChild < 0 && rw <= 0 && parentHess > 0 {
				lw = 0.5 * parentHess
			} else if parentHess > rw && rw > 0 {
				lw = parentHess - rw
			} else {
				lw = 1.0
			}
		}
		if rightChild < 0 && rw <= 0 {
			if parentHess > lw {
				rw = parentHess - lw
			} else {
				rw = 1.0
			}
		}

		if lw <= 0 {
			lw = 1e-9
		}
		if rw <= 0 {
			rw = 1e-9
		}
		sw.leftW[ni] = lw
		sw.rightW[ni] = rw
		if parentHess > 0 {
			sw.nodeW[ni] = parentHess
		} else {
			sw.nodeW[ni] = lw + rw
		}
		return sw.nodeW[ni]
	}

	for i := 0; i < n; i++ {
		if !visited[i] {
			fill(int32(i))
		}
	}
	return sw
}

// computeTreeExpectedValues 计算标量或向量叶树在 tree_path_dependent 权重下的条件期望。
// 返回 nodeExp [NumNodes*dim] 与 rootExp [dim]。
func computeTreeExpectedValues(t *tree.TreeIR, sw nodeSplitWeights, dim int) ([]float64, []float64) {
	if dim <= 0 {
		dim = 1
	}
	rootExp := make([]float64, dim)
	if t == nil {
		return nil, rootExp
	}
	if t.NumNodes <= 0 {
		for d := 0; d < dim && d < len(t.LeafValue); d++ {
			rootExp[d] = t.LeafValue[d]
		}
		return nil, rootExp
	}
	if len(t.LeftChild) < t.NumNodes || len(t.RightChild) < t.NumNodes || len(sw.leftW) < t.NumNodes || len(sw.rightW) < t.NumNodes {
		return nil, rootExp
	}

	n := t.NumNodes
	nodeExp := make([]float64, n*dim)
	done := make([]bool, n)

	var eval func(node int32, depth int) []float64
	eval = func(node int32, depth int) []float64 {
		out := make([]float64, dim)
		if node < 0 {
			leafIdx := int(^node)
			base := leafIdx * dim
			for d := 0; d < dim; d++ {
				if base+d >= 0 && base+d < len(t.LeafValue) {
					out[d] = t.LeafValue[base+d]
				}
			}
			return out
		}
		ni := int(node)
		if ni < 0 || ni >= n || depth > n {
			return out
		}
		if done[ni] {
			copy(out, nodeExp[ni*dim:(ni+1)*dim])
			return out
		}
		done[ni] = true

		lv := eval(t.LeftChild[ni], depth+1)
		rv := eval(t.RightChild[ni], depth+1)
		lw := sw.leftW[ni]
		rw := sw.rightW[ni]
		denom := lw + rw
		if denom <= 0 {
			lw, rw, denom = 0.5, 0.5, 1.0
		}
		base := ni * dim
		for d := 0; d < dim; d++ {
			v := (lw*lv[d] + rw*rv[d]) / denom
			nodeExp[base+d] = v
			out[d] = v
		}
		return out
	}

	copy(rootExp, eval(0, 0))
	return nodeExp, rootExp
}
