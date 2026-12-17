package tree

import (
	"fmt"
	"math"
)

const (
	maxValidatedTrees     = 1_000_000
	maxValidatedTreeNodes = 2_000_000
)

// ValidateForestIR 校验反序列化或构造出的 ForestIR 结构合法性（防环、防数组越界、防超大分配）。
func ValidateForestIR(f *ForestIR) error {
	if f == nil {
		return fmt.Errorf("tree: nil forest")
	}
	if f.NumFeatures < 0 {
		return fmt.Errorf("tree: invalid NumFeatures=%d", f.NumFeatures)
	}
	if f.NumOutputGroups < 0 {
		return fmt.Errorf("tree: invalid NumOutputGroups=%d", f.NumOutputGroups)
	}
	if len(f.Trees) > maxValidatedTrees {
		return fmt.Errorf("tree: too many trees %d (max %d)", len(f.Trees), maxValidatedTrees)
	}
	if len(f.IterationIndptr) > 0 {
		prev := 0
		for i, ptr := range f.IterationIndptr {
			if ptr < prev || ptr < 0 || ptr > len(f.Trees) {
				return fmt.Errorf("tree: invalid IterationIndptr[%d]=%d (trees=%d)", i, ptr, len(f.Trees))
			}
			prev = ptr
		}
	}
	for ti := range f.Trees {
		if err := validateTreeIR(&f.Trees[ti], ti, f.NumFeatures); err != nil {
			return err
		}
	}
	return nil
}

func validateTreeIR(t *TreeIR, treeIdx, numFeatures int) error {
	if t.NumNodes < 0 || t.NumNodes > maxValidatedTreeNodes {
		return fmt.Errorf("tree[%d]: invalid NumNodes=%d", treeIdx, t.NumNodes)
	}
	if t.NumLeaves < 0 || t.NumLeaves > maxValidatedTreeNodes+1 {
		return fmt.Errorf("tree[%d]: invalid NumLeaves=%d", treeIdx, t.NumLeaves)
	}
	if t.OutputDim < 0 {
		return fmt.Errorf("tree[%d]: invalid OutputDim=%d", treeIdx, t.OutputDim)
	}
	dim := t.OutputDim
	if dim == 0 {
		dim = 1
	}
	if t.NumNodes == 0 {
		if len(t.LeafValue) > 0 && dim > 1 && len(t.LeafValue) < dim {
			return fmt.Errorf("tree[%d]: leaf vector length %d < OutputDim %d", treeIdx, len(t.LeafValue), dim)
		}
		return nil
	}
	if len(t.LeftChild) < t.NumNodes || len(t.RightChild) < t.NumNodes ||
		len(t.SplitFeature) < t.NumNodes || len(t.SplitThreshold) < t.NumNodes {
		return fmt.Errorf("tree[%d]: node arrays shorter than NumNodes=%d", treeIdx, t.NumNodes)
	}

	// 三色 DFS 判环（0=未访问, 1=访问中, 2=已完成），同时校验可达节点特征/叶子/分类 bitset 边界。
	color := make([]uint8, t.NumNodes)
	type frame struct {
		id    int32
		state uint8
	}
	stack := make([]frame, 0, 64)
	stack = append(stack, frame{id: 0, state: 0})
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		ni := int(top.id)
		if top.state == 0 {
			if ni < 0 || ni >= t.NumNodes {
				return fmt.Errorf("tree[%d]: node index %d out of bounds [0,%d)", treeIdx, ni, t.NumNodes)
			}
			if color[ni] == 1 {
				return fmt.Errorf("tree[%d]: cycle detected at node %d", treeIdx, ni)
			}
			if color[ni] == 2 {
				stack = stack[:len(stack)-1]
				continue
			}
			color[ni] = 1
			top.state = 1

			feat := t.SplitFeature[ni]
			if feat < 0 || (numFeatures > 0 && int(feat) >= numFeatures) {
				return fmt.Errorf("tree[%d]: node %d feature %d out of bounds (numFeatures=%d)", treeIdx, ni, feat, numFeatures)
			}
			if ni < len(t.IsCategorical) && t.IsCategorical[ni] {
				isOneHot := ni < len(t.CatOneHot) && t.CatOneHot[ni]
				isSmall := ni < len(t.CatSmall) && t.CatSmall[ni]
				if !isOneHot && !isSmall {
					thr := t.SplitThreshold[ni]
					if math.IsNaN(thr) || math.IsInf(thr, 0) || thr < 0 || thr > float64(len(t.CatBoundaries)) {
						return fmt.Errorf("tree[%d]: node %d invalid categorical boundary index %v", treeIdx, ni, thr)
					}
					catIdx := int(thr)
					if catIdx+1 >= len(t.CatBoundaries) {
						return fmt.Errorf("tree[%d]: node %d catIdx %d out of CatBoundaries(%d)", treeIdx, ni, catIdx, len(t.CatBoundaries))
					}
					s, e := t.CatBoundaries[catIdx], t.CatBoundaries[catIdx+1]
					if e < s || int(e) > len(t.CatThresholds) {
						return fmt.Errorf("tree[%d]: node %d cat bounds [%d,%d) exceed CatThresholds(%d)", treeIdx, ni, s, e, len(t.CatThresholds))
					}
				}
			}

			children := [2]int32{t.LeftChild[ni], t.RightChild[ni]}
			for _, ch := range children {
				if ch < 0 {
					leafIdx := int(^ch)
					if leafIdx < 0 || leafIdx*dim+dim-1 >= len(t.LeafValue) {
						return fmt.Errorf("tree[%d]: node %d leaf index %d out of bounds (len=%d, dim=%d)", treeIdx, ni, leafIdx, len(t.LeafValue), dim)
					}
					continue
				}
				if int(ch) >= t.NumNodes {
					return fmt.Errorf("tree[%d]: node %d child %d out of bounds [0,%d)", treeIdx, ni, ch, t.NumNodes)
				}
				if color[ch] == 1 {
					return fmt.Errorf("tree[%d]: cycle detected from %d to %d", treeIdx, ni, ch)
				}
				if color[ch] == 0 {
					stack = append(stack, frame{id: ch, state: 0})
				}
			}
		} else {
			color[ni] = 2
			stack = stack[:len(stack)-1]
		}
	}
	return nil
}
