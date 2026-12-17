package tree

// ForestMarginsInto 将各 output group 的 raw margin（含 BaseScore）直接写入 dst[0:g]，避免堆分配。
func ForestMarginsInto(f *ForestIR, fvals []float64, nEstimators int, dst []float64) {
	if f == nil {
		return
	}
	g := f.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	if len(dst) < g {
		return
	}
	for k := 0; k < g; k++ {
		dst[k] = classBaseScore(f, k)
	}

	nEst := adjustNEstimators(f, nEstimators)
	if nEst <= 0 {
		return
	}

	if len(f.IterationIndptr) > 1 {
		var stackCounts [16]int
		var counts []int
		if f.AverageOutput {
			if g <= len(stackCounts) {
				counts = stackCounts[:g]
			} else {
				counts = make([]int, g)
			}
		}
		for iter := 0; iter < nEst; iter++ {
			if iter+1 >= len(f.IterationIndptr) {
				break
			}
			for ti := f.IterationIndptr[iter]; ti < f.IterationIndptr[iter+1]; ti++ {
				addTreeToMargins(dst[:g], f, ti, fvals, 1.0)
				if f.AverageOutput && ti >= 0 && ti < len(f.Trees) {
					t := &f.Trees[ti]
					if t.OutputDim > 1 {
						for d := 0; d < t.OutputDim && d < g; d++ {
							counts[d]++
						}
					} else {
						k := forestTreeClassIndex(f, ti)
						if k >= 0 && k < g {
							counts[k]++
						}
					}
				}
			}
		}
		if f.AverageOutput {
			scaleExceptBasePerGroup(f, dst[:g], counts)
		}
		return
	}

	coef := 1.0
	if f.AverageOutput {
		coef = 1.0 / float64(nEst)
	}
	for i := 0; i < nEst; i++ {
		for k := 0; k < g; k++ {
			treeIdx := i*g + k
			if treeIdx >= len(f.Trees) {
				continue
			}
			addTreeToMargins(dst[:g], f, treeIdx, fvals, coef)
		}
	}
}

// ForestMargins 计算各 output group 的 raw margin（含 BaseScore）。
func ForestMargins(f *ForestIR, fvals []float64, nEstimators int) []float64 {
	if f == nil {
		return nil
	}
	g := f.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	out := make([]float64, g)
	ForestMarginsInto(f, fvals, nEstimators, out)
	return out
}

// ForestMargin 单输出便捷封装。
func ForestMargin(f *ForestIR, fvals []float64, nEstimators int) float64 {
	m := ForestMargins(f, fvals, nEstimators)
	if len(m) == 0 {
		return 0
	}
	return m[0]
}

func classBaseScore(f *ForestIR, classIdx int) float64 {
	if len(f.BaseScores) > classIdx {
		return f.BaseScores[classIdx]
	}
	return f.BaseScore
}

func adjustNEstimators(f *ForestIR, nEstimators int) int {
	nEst := nEstimators
	if nEst <= 0 || nEst > f.NEstimators() {
		nEst = f.NEstimators()
	}
	return nEst
}

func weightDrop(f *ForestIR, treeIdx int) float64 {
	if treeIdx < len(f.WeightDrop) {
		return f.WeightDrop[treeIdx]
	}
	return 1.0
}

// ForestTreeClassIndex 返回树所属 output group。
func ForestTreeClassIndex(f *ForestIR, treeIdx int) int {
	return forestTreeClassIndex(f, treeIdx)
}

func forestTreeClassIndex(f *ForestIR, treeIdx int) int {
	if f == nil || f.NumOutputGroups <= 0 {
		return 0
	}
	if len(f.TreeInfo) > treeIdx {
		return f.TreeInfo[treeIdx]
	}
	return treeIdx % f.NumOutputGroups
}

func addTreeToMargins(out []float64, f *ForestIR, treeIdx int, fvals []float64, coef float64) {
	if treeIdx < 0 || treeIdx >= len(f.Trees) {
		return
	}
	t := &f.Trees[treeIdx]
	w := weightDrop(f, treeIdx) * coef
	if t.OutputDim > 1 {
		var stackBuf [16]float64
		var vec []float64
		if t.OutputDim <= len(stackBuf) {
			vec = stackBuf[:t.OutputDim]
		} else {
			vec = make([]float64, t.OutputDim)
		}
		treeVectorMarginInto(t, fvals, vec)
		for d := 0; d < len(vec) && d < len(out); d++ {
			out[d] += vec[d] * w
		}
		return
	}
	k := forestTreeClassIndex(f, treeIdx)
	if k >= 0 && k < len(out) {
		out[k] += predictTreeScalar(t, fvals) * w
	}
}

func scaleExceptBasePerGroup(f *ForestIR, out []float64, counts []int) {
	for k := range out {
		if k < len(counts) && counts[k] > 0 {
			base := classBaseScore(f, k)
			out[k] = base + (out[k]-base)/float64(counts[k])
		}
	}
}

// ForestTreeAverageDenom 返回在 AverageOutput 开启时 treeIdx 所在 output group 的平均除数。
func ForestTreeAverageDenom(f *ForestIR, treeIdx int) float64 {
	if f == nil || !f.AverageOutput {
		return 1.0
	}
	if len(f.IterationIndptr) <= 1 {
		nEst := f.NEstimators()
		if nEst <= 0 {
			return 1.0
		}
		return float64(nEst)
	}
	targetClass := 0
	isVec := treeIdx >= 0 && treeIdx < len(f.Trees) && f.Trees[treeIdx].OutputDim > 1
	if !isVec {
		targetClass = forestTreeClassIndex(f, treeIdx)
	}
	count := 0
	nEst := f.NEstimators()
	for iter := 0; iter < nEst && iter+1 < len(f.IterationIndptr); iter++ {
		for ti := f.IterationIndptr[iter]; ti < f.IterationIndptr[iter+1]; ti++ {
			if ti < 0 || ti >= len(f.Trees) {
				continue
			}
			t := &f.Trees[ti]
			if t.OutputDim > 1 {
				if isVec || (targetClass >= 0 && targetClass < t.OutputDim) {
					count++
				}
			} else if !isVec && forestTreeClassIndex(f, ti) == targetClass {
				count++
			}
		}
	}
	if count <= 0 {
		return 1.0
	}
	return float64(count)
}

func treeVectorMarginInto(t *TreeIR, fvals []float64, dst []float64) {
	if t == nil {
		return
	}
	dim := t.OutputDim
	if dim <= 0 {
		dim = 1
	}
	if len(dst) < dim {
		return
	}
	if t.NumNodes == 0 {
		for d := 0; d < dim && d < len(t.LeafValue); d++ {
			dst[d] = t.LeafValue[d]
		}
		return
	}
	leafNode := walkTree(t, fvals)
	if leafNode >= 0 {
		return
	}
	leafIdx := int(^leafNode)
	base := leafIdx * dim
	for d := 0; d < dim; d++ {
		if base+d >= 0 && base+d < len(t.LeafValue) {
			dst[d] = t.LeafValue[base+d]
		}
	}
}

// treeVectorMargin 返回向量叶各维 margin 贡献。
func treeVectorMargin(t *TreeIR, fvals []float64) []float64 {
	if t == nil {
		return nil
	}
	dim := t.OutputDim
	if dim <= 0 {
		dim = 1
	}
	out := make([]float64, dim)
	treeVectorMarginInto(t, fvals, out)
	return out
}

func predictTreeScalar(t *TreeIR, fvals []float64) float64 {
	if t.NumNodes == 0 {
		if len(t.LeafValue) > 0 {
			return t.LeafValue[0]
		}
		return 0
	}
	return treeLeafScalar(t, walkTree(t, fvals))
}

func walkTree(t *TreeIR, fvals []float64) int32 {
	if t == nil || t.NumNodes <= 0 {
		return ^int32(0)
	}
	nodeIdx := int32(0)
	for step := 0; step < t.NumNodes; step++ {
		if nodeIdx < 0 || int(nodeIdx) >= len(t.LeftChild) || int(nodeIdx) >= len(t.RightChild) {
			return 0
		}
		leftChild := t.LeftChild[nodeIdx]
		rightChild := t.RightChild[nodeIdx]
		goLeft := treeDecision(t, int(nodeIdx), fvals)
		var next int32
		if goLeft {
			next = leftChild
		} else {
			next = rightChild
		}
		if next < 0 {
			return next
		}
		nodeIdx = next
	}
	return 0
}

// TreeLeafScalar 安全提取叶节点第 0 维标量值（含 OutputDim > 1 边界校验）。
func TreeLeafScalar(t *TreeIR, leafNode int32) float64 {
	return treeLeafScalar(t, leafNode)
}

func treeLeafScalar(t *TreeIR, leafNode int32) float64 {
	if leafNode >= 0 || t == nil {
		return 0
	}
	leafIdx := int(^leafNode)
	if leafIdx < 0 {
		return 0
	}
	if t.OutputDim > 1 {
		idx := leafIdx * t.OutputDim
		if idx < 0 || idx >= len(t.LeafValue) {
			return 0
		}
		return t.LeafValue[idx]
	}
	if leafIdx >= len(t.LeafValue) {
		return 0
	}
	return t.LeafValue[leafIdx]
}

// treeLeafVector 取向量叶；layout = [leafIdx * OutputDim + dim]。
func treeLeafVector(t *TreeIR, leafNode int32) []float64 {
	dim := t.OutputDim
	if dim <= 0 {
		dim = 1
	}
	out := make([]float64, dim)
	if leafNode >= 0 {
		return out
	}
	leafIdx := int(^leafNode)
	base := leafIdx * dim
	for d := 0; d < dim; d++ {
		if base+d < len(t.LeafValue) {
			out[d] = t.LeafValue[base+d]
		}
	}
	return out
}
