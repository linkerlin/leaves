package quantize

import (
	"math"

	"github.com/linkerlin/leaves/v2/tree"
)

// forestMarginsQ 与 tree.ForestMargins 等价，但数值分裂使用量化阈值。
func forestMarginsQ(qf *QuantizedForest, fvals []float64, nEstimators int) []float64 {
	if qf == nil {
		return nil
	}
	g := qf.Forest.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	out := make([]float64, g)
	forestMarginsQInto(qf, fvals, nEstimators, out)
	return out
}

func forestMarginsQInto(qf *QuantizedForest, fvals []float64, nEstimators int, out []float64) {
	if qf == nil {
		return
	}
	f := &qf.Forest
	g := f.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	if len(out) < g {
		return
	}
	for k := 0; k < g; k++ {
		out[k] = classBaseScore(f, k)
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
				addTreeToMarginsQ(out[:g], qf, ti, fvals, 1.0)
				if f.AverageOutput && ti >= 0 && ti < len(f.Trees) {
					t := &f.Trees[ti]
					if t.OutputDim > 1 {
						for d := 0; d < t.OutputDim && d < g; d++ {
							counts[d]++
						}
					} else {
						k := tree.ForestTreeClassIndex(f, ti)
						if k >= 0 && k < g {
							counts[k]++
						}
					}
				}
			}
		}
		if f.AverageOutput {
			for k := range out[:g] {
				if counts[k] > 0 {
					base := classBaseScore(f, k)
					out[k] = base + (out[k]-base)/float64(counts[k])
				}
			}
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
			addTreeToMarginsQ(out[:g], qf, treeIdx, fvals, coef)
		}
	}
}

func addTreeToMarginsQ(out []float64, qf *QuantizedForest, treeIdx int, fvals []float64, coef float64) {
	f := &qf.Forest
	if treeIdx < 0 || treeIdx >= len(f.Trees) {
		return
	}
	t := &f.Trees[treeIdx]
	w := weightDrop(f, treeIdx) * coef
	if t.OutputDim > 1 {
		vec := treeVectorMarginQ(qf, treeIdx, t, fvals)
		for d := 0; d < len(vec) && d < len(out); d++ {
			out[d] += vec[d] * w
		}
		return
	}
	k := tree.ForestTreeClassIndex(f, treeIdx)
	if k >= 0 && k < len(out) {
		out[k] += predictTreeScalarQ(qf, treeIdx, t, fvals) * w
	}
}

func predictTreeScalarQ(qf *QuantizedForest, treeIdx int, t *tree.TreeIR, fvals []float64) float64 {
	if t.NumNodes == 0 {
		if len(t.LeafValue) > 0 {
			return t.LeafValue[0]
		}
		return 0
	}
	return tree.TreeLeafScalar(t, walkTreeQ(qf, treeIdx, t, fvals))
}

func treeVectorMarginQ(qf *QuantizedForest, treeIdx int, t *tree.TreeIR, fvals []float64) []float64 {
	if t == nil {
		return nil
	}
	dim := t.OutputDim
	if dim <= 0 {
		dim = 1
	}
	if t.NumNodes == 0 {
		out := make([]float64, dim)
		for d := 0; d < dim && d < len(t.LeafValue); d++ {
			out[d] = t.LeafValue[d]
		}
		return out
	}
	return treeLeafVectorQ(t, walkTreeQ(qf, treeIdx, t, fvals))
}

func walkTreeQ(qf *QuantizedForest, treeIdx int, t *tree.TreeIR, fvals []float64) int32 {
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
		goLeft := treeDecisionQ(qf, treeIdx, t, int(nodeIdx), fvals)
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

func treeDecisionQ(qf *QuantizedForest, treeIdx int, t *tree.TreeIR, nodeIdx int, fvals []float64) bool {
	if nodeIdx < 0 || nodeIdx >= t.NumNodes || nodeIdx >= len(t.SplitFeature) {
		return false
	}
	feat := t.SplitFeature[nodeIdx]
	if feat < 0 || int(feat) >= len(fvals) {
		return false
	}
	if isCategoricalNode(t, nodeIdx) {
		return tree.TreeDecision(t, nodeIdx, fvals)
	}
	return numericalDecisionQ(qf, treeIdx, t, nodeIdx, fvals[feat])
}

func numericalDecisionQ(qf *QuantizedForest, treeIdx int, t *tree.TreeIR, nodeIdx int, fval float64) bool {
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
	th := t.SplitThreshold[nodeIdx]
	if treeIdx < len(qf.Quantized) && nodeIdx < len(qf.Quantized[treeIdx]) && qf.Quantized[treeIdx][nodeIdx] {
		feat := int(t.SplitFeature[nodeIdx])
		if feat >= 0 && feat < len(qf.FeatureMin) && feat < len(qf.FeatureSpan) {
			th = decodeThreshold(qf.QThreshold[treeIdx][nodeIdx], qf.FeatureMin[feat], qf.FeatureSpan[feat], qf.levels)
		}
	}
	if t.SplitStrictLess {
		return fval < th
	}
	return fval <= th
}

func treeLeafVectorQ(t *tree.TreeIR, leafNode int32) []float64 {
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

func classBaseScore(f *tree.ForestIR, classIdx int) float64 {
	if len(f.BaseScores) > classIdx {
		return f.BaseScores[classIdx]
	}
	return f.BaseScore
}

func adjustNEstimators(f *tree.ForestIR, nEstimators int) int {
	maxEstimators := f.NEstimators()
	if nEstimators > 0 && nEstimators < maxEstimators {
		return nEstimators
	}
	return maxEstimators
}

func weightDrop(f *tree.ForestIR, treeIdx int) float64 {
	if treeIdx < len(f.WeightDrop) {
		return f.WeightDrop[treeIdx]
	}
	return 1.0
}

func isZeroFval(fval float64) bool {
	const zeroThreshold = 1e-35
	return fval > -zeroThreshold && fval <= zeroThreshold
}
