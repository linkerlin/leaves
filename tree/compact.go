package tree

import "math"

// compactNode packs all per-split fields into a contiguous 24-byte struct for cache locality
// on the NativeEngine hot path while keeping TreeIR untouched for compatibility and inspection.
type compactNode struct {
	threshold float64
	left      int32
	right     int32
	feature   int32
	flags     uint32
}

const (
	cnFlagDefaultLeft uint32 = 1 << 0
	cnFlagMissingZero uint32 = 1 << 1
	cnFlagMissingNan  uint32 = 1 << 2
	cnFlagCategorical uint32 = 1 << 3
	cnFlagCatOneHot   uint32 = 1 << 4
	cnFlagCatSmall    uint32 = 1 << 5
	cnFlagStrictLess  uint32 = 1 << 6
	cnFlagXGBCatRight uint32 = 1 << 7
)

type compactTree struct {
	nodes         []compactNode
	leafValues    []float64
	catBoundaries []uint32
	catThresholds []uint32
	outputDim     int
	classIdx      int
	weight        float64
	numNodes      int
}

type compactForest struct {
	trees           []compactTree
	numFeatures     int
	numOutputGroups int
	baseScores      []float64
	iterationIndptr []int
	averageOutput   bool
	maxEst          int
}

func compileCompactForest(f *ForestIR) *compactForest {
	if f == nil {
		return nil
	}
	g := f.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	baseScores := make([]float64, g)
	for k := 0; k < g; k++ {
		baseScores[k] = classBaseScore(f, k)
	}
	trees := make([]compactTree, len(f.Trees))
	for ti := range f.Trees {
		t := &f.Trees[ti]
		ct := compactTree{
			leafValues:    t.LeafValue,
			catBoundaries: t.CatBoundaries,
			catThresholds: t.CatThresholds,
			outputDim:     t.OutputDim,
			classIdx:      forestTreeClassIndex(f, ti),
			weight:        weightDrop(f, ti),
			numNodes:      t.NumNodes,
		}
		if ct.outputDim <= 0 {
			ct.outputDim = 1
		}
		if t.NumNodes > 0 {
			nodes := make([]compactNode, t.NumNodes)
			for ni := 0; ni < t.NumNodes; ni++ {
				var fl uint32
				if ni < len(t.DefaultLeft) && t.DefaultLeft[ni] {
					fl |= cnFlagDefaultLeft
				}
				if ni < len(t.MissingZero) && t.MissingZero[ni] {
					fl |= cnFlagMissingZero
				}
				if ni < len(t.MissingNan) && t.MissingNan[ni] {
					fl |= cnFlagMissingNan
				}
				if ni < len(t.IsCategorical) && t.IsCategorical[ni] {
					fl |= cnFlagCategorical
				}
				if ni < len(t.CatOneHot) && t.CatOneHot[ni] {
					fl |= cnFlagCatOneHot
				}
				if ni < len(t.CatSmall) && t.CatSmall[ni] {
					fl |= cnFlagCatSmall
				}
				if t.SplitStrictLess {
					fl |= cnFlagStrictLess
				}
				if t.XGBCatRight {
					fl |= cnFlagXGBCatRight
				}
				var feat int32
				if ni < len(t.SplitFeature) {
					feat = t.SplitFeature[ni]
				}
				var thr float64
				if ni < len(t.SplitThreshold) {
					thr = t.SplitThreshold[ni]
				}
				var lc, rc int32 = -1, -1
				if ni < len(t.LeftChild) {
					lc = t.LeftChild[ni]
				}
				if ni < len(t.RightChild) {
					rc = t.RightChild[ni]
				}
				nodes[ni] = compactNode{
					threshold: thr,
					left:      lc,
					right:     rc,
					feature:   feat,
					flags:     fl,
				}
			}
			ct.nodes = nodes
		}
		trees[ti] = ct
	}
	return &compactForest{
		trees:           trees,
		numFeatures:     f.NumFeatures,
		numOutputGroups: g,
		baseScores:      baseScores,
		iterationIndptr: f.IterationIndptr,
		averageOutput:   f.AverageOutput,
		maxEst:          f.NEstimators(),
	}
}

func (cf *compactForest) predictMarginsInto(fvals []float64, nEst int, dst []float64) {
	g := cf.numOutputGroups
	for k := 0; k < g; k++ {
		dst[k] = cf.baseScores[k]
	}
	if nEst <= 0 {
		return
	}
	if len(cf.iterationIndptr) > 1 {
		var stackCounts [16]int
		var counts []int
		if cf.averageOutput {
			if g <= len(stackCounts) {
				counts = stackCounts[:g]
			} else {
				counts = make([]int, g)
			}
		}
		for iter := 0; iter < nEst; iter++ {
			if iter+1 >= len(cf.iterationIndptr) {
				break
			}
			for ti := cf.iterationIndptr[iter]; ti < cf.iterationIndptr[iter+1]; ti++ {
				if ti >= 0 && ti < len(cf.trees) {
					cf.addTree(ti, fvals, 1.0, dst, g)
					if cf.averageOutput {
						ct := &cf.trees[ti]
						if ct.outputDim > 1 {
							for d := 0; d < ct.outputDim && d < g; d++ {
								counts[d]++
							}
						} else if ct.classIdx >= 0 && ct.classIdx < g {
							counts[ct.classIdx]++
						}
					}
				}
			}
		}
		if cf.averageOutput {
			for k := 0; k < g; k++ {
				if counts[k] > 0 {
					base := cf.baseScores[k]
					dst[k] = base + (dst[k]-base)/float64(counts[k])
				}
			}
		}
		return
	}

	coef := 1.0
	if cf.averageOutput {
		coef = 1.0 / float64(nEst)
	}
	for i := 0; i < nEst; i++ {
		for k := 0; k < g; k++ {
			ti := i*g + k
			if ti >= len(cf.trees) {
				continue
			}
			cf.addTree(ti, fvals, coef, dst, g)
		}
	}
}

func (cf *compactForest) addTree(ti int, fvals []float64, coef float64, dst []float64, g int) {
	ct := &cf.trees[ti]
	w := ct.weight * coef
	if ct.outputDim > 1 {
		leafRef := ct.walk(fvals)
		if leafRef >= 0 && ct.numNodes > 0 {
			return
		}
		leafIdx := 0
		if ct.numNodes > 0 {
			leafIdx = int(^leafRef)
		}
		base := leafIdx * ct.outputDim
		for d := 0; d < ct.outputDim && d < g; d++ {
			if base+d >= 0 && base+d < len(ct.leafValues) {
				dst[d] += ct.leafValues[base+d] * w
			}
		}
		return
	}
	if ct.classIdx < 0 || ct.classIdx >= g {
		return
	}
	if ct.numNodes == 0 {
		if len(ct.leafValues) > 0 {
			dst[ct.classIdx] += ct.leafValues[0] * w
		}
		return
	}
	leafRef := ct.walk(fvals)
	if leafRef >= 0 {
		return
	}
	leafIdx := int(^leafRef)
	if leafIdx >= 0 && leafIdx < len(ct.leafValues) {
		dst[ct.classIdx] += ct.leafValues[leafIdx] * w
	}
}

func (ct *compactTree) walk(fvals []float64) int32 {
	if ct.numNodes == 0 || len(ct.nodes) == 0 {
		return ^int32(0)
	}
	nodeIdx := int32(0)
	// Bound steps by numNodes to guarantee termination even on malformed graphs with cycles.
	for step := 0; step < ct.numNodes; step++ {
		if nodeIdx < 0 || int(nodeIdx) >= len(ct.nodes) {
			return 0
		}
		n := &ct.nodes[nodeIdx]
		var goLeft bool
		if n.feature >= 0 && int(n.feature) < len(fvals) {
			fval := fvals[n.feature]
			if n.flags&cnFlagCategorical != 0 {
				goLeft = ct.categoricalGoLeft(n, fval)
			} else {
				goLeft = numericalGoLeft(n, fval)
			}
		}
		var child int32
		if goLeft {
			child = n.left
		} else {
			child = n.right
		}
		if child < 0 {
			return child
		}
		nodeIdx = child
	}
	return 0
}

func numericalGoLeft(n *compactNode, fval float64) bool {
	if math.IsNaN(fval) && (n.flags&cnFlagMissingNan == 0) {
		fval = 0.0
	}
	missingZero := n.flags&cnFlagMissingZero != 0
	missingNan := n.flags&cnFlagMissingNan != 0
	if (missingZero && isZeroFval(fval)) || (missingNan && math.IsNaN(fval)) {
		return n.flags&cnFlagDefaultLeft != 0
	}
	if n.flags&cnFlagStrictLess != 0 {
		return fval < n.threshold
	}
	return fval <= n.threshold
}

func (ct *compactTree) categoricalGoLeft(n *compactNode, fval float64) bool {
	if math.IsNaN(fval) {
		if n.flags&cnFlagMissingNan != 0 {
			return n.flags&cnFlagDefaultLeft != 0
		}
		fval = 0
	}
	xgbRight := n.flags&cnFlagXGBCatRight != 0
	if fval < 0 || fval > float64(math.MaxInt32) || math.Trunc(fval) != fval {
		return xgbRight
	}
	ifval := int32(fval)
	var matched bool
	switch {
	case n.flags&cnFlagCatOneHot != 0:
		matched = int32(n.threshold) == ifval
	case n.flags&cnFlagCatSmall != 0:
		matched = findInBitsetUint32(uint32(n.threshold), uint32(ifval))
	default:
		catIdx := uint32(n.threshold)
		if int(catIdx)+1 < len(ct.catBoundaries) {
			idxS := ct.catBoundaries[catIdx]
			idxE := ct.catBoundaries[catIdx+1]
			pos := uint32(ifval)
			i1 := pos / 32
			if idxE >= idxS && i1 < (idxE-idxS) {
				wordIdx := idxS + i1
				if int(wordIdx) < len(ct.catThresholds) {
					matched = (ct.catThresholds[wordIdx]>>(pos%32))&1 > 0
				}
			}
		}
	}
	if xgbRight {
		return !matched
	}
	return matched
}

func (ct *compactTree) leafIndex(fvals []float64) int32 {
	if ct.numNodes == 0 {
		return 0
	}
	leafRef := ct.walk(fvals)
	if leafRef >= 0 {
		return 0
	}
	return int32(^leafRef)
}
