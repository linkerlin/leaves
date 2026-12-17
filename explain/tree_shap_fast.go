package explain

import (
	"fmt"
	"math"

	"github.com/linkerlin/leaves/v2/tree"
)

const maxTreeShapDepth = 1024

// pathElement Tree SHAP 唯一路径元素（Lundberg et al. 2018）。
type pathElement struct {
	featureIndex int
	zeroFraction float64
	oneFraction  float64
	pweight      float64
}

// treeShapFastReuse 使用预计算节点分裂权重计算单棵树的 Tree SHAP，并按 treeScale 缩放贡献。
func treeShapFastReuse(t *tree.TreeIR, x []float64, xMissing []bool, sw nodeSplitWeights, pathBuf []pathElement, phi []float64, treeScale float64) {
	if t == nil || t.NumNodes <= 0 || treeScale == 0 || math.IsNaN(treeScale) || math.IsInf(treeScale, 0) {
		return
	}
	if len(t.LeftChild) < t.NumNodes || len(t.RightChild) < t.NumNodes || len(t.SplitFeature) < t.NumNodes {
		return
	}
	if len(sw.leftW) == 0 {
		sw = computeNodeSplitWeights(t)
	}
	if len(sw.leftW) < t.NumNodes || len(sw.rightW) < t.NumNodes {
		return
	}
	need := pathBufLen(t)
	if cap(pathBuf) < need {
		pathBuf = make([]pathElement, need)
	} else {
		pathBuf = pathBuf[:need]
	}
	if xMissing == nil || len(xMissing) < len(x) {
		xMissing = make([]bool, len(x))
		for i, v := range x {
			xMissing[i] = math.IsNaN(v)
		}
	}
	dim := t.OutputDim
	if dim <= 1 {
		dim = 1
	}
	if len(phi) < dim || len(phi)%dim != 0 {
		return
	}
	treeShapRecursive(t, x, xMissing, sw, phi, dim, len(phi)/dim, treeScale, 0, 0, pathBuf, 1, 1, -1, 0, 0, 1)
}

func actualTreeDepth(t *tree.TreeIR) int {
	if t == nil || t.NumNodes <= 0 || len(t.LeftChild) < t.NumNodes || len(t.RightChild) < t.NumNodes {
		return 0
	}
	memo := make([]int, t.NumNodes)
	state := make([]uint8, t.NumNodes) // 0=unvisited, 1=visiting, 2=done
	var walk func(node int32) int
	walk = func(node int32) int {
		if node < 0 || int(node) >= t.NumNodes {
			return 0
		}
		ni := int(node)
		switch state[ni] {
		case 1:
			return 0
		case 2:
			return memo[ni]
		}
		state[ni] = 1
		ld := walk(t.LeftChild[ni])
		rd := walk(t.RightChild[ni])
		d := ld
		if rd > d {
			d = rd
		}
		d++
		memo[ni] = d
		state[ni] = 2
		return d
	}
	return walk(0) + 1
}

func checkTreeShapDepth(f *tree.ForestIR) error {
	if f == nil {
		return nil
	}
	for ti := range f.Trees {
		if d := actualTreeDepth(&f.Trees[ti]); d > maxTreeShapDepth {
			return fmt.Errorf("explain: tree %d depth %d exceeds limit %d", ti, d, maxTreeShapDepth)
		}
	}
	return nil
}

func pathBufLen(t *tree.TreeIR) int {
	maxd := actualTreeDepth(t) + 2
	if maxd < 4 {
		maxd = 4
	}
	if maxd > maxTreeShapDepth+2 {
		maxd = maxTreeShapDepth + 2
	}
	return (maxd * (maxd + 1)) / 2
}

func extendPath(path []pathElement, uniqueDepth int, zeroFraction, oneFraction float64, featureIndex int) {
	path[uniqueDepth].featureIndex = featureIndex
	path[uniqueDepth].zeroFraction = zeroFraction
	path[uniqueDepth].oneFraction = oneFraction
	path[uniqueDepth].pweight = 0
	if uniqueDepth == 0 {
		path[0].pweight = 1
		return
	}
	path[uniqueDepth].pweight = 0
	for i := uniqueDepth - 1; i >= 0; i-- {
		path[i+1].pweight += oneFraction * path[i].pweight * float64(i+1) / float64(uniqueDepth+1)
		path[i].pweight = zeroFraction * path[i].pweight * float64(uniqueDepth-i) / float64(uniqueDepth+1)
	}
}

func unwindPath(path []pathElement, uniqueDepth, pathIndex int) {
	oneFraction := path[pathIndex].oneFraction
	zeroFraction := path[pathIndex].zeroFraction
	nextOnePortion := path[uniqueDepth].pweight
	for i := uniqueDepth - 1; i >= 0; i-- {
		if oneFraction != 0 {
			tmp := path[i].pweight
			path[i].pweight = nextOnePortion * float64(uniqueDepth+1) / (float64(i+1) * oneFraction)
			nextOnePortion = tmp - path[i].pweight*zeroFraction*float64(uniqueDepth-i)/float64(uniqueDepth+1)
		} else if zeroFraction != 0 {
			path[i].pweight = path[i].pweight * float64(uniqueDepth+1) / (zeroFraction * float64(uniqueDepth-i))
		}
	}
	for i := pathIndex; i < uniqueDepth; i++ {
		path[i].featureIndex = path[i+1].featureIndex
		path[i].zeroFraction = path[i+1].zeroFraction
		path[i].oneFraction = path[i+1].oneFraction
	}
}

func unwoundPathSum(path []pathElement, uniqueDepth, pathIndex int) float64 {
	oneFraction := path[pathIndex].oneFraction
	zeroFraction := path[pathIndex].zeroFraction
	nextOnePortion := path[uniqueDepth].pweight
	total := 0.0
	if oneFraction != 0 {
		for i := uniqueDepth - 1; i >= 0; i-- {
			tmp := nextOnePortion / (float64(i+1) * oneFraction)
			total += tmp
			nextOnePortion = path[i].pweight - tmp*zeroFraction*float64(uniqueDepth-i)
		}
	} else if zeroFraction != 0 {
		for i := uniqueDepth - 1; i >= 0; i-- {
			total += path[i].pweight / (zeroFraction * float64(uniqueDepth-i))
		}
	}
	return total * float64(uniqueDepth+1)
}

func treeShapRecursive(
	t *tree.TreeIR, x []float64, xMissing []bool, sw nodeSplitWeights,
	phi []float64, dim int, nFeats int, treeScale float64,
	nodeIndex int32, uniqueDepth int,
	parentPath []pathElement,
	parentZeroFraction, parentOneFraction float64,
	parentFeatureIndex int,
	condition int, conditionFeature int,
	conditionFraction float64,
) {
	if conditionFraction == 0 {
		return
	}
	uniquePath := parentPath[uniqueDepth+1:]
	copy(uniquePath[:uniqueDepth+1], parentPath[:uniqueDepth+1])

	if condition == 0 || parentFeatureIndex != conditionFeature {
		extendPath(uniquePath, uniqueDepth, parentZeroFraction, parentOneFraction, parentFeatureIndex)
	}

	if nodeIndex < 0 {
		leafIdx := int(^nodeIndex)
		base := leafIdx * dim
		for i := 1; i <= uniqueDepth; i++ {
			w := unwoundPathSum(uniquePath, uniqueDepth, i)
			if math.IsNaN(w) || math.IsInf(w, 0) {
				continue
			}
			el := uniquePath[i]
			if el.featureIndex < 0 || el.featureIndex >= nFeats {
				continue
			}
			scale := w * (el.oneFraction - el.zeroFraction) * conditionFraction * treeScale
			for d := 0; d < dim; d++ {
				if base+d >= 0 && base+d < len(t.LeafValue) {
					phi[d*nFeats+el.featureIndex] += scale * t.LeafValue[base+d]
				}
			}
		}
		return
	}

	ni := int(nodeIndex)
	if ni >= t.NumNodes {
		return
	}
	splitFeat := int(t.SplitFeature[ni])
	hot, cold, hotW, coldW := hotColdChildrenWeights(t, ni, sw, x, xMissing)
	denom := hotW + coldW
	if denom <= 0 {
		hotW, coldW, denom = 0.5, 0.5, 1.0
	}
	hotZeroFraction := hotW / denom
	coldZeroFraction := coldW / denom
	incomingZeroFraction := 1.0
	incomingOneFraction := 1.0

	pathIndex := 0
	for ; pathIndex <= uniqueDepth; pathIndex++ {
		if uniquePath[pathIndex].featureIndex == splitFeat {
			break
		}
	}
	if pathIndex <= uniqueDepth {
		incomingZeroFraction = uniquePath[pathIndex].zeroFraction
		incomingOneFraction = uniquePath[pathIndex].oneFraction
		unwindPath(uniquePath, uniqueDepth, pathIndex)
		uniqueDepth--
	}

	hotCond := conditionFraction
	coldCond := conditionFraction
	if condition > 0 && splitFeat == conditionFeature {
		coldCond = 0
		uniqueDepth--
	} else if condition < 0 && splitFeat == conditionFeature {
		hotCond *= hotZeroFraction
		coldCond *= coldZeroFraction
		uniqueDepth--
	}

	treeShapRecursive(t, x, xMissing, sw, phi, dim, nFeats, treeScale, hot, uniqueDepth+1, uniquePath,
		hotZeroFraction*incomingZeroFraction, incomingOneFraction, splitFeat,
		condition, conditionFeature, hotCond)
	treeShapRecursive(t, x, xMissing, sw, phi, dim, nFeats, treeScale, cold, uniqueDepth+1, uniquePath,
		coldZeroFraction*incomingZeroFraction, 0, splitFeat,
		condition, conditionFeature, coldCond)
}

func hotColdChildrenWeights(t *tree.TreeIR, ni int, sw nodeSplitWeights, x []float64, _ []bool) (hot, cold int32, hotW, coldW float64) {
	left := t.LeftChild[ni]
	right := t.RightChild[ni]
	lw := sw.leftW[ni]
	rw := sw.rightW[ni]
	feat := int(t.SplitFeature[ni])
	if feat < 0 || feat >= len(x) {
		if ni < len(t.DefaultLeft) && t.DefaultLeft[ni] {
			return left, right, lw, rw
		}
		return right, left, rw, lw
	}
	if tree.TreeDecision(t, ni, x) {
		return left, right, lw, rw
	}
	return right, left, rw, lw
}
