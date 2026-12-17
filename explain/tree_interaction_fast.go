package explain

import "github.com/linkerlin/leaves/v2/tree"

// treeInteractionFast 用条件 Tree SHAP 计算交互值（O(T·D²·U)，U=树内唯一特征数）。
// 外层固定 j 遍历树内全部唯一特征，内层对每个 l != j 仅累加 phi[l][j]（避免 2x 双计数）。
func treeInteractionFast(t *tree.TreeIR, x []float64, sw nodeSplitWeights, pathBuf []pathElement, phi [][]float64, treeScale float64) {
	if t == nil || t.NumNodes == 0 || len(phi) == 0 || treeScale == 0 {
		return
	}
	n := len(phi)
	uniq := uniqueTreeFeatures(t)
	if len(uniq) == 0 {
		return
	}
	if len(sw.leftW) == 0 {
		sw = computeNodeSplitWeights(t)
	}
	need := pathBufLen(t)
	if cap(pathBuf) < need {
		pathBuf = make([]pathElement, need)
	} else {
		pathBuf = pathBuf[:need]
	}
	xMissing := xMissingMask(x)

	phiOn := make([]float64, n)
	phiOff := make([]float64, n)
	for _, j := range uniq {
		if j < 0 || j >= n {
			continue
		}
		clearFloats(phiOn)
		clearFloats(phiOff)
		treeShapConditioned(t, x, xMissing, sw, pathBuf, phiOn, treeScale, 1, j)
		treeShapConditioned(t, x, xMissing, sw, pathBuf, phiOff, treeScale, -1, j)
		for l := 0; l < n; l++ {
			if l == j {
				continue
			}
			val := (phiOn[l] - phiOff[l]) * 0.5
			if l < len(phi) && j < len(phi[l]) {
				phi[l][j] += val
			}
		}
	}
}

// treeInteractionFastVector 支持向量叶 (OutputDim > 1) 的各输出维交互值计算。
func treeInteractionFastVector(t *tree.TreeIR, x []float64, sw nodeSplitWeights, pathBuf []pathElement, perClassPhi [][][]float64, treeScale float64) {
	if t == nil || t.NumNodes == 0 || len(perClassPhi) == 0 || treeScale == 0 {
		return
	}
	dim := t.OutputDim
	if dim <= 0 {
		dim = 1
	}
	n := len(perClassPhi[0])
	uniq := uniqueTreeFeatures(t)
	if len(uniq) == 0 {
		return
	}
	if len(sw.leftW) == 0 {
		sw = computeNodeSplitWeights(t)
	}
	need := pathBufLen(t)
	if cap(pathBuf) < need {
		pathBuf = make([]pathElement, need)
	} else {
		pathBuf = pathBuf[:need]
	}
	xMissing := xMissingMask(x)

	phiOn := make([]float64, dim*n)
	phiOff := make([]float64, dim*n)
	for _, j := range uniq {
		if j < 0 || j >= n {
			continue
		}
		clearFloats(phiOn)
		clearFloats(phiOff)
		treeShapRecursive(t, x, xMissing, sw, phiOn, dim, n, treeScale, 0, 0, pathBuf, 1, 1, -1, 1, j, 1)
		treeShapRecursive(t, x, xMissing, sw, phiOff, dim, n, treeScale, 0, 0, pathBuf, 1, 1, -1, -1, j, 1)
		for d := 0; d < dim && d < len(perClassPhi); d++ {
			base := d * n
			for l := 0; l < n; l++ {
				if l == j {
					continue
				}
				val := (phiOn[base+l] - phiOff[base+l]) * 0.5
				if l < len(perClassPhi[d]) && j < len(perClassPhi[d][l]) {
					perClassPhi[d][l][j] += val
				}
			}
		}
	}
}

func treeShapConditioned(t *tree.TreeIR, x []float64, xMissing []bool, sw nodeSplitWeights, pathBuf []pathElement, phi []float64, treeScale float64, condition, conditionFeature int) {
	treeShapRecursive(t, x, xMissing, sw, phi, 1, len(phi), treeScale, 0, 0, pathBuf, 1, 1, -1, condition, conditionFeature, 1)
}

func uniqueTreeFeatures(t *tree.TreeIR) []int {
	seen := make(map[int]bool)
	var out []int
	for i := 0; i < t.NumNodes; i++ {
		f := int(t.SplitFeature[i])
		if f < 0 || seen[f] {
			continue
		}
		seen[f] = true
		out = append(out, f)
	}
	return out
}

func xMissingMask(x []float64) []bool {
	m := make([]bool, len(x))
	for i, v := range x {
		m[i] = isMissingFval(v)
	}
	return m
}

func isMissingFval(v float64) bool {
	return v != v // NaN
}

func clearFloats(a []float64) {
	for i := range a {
		a[i] = 0
	}
}
