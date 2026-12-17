package explain

import (
	"fmt"
	"sync"

	"github.com/linkerlin/leaves/v2/tree"
)

// TreeExplainer 基于 Tree SHAP 的可解释器（CPU，margin 空间，tree_path_dependent）。
type TreeExplainer struct {
	forest      *tree.ForestIR
	nFeatures   int
	nEstimators int

	cacheOnce  sync.Once
	nodeWCache []nodeSplitWeights
	nodeExp    [][]float64 // 按树预计算的节点条件期望 [NumNodes * dim]
	treeBase   [][]float64 // 按树预计算的根期望 [dim]
	pathBufMax int
	err        error
}

// NewTreeExplainer 创建 Tree SHAP 解释器。
func NewTreeExplainer(f *tree.ForestIR) *TreeExplainer {
	if f == nil {
		return nil
	}
	n := f.NumFeatures
	if n <= 0 {
		n = maxFeatureIndex(f) + 1
	}
	e := &TreeExplainer{
		forest:      f,
		nFeatures:   n,
		nEstimators: f.NEstimators(),
	}
	e.ensureCache()
	return e
}

// ensureCache 线程安全预计算每棵树的节点权重、节点期望与病理路径缓冲长度。
func (e *TreeExplainer) ensureCache() {
	if e == nil || e.forest == nil {
		return
	}
	e.cacheOnce.Do(func() {
		if err := checkTreeShapDepth(e.forest); err != nil {
			e.err = err
			return
		}
		nt := len(e.forest.Trees)
		e.nodeWCache = make([]nodeSplitWeights, nt)
		e.nodeExp = make([][]float64, nt)
		e.treeBase = make([][]float64, nt)
		maxPath := 0
		for ti := range e.forest.Trees {
			t := &e.forest.Trees[ti]
			dim := t.OutputDim
			if dim <= 0 {
				dim = 1
			}
			sw := computeNodeSplitWeights(t)
			nExp, rExp := computeTreeExpectedValues(t, sw, dim)
			e.nodeWCache[ti] = sw
			e.nodeExp[ti] = nExp
			e.treeBase[ti] = rExp
			if n := pathBufLen(t); n > maxPath {
				maxPath = n
			}
		}
		e.pathBufMax = maxPath
		if e.pathBufMax < 16 {
			e.pathBufMax = 16
		}
	})
}

func treeScaleFactor(f *tree.ForestIR, treeIdx int) float64 {
	if f == nil {
		return 1.0
	}
	w := 1.0
	if treeIdx >= 0 && treeIdx < len(f.WeightDrop) {
		w = f.WeightDrop[treeIdx]
	}
	if f.AverageOutput {
		d := tree.ForestTreeAverageDenom(f, treeIdx)
		if d > 0 {
			w /= d
		}
	}
	return w
}

func classBaseScore(f *tree.ForestIR, classIdx int) float64 {
	if f == nil {
		return 0
	}
	if classIdx >= 0 && classIdx < len(f.BaseScores) {
		return f.BaseScores[classIdx]
	}
	return f.BaseScore
}

// ExpectedValue 返回 tree_path_dependent 基线期望预测（margin 空间，含 BaseScore）。
func (e *TreeExplainer) ExpectedValue() float64 {
	vals := e.ExpectedValues()
	if len(vals) == 0 {
		return 0
	}
	return vals[0]
}

// ExpectedValues 返回每个 output group 在 tree_path_dependent 下的基线期望 margin。
func (e *TreeExplainer) ExpectedValues() []float64 {
	if e == nil || e.forest == nil {
		return nil
	}
	e.ensureCache()
	g := e.forest.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	out := make([]float64, g)
	for k := 0; k < g; k++ {
		out[k] = classBaseScore(e.forest, k)
	}
	for ti := range e.forest.Trees {
		t := &e.forest.Trees[ti]
		scale := treeScaleFactor(e.forest, ti)
		if scale == 0 {
			continue
		}
		if t.OutputDim > 1 {
			for d := 0; d < t.OutputDim && d < g && d < len(e.treeBase[ti]); d++ {
				out[d] += scale * e.treeBase[ti][d]
			}
			continue
		}
		c := treeClassIndex(e.forest, ti)
		if c >= 0 && c < g && len(e.treeBase[ti]) > 0 {
			out[c] += scale * e.treeBase[ti][0]
		}
	}
	return out
}

// ShapleyValuesMulticlass 计算多类 Tree SHAP，返回 [sample][class][feature]（margin 空间）。
func (e *TreeExplainer) ShapleyValuesMulticlass(features [][]float64) ([][][]float64, error) {
	if e == nil || e.forest == nil {
		return nil, fmt.Errorf("nil explainer")
	}
	e.ensureCache()
	if e.err != nil {
		return nil, e.err
	}
	g := e.forest.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	maxDim := g
	for ti := range e.forest.Trees {
		if d := e.forest.Trees[ti].OutputDim; d > maxDim {
			maxDim = d
		}
	}
	out := make([][][]float64, len(features))
	treePhi := make([]float64, maxDim*e.nFeatures)
	pathBuf := make([]pathElement, e.pathBufMax)
	xMissing := make([]bool, e.nFeatures)

	for i, x := range features {
		if len(x) < e.nFeatures {
			return nil, fmt.Errorf("sample %d: need %d features, got %d", i, e.nFeatures, len(x))
		}
		for j := 0; j < e.nFeatures; j++ {
			xMissing[j] = x[j] != x[j]
		}
		phi := make([][]float64, g)
		for k := 0; k < g; k++ {
			phi[k] = make([]float64, e.nFeatures)
		}
		for ti := range e.forest.Trees {
			scale := treeScaleFactor(e.forest, ti)
			if scale == 0 {
				continue
			}
			t := &e.forest.Trees[ti]
			dim := t.OutputDim
			if dim <= 1 {
				dim = 1
			}
			need := dim * e.nFeatures
			if need > len(treePhi) {
				treePhi = make([]float64, need)
			}
			clearFloats(treePhi[:need])
			treeShapFastReuse(t, x, xMissing, e.nodeWCache[ti], pathBuf, treePhi[:need], scale)
			if dim > 1 {
				for d := 0; d < dim && d < g; d++ {
					base := d * e.nFeatures
					for f := 0; f < e.nFeatures; f++ {
						phi[d][f] += treePhi[base+f]
					}
				}
			} else {
				classIdx := treeClassIndex(e.forest, ti)
				if classIdx >= 0 && classIdx < g {
					for f := 0; f < e.nFeatures; f++ {
						phi[classIdx][f] += treePhi[f]
					}
				}
			}
		}
		out[i] = phi
	}
	return out, nil
}

// ShapleyValues 计算精确 Tree SHAP（单输出，margin 空间，tree_path_dependent）。
func (e *TreeExplainer) ShapleyValues(features [][]float64) ([][]float64, error) {
	if e == nil || e.forest == nil {
		return nil, fmt.Errorf("nil explainer")
	}
	if e.forest.NumOutputGroups > 1 {
		return nil, fmt.Errorf("multiclass: use ShapleyValuesMulticlass")
	}
	e.ensureCache()
	if e.err != nil {
		return nil, e.err
	}
	out := make([][]float64, len(features))
	pathBuf := make([]pathElement, e.pathBufMax)
	xMissing := make([]bool, e.nFeatures)
	for i, x := range features {
		if len(x) < e.nFeatures {
			return nil, fmt.Errorf("sample %d: need %d features, got %d", i, e.nFeatures, len(x))
		}
		for j := 0; j < e.nFeatures; j++ {
			xMissing[j] = x[j] != x[j]
		}
		phi := make([]float64, e.nFeatures)
		for ti := range e.forest.Trees {
			scale := treeScaleFactor(e.forest, ti)
			if scale == 0 {
				continue
			}
			t := &e.forest.Trees[ti]
			treeShapFastReuse(t, x, xMissing, e.nodeWCache[ti], pathBuf, phi, scale)
		}
		out[i] = phi
	}
	return out, nil
}

// InteractionValues 计算 Tree SHAP 交互值（单输出，margin 空间，tree_path_dependent）。
// 返回 [sample][feature][feature]；对角元满足 Σ_j φ_ij = 主效应 φ_i。
func (e *TreeExplainer) InteractionValues(features [][]float64) ([][][]float64, error) {
	if e == nil || e.forest == nil {
		return nil, fmt.Errorf("nil explainer")
	}
	if e.forest.NumOutputGroups > 1 {
		return nil, fmt.Errorf("multiclass: use InteractionValuesMulticlass")
	}
	main, err := e.ShapleyValues(features)
	if err != nil {
		return nil, err
	}
	e.ensureCache()
	if e.err != nil {
		return nil, e.err
	}
	pathBuf := make([]pathElement, e.pathBufMax)
	out := make([][][]float64, len(features))
	for i, x := range features {
		n := e.nFeatures
		mat := make([][]float64, n)
		for j := range mat {
			mat[j] = make([]float64, n)
		}
		for ti := range e.forest.Trees {
			scale := treeScaleFactor(e.forest, ti)
			if scale == 0 {
				continue
			}
			treeInteractionFast(&e.forest.Trees[ti], x, e.nodeWCache[ti], pathBuf, mat, scale)
		}
		for fi := 0; fi < n; fi++ {
			rowSum := 0.0
			for fj := 0; fj < n; fj++ {
				if fi != fj {
					rowSum += mat[fi][fj]
				}
			}
			mat[fi][fi] = main[i][fi] - rowSum
		}
		out[i] = mat
	}
	return out, nil
}

// ApproximateContributions Saabas 近似贡献（沿样本路径的条件期望差分，margin 空间）。
func (e *TreeExplainer) ApproximateContributions(features [][]float64) ([][]float64, error) {
	if e == nil || e.forest == nil {
		return nil, fmt.Errorf("nil explainer")
	}
	if e.forest.NumOutputGroups > 1 {
		return nil, fmt.Errorf("multiclass: use ApproximateContributionsMulticlass")
	}
	e.ensureCache()
	if e.err != nil {
		return nil, e.err
	}
	out := make([][]float64, len(features))
	for i, x := range features {
		if len(x) < e.nFeatures {
			return nil, fmt.Errorf("sample %d: need %d features, got %d", i, e.nFeatures, len(x))
		}
		phi := make([]float64, e.nFeatures)
		for ti := range e.forest.Trees {
			scale := treeScaleFactor(e.forest, ti)
			if scale == 0 {
				continue
			}
			saabasTreeScalar(&e.forest.Trees[ti], e.nodeExp[ti], x, phi, scale)
		}
		out[i] = phi
	}
	return out, nil
}

// InteractionValuesMulticlass 多类交互 SHAP，返回 [sample][class][feature][feature]。
func (e *TreeExplainer) InteractionValuesMulticlass(features [][]float64) ([][][][]float64, error) {
	main, err := e.ShapleyValuesMulticlass(features)
	if err != nil {
		return nil, err
	}
	e.ensureCache()
	if e.err != nil {
		return nil, e.err
	}
	g := e.forest.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	pathBuf := make([]pathElement, e.pathBufMax)
	out := make([][][][]float64, len(features))
	for i, x := range features {
		n := e.nFeatures
		perClass := make([][][]float64, g)
		for k := 0; k < g; k++ {
			mat := make([][]float64, n)
			for j := range mat {
				mat[j] = make([]float64, n)
			}
			perClass[k] = mat
		}
		for ti := range e.forest.Trees {
			scale := treeScaleFactor(e.forest, ti)
			if scale == 0 {
				continue
			}
			t := &e.forest.Trees[ti]
			if t.OutputDim > 1 {
				treeInteractionFastVector(t, x, e.nodeWCache[ti], pathBuf, perClass, scale)
			} else {
				k := treeClassIndex(e.forest, ti)
				if k >= 0 && k < g {
					treeInteractionFast(t, x, e.nodeWCache[ti], pathBuf, perClass[k], scale)
				}
			}
		}
		for k := 0; k < g; k++ {
			for fi := 0; fi < n; fi++ {
				rowSum := 0.0
				for fj := 0; fj < n; fj++ {
					if fi != fj {
						rowSum += perClass[k][fi][fj]
					}
				}
				perClass[k][fi][fi] = main[i][k][fi] - rowSum
			}
		}
		out[i] = perClass
	}
	return out, nil
}

// ApproximateContributionsMulticlass Saabas 多类近似，返回 [sample][class][feature]。
func (e *TreeExplainer) ApproximateContributionsMulticlass(features [][]float64) ([][][]float64, error) {
	if e == nil || e.forest == nil {
		return nil, fmt.Errorf("nil explainer")
	}
	e.ensureCache()
	if e.err != nil {
		return nil, e.err
	}
	g := e.forest.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	out := make([][][]float64, len(features))
	for i, x := range features {
		if len(x) < e.nFeatures {
			return nil, fmt.Errorf("sample %d: need %d features, got %d", i, e.nFeatures, len(x))
		}
		phi := make([][]float64, g)
		for k := 0; k < g; k++ {
			phi[k] = make([]float64, e.nFeatures)
		}
		for ti := range e.forest.Trees {
			scale := treeScaleFactor(e.forest, ti)
			if scale == 0 {
				continue
			}
			t := &e.forest.Trees[ti]
			if t.OutputDim > 1 {
				saabasTreeVector(t, e.nodeExp[ti], x, phi, scale)
			} else {
				k := treeClassIndex(e.forest, ti)
				if k >= 0 && k < g {
					saabasTreeScalar(t, e.nodeExp[ti], x, phi[k], scale)
				}
			}
		}
		out[i] = phi
	}
	return out, nil
}

func nodeExpectedAt(t *tree.TreeIR, nodeExp []float64, nodeIdx int32, dim int) []float64 {
	out := make([]float64, dim)
	if nodeIdx < 0 {
		leafIdx := int(^nodeIdx)
		base := leafIdx * dim
		for d := 0; d < dim; d++ {
			if base+d >= 0 && base+d < len(t.LeafValue) {
				out[d] = t.LeafValue[base+d]
			}
		}
		return out
	}
	ni := int(nodeIdx)
	base := ni * dim
	if base >= 0 && base+dim <= len(nodeExp) {
		copy(out, nodeExp[base:base+dim])
	}
	return out
}

// saabasTreeScalar 沿样本决策路径计算真实的 Saabas 条件期望差：Δ = E[child] - E[parent]。
func saabasTreeScalar(t *tree.TreeIR, nodeExp []float64, x []float64, phi []float64, scale float64) {
	if t == nil || t.NumNodes == 0 || scale == 0 {
		return
	}
	nodeIdx := int32(0)
	curExp := nodeExpectedAt(t, nodeExp, 0, 1)[0]
	for steps := 0; steps < t.NumNodes && nodeIdx >= 0; steps++ {
		ni := int(nodeIdx)
		feat := int(t.SplitFeature[ni])
		var next int32
		if treeDecision(t, ni, x) {
			next = t.LeftChild[ni]
		} else {
			next = t.RightChild[ni]
		}
		nextExp := nodeExpectedAt(t, nodeExp, next, 1)[0]
		if feat >= 0 && feat < len(phi) {
			phi[feat] += scale * (nextExp - curExp)
		}
		if next < 0 {
			break
		}
		curExp = nextExp
		nodeIdx = next
	}
}

func saabasTreeVector(t *tree.TreeIR, nodeExp []float64, x []float64, phi [][]float64, scale float64) {
	if t == nil || t.NumNodes == 0 || scale == 0 {
		return
	}
	dim := t.OutputDim
	if dim <= 0 {
		dim = 1
	}
	nodeIdx := int32(0)
	curExp := nodeExpectedAt(t, nodeExp, 0, dim)
	for steps := 0; steps < t.NumNodes && nodeIdx >= 0; steps++ {
		ni := int(nodeIdx)
		feat := int(t.SplitFeature[ni])
		var next int32
		if treeDecision(t, ni, x) {
			next = t.LeftChild[ni]
		} else {
			next = t.RightChild[ni]
		}
		nextExp := nodeExpectedAt(t, nodeExp, next, dim)
		for d := 0; d < dim && d < len(phi); d++ {
			if feat >= 0 && feat < len(phi[d]) {
				phi[d][feat] += scale * (nextExp[d] - curExp[d])
			}
		}
		if next < 0 {
			break
		}
		curExp = nextExp
		nodeIdx = next
	}
}
