package tree

import (
	"fmt"
	"math"

	"github.com/linkerlin/leaves/v2/internal/safemath"
	"github.com/linkerlin/leaves/v2/predict"
)

// 编译期检查：NativeEngine 实现 predict.Engine。
var _ predict.Engine = (*NativeEngine)(nil)

// NativeEngine 纯 Go 实现的树推理引擎，封装当前 leaves 的全部预测逻辑。
// 零外部依赖，作为正确性 golden 与其他后端的回退路径。
type NativeEngine struct {
	forest     *ForestIR
	compact    *compactForest
	transform  TransformFn
	outputType TransformType

	nRawOutputGroups int
	nOutputGroups    int
}

// NewNativeEngine 用原生 Go 推理逻辑创建引擎。
func NewNativeEngine(forest *ForestIR, transform TransformFn, outputType TransformType, nOutputGroups int) *NativeEngine {
	nRaw := 0
	if forest != nil {
		nRaw = forest.NumOutputGroups
	}
	if nRaw <= 0 {
		nRaw = 1
	}
	if nOutputGroups <= 0 {
		nOutputGroups = nRaw
	}
	return &NativeEngine{
		forest:           forest,
		compact:          compileCompactForest(forest),
		transform:        transform,
		outputType:       outputType,
		nRawOutputGroups: nRaw,
		nOutputGroups:    nOutputGroups,
	}
}

// adjustNEstimators 将 nEstimators 钳制到有效范围。
func (e *NativeEngine) adjustNEstimators(nEstimators int) int {
	if e.forest == nil {
		return 0
	}
	maxEstimators := e.forest.NEstimators()
	if nEstimators > 0 && nEstimators < maxEstimators {
		return nEstimators
	}
	return maxEstimators
}

// ---- Engine 接口实现 ----

func (e *NativeEngine) NOutputGroups() int    { return e.nOutputGroups }
func (e *NativeEngine) NRawOutputGroups() int { return e.nRawOutputGroups }
func (e *NativeEngine) NFeatures() int {
	if e.forest == nil {
		return 0
	}
	return e.forest.NumFeatures
}
func (e *NativeEngine) NEstimators() int {
	if e.forest == nil {
		return 0
	}
	return e.forest.NEstimators()
}
func (e *NativeEngine) NLeaves() []int {
	if e.forest == nil {
		return nil
	}
	return e.forest.NLeaves()
}
func (e *NativeEngine) Name() string {
	if e.forest == nil {
		return ""
	}
	return e.forest.Name
}
func (e *NativeEngine) Close() error { return nil }

// ---- 核心预测逻辑 ----

// Forest 返回底层 ForestIR（可解释性 API 使用）。
func (e *NativeEngine) Forest() *ForestIR { return e.forest }

// PredictSingle 单样本单输出预测。
func (e *NativeEngine) PredictSingle(fvals []float64, nEstimators int) float64 {
	if e.forest == nil || e.NOutputGroups() != 1 || e.NFeatures() > len(fvals) {
		return 0.0
	}
	if e.outputType == TransformLeafIndex {
		return 0.0
	}
	nEst := e.adjustNEstimators(nEstimators)
	var out [1]float64
	if e.outputType == TransformRaw || e.transform == nil {
		e.predictInner(fvals, nEst, out[:], 0)
		return out[0]
	}
	if e.outputType == TransformLogistic && e.nRawOutputGroups == 1 {
		e.predictInner(fvals, nEst, out[:], 0)
		return 1.0 / (1.0 + math.Exp(-out[0]))
	}
	if err := e.predictRowTransformed(fvals, nEst, out[:], 0); err != nil {
		return 0.0
	}
	return out[0]
}

func (e *NativeEngine) leafStride(nEstimators int) (int, bool) {
	g := e.forest.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	return safemath.CheckedMulInt(g, nEstimators)
}

// Predict 单样本多输出预测。
func (e *NativeEngine) Predict(fvals []float64, nEstimators int, predictions []float64) error {
	if e.forest == nil {
		return fmt.Errorf("native: nil forest")
	}
	if e.NFeatures() > len(fvals) {
		return fmt.Errorf("incorrect number of features (%d)", len(fvals))
	}
	nEstimators = e.adjustNEstimators(nEstimators)

	if e.outputType == TransformLeafIndex {
		stride, ok := e.leafStride(nEstimators)
		if !ok {
			return fmt.Errorf("native: leaf stride overflow")
		}
		if len(predictions) < stride {
			return fmt.Errorf("predictions slice too short (need at least %d)", stride)
		}
		return e.predictLeafIndicesInner(fvals, 0, nEstimators, predictions, 0)
	}
	if len(predictions) < e.NOutputGroups() {
		return fmt.Errorf("predictions slice too short (need at least %d)", e.NOutputGroups())
	}
	return e.predictRowTransformed(fvals, nEstimators, predictions, 0)
}

// PredictDense 稠密矩阵批量预测。
func (e *NativeEngine) PredictDense(
	vals []float64, nrows int, ncols int,
	predictions []float64,
	nEstimators int,
) error {
	if e.forest == nil {
		return fmt.Errorf("native: nil forest")
	}
	if nrows < 0 {
		return fmt.Errorf("invalid nrows %d", nrows)
	}
	if ncols <= 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short (need at least %d)", needVals)
	}
	nEstimators = e.adjustNEstimators(nEstimators)
	if e.outputType == TransformLeafIndex {
		stride, ok := e.leafStride(nEstimators)
		if !ok {
			return fmt.Errorf("native: leaf stride overflow")
		}
		needPreds, ok := safemath.CheckedMulInt(stride, nrows)
		if !ok {
			return fmt.Errorf("predictions dimensions overflow (%d * %d)", stride, nrows)
		}
		if len(predictions) < needPreds {
			return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
		}
		if nrows == 0 {
			return nil
		}
		for i := 0; i < nrows; i++ {
			fvals := vals[i*ncols : (i+1)*ncols]
			if err := e.predictLeafIndicesInner(fvals, 0, nEstimators, predictions, i*stride); err != nil {
				return err
			}
		}
		return nil
	}

	nOut := e.NOutputGroups()
	needPreds, ok := safemath.CheckedMulInt(nOut, nrows)
	if !ok {
		return fmt.Errorf("predictions dimensions overflow (%d * %d)", nOut, nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	if nrows == 0 {
		return nil
	}

	var rawBuf []float64
	if e.nRawOutputGroups > nOut && e.transform != nil && e.outputType != TransformRaw {
		rawBuf = make([]float64, e.nRawOutputGroups)
	}

	for i := 0; i < nrows; i++ {
		fvals := vals[i*ncols : (i+1)*ncols]
		off := i * nOut
		if err := e.predictRowWithScratch(fvals, nEstimators, predictions, off, rawBuf); err != nil {
			return err
		}
	}
	return nil
}

// PredictMarginDense 稠密矩阵 raw margin 预测（跳过 sigmoid/softmax）。
func (e *NativeEngine) PredictMarginDense(
	vals []float64, nrows int, ncols int,
	predictions []float64,
	nEstimators int,
) error {
	if e.forest == nil {
		return fmt.Errorf("native: nil forest")
	}
	if nrows < 0 {
		return fmt.Errorf("invalid nrows %d", nrows)
	}
	if ncols <= 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short (need at least %d)", needVals)
	}
	g := e.NRawOutputGroups()
	needPreds, ok := safemath.CheckedMulInt(g, nrows)
	if !ok {
		return fmt.Errorf("predictions dimensions overflow (%d * %d)", g, nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	if nrows == 0 {
		return nil
	}
	nEstimators = e.adjustNEstimators(nEstimators)
	for i := 0; i < nrows; i++ {
		fvals := vals[i*ncols : (i+1)*ncols]
		e.predictInner(fvals, nEstimators, predictions, i*g)
	}
	return nil
}

// PredictCSR CSR 稀疏矩阵批量预测。
func (e *NativeEngine) PredictCSR(
	indptr []int, cols []int, vals []float64,
	predictions []float64,
	nEstimators int,
) error {
	if e.forest == nil {
		return fmt.Errorf("native: nil forest")
	}
	nRows, err := safemath.ValidateCSR(indptr, cols, vals)
	if err != nil {
		return err
	}
	nEstimators = e.adjustNEstimators(nEstimators)
	nf := e.NFeatures()
	if nf < 0 {
		return fmt.Errorf("native: invalid feature count %d", nf)
	}
	fvals := make([]float64, nf)
	useNaN := !e.forest.SparseMissingZero

	if e.outputType == TransformLeafIndex {
		stride, ok := e.leafStride(nEstimators)
		if !ok {
			return fmt.Errorf("native: leaf stride overflow")
		}
		needPreds, ok := safemath.CheckedMulInt(stride, nRows)
		if !ok {
			return fmt.Errorf("predictions dimensions overflow (%d * %d)", stride, nRows)
		}
		if len(predictions) < needPreds {
			return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
		}
		if nRows == 0 {
			return nil
		}
		for i := 0; i < nRows; i++ {
			fillCSRRow(fvals, indptr[i], indptr[i+1], cols, vals, useNaN)
			if err := e.predictLeafIndicesInner(fvals, 0, nEstimators, predictions, i*stride); err != nil {
				return err
			}
		}
		return nil
	}

	nOut := e.NOutputGroups()
	needPreds, ok := safemath.CheckedMulInt(nOut, nRows)
	if !ok {
		return fmt.Errorf("predictions dimensions overflow (%d * %d)", nOut, nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	if nRows == 0 {
		return nil
	}

	var rawBuf []float64
	if e.nRawOutputGroups > nOut && e.transform != nil && e.outputType != TransformRaw {
		rawBuf = make([]float64, e.nRawOutputGroups)
	}

	for i := 0; i < nRows; i++ {
		fillCSRRow(fvals, indptr[i], indptr[i+1], cols, vals, useNaN)
		if err := e.predictRowWithScratch(fvals, nEstimators, predictions, i*nOut, rawBuf); err != nil {
			return err
		}
	}
	return nil
}

// PredictMarginCSR CSR 稀疏矩阵 raw margin 预测。
func (e *NativeEngine) PredictMarginCSR(
	indptr []int, cols []int, vals []float64,
	predictions []float64,
	nEstimators int,
) error {
	if e.forest == nil {
		return fmt.Errorf("native: nil forest")
	}
	nRows, err := safemath.ValidateCSR(indptr, cols, vals)
	if err != nil {
		return err
	}
	g := e.NRawOutputGroups()
	needPreds, ok := safemath.CheckedMulInt(g, nRows)
	if !ok {
		return fmt.Errorf("predictions dimensions overflow (%d * %d)", g, nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	if nRows == 0 {
		return nil
	}
	nf := e.NFeatures()
	if nf < 0 {
		return fmt.Errorf("native: invalid feature count %d", nf)
	}
	nEstimators = e.adjustNEstimators(nEstimators)
	fvals := make([]float64, nf)
	useNaN := !e.forest.SparseMissingZero
	for i := 0; i < nRows; i++ {
		fillCSRRow(fvals, indptr[i], indptr[i+1], cols, vals, useNaN)
		e.predictInner(fvals, nEstimators, predictions, i*g)
	}
	return nil
}

// PredictLeafIndicesDense 稠密矩阵叶子索引预测（与引擎创建时 outputType 无关）。
func (e *NativeEngine) PredictLeafIndicesDense(
	vals []float64, nrows int, ncols int,
	predictions []float64,
) error {
	return e.PredictLeafIndicesRangeDense(vals, nrows, ncols, predictions, 0, e.NEstimators())
}

// PredictLeafIndicesRangeDense 支持指定迭代区间 [beginEst, endEst) 的稠密矩阵叶子索引预测。
func (e *NativeEngine) PredictLeafIndicesRangeDense(
	vals []float64, nrows int, ncols int,
	predictions []float64,
	beginEst, endEst int,
) error {
	if e.forest == nil {
		return fmt.Errorf("native: nil forest")
	}
	if nrows < 0 {
		return fmt.Errorf("invalid nrows %d", nrows)
	}
	if ncols <= 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short (need at least %d)", needVals)
	}
	begin, nEst := normalizeEstRange(e.NEstimators(), beginEst, endEst)
	stride, ok := safemath.CheckedMulInt(e.NRawOutputGroups(), nEst)
	if !ok {
		return fmt.Errorf("leaf stride overflow")
	}
	needPreds, ok := safemath.CheckedMulInt(stride, nrows)
	if !ok {
		return fmt.Errorf("predictions dimensions overflow (%d * %d)", stride, nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	for i := 0; i < nrows; i++ {
		fvals := vals[i*ncols : (i+1)*ncols]
		if err := e.predictLeafIndicesInner(fvals, begin, nEst, predictions, i*stride); err != nil {
			return err
		}
	}
	return nil
}

// PredictLeafIndicesCSR CSR 稀疏矩阵叶子索引预测（与引擎创建时 outputType 无关）。
func (e *NativeEngine) PredictLeafIndicesCSR(
	indptr []int, cols []int, vals []float64,
	predictions []float64,
) error {
	return e.PredictLeafIndicesRangeCSR(indptr, cols, vals, predictions, 0, e.NEstimators())
}

// PredictLeafIndicesRangeCSR 支持指定迭代区间 [beginEst, endEst) 的 CSR 叶子索引预测。
func (e *NativeEngine) PredictLeafIndicesRangeCSR(
	indptr []int, cols []int, vals []float64,
	predictions []float64,
	beginEst, endEst int,
) error {
	if e.forest == nil {
		return fmt.Errorf("native: nil forest")
	}
	nRows, err := safemath.ValidateCSR(indptr, cols, vals)
	if err != nil {
		return err
	}
	begin, nEst := normalizeEstRange(e.NEstimators(), beginEst, endEst)
	stride, ok := safemath.CheckedMulInt(e.NRawOutputGroups(), nEst)
	if !ok {
		return fmt.Errorf("native: leaf stride overflow (%d * %d)", e.NRawOutputGroups(), nEst)
	}
	needPreds, ok := safemath.CheckedMulInt(stride, nRows)
	if !ok {
		return fmt.Errorf("predictions dimensions overflow (%d * %d)", stride, nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	nf := e.NFeatures()
	if nf < 0 {
		return fmt.Errorf("native: invalid feature count %d", nf)
	}
	fvals := make([]float64, nf)
	useNaN := !e.forest.SparseMissingZero
	for i := 0; i < nRows; i++ {
		fillCSRRow(fvals, indptr[i], indptr[i+1], cols, vals, useNaN)
		if err := e.predictLeafIndicesInner(fvals, begin, nEst, predictions, i*stride); err != nil {
			return err
		}
	}
	return nil
}

// ---- 内部实现 ----

func (e *NativeEngine) predictRowTransformed(fvals []float64, nEstimators int, predictions []float64, startIndex int) error {
	var rawBuf []float64
	if e.nRawOutputGroups > e.nOutputGroups && e.transform != nil && e.outputType != TransformRaw {
		rawBuf = make([]float64, e.nRawOutputGroups)
	}
	return e.predictRowWithScratch(fvals, nEstimators, predictions, startIndex, rawBuf)
}

func (e *NativeEngine) predictRowWithScratch(
	fvals []float64,
	nEstimators int,
	predictions []float64,
	startIndex int,
	rawBuf []float64,
) error {
	if rawBuf != nil {
		e.predictInner(fvals, nEstimators, rawBuf, 0)
		return e.transform(rawBuf[:e.nRawOutputGroups], predictions, startIndex)
	}
	e.predictInner(fvals, nEstimators, predictions, startIndex)
	return e.applyTransform(predictions, predictions, startIndex)
}

// predictInner 计算单样本原始预测值（不应用变换，零堆分配）。
func (e *NativeEngine) predictInner(fvals []float64, nEstimators int, predictions []float64, startIndex int) {
	if e.compact != nil {
		e.compact.predictMarginsInto(fvals, nEstimators, predictions[startIndex:startIndex+e.nRawOutputGroups])
		return
	}
	ForestMarginsInto(e.forest, fvals, nEstimators, predictions[startIndex:startIndex+e.nRawOutputGroups])
}

// predictLeafIndicesInner 计算叶子索引（支持 IterationIndptr 与 [beginEst, beginEst+nEstimators)）。
func (e *NativeEngine) predictLeafIndicesInner(fvals []float64, beginEst, nEstimators int, predictions []float64, startIndex int) error {
	f := e.forest
	g := f.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	nResults := g * nEstimators
	for k := 0; k < nResults; k++ {
		predictions[startIndex+k] = 0.0
	}

	if len(f.IterationIndptr) > 1 {
		for i := 0; i < nEstimators; i++ {
			iter := beginEst + i
			if iter+1 >= len(f.IterationIndptr) {
				break
			}
			for ti := f.IterationIndptr[iter]; ti < f.IterationIndptr[iter+1]; ti++ {
				if ti < 0 || ti >= len(f.Trees) {
					continue
				}
				k := forestTreeClassIndex(f, ti)
				if k >= 0 && k < g {
					predictions[startIndex+k*nEstimators+i] = float64(e.leafIndexAt(ti, fvals))
				}
			}
		}
		return nil
	}

	for i := 0; i < nEstimators; i++ {
		iter := beginEst + i
		for k := 0; k < g; k++ {
			treeIdx := iter*g + k
			if treeIdx < 0 || treeIdx >= len(f.Trees) {
				continue
			}
			predictions[startIndex+k*nEstimators+i] = float64(e.leafIndexAt(treeIdx, fvals))
		}
	}
	return nil
}

func (e *NativeEngine) leafIndexAt(treeIdx int, fvals []float64) int32 {
	if e.compact != nil && treeIdx >= 0 && treeIdx < len(e.compact.trees) {
		return e.compact.trees[treeIdx].leafIndex(fvals)
	}
	return e.predictTreeIndex(&e.forest.Trees[treeIdx], fvals)
}

// applyTransform 将变换函数应用于原始预测值。
func (e *NativeEngine) applyTransform(rawPredictions []float64, output []float64, startIndex int) error {
	if e.transform == nil || e.outputType == TransformRaw {
		return nil
	}
	raw := rawPredictions[startIndex : startIndex+e.nRawOutputGroups]
	return e.transform(raw, output, startIndex)
}

func normalizeEstRange(total, begin, end int) (int, int) {
	if begin < 0 {
		begin = 0
	}
	if end <= 0 || end > total {
		end = total
	}
	if begin >= end {
		return begin, 0
	}
	return begin, end - begin
}

func fillCSRRow(fvals []float64, start, end int, cols []int, vals []float64, useNaN bool) {
	if useNaN {
		for j := range fvals {
			fvals[j] = math.NaN()
		}
	} else {
		for j := range fvals {
			fvals[j] = 0.0
		}
	}
	for j := start; j < end; j++ {
		c := cols[j]
		if c >= 0 && c < len(fvals) {
			fvals[c] = vals[j]
		}
	}
}

// ---- 单棵树推理（兼容辅助） ----

func (e *NativeEngine) predictTree(t *TreeIR, fvals []float64) float64 {
	return predictTreeScalar(t, fvals)
}

// predictTreeIndex 在单棵树上推理，返回叶子索引。
func (e *NativeEngine) predictTreeIndex(t *TreeIR, fvals []float64) int32 {
	if t == nil || t.NumNodes == 0 {
		return 0
	}
	leafRef := walkTree(t, fvals)
	if leafRef >= 0 {
		return 0
	}
	return int32(^leafRef)
}
