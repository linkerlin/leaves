package linear

import (
	"fmt"
	"math"

	"github.com/linkerlin/leaves/v2/internal/safemath"
	"github.com/linkerlin/leaves/v2/predict"
	"github.com/linkerlin/leaves/v2/tree"
)

// 编译期检查：NativeEngine 实现 predict.Engine。
var _ predict.Engine = (*NativeEngine)(nil)

// NativeEngine 纯 Go 线性模型推理引擎。
type NativeEngine struct {
	linear        *LinearIR
	transform     tree.TransformFn
	outputType    tree.TransformType
	nOutputGroups int
}

// NewNativeEngine 创建线性推理引擎。
func NewNativeEngine(lin *LinearIR, transform tree.TransformFn, outputType tree.TransformType, nOutputGroups int) *NativeEngine {
	if nOutputGroups <= 0 && lin != nil {
		nOutputGroups = lin.NumOutputGroups
	}
	if nOutputGroups <= 0 {
		nOutputGroups = 1
	}
	return &NativeEngine{
		linear:        lin,
		transform:     transform,
		outputType:    outputType,
		nOutputGroups: nOutputGroups,
	}
}

func (e *NativeEngine) predictRaw(fvals []float64, predictions []float64, startIndex int) {
	lin := e.linear
	g := lin.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	nf := lin.NumFeatures
	biasOff := nf * g

	for k := 0; k < g; k++ {
		sum := lin.BaseScore
		if biasOff+k < len(lin.Weights) {
			sum += lin.Weights[biasOff+k]
		}
		for i := 0; i < nf && i < len(fvals); i++ {
			v := fvals[i]
			if math.IsNaN(v) || math.IsInf(v, 0) {
				continue
			}
			idx := g*i + k
			if idx < len(lin.Weights) {
				sum += v * lin.Weights[idx]
			}
		}
		predictions[startIndex+k] = sum
	}
}

// predictRawCSR computes O(nnz) sparse linear dot product without allocating a dense row.
func (e *NativeEngine) predictRawCSR(cols []int, vals []float64, start, end int, predictions []float64, startIndex int) {
	lin := e.linear
	g := lin.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	nf := lin.NumFeatures
	biasOff := nf * g

	for k := 0; k < g; k++ {
		sum := lin.BaseScore
		if biasOff+k < len(lin.Weights) {
			sum += lin.Weights[biasOff+k]
		}
		predictions[startIndex+k] = sum
	}
	for j := start; j < end; j++ {
		c := cols[j]
		if c < 0 || c >= nf {
			continue
		}
		v := vals[j]
		if v == 0 || math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		base := g * c
		for k := 0; k < g; k++ {
			if base+k < len(lin.Weights) {
				predictions[startIndex+k] += v * lin.Weights[base+k]
			}
		}
	}
}

func (e *NativeEngine) applyTransform(raw []float64, predictions []float64, startIndex int) error {
	if e.transform == nil || e.outputType == tree.TransformRaw {
		return nil
	}
	return e.transform(raw, predictions, startIndex)
}

func (e *NativeEngine) PredictSingle(fvals []float64, nEstimators int) float64 {
	if e.linear == nil || e.NOutputGroups() != 1 || e.NFeatures() > len(fvals) {
		return 0.0
	}
	var out [1]float64
	if err := e.Predict(fvals, nEstimators, out[:]); err != nil {
		return 0.0
	}
	return out[0]
}

func (e *NativeEngine) Predict(fvals []float64, nEstimators int, predictions []float64) error {
	if e == nil || e.linear == nil {
		return fmt.Errorf("linear: nil model")
	}
	if len(predictions) < e.NOutputGroups() {
		return fmt.Errorf("predictions slice too short")
	}
	if e.NFeatures() > len(fvals) {
		return fmt.Errorf("incorrect number of features")
	}
	nRaw := e.NRawOutputGroups()
	nOut := e.NOutputGroups()
	if nRaw > nOut {
		raw := make([]float64, nRaw)
		e.predictRaw(fvals, raw, 0)
		if e.transform != nil && e.outputType != tree.TransformRaw {
			return e.applyTransform(raw, predictions, 0)
		}
		copy(predictions[:nOut], raw[:nOut])
		return nil
	}
	e.predictRaw(fvals, predictions, 0)
	return e.applyTransform(predictions[:nRaw], predictions, 0)
}

func (e *NativeEngine) PredictDense(
	vals []float64, nrows int, ncols int,
	predictions []float64,
	nEstimators int,
) error {
	if e == nil || e.linear == nil {
		return fmt.Errorf("linear: nil model")
	}
	if nrows < 0 {
		return fmt.Errorf("invalid nrows %d", nrows)
	}
	if ncols <= 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("linear: matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short")
	}
	g := e.NOutputGroups()
	needPreds, ok := safemath.CheckedMulInt(g, nrows)
	if !ok {
		return fmt.Errorf("linear: output dimensions overflow (%d * %d)", g, nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short")
	}
	if nrows == 0 {
		return nil
	}
	nRaw := e.NRawOutputGroups()
	var rawBuf []float64
	if nRaw > g {
		rawBuf = make([]float64, nRaw)
	}
	for i := 0; i < nrows; i++ {
		fvals := vals[i*ncols : (i+1)*ncols]
		start := i * g
		if rawBuf != nil {
			e.predictRaw(fvals, rawBuf, 0)
			if e.transform != nil && e.outputType != tree.TransformRaw {
				if err := e.applyTransform(rawBuf, predictions, start); err != nil {
					return err
				}
			} else {
				copy(predictions[start:start+g], rawBuf[:g])
			}
			continue
		}
		e.predictRaw(fvals, predictions, start)
		if err := e.applyTransform(predictions[start:start+nRaw], predictions, start); err != nil {
			return err
		}
	}
	return nil
}

func (e *NativeEngine) PredictMarginDense(
	vals []float64, nrows int, ncols int,
	predictions []float64,
	nEstimators int,
) error {
	if e == nil || e.linear == nil {
		return fmt.Errorf("linear: nil model")
	}
	if nrows < 0 {
		return fmt.Errorf("invalid nrows %d", nrows)
	}
	if ncols <= 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("linear: matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short")
	}
	g := e.NRawOutputGroups()
	needPreds, ok := safemath.CheckedMulInt(g, nrows)
	if !ok {
		return fmt.Errorf("linear: output dimensions overflow (%d * %d)", g, nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short")
	}
	for i := 0; i < nrows; i++ {
		fvals := vals[i*ncols : (i+1)*ncols]
		e.predictRaw(fvals, predictions, i*g)
	}
	return nil
}

func validateCSR(indptr, cols []int, vals []float64) (int, error) {
	return safemath.ValidateCSR(indptr, cols, vals)
}

func (e *NativeEngine) PredictCSR(
	indptr []int, cols []int, vals []float64,
	predictions []float64,
	nEstimators int,
) error {
	if e == nil || e.linear == nil {
		return fmt.Errorf("linear: nil model")
	}
	nRows, err := validateCSR(indptr, cols, vals)
	if err != nil {
		return err
	}
	g := e.NOutputGroups()
	needPreds, ok := safemath.CheckedMulInt(g, nRows)
	if !ok {
		return fmt.Errorf("linear: output dimensions overflow (%d * %d)", g, nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short")
	}
	nRaw := e.NRawOutputGroups()
	var rawBuf []float64
	if nRaw > g {
		rawBuf = make([]float64, nRaw)
	}
	for i := 0; i < nRows; i++ {
		start, end := indptr[i], indptr[i+1]
		idx := i * g
		if rawBuf != nil {
			e.predictRawCSR(cols, vals, start, end, rawBuf, 0)
			if e.transform != nil && e.outputType != tree.TransformRaw {
				if err := e.applyTransform(rawBuf, predictions, idx); err != nil {
					return err
				}
			} else {
				copy(predictions[idx:idx+g], rawBuf[:g])
			}
			continue
		}
		e.predictRawCSR(cols, vals, start, end, predictions, idx)
		if err := e.applyTransform(predictions[idx:idx+nRaw], predictions, idx); err != nil {
			return err
		}
	}
	return nil
}

func (e *NativeEngine) PredictMarginCSR(
	indptr []int, cols []int, vals []float64,
	predictions []float64,
	nEstimators int,
) error {
	if e == nil || e.linear == nil {
		return fmt.Errorf("linear: nil model")
	}
	nRows, err := validateCSR(indptr, cols, vals)
	if err != nil {
		return err
	}
	g := e.NRawOutputGroups()
	needPreds, ok := safemath.CheckedMulInt(g, nRows)
	if !ok {
		return fmt.Errorf("linear: output dimensions overflow (%d * %d)", g, nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short")
	}
	for i := 0; i < nRows; i++ {
		e.predictRawCSR(cols, vals, indptr[i], indptr[i+1], predictions, i*g)
	}
	return nil
}

func (e *NativeEngine) PredictLeafIndicesDense(
	vals []float64, nrows int, ncols int,
	predictions []float64,
) error {
	return fmt.Errorf("gblinear does not support leaf index prediction")
}

func (e *NativeEngine) PredictLeafIndicesCSR(
	indptr []int, cols []int, vals []float64,
	predictions []float64,
) error {
	return fmt.Errorf("gblinear does not support leaf index prediction")
}

func (e *NativeEngine) NOutputGroups() int {
	if e == nil {
		return 0
	}
	return e.nOutputGroups
}
func (e *NativeEngine) NRawOutputGroups() int {
	if e == nil || e.linear == nil {
		return 0
	}
	return e.linear.NumOutputGroups
}
func (e *NativeEngine) NFeatures() int {
	if e == nil || e.linear == nil {
		return 0
	}
	return e.linear.NumFeatures
}
func (e *NativeEngine) NEstimators() int { return 1 }
func (e *NativeEngine) NLeaves() []int   { return nil }
func (e *NativeEngine) Name() string {
	if e != nil && e.linear != nil && e.linear.Name != "" {
		return e.linear.Name
	}
	return "xgboost.gblinear"
}
func (e *NativeEngine) Close() error { return nil }
