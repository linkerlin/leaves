package model

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/linkerlin/leaves/v2/internal/safemath"
	"github.com/linkerlin/leaves/v2/predict"
)

// marginEngine 支持 raw margin 预测的后端（跳过 objective transform）。
type marginEngine interface {
	PredictMarginDense(vals []float64, nrows, ncols int, predictions []float64, nEstimators int) error
	PredictMarginCSR(indptr []int, cols []int, vals []float64, predictions []float64, nEstimators int) error
}

// leafRangeEngine 支持指定 [beginEst, endEst) 迭代区间叶子索引预测的后端。
type leafRangeEngine interface {
	PredictLeafIndicesRangeDense(vals []float64, nrows, ncols int, predictions []float64, beginEst, endEst int) error
	PredictLeafIndicesRangeCSR(indptr []int, cols []int, vals []float64, predictions []float64, beginEst, endEst int) error
}

// PredictWithRequest 按统一 Request 语义执行批量预测。
func (e *Ensemble) PredictWithRequest(req predict.Request, out []float64) error {
	s, err := e.acquire()
	if err != nil {
		return err
	}
	defer e.unpin(s)

	eng := s.eng
	nRows, nCols, err := matrixShape(req.Matrix)
	if err != nil {
		return err
	}

	if isContribOutput(req.Output) {
		var f *treeForestRef
		if fs, ok := eng.(forestSource); ok && fs.Forest() != nil {
			f = &treeForestRef{}
		}
		if f == nil {
			return fmt.Errorf("output %d requires tree model", req.Output)
		}
		nGroups := eng.NRawOutputGroups()
		if nGroups <= 0 {
			nGroups = 1
		}
		nFeat := eng.NFeatures()
		need, ok := contribOutputLen(nRows, nFeat, nGroups, req.Output)
		if !ok {
			return fmt.Errorf("contribution output dimensions overflow")
		}
		if len(out) < need {
			return fmt.Errorf("output slice too short (need %d)", need)
		}
		return e.predictContribWithEngine(eng, req, out, nRows, nFeat, nGroups)
	}

	beginEst, endEst, nEst := iterBoundsFromRequest(eng, req)

	switch req.Output {
	case predict.OutputLeaf:
		nRaw := eng.NRawOutputGroups()
		if nRaw <= 0 {
			nRaw = 1
		}
		nEstOut := nEst
		if nEstOut <= 0 {
			nEstOut = eng.NEstimators()
		}
		stride, ok := safemath.CheckedMulInt(nRaw, nEstOut)
		if !ok {
			return fmt.Errorf("leaf stride overflow")
		}
		need, ok := safemath.CheckedMulInt(stride, nRows)
		if !ok {
			return fmt.Errorf("output dimensions overflow")
		}
		if len(out) < need {
			return fmt.Errorf("output slice too short (need %d)", need)
		}
		return predictLeaf(eng, req, out, nRows, nCols, beginEst, endEst)
	case predict.OutputMargin:
		nOut := eng.NRawOutputGroups()
		need, ok := safemath.CheckedMulInt(nOut, nRows)
		if !ok {
			return fmt.Errorf("output dimensions overflow")
		}
		if len(out) < need {
			return fmt.Errorf("output slice too short (need %d)", need)
		}
		return predictMargin(eng, req, out, nRows, nCols, nEst)
	default:
		if req.IterRange.Begin > 0 {
			return fmt.Errorf("OutputValue does not support non-zero IterRange.Begin=%d", req.IterRange.Begin)
		}
		nOut := eng.NOutputGroups()
		need, ok := safemath.CheckedMulInt(nOut, nRows)
		if !ok {
			return fmt.Errorf("output dimensions overflow")
		}
		if len(out) < need {
			return fmt.Errorf("output slice too short (need %d)", need)
		}
		return predictValueWithEngine(eng, req, out, nRows, nCols, nEst)
	}
}

type treeForestRef struct{}

func predictValueWithEngine(eng predict.Engine, req predict.Request, out []float64, nRows, nCols, nEst int) error {
	switch m := req.Matrix.(type) {
	case predict.DenseMatrix:
		if err := predictDenseDispatch(eng, m.Values, nRows, nCols, out, nEst, 0); err != nil {
			return err
		}
		return nil
	case predict.CSRMatrix:
		return eng.PredictCSR(m.Indptr, m.Cols, m.Values, out, nEst)
	default:
		return fmt.Errorf("unsupported matrix kind")
	}
}

func predictDenseDispatch(eng predict.Engine, vals []float64, nrows, ncols int, predictions []float64, nEstimators, nThreads int) error {
	nOut := eng.NOutputGroups()
	nf := eng.NFeatures()
	if nrows < 0 {
		return fmt.Errorf("invalid nrows %d", nrows)
	}
	if ncols <= 0 || nf > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short (need at least %d)", needVals)
	}
	needPreds, ok := safemath.CheckedMulInt(nOut, nrows)
	if !ok {
		return fmt.Errorf("output dimensions overflow (%d * %d)", nOut, nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	if nrows == 0 {
		return nil
	}
	if bp, ok := eng.(batchPreferredEngine); ok && bp.PreferBatchDispatch() {
		return eng.PredictDense(vals, nrows, ncols, predictions, nEstimators)
	}
	if nrows <= BatchSize || nThreads <= 1 {
		return eng.PredictDense(vals, nrows, ncols, predictions, nEstimators)
	}
	maxProcs := runtime.GOMAXPROCS(0)
	if nThreads > maxProcs {
		nThreads = maxProcs
	}
	nBatches := (nrows + BatchSize - 1) / BatchSize
	if nThreads > nBatches {
		nThreads = nBatches
	}
	if nThreads <= 1 {
		return eng.PredictDense(vals, nrows, ncols, predictions, nEstimators)
	}
	chunk := (nrows + nThreads - 1) / nThreads
	var (
		wg      sync.WaitGroup
		errMu   sync.Mutex
		firstEr error
	)
	for start := 0; start < nrows; start += chunk {
		end := start + chunk
		if end > nrows {
			end = nrows
		}
		wg.Add(1)
		sRow, eRow := start, end
		go func() {
			defer wg.Done()
			if err := eng.PredictDense(
				vals[sRow*ncols:eRow*ncols],
				eRow-sRow,
				ncols,
				predictions[sRow*nOut:eRow*nOut],
				nEstimators,
			); err != nil {
				errMu.Lock()
				if firstEr == nil {
					firstEr = err
				}
				errMu.Unlock()
			}
		}()
	}
	wg.Wait()
	return firstEr
}

func predictMargin(eng predict.Engine, req predict.Request, out []float64, nRows, nCols, nEst int) error {
	if req.IterRange.Begin > 0 {
		return fmt.Errorf("OutputMargin does not support non-zero IterRange.Begin=%d", req.IterRange.Begin)
	}
	me, ok := eng.(marginEngine)
	if !ok {
		return fmt.Errorf("engine does not support margin prediction")
	}
	switch m := req.Matrix.(type) {
	case predict.DenseMatrix:
		return me.PredictMarginDense(m.Values, nRows, nCols, out, nEst)
	case predict.CSRMatrix:
		return me.PredictMarginCSR(m.Indptr, m.Cols, m.Values, out, nEst)
	default:
		return fmt.Errorf("unsupported matrix kind")
	}
}

func predictLeaf(eng predict.Engine, req predict.Request, out []float64, nRows, nCols, beginEst, endEst int) error {
	if lre, ok := eng.(leafRangeEngine); ok {
		switch m := req.Matrix.(type) {
		case predict.DenseMatrix:
			return lre.PredictLeafIndicesRangeDense(m.Values, nRows, nCols, out, beginEst, endEst)
		case predict.CSRMatrix:
			return lre.PredictLeafIndicesRangeCSR(m.Indptr, m.Cols, m.Values, out, beginEst, endEst)
		default:
			return fmt.Errorf("unsupported matrix kind")
		}
	}
	if beginEst > 0 || (endEst > 0 && endEst < eng.NEstimators()) {
		return fmt.Errorf("engine does not support partial IterRange for leaf indices")
	}
	switch m := req.Matrix.(type) {
	case predict.DenseMatrix:
		return eng.PredictLeafIndicesDense(m.Values, nRows, nCols, out)
	case predict.CSRMatrix:
		return eng.PredictLeafIndicesCSR(m.Indptr, m.Cols, m.Values, out)
	default:
		return fmt.Errorf("unsupported matrix kind")
	}
}

func matrixShape(m predict.Matrix) (nRows, nCols int, err error) {
	switch dm := m.(type) {
	case predict.DenseMatrix:
		if dm.Rows <= 0 || dm.Cols <= 0 {
			return 0, 0, fmt.Errorf("invalid dense matrix shape")
		}
		return dm.Rows, dm.Cols, nil
	case predict.CSRMatrix:
		nRows = len(dm.Indptr) - 1
		if nRows < 0 {
			return 0, 0, fmt.Errorf("invalid csr indptr")
		}
		return nRows, eColsFromCSR(dm), nil
	default:
		return 0, 0, fmt.Errorf("unknown matrix type")
	}
}

func eColsFromCSR(m predict.CSRMatrix) int {
	maxCol := 0
	for _, c := range m.Cols {
		if c+1 > maxCol {
			maxCol = c + 1
		}
	}
	return maxCol
}

func iterBoundsFromRequest(eng predict.Engine, req predict.Request) (beginEst, endEst, nEst int) {
	total := eng.NEstimators()
	if req.NEstimators > 0 {
		n := req.NEstimators
		if n > total {
			n = total
		}
		return 0, n, n
	}
	if req.IterRange.End > req.IterRange.Begin {
		b := req.IterRange.Begin
		if b < 0 {
			b = 0
		}
		end := req.IterRange.End
		if end > total {
			end = total
		}
		if b >= end {
			return b, b, 0
		}
		return b, end, end - b
	}
	return 0, total, 0
}
