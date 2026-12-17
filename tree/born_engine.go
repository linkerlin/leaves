//go:build !js

// Package tree — Born 张量推理引擎（ForestIR 直读；CPU / WebGPU）。
package tree

import (
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	borncpu "github.com/born-ml/born/backend/cpu"
	"github.com/linkerlin/leaves/v2/internal/safemath"
)

// GPUPredictTimeout 显式 BornGPU Predict* 超时（与 profiling 总超时同量级）。
const GPUPredictTimeout = 8 * time.Second

var _ Engine = (*BornEngine)(nil)

// BornEngine 基于 Born 张量后端的树推理引擎，直接持有 ForestIR。
//
// 定位（GPU-O4，2026-08-22 诚实化）：**parity/兼容路径**，非加速路径——
// 本实现的张量 walk 每步回主机跑 Go 循环且树张量零缓存，实测为 Native 的
// 0.03–0.16×（见 docs/benchmark-baseline.md §再测量）。Auto 一律 Native；
// 需要实测对比时用 tree.ProfileBackend（带预算与超时守卫）。
type BornEngine struct {
	mu               sync.RWMutex
	cpuOnce          sync.Once
	closed           bool
	gpuPoisoned      atomic.Bool
	gpuWG            sync.WaitGroup
	forest           *ForestIR
	transform        TransformFn
	outputType       TransformType
	nRawOutputGroups int
	nOutputGroups    int
	cpu              *borncpu.Backend
	gpu              any // *webgpu.Backend on Windows when UseGPU 成功
	usingGPU         bool
}

// BornConfig Born 引擎配置。
type BornConfig struct {
	// UseGPU 请求 WebGPU 张量后端（仅 Windows）。experimental（GPU-O2，2026-08-22）：
	// 参考机（wgpu v0.30.x）上 BornGPU 推理计时异常（≈0 或大批量挂起，驱动层
	// vkMapMemory panic）；Auto 决策表已不再选择 BornGPU（v2.7.1）。显式使用前
	// 请先以 scripts/born_upgrade_gate 自测；初始化失败自动回落 CPU 张量。
	UseGPU bool
}

// NewBornEngine 创建 Born 推理引擎。
func NewBornEngine(forest *ForestIR, transform TransformFn, outputType TransformType, nOutputGroups int, cfg *BornConfig) (*BornEngine, error) {
	if forest == nil {
		return nil, fmt.Errorf("born: nil forest")
	}
	nRaw := forest.NumOutputGroups
	if nRaw <= 0 {
		nRaw = 1
	}
	if nOutputGroups <= 0 {
		nOutputGroups = nRaw
	}
	useGPU := cfg != nil && cfg.UseGPU
	e := &BornEngine{
		forest:           forest,
		transform:        transform,
		outputType:       outputType,
		nRawOutputGroups: nRaw,
		nOutputGroups:    nOutputGroups,
	}
	if useGPU {
		gpu, err := bornOpenWebGPU()
		if err == nil && gpu != nil {
			e.gpu = gpu
			e.usingGPU = true
			return e, nil
		}
	}
	e.ensureCPU()
	return e, nil
}

func (e *BornEngine) ensureCPU() *borncpu.Backend {
	e.cpuOnce.Do(func() {
		e.cpu = borncpu.New()
	})
	return e.cpu
}

// BornUsingGPU 引擎是否实际使用 WebGPU 张量后端。
func (e *BornEngine) BornUsingGPU() bool {
	if e == nil {
		return false
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.usingGPU && !e.closed
}

// PreferBatchDispatch 声明该引擎在批量预测时应保持整批调用而不按 16 行打散。
func (e *BornEngine) PreferBatchDispatch() bool { return true }

func (e *BornEngine) NOutputGroups() int    { return e.nOutputGroups }
func (e *BornEngine) NRawOutputGroups() int { return e.nRawOutputGroups }
func (e *BornEngine) NFeatures() int        { return e.forest.NumFeatures }
func (e *BornEngine) NEstimators() int      { return e.forest.NEstimators() }
func (e *BornEngine) NLeaves() []int        { return e.forest.NLeaves() }
func (e *BornEngine) Name() string          { return e.forest.Name }
func (e *BornEngine) Forest() *ForestIR     { return e.forest }
func (e *BornEngine) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil
	}
	e.closed = true
	gpu := e.gpu
	poisoned := e.gpuPoisoned.Load()
	e.gpu = nil
	e.usingGPU = false
	e.mu.Unlock()

	if gpu != nil {
		drained := make(chan struct{})
		go func() {
			e.gpuWG.Wait()
			close(drained)
		}()
		waitTimeout := 5 * time.Second
		if poisoned {
			waitTimeout = 200 * time.Millisecond
		}
		select {
		case <-drained:
			bornCloseWebGPU(gpu)
		case <-time.After(waitTimeout):
			// GPU 任务已卡死时不永久阻塞 Close()；留给进程生命周期回收。
			e.gpuPoisoned.Store(true)
		}
	}
	return nil
}

func (e *BornEngine) adjNEst(n int) int {
	return adjustNEstimators(e.forest, n)
}

func (e *BornEngine) PredictSingle(fvals []float64, nEstimators int) float64 {
	if e == nil || e.NOutputGroups() != 1 || e.NFeatures() > len(fvals) || e.outputType == TransformLeafIndex {
		return 0
	}
	var out [1]float64
	if err := e.Predict(fvals, nEstimators, out[:]); err != nil {
		return 0
	}
	return out[0]
}

func (e *BornEngine) Predict(fvals []float64, nEstimators int, predictions []float64) error {
	return e.PredictDense(fvals, 1, len(fvals), predictions, nEstimators)
}

func (e *BornEngine) PredictDense(vals []float64, nrows, ncols int, predictions []float64, nEstimators int) error {
	if e == nil {
		return fmt.Errorf("born: nil engine")
	}
	if nrows < 0 {
		return fmt.Errorf("born: invalid nrows %d", nrows)
	}
	if ncols <= 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("born: matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short (need %d)", needVals)
	}
	outCount := e.NOutputGroups()
	if e.outputType == TransformLeafIndex {
		nEst := e.adjNEst(nEstimators)
		var strideOK bool
		outCount, strideOK = safemath.CheckedMulInt(e.nRawOutputGroups, nEst)
		if !strideOK {
			return fmt.Errorf("born: leaf stride overflow")
		}
	}
	needPreds, ok := safemath.CheckedMulInt(outCount, nrows)
	if !ok {
		return fmt.Errorf("born: output dimensions overflow (%d * %d)", outCount, nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	if nrows == 0 {
		return nil
	}
	return e.predictGuarded(predictions[:needPreds], func(dst []float64) error {
		return e.predictDenseInner(vals, nrows, ncols, dst, nEstimators, false)
	})
}

func (e *BornEngine) PredictMarginDense(vals []float64, nrows, ncols int, predictions []float64, nEstimators int) error {
	if e == nil {
		return fmt.Errorf("born: nil engine")
	}
	if nrows < 0 {
		return fmt.Errorf("born: invalid nrows %d", nrows)
	}
	if ncols <= 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("born: matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short (need %d)", needVals)
	}
	needPreds, ok := safemath.CheckedMulInt(e.NRawOutputGroups(), nrows)
	if !ok {
		return fmt.Errorf("born: output dimensions overflow (%d * %d)", e.NRawOutputGroups(), nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	if nrows == 0 {
		return nil
	}
	return e.predictGuarded(predictions[:needPreds], func(dst []float64) error {
		return e.predictDenseInner(vals, nrows, ncols, dst, nEstimators, true)
	})
}

func (e *BornEngine) predictGuarded(dst []float64, fn func(out []float64) error) (err error) {
	e.mu.RLock()
	if e.closed {
		e.mu.RUnlock()
		return fmt.Errorf("born: engine closed")
	}
	usingGPU := e.usingGPU
	if !usingGPU {
		defer e.mu.RUnlock()
		defer func() {
			if rec := recover(); rec != nil {
				err = fmt.Errorf("born: walk panic: %v", rec)
			}
		}()
		return fn(dst)
	}
	if e.gpuPoisoned.Load() {
		e.mu.RUnlock()
		return fmt.Errorf("born: GPU backend disabled after previous timeout; use BackendNative or set LEAVES_BORN_GPU=0")
	}
	e.gpuWG.Add(1)
	e.mu.RUnlock()

	// Run GPU prediction without holding e.mu.RLock so a stalled driver never deadlocks Close().
	tmp := make([]float64, len(dst))
	done := make(chan error, 1)
	go func() {
		defer e.gpuWG.Done()
		defer func() {
			if rec := recover(); rec != nil {
				done <- fmt.Errorf("born: GPU walk panic: %v", rec)
			}
		}()
		done <- fn(tmp)
	}()
	select {
	case err := <-done:
		if err != nil {
			return err
		}
		copy(dst, tmp)
		return nil
	case <-time.After(GPUPredictTimeout):
		e.gpuPoisoned.Store(true)
		return fmt.Errorf("born: GPU predict timed out after %s; use BackendNative or set LEAVES_BORN_GPU=0", GPUPredictTimeout)
	}
}

func (e *BornEngine) predictDenseInner(vals []float64, nrows, ncols int, predictions []float64, nEstimators int, rawOnly bool) error {
	nEst := e.adjNEst(nEstimators)
	if !rawOnly && e.outputType == TransformLeafIndex {
		g := e.nRawOutputGroups
		stride := g * nEst
		if len(predictions) < stride*nrows {
			return fmt.Errorf("predictions slice too short")
		}
		for i := 0; i < nrows; i++ {
			fv := vals[i*ncols : (i+1)*ncols]
			if err := e.predictLeafIndicesRow(fv, nEst, predictions, i*stride); err != nil {
				return err
			}
		}
		return nil
	}
	margins, err := e.bornMargins(vals, nrows, ncols, nEst)
	if err != nil {
		return err
	}
	if rawOnly {
		g := e.nRawOutputGroups
		for i := 0; i < nrows; i++ {
			copy(predictions[i*g:(i+1)*g], margins[i])
		}
		return nil
	}
	nOut := e.nOutputGroups
	nRaw := e.nRawOutputGroups
	if nRaw == nOut {
		for i := 0; i < nrows; i++ {
			off := i * nOut
			copy(predictions[off:off+nOut], margins[i])
			if err := e.applyTransform(predictions, off); err != nil {
				return err
			}
		}
		return nil
	}
	var stackRaw [16]float64
	var rawBuf []float64
	if nRaw <= len(stackRaw) {
		rawBuf = stackRaw[:nRaw]
	} else {
		rawBuf = make([]float64, nRaw)
	}
	for i := 0; i < nrows; i++ {
		copy(rawBuf, margins[i])
		if e.transform != nil && e.outputType != TransformRaw {
			if err := e.transform(rawBuf, predictions, i*nOut); err != nil {
				return err
			}
		} else {
			copy(predictions[i*nOut:(i+1)*nOut], rawBuf[:nOut])
		}
	}
	return nil
}

func (e *BornEngine) PredictCSR(indptr, cols []int, vals, predictions []float64, nEstimators int) error {
	if e == nil {
		return fmt.Errorf("born: nil engine")
	}
	nRows, err := safemath.ValidateCSR(indptr, cols, vals)
	if err != nil {
		return err
	}
	outCount := e.NOutputGroups()
	if e.outputType == TransformLeafIndex {
		nEst := e.adjNEst(nEstimators)
		var ok bool
		outCount, ok = safemath.CheckedMulInt(e.nRawOutputGroups, nEst)
		if !ok {
			return fmt.Errorf("born: leaf stride overflow")
		}
	}
	needPreds, ok := safemath.CheckedMulInt(outCount, nRows)
	if !ok {
		return fmt.Errorf("born: output dimensions overflow (%d * %d)", outCount, nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short")
	}
	if nRows == 0 {
		return nil
	}
	dense, nf, err := e.csrToDense(indptr, cols, vals, nRows)
	if err != nil {
		return err
	}
	return e.PredictDense(dense, nRows, nf, predictions, nEstimators)
}

func (e *BornEngine) PredictMarginCSR(indptr, cols []int, vals, predictions []float64, nEstimators int) error {
	if e == nil {
		return fmt.Errorf("born: nil engine")
	}
	nRows, err := safemath.ValidateCSR(indptr, cols, vals)
	if err != nil {
		return err
	}
	needPreds, ok := safemath.CheckedMulInt(e.NRawOutputGroups(), nRows)
	if !ok {
		return fmt.Errorf("born: output dimensions overflow (%d * %d)", e.NRawOutputGroups(), nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short")
	}
	if nRows == 0 {
		return nil
	}
	dense, nf, err := e.csrToDense(indptr, cols, vals, nRows)
	if err != nil {
		return err
	}
	return e.PredictMarginDense(dense, nRows, nf, predictions, nEstimators)
}

func (e *BornEngine) csrToDense(indptr, cols []int, vals []float64, nRows int) ([]float64, int, error) {
	nf := e.NFeatures()
	if nf <= 0 {
		nf = 1
	}
	total, ok := safemath.CheckedMulInt(nRows, nf)
	if !ok {
		return nil, 0, fmt.Errorf("born: csr dense expansion overflow (%d * %d)", nRows, nf)
	}
	dense := make([]float64, total)
	useNaN := e.forest == nil || !e.forest.SparseMissingZero
	for i := 0; i < nRows; i++ {
		fillCSRRow(dense[i*nf:(i+1)*nf], indptr[i], indptr[i+1], cols, vals, useNaN)
	}
	return dense, nf, nil
}

func (e *BornEngine) PredictLeafIndicesDense(vals []float64, nrows, ncols int, predictions []float64) error {
	if e == nil {
		return fmt.Errorf("born: nil engine")
	}
	if nrows < 0 {
		return fmt.Errorf("born: invalid nrows %d", nrows)
	}
	if ncols <= 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := safemath.CheckedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("born: matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short (need %d)", needVals)
	}
	nEst := e.NEstimators()
	stride, ok := safemath.CheckedMulInt(e.nRawOutputGroups, nEst)
	if !ok {
		return fmt.Errorf("born: leaf stride overflow")
	}
	needPreds, ok := safemath.CheckedMulInt(stride, nrows)
	if !ok {
		return fmt.Errorf("born: output dimensions overflow (%d * %d)", stride, nrows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short")
	}
	if nrows == 0 {
		return nil
	}
	return e.predictGuarded(predictions[:needPreds], func(dst []float64) error {
		for i := 0; i < nrows; i++ {
			fv := vals[i*ncols : (i+1)*ncols]
			if err := e.predictLeafIndicesRow(fv, nEst, dst, i*stride); err != nil {
				return err
			}
		}
		return nil
	})
}

func (e *BornEngine) PredictLeafIndicesCSR(indptr, cols []int, vals, predictions []float64) error {
	if e == nil {
		return fmt.Errorf("born: nil engine")
	}
	nRows, err := safemath.ValidateCSR(indptr, cols, vals)
	if err != nil {
		return err
	}
	nEst := e.NEstimators()
	stride, ok := safemath.CheckedMulInt(e.nRawOutputGroups, nEst)
	if !ok {
		return fmt.Errorf("born: leaf stride overflow")
	}
	needPreds, ok := safemath.CheckedMulInt(stride, nRows)
	if !ok {
		return fmt.Errorf("born: output dimensions overflow (%d * %d)", stride, nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short")
	}
	if nRows == 0 {
		return nil
	}
	dense, nf, err := e.csrToDense(indptr, cols, vals, nRows)
	if err != nil {
		return err
	}
	return e.PredictLeafIndicesDense(dense, nRows, nf, predictions)
}

func (e *BornEngine) predictLeafIndicesRow(fvals []float64, nEst int, predictions []float64, start int) error {
	f := e.forest
	g := f.NumOutputGroups
	if g <= 0 {
		g = 1
	}
	nResults := g * nEst
	for k := 0; k < nResults; k++ {
		predictions[start+k] = 0
	}
	leafIndexFor := func(treeIdx int) float64 {
		t := &f.Trees[treeIdx]
		if t.NumNodes == 0 {
			return 0
		}
		var leaf int32
		if treeNeedsBornWalk(t) {
			leaf = walkTree(t, fvals)
		} else {
			leaf = e.bornWalkTreeBatch1(fvals, t)
		}
		if leaf < 0 {
			return float64(int(^leaf))
		}
		return 0
	}
	if len(f.IterationIndptr) > 1 {
		for i := 0; i < nEst; i++ {
			if i+1 >= len(f.IterationIndptr) {
				break
			}
			for ti := f.IterationIndptr[i]; ti < f.IterationIndptr[i+1]; ti++ {
				if ti < 0 || ti >= len(f.Trees) {
					continue
				}
				k := forestTreeClassIndex(f, ti)
				if k >= 0 && k < g {
					predictions[start+k*nEst+i] = leafIndexFor(ti)
				}
			}
		}
		return nil
	}
	for i := 0; i < nEst; i++ {
		for k := 0; k < g; k++ {
			treeIdx := i*g + k
			if treeIdx >= len(f.Trees) {
				continue
			}
			predictions[start+k*nEst+i] = leafIndexFor(treeIdx)
		}
	}
	return nil
}

func (e *BornEngine) bornWalkTreeBatch1(fvals []float64, t *TreeIR) int32 {
	return e.bornWalkTreeBatch(fvals, 1, len(fvals), t)[0]
}

func (e *BornEngine) applyTransform(predictions []float64, startIndex int) error {
	if e.transform == nil || e.outputType == TransformRaw {
		return nil
	}
	raw := predictions[startIndex : startIndex+e.nRawOutputGroups]
	return e.transform(raw, predictions, startIndex)
}
