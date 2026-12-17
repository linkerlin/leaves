// Package model 提供基于 tree.Engine 的统一模型封装。
// 这是 leaves v1.0 的推荐 API——使用 tree.Engine 作为可插拔后端。
// 根包中的旧 Ensemble 类型在 v1.0 之前仍可用，通过类型别名保持兼容。
package model

import (
	"errors"
	"fmt"
	"reflect"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/linkerlin/leaves/v2/internal/safemath"
	"github.com/linkerlin/leaves/v2/predict"
)

// ErrEnsembleClosed is returned when a publish or predict runs after Close.
var ErrEnsembleClosed = errors.New("model: ensemble closed")

// PublishedError means next is already the installed engine and closing the
// previous engine failed. Callers must not close next again.
type PublishedError struct {
	CloseErr error
}

func (e *PublishedError) Error() string {
	return fmt.Sprintf("model: new engine is published, previous engine close failed: %v", e.CloseErr)
}

func (e *PublishedError) Unwrap() error { return e.CloseErr }

// BatchSize 并行批预测的最小分批阈值。
const BatchSize = 16

type engineSlot struct {
	eng         predict.Engine
	refs        atomic.Int64
	retired     atomic.Bool
	detached    atomic.Bool
	closeOnce   sync.Once
	drainedOnce sync.Once
	drained     chan struct{}
	closeErr    atomic.Pointer[error]
}

func newEngineSlot(eng predict.Engine) *engineSlot {
	return &engineSlot{
		eng:     eng,
		drained: make(chan struct{}),
	}
}

func (s *engineSlot) finishRetired() error {
	s.closeOnce.Do(func() {
		if s.eng != nil && !s.detached.Load() {
			if err := s.eng.Close(); err != nil {
				s.closeErr.Store(&err)
			}
		}
	})
	if s.drained != nil {
		s.drainedOnce.Do(func() {
			close(s.drained)
		})
	}
	if p := s.closeErr.Load(); p != nil {
		return *p
	}
	return nil
}

func (s *engineSlot) release() error {
	if s.refs.Add(-1) == 0 && s.retired.Load() {
		return s.finishRetired()
	}
	return nil
}

type batchPreferredEngine interface {
	PreferBatchDispatch() bool
}

// Ensemble 基于 predict.Engine 的统一模型封装。
// 提供并发安全的 PredictSingle / Predict / PredictDense / PredictCSR 及零停机 Reload。
type Ensemble struct {
	slot     atomic.Pointer[engineSlot]
	pubMu    sync.Mutex
	reloadMu sync.Mutex
	closed   atomic.Bool
	closeErr atomic.Pointer[error]
}

// NewEnsemble 用 predict.Engine 创建 Ensemble。
func NewEnsemble(engine predict.Engine) *Ensemble {
	e := &Ensemble{}
	if engine != nil {
		e.slot.Store(newEngineSlot(engine))
	}
	return e
}

func (e *Ensemble) noteCloseErr(err error) {
	if e == nil || err == nil {
		return
	}
	e.closeErr.CompareAndSwap(nil, &err)
}

func (e *Ensemble) unpin(s *engineSlot) {
	if s == nil {
		return
	}
	e.noteCloseErr(s.release())
}

func (e *Ensemble) acquire() (*engineSlot, error) {
	if e == nil {
		return nil, fmt.Errorf("model: nil ensemble")
	}
	for {
		if e.closed.Load() {
			return nil, ErrEnsembleClosed
		}
		s := e.slot.Load()
		if s == nil || s.eng == nil {
			return nil, fmt.Errorf("model: nil or closed ensemble")
		}
		if s.retired.Load() {
			// This load observed a slot that publish already replaced.
			// Retry when the pointer has moved. A slot retired in place,
			// with the pointer unchanged, is not a live engine.
			runtime.Gosched()
			if e.slot.Load() == s {
				return nil, fmt.Errorf("model: nil or closed ensemble")
			}
			continue
		}
		s.refs.Add(1)
		// Re-check after incrementing refs so a concurrent retire cannot
		// close the engine before this reference is visible.
		if !s.retired.Load() && !e.closed.Load() && e.slot.Load() == s {
			return s, nil
		}
		e.noteCloseErr(s.release())
		runtime.Gosched()
	}
}

func retireSlot(old *engineSlot) error {
	if old == nil || old.eng == nil {
		return nil
	}
	old.retired.Store(true)
	if old.refs.Load() == 0 {
		return old.finishRetired()
	}
	return nil
}

func checkedMulInt(a, b int) (int, bool) {
	return safemath.CheckedMulInt(a, b)
}

// ---- 预测 API ----

// PredictSingle 单样本单输出预测。
func (e *Ensemble) PredictSingle(fvals []float64, nEstimators int) float64 {
	s, err := e.acquire()
	if err != nil {
		return 0
	}
	defer e.unpin(s)
	return s.eng.PredictSingle(fvals, nEstimators)
}

// Predict 单样本预测（支持多输出）。
func (e *Ensemble) Predict(fvals []float64, nEstimators int, predictions []float64) error {
	s, err := e.acquire()
	if err != nil {
		return err
	}
	defer e.unpin(s)
	return s.eng.Predict(fvals, nEstimators, predictions)
}

// PredictDense 稠密矩阵批量预测。
// nThreads 控制并发数（0=单线程，>GOMAXPROCS=自动调整）。
func (e *Ensemble) PredictDense(
	vals []float64, nrows int, ncols int,
	predictions []float64,
	nEstimators int,
	nThreads int,
) error {
	s, err := e.acquire()
	if err != nil {
		return err
	}
	defer e.unpin(s)

	eng := s.eng
	nOut := eng.NOutputGroups()
	nf := eng.NFeatures()

	if nrows < 0 {
		return fmt.Errorf("invalid nrows %d", nrows)
	}
	if ncols <= 0 || nf > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	needVals, ok := checkedMulInt(nrows, ncols)
	if !ok {
		return fmt.Errorf("matrix dimensions overflow (%d * %d)", nrows, ncols)
	}
	if len(vals) < needVals {
		return fmt.Errorf("vals slice too short (need at least %d)", needVals)
	}
	needPreds, ok := checkedMulInt(nOut, nrows)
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

// PredictCSR CSR 稀疏矩阵批量预测。
// 始终委托引擎 CSR 实现（保证缺失语义正确）。
func (e *Ensemble) PredictCSR(
	indptr []int, cols []int, vals []float64,
	predictions []float64,
	nEstimators int,
	nThreads int,
) error {
	s, err := e.acquire()
	if err != nil {
		return err
	}
	defer e.unpin(s)

	if len(indptr) == 0 {
		return fmt.Errorf("invalid csr indptr: empty")
	}
	if len(cols) != len(vals) {
		return fmt.Errorf("csr cols (%d) != vals (%d)", len(cols), len(vals))
	}
	nRows := len(indptr) - 1
	needPreds, ok := checkedMulInt(s.eng.NOutputGroups(), nRows)
	if !ok {
		return fmt.Errorf("csr output dimensions overflow (%d * %d)", s.eng.NOutputGroups(), nRows)
	}
	if len(predictions) < needPreds {
		return fmt.Errorf("predictions slice too short (need at least %d)", needPreds)
	}
	_ = nThreads
	return s.eng.PredictCSR(indptr, cols, vals, predictions, nEstimators)
}

// ---- 元数据查询 ----

// NEstimators 每组估计器数量。
func (e *Ensemble) NEstimators() int {
	s, err := e.acquire()
	if err != nil {
		return 0
	}
	defer e.unpin(s)
	return s.eng.NEstimators()
}

// NRawOutputGroups 原始输出维度。
func (e *Ensemble) NRawOutputGroups() int {
	s, err := e.acquire()
	if err != nil {
		return 0
	}
	defer e.unpin(s)
	return s.eng.NRawOutputGroups()
}

// NOutputGroups 变换后输出维度。
func (e *Ensemble) NOutputGroups() int {
	s, err := e.acquire()
	if err != nil {
		return 0
	}
	defer e.unpin(s)
	return s.eng.NOutputGroups()
}

// NFeatures 输入特征数。
func (e *Ensemble) NFeatures() int {
	s, err := e.acquire()
	if err != nil {
		return 0
	}
	defer e.unpin(s)
	return s.eng.NFeatures()
}

// NLeaves 每棵树叶子数。
func (e *Ensemble) NLeaves() []int {
	s, err := e.acquire()
	if err != nil {
		return nil
	}
	defer e.unpin(s)
	src := s.eng.NLeaves()
	out := make([]int, len(src))
	copy(out, src)
	return out
}

// Name 模型名称。
func (e *Ensemble) Name() string {
	s, err := e.acquire()
	if err != nil {
		return ""
	}
	defer e.unpin(s)
	return s.eng.Name()
}

// Engine 返回当前安装的引擎，不增加引用。
// 返回值在并发的 ReplaceEngine 或 Close 之后可能已被关闭。跨过这两次调用使用引擎时用 Use。
func (e *Ensemble) Engine() predict.Engine {
	if e == nil || e.closed.Load() {
		return nil
	}
	s := e.slot.Load()
	if s == nil || s.retired.Load() {
		return nil
	}
	return s.eng
}

// Use 在引擎被钉住期间调用 fn。fn 返回后引用才释放，期间的替换不会关闭这次调用看到的引擎。
func (e *Ensemble) Use(fn func(predict.Engine) error) error {
	if fn == nil {
		return fmt.Errorf("model: nil engine callback")
	}
	s, err := e.acquire()
	if err != nil {
		return err
	}
	defer e.unpin(s)
	return fn(s.eng)
}

func sameEngine(a, b predict.Engine) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	ta, tb := reflect.TypeOf(a), reflect.TypeOf(b)
	if ta != tb || !ta.Comparable() {
		return false
	}
	return a == b
}

// publishLocked 安装 next。调用方必须持有 pubMu。
// 已安装的同一个引擎是空操作，不会进入退休关闭。
// 集合已 Close 时不接收 next，所有权仍在调用方。
// 发布成功后所有权归集合。旧引擎关闭失败时返回 PublishedError，next 已经在服务。
func (e *Ensemble) publishLocked(next predict.Engine) error {
	if e.closed.Load() {
		return ErrEnsembleClosed
	}
	old := e.slot.Load()
	if next != nil && old != nil && !old.retired.Load() && sameEngine(old.eng, next) {
		return nil
	}
	var newSlot *engineSlot
	if next != nil {
		newSlot = newEngineSlot(next)
	}
	e.slot.Store(newSlot)
	if err := retireSlot(old); err != nil {
		pubErr := &PublishedError{CloseErr: err}
		e.noteCloseErr(pubErr)
		return pubErr
	}
	return nil
}

// ReplaceEngine 替换底层引擎。旧引擎在没有在途预测后关闭。
// 与当前安装的是同一个指针时不关闭它。Close 之后返回 ErrEnsembleClosed，且不关闭 next。
func (e *Ensemble) ReplaceEngine(next predict.Engine) error {
	if e == nil {
		return fmt.Errorf("model: nil ensemble")
	}
	e.pubMu.Lock()
	defer e.pubMu.Unlock()
	return e.publishLocked(next)
}

// DetachEngine 取出引擎引用并将 Ensemble 置空；等待活跃请求排空后交还调用方。
// 取出的引擎不会被本集合关闭。
// 不要在 Use 的回调里对同一个集合调用：回调持有的引用要等回调返回才释放，这次等待不会结束。
func (e *Ensemble) DetachEngine() predict.Engine {
	if e == nil {
		return nil
	}
	e.pubMu.Lock()
	old := e.slot.Swap(nil)
	e.pubMu.Unlock()
	if old == nil || old.eng == nil {
		return nil
	}
	old.detached.Store(true)
	old.retired.Store(true)
	if old.refs.Load() == 0 {
		_ = old.finishRetired()
	} else if old.drained != nil {
		<-old.drained
	}
	return old.eng
}

// Close 标记集合关闭并卸下当前引擎。之后的 ReplaceEngine 与 Reload 都会失败。
// 仍有在途预测时本次返回 nil，引擎在最后一个预测结束时关闭；再次 Close 返回那次关闭的错误。
func (e *Ensemble) Close() error {
	if e == nil {
		return nil
	}
	e.pubMu.Lock()
	defer e.pubMu.Unlock()
	if !e.closed.CompareAndSwap(false, true) {
		if p := e.closeErr.Load(); p != nil {
			return *p
		}
		return nil
	}
	old := e.slot.Swap(nil)
	err := retireSlot(old)
	if err != nil {
		e.noteCloseErr(err)
	}
	return err
}
