package model_test

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/predict"
	"github.com/linkerlin/leaves/v2/tree"
)

type trackedEngine struct {
	inner    predict.Engine
	inFlight atomic.Int64
	closed   atomic.Bool
	uafCount *atomic.Int64
}

func (e *trackedEngine) PredictDense(vals []float64, nrows, ncols int, predictions []float64, nEstimators int) error {
	e.inFlight.Add(1)
	defer e.inFlight.Add(-1)
	if e.closed.Load() {
		e.uafCount.Add(1)
	}
	return e.inner.PredictDense(vals, nrows, ncols, predictions, nEstimators)
}

func (e *trackedEngine) PredictCSR(indptr, cols []int, vals, predictions []float64, nEstimators int) error {
	e.inFlight.Add(1)
	defer e.inFlight.Add(-1)
	if e.closed.Load() {
		e.uafCount.Add(1)
	}
	return e.inner.PredictCSR(indptr, cols, vals, predictions, nEstimators)
}

func (e *trackedEngine) PredictSingle(fvals []float64, nEstimators int) float64 {
	e.inFlight.Add(1)
	defer e.inFlight.Add(-1)
	if e.closed.Load() {
		e.uafCount.Add(1)
	}
	return e.inner.PredictSingle(fvals, nEstimators)
}

func (e *trackedEngine) Predict(fvals []float64, nEstimators int, predictions []float64) error {
	e.inFlight.Add(1)
	defer e.inFlight.Add(-1)
	if e.closed.Load() {
		e.uafCount.Add(1)
	}
	return e.inner.Predict(fvals, nEstimators, predictions)
}

func (e *trackedEngine) PredictLeafIndicesDense(vals []float64, nrows, ncols int, predictions []float64) error {
	return e.inner.PredictLeafIndicesDense(vals, nrows, ncols, predictions)
}

func (e *trackedEngine) PredictLeafIndicesCSR(indptr, cols []int, vals, predictions []float64) error {
	return e.inner.PredictLeafIndicesCSR(indptr, cols, vals, predictions)
}

func (e *trackedEngine) NOutputGroups() int    { return e.inner.NOutputGroups() }
func (e *trackedEngine) NRawOutputGroups() int { return e.inner.NRawOutputGroups() }
func (e *trackedEngine) NFeatures() int        { return e.inner.NFeatures() }
func (e *trackedEngine) NEstimators() int      { return e.inner.NEstimators() }
func (e *trackedEngine) NLeaves() []int        { return e.inner.NLeaves() }
func (e *trackedEngine) Name() string          { return e.inner.Name() }
func (e *trackedEngine) Close() error {
	if e.inFlight.Load() > 0 {
		e.uafCount.Add(1)
	}
	e.closed.Store(true)
	return e.inner.Close()
}

func makeTrackedStump(base float64, uaf *atomic.Int64) *trackedEngine {
	tr := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: 1<<2 | 1<<3, Left: 0, Right: 1},
	}, []float64{1.0, 2.0}, nil, nil, 0)
	f := &tree.ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 1,
		BaseScore:       base,
		Trees:           []tree.TreeIR{*tr},
	}
	return &trackedEngine{
		inner:    tree.NewNativeEngine(f, tree.ApplyTransformRaw, tree.TransformRaw, 1),
		uafCount: uaf,
	}
}

func TestEnsembleConcurrentPredictAndReplaceEngineNoUAF(t *testing.T) {
	var uaf atomic.Int64
	ens := model.NewEnsemble(makeTrackedStump(0.0, &uaf))
	defer ens.Close()

	stop := make(chan struct{})
	var wg sync.WaitGroup

	// 16 concurrent readers
	for r := 0; r < 16; r++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			dense := make([]float64, 32*2)
			preds := make([]float64, 32)
			single := make([]float64, 1)
			for {
				select {
				case <-stop:
					return
				default:
					_ = ens.PredictSingle([]float64{0.2, 0.3}, 0)
					_ = ens.Predict([]float64{0.7, 0.1}, 0, single)
					_ = ens.PredictDense(dense, 32, 2, preds, 0, 2)
				}
			}
		}(r)
	}

	// Concurrent hot-swapper
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 150; i++ {
			if err := ens.ReplaceEngine(makeTrackedStump(float64(i%5), &uaf)); err != nil {
				t.Errorf("ReplaceEngine: %v", err)
				return
			}
			time.Sleep(time.Millisecond)
		}
		close(stop)
	}()

	wg.Wait()
	if got := uaf.Load(); got != 0 {
		t.Fatalf("detected %d use-after-close or in-flight close races", got)
	}
}

func TestEnsemblePredictWithRequestLeafAndIterRange(t *testing.T) {
	tr0 := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: 1<<2 | 1<<3, Left: 0, Right: 1},
	}, []float64{0.1, 0.2}, nil, nil, 0)
	tr1 := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 1, Threshold: 1.5, Flags: 1<<2 | 1<<3, Left: 0, Right: 1},
	}, []float64{0.3, 0.4}, nil, nil, 0)
	tr2 := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 2.5, Flags: 1<<2 | 1<<3, Left: 0, Right: 1},
	}, []float64{0.5, 0.6}, nil, nil, 0)
	f := &tree.ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 1,
		Trees:           []tree.TreeIR{*tr0, *tr1, *tr2},
	}
	ens := model.NewEnsemble(tree.NewNativeEngine(f, tree.ApplyTransformRaw, tree.TransformRaw, 1))
	defer ens.Close()

	// IterRange [1, 3) -> tree 1 and tree 2 only!
	out := make([]float64, 2)
	err := ens.PredictWithRequest(predict.Request{
		Matrix:    predict.DenseMatrix{Values: []float64{1.0, 2.0}, Rows: 1, Cols: 2},
		Output:    predict.OutputLeaf,
		IterRange: predict.IterationRange{Begin: 1, End: 3},
	}, out)
	if err != nil {
		t.Fatalf("PredictWithRequest OutputLeaf: %v", err)
	}
	// tree1: f1=2.0 > 1.5 -> right leaf (1); tree2: f0=1.0 <= 2.5 -> left leaf (0)
	if out[0] != 1 || out[1] != 0 {
		t.Fatalf("leaf indices [1,3) got %v, want [1 0]", out)
	}

	// Short buffer must error cleanly
	short := make([]float64, 1)
	if err := ens.PredictWithRequest(predict.Request{
		Matrix:    predict.DenseMatrix{Values: []float64{1.0, 2.0}, Rows: 1, Cols: 2},
		Output:    predict.OutputLeaf,
		IterRange: predict.IterationRange{Begin: 1, End: 3},
	}, short); err == nil {
		t.Fatal("expected error for short leaf output buffer")
	}
}
