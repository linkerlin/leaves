package model_test

import (
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/tree"
)

func makeTestEngine() *tree.NativeEngine {
	t0 := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: 1<<1 | 1<<2 | 1<<3 | 1<<5, Left: 0, Right: 1},
	}, []float64{-1.0, 2.0}, nil, nil, 0)
	f := &tree.ForestIR{
		NumFeatures:     2,
		NumOutputGroups: 1,
		Trees:           []tree.TreeIR{*t0},
	}
	return tree.NewNativeEngine(f, tree.ApplyTransformRaw, tree.TransformRaw, 1)
}

func TestConcurrentPredictAndDetachEngineNoRace(t *testing.T) {
	eng := makeTestEngine()
	ens := model.NewEnsemble(eng)

	var wg sync.WaitGroup
	var stop atomic.Bool
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			vals := []float64{0.1, 0.2, 0.9, 0.3}
			out := make([]float64, 2)
			for !stop.Load() {
				_ = ens.PredictDense(vals, 2, 2, out, 0, 0)
			}
		}()
	}

	time.Sleep(15 * time.Millisecond)
	detached := ens.DetachEngine()
	stop.Store(true)
	wg.Wait()
	if detached == nil {
		t.Fatal("expected non-nil detached engine")
	}
	_ = detached.Close()
}

func TestPredictDenseDimensionOverflowError(t *testing.T) {
	ens := model.NewEnsemble(makeTestEngine())
	defer ens.Close()

	preds := make([]float64, 4)
	if err := ens.PredictDense([]float64{0, 1}, math.MaxInt, 2, preds, 0, 0); err == nil {
		t.Fatal("expected overflow error on math.MaxInt * 2")
	}
}
