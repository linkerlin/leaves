package model

import (
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/linkerlin/leaves/v2/predict"
	"github.com/linkerlin/leaves/v2/tree"
)

type errCloseEngine struct{ predict.Engine }

func (errCloseEngine) Close() error { return errors.New("close failed") }

type closeCountEngine struct {
	predict.Engine
	closes atomic.Int32
}

func (c *closeCountEngine) Close() error {
	c.closes.Add(1)
	if c.Engine == nil {
		return nil
	}
	return c.Engine.Close()
}

func constantForest(base float64, leaf float64) *tree.ForestIR {
	tr := tree.BuildTreeIR(nil, []float64{leaf}, nil, nil, 0)
	return &tree.ForestIR{
		NumFeatures:     1,
		NumOutputGroups: 1,
		Trees:           []tree.TreeIR{*tr},
		BaseScore:       base,
	}
}

func TestReloadWithoutRegisteredLoader(t *testing.T) {
	old := registeredReloadLoader.Load()
	t.Cleanup(func() { registeredReloadLoader.Store(old) })
	registeredReloadLoader.Store(nil)

	f := constantForest(0.5, 0.1)
	eng := tree.NewNativeEngine(f, tree.ApplyTransformRaw, tree.TransformRaw, 1)
	e := NewEnsemble(eng)

	err := e.Reload("any.json", nil)
	if err == nil || !strings.Contains(err.Error(), "not registered") {
		t.Fatalf("expected not registered error, got %v", err)
	}
}

func TestReplaceEngineSwapsPredictions(t *testing.T) {
	eng1 := tree.NewNativeEngine(constantForest(0.5, 0.1), tree.ApplyTransformRaw, tree.TransformRaw, 1)
	eng2 := tree.NewNativeEngine(constantForest(1.0, 0.2), tree.ApplyTransformRaw, tree.TransformRaw, 1)
	e := NewEnsemble(eng1)

	before := e.PredictSingle([]float64{0.0}, 0)
	if err := e.ReplaceEngine(eng2); err != nil {
		t.Fatal(err)
	}
	after := e.PredictSingle([]float64{0.0}, 0)
	if before == after {
		t.Fatalf("predictions should differ after ReplaceEngine: %v vs %v", before, after)
	}
}

func TestDetachEnginePreventsDoubleClose(t *testing.T) {
	eng := tree.NewNativeEngine(constantForest(0.0, 0.3), tree.ApplyTransformRaw, tree.TransformRaw, 1)
	e := NewEnsemble(eng)
	detached := e.DetachEngine()
	if e.Engine() != nil {
		t.Fatal("ensemble engine should be nil after detach")
	}
	if detached == nil {
		t.Fatal("detached engine nil")
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	if err := detached.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestReplaceEngineSameEngineDoesNotClose(t *testing.T) {
	inner := tree.NewNativeEngine(constantForest(0.2, 0.1), tree.ApplyTransformRaw, tree.TransformRaw, 1)
	wrapped := &closeCountEngine{Engine: inner}
	e := NewEnsemble(wrapped)

	if err := e.ReplaceEngine(e.Engine()); err != nil {
		t.Fatal(err)
	}
	if wrapped.closes.Load() != 0 {
		t.Fatalf("same-engine replace closed the live engine %d times", wrapped.closes.Load())
	}
	if e.PredictSingle([]float64{0}, 0) == 0 && e.Engine() == nil {
		t.Fatal("ensemble lost its engine")
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	if wrapped.closes.Load() != 1 {
		t.Fatalf("close count = %d, want 1", wrapped.closes.Load())
	}
}

func TestCloseRejectsLaterPublish(t *testing.T) {
	e := NewEnsemble(tree.NewNativeEngine(constantForest(0.2, 0.1), tree.ApplyTransformRaw, tree.TransformRaw, 1))
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	next := &closeCountEngine{Engine: tree.NewNativeEngine(constantForest(1, 0.2), tree.ApplyTransformRaw, tree.TransformRaw, 1)}
	if err := e.ReplaceEngine(next); err == nil {
		t.Fatal("replace after close succeeded")
	}
	if next.closes.Load() != 0 {
		t.Fatal("failed replace closed an engine the caller still owns")
	}
	if err := next.Close(); err != nil {
		t.Fatal(err)
	}
	if err := e.Predict([]float64{0}, 0, make([]float64, 1)); err == nil {
		t.Fatal("predict after close returned nil")
	}
}

func TestReloadLastCriticalSectionWins(t *testing.T) {
	old := registeredReloadLoader.Load()
	t.Cleanup(func() { registeredReloadLoader.Store(old) })

	scoreOf := func(path string) float64 {
		if path == "fast" {
			return 0.8
		}
		return 0.2
	}
	var last atomic.Value
	fn := ReloadLoader(func(path string, _ any) (*Ensemble, error) {
		if path == "slow" {
			time.Sleep(200 * time.Millisecond)
		} else {
			time.Sleep(20 * time.Millisecond)
		}
		last.Store(path)
		eng := tree.NewNativeEngine(constantForest(scoreOf(path), 0), tree.ApplyTransformRaw, tree.TransformRaw, 1)
		return NewEnsemble(eng), nil
	})
	registeredReloadLoader.Store(&fn)

	e := NewEnsemble(tree.NewNativeEngine(constantForest(0, 0), tree.ApplyTransformRaw, tree.TransformRaw, 1))
	ref := NewEnsemble(tree.NewNativeEngine(constantForest(scoreOf("fast"), 0), tree.ApplyTransformRaw, tree.TransformRaw, 1))
	want := ref.PredictSingle([]float64{0}, 0)
	ref.Close()

	var wg sync.WaitGroup
	errCh := make(chan error, 2)
	wg.Add(2)
	go func() {
		defer wg.Done()
		errCh <- e.Reload("slow", nil)
	}()
	time.Sleep(30 * time.Millisecond)
	go func() {
		defer wg.Done()
		errCh <- e.Reload("fast", nil)
	}()
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatal(err)
		}
	}
	if got := last.Load(); got != "fast" {
		t.Fatalf("last publish = %v, want fast", got)
	}
	if got := e.PredictSingle([]float64{0}, 0); got != want {
		t.Fatalf("prediction = %v, want fast score %v", got, want)
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestUseKeepsEngineAliveAcrossReplace(t *testing.T) {
	oldEng := &closeCountEngine{Engine: tree.NewNativeEngine(constantForest(0.3, 0.1), tree.ApplyTransformRaw, tree.TransformRaw, 1)}
	e := NewEnsemble(oldEng)
	started := make(chan struct{})
	release := make(chan struct{})
	errCh := make(chan error, 1)
	go func() {
		errCh <- e.Use(func(eng predict.Engine) error {
			close(started)
			<-release
			if oldEng.closes.Load() != 0 {
				t.Errorf("engine closed while Use still holds it")
			}
			_ = eng.PredictSingle([]float64{0}, 0)
			return nil
		})
	}()
	<-started
	next := tree.NewNativeEngine(constantForest(0.9, 0.1), tree.ApplyTransformRaw, tree.TransformRaw, 1)
	if err := e.ReplaceEngine(next); err != nil {
		t.Fatal(err)
	}
	if oldEng.closes.Load() != 0 {
		t.Fatal("replace closed an engine that Use still has pinned")
	}
	close(release)
	if err := <-errCh; err != nil {
		t.Fatal(err)
	}
	if oldEng.closes.Load() != 1 {
		t.Fatalf("close count after Use = %d, want 1", oldEng.closes.Load())
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestFinishRetiredCloseErrorIsShared(t *testing.T) {
	s := newEngineSlot(errCloseEngine{})
	s.retired.Store(true)
	errs := make(chan error, 2)
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs <- s.finishRetired()
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err == nil || !strings.Contains(err.Error(), "close failed") {
			t.Fatalf("finishRetired = %v", err)
		}
	}
}

func TestReplaceEngineReturnsPreviousCloseError(t *testing.T) {
	e := NewEnsemble(errCloseEngine{})
	next := tree.NewNativeEngine(constantForest(0.4, 0.1), tree.ApplyTransformRaw, tree.TransformRaw, 1)
	err := e.ReplaceEngine(next)
	var pub *PublishedError
	if !errors.As(err, &pub) || !strings.Contains(err.Error(), "close failed") {
		t.Fatalf("got %v", err)
	}
	if e.Engine() == nil {
		t.Fatal("published engine is not installed")
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestPredictSurvivesReplaceOfRetiredSlot(t *testing.T) {
	e := NewEnsemble(tree.NewNativeEngine(constantForest(0.1, 0.2), tree.ApplyTransformRaw, tree.TransformRaw, 1))
	var failures atomic.Int64
	stop := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out := make([]float64, 1)
			for {
				select {
				case <-stop:
					return
				default:
				}
				if err := e.Predict([]float64{0}, 0, out); err != nil {
					failures.Add(1)
				}
			}
		}()
	}
	for i := 0; i < 40; i++ {
		next := tree.NewNativeEngine(constantForest(float64(i+1), 0.2), tree.ApplyTransformRaw, tree.TransformRaw, 1)
		if err := e.ReplaceEngine(next); err != nil {
			close(stop)
			wg.Wait()
			t.Fatal(err)
		}
	}
	close(stop)
	wg.Wait()
	if failures.Load() != 0 {
		t.Fatalf("predict failed %d times while a successor engine was installed", failures.Load())
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
}
