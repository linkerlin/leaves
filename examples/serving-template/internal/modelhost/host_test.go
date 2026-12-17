package modelhost_test

import (
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/example/leaves-serving/internal/modelhost"
)

func TestConcurrentPredictAndReload(t *testing.T) {
	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	altPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")

	host, err := modelhost.Load(modelPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer host.Close()

	nf, nOut := host.Meta()
	if nf <= 0 || nOut <= 0 {
		t.Fatalf("unexpected meta: nf=%d nOut=%d", nf, nOut)
	}

	var stop atomic.Bool
	var wg sync.WaitGroup
	var errCount atomic.Int64

	// Launch concurrent readers running PredictDense, PredictSingle, and Snapshot.
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			vals := make([]float64, 4*nf)
			out := make([]float64, 4*nOut)
			x := make([]float64, nf)
			for !stop.Load() {
				if perr := host.PredictDense(vals, 4, nf, out); perr != nil {
					errCount.Add(1)
				}
				_ = host.PredictSingle(x)
				snap := host.Snapshot()
				if !snap.Ready || snap.NFeatures != nf || snap.NOutputs != nOut {
					errCount.Add(1)
				}
			}
		}()
	}

	// Perform repeated hot reloads concurrently.
	for i := 0; i < 12; i++ {
		if rerr := host.Reload(altPath); rerr != nil {
			stop.Store(true)
			wg.Wait()
			t.Fatalf("Reload %d failed: %v", i, rerr)
		}
	}
	stop.Store(true)
	wg.Wait()

	if errCount.Load() != 0 {
		t.Fatalf("expected 0 prediction/snapshot errors during reload, got %d", errCount.Load())
	}
	if snap := host.Snapshot(); snap.ReloadCount != 12 {
		t.Fatalf("expected ReloadCount=12, got %d", snap.ReloadCount)
	}
}

func TestReloadFailureKeepsOldModel(t *testing.T) {
	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	host, err := modelhost.Load(modelPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer host.Close()

	if err := host.Reload(filepath.Join(t.TempDir(), "missing.json")); err == nil {
		t.Fatal("expected Reload failure on missing file")
	}
	if !host.Ready() {
		t.Fatal("expected previous model to remain ready after failed reload")
	}
}
