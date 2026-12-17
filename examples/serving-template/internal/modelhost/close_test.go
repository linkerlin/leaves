package modelhost

import (
	"path/filepath"
	"testing"
	"time"
)

func TestCloseWaitsForRetiredGeneration(t *testing.T) {
	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	h, err := Load(modelPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	lease, err := h.Acquire()
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Reload(modelPath); err != nil {
		t.Fatal(err)
	}
	released := make(chan struct{})
	go func() {
		time.Sleep(250 * time.Millisecond)
		lease.Release()
		close(released)
	}()
	start := time.Now()
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	if time.Since(start) < 200*time.Millisecond {
		t.Fatal("Close returned while a request still held the retired model")
	}
	select {
	case <-released:
	default:
		t.Fatal("lease was not released")
	}
}
