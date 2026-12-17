package autotune_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/linkerlin/leaves/v2/internal/autotune"
)

func writeTinyRegressionCSV(t *testing.T, path string, n int) {
	t.Helper()
	var sb strings.Builder
	sb.WriteString("f0,f1,y\n")
	for i := 0; i < n; i++ {
		f0 := float64(i) * 0.1
		f1 := float64(i%5) * 0.2
		y := 2.0*f0 - f1
		fmt.Fprintf(&sb, "%g,%g,%g\n", f0, f1, y)
	}
	if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestExecuteTrainPreservesExplicitZeroHyperparams(t *testing.T) {
	dir := t.TempDir()
	dataPath := filepath.Join(dir, "train.csv")
	writeTinyRegressionCSV(t, dataPath, 40)

	doc, _, err := autotune.ExecuteTrain(context.Background(), autotune.TrainRequest{
		DataPath:       dataPath,
		Objective:      "reg:squarederror",
		Rounds:         5,
		Depth:          3,
		LR:             0.2,
		Lambda:         0,
		MinChildWeight: 0,
		SetFlags: map[string]bool{
			"lambda":           true,
			"min-child-weight": true,
		},
		SuppressMetricsFile: true,
	})
	if err != nil {
		t.Fatalf("ExecuteTrain explicit zeros: %v", err)
	}
	if doc.Params == nil || doc.Params.Lambda != 0 || doc.Params.MinChildWeight != 0 {
		t.Fatalf("explicit zero hyperparameters overwritten: %+v", doc.Params)
	}
}

func TestExecuteTrainDARTSkipDropProbForwarding(t *testing.T) {
	dir := t.TempDir()
	dataPath := filepath.Join(dir, "train.csv")
	writeTinyRegressionCSV(t, dataPath, 40)

	doc, _, err := autotune.ExecuteTrain(context.Background(), autotune.TrainRequest{
		DataPath:            dataPath,
		Objective:           "reg:squarederror",
		Booster:             "dart",
		RateDrop:            0.3,
		SkipDrop:            0.5,
		Rounds:              6,
		Depth:               3,
		SuppressMetricsFile: true,
	})
	if err != nil {
		t.Fatalf("ExecuteTrain DART: %v", err)
	}
	if doc.Params == nil || doc.Params.SkipDrop != 0.5 {
		t.Fatalf("expected SkipDrop=0.5 preserved in ParamsRecord, got %+v", doc.Params)
	}

	if _, _, err := autotune.ExecuteTrain(context.Background(), autotune.TrainRequest{
		DataPath:            dataPath,
		Objective:           "reg:squarederror",
		Booster:             "dart",
		SkipDrop:            -0.2,
		Rounds:              4,
		SuppressMetricsFile: true,
	}); err == nil {
		t.Fatal("expected error for negative --skip-drop")
	}
}

func TestExecuteTrainCVCancellation(t *testing.T) {
	dir := t.TempDir()
	dataPath := filepath.Join(dir, "train.csv")
	writeTinyRegressionCSV(t, dataPath, 60)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, _, err := autotune.ExecuteTrain(ctx, autotune.TrainRequest{
		DataPath:            dataPath,
		Objective:           "reg:squarederror",
		CV:                  3,
		Rounds:              20,
		Depth:               3,
		SuppressMetricsFile: true,
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled from CV train, got %v", err)
	}
}

func TestExecuteTrainSaveBestFalseUsesFinalModelScore(t *testing.T) {
	dir := t.TempDir()
	trainPath := filepath.Join(dir, "train.csv")
	valPath := filepath.Join(dir, "val.csv")
	writeTinyRegressionCSV(t, trainPath, 40)
	writeTinyRegressionCSV(t, valPath, 20)

	outModel := filepath.Join(dir, "final.leaves.json")
	doc, _, err := autotune.ExecuteTrain(context.Background(), autotune.TrainRequest{
		DataPath:            trainPath,
		ValPath:             valPath,
		Objective:           "reg:squarederror",
		Rounds:              8,
		Depth:               3,
		EarlyStop:           1,
		SaveBest:            false,
		OutModel:            outModel,
		SuppressMetricsFile: true,
	})
	if err != nil {
		t.Fatalf("ExecuteTrain save-best=false: %v", err)
	}
	if doc.ModelRound != doc.StoppedRound {
		t.Fatalf("expected ModelRound==StoppedRound when SaveBest=false, got model=%d stopped=%d", doc.ModelRound, doc.StoppedRound)
	}
}

func TestAutotuneResumeFailsOnCorruptLedger(t *testing.T) {
	dir := t.TempDir()
	dataPath := filepath.Join(dir, "train.csv")
	writeTinyRegressionCSV(t, dataPath, 30)

	outDir := filepath.Join(dir, "work")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(outDir, "runs.jsonl"), []byte("{not valid json\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := autotune.Run(context.Background(), autotune.Config{
		DataPath: dataPath,
		OutDir:   outDir,
		Budget:   2,
		Rounds:   5,
		Resume:   true,
	})
	if err == nil {
		t.Fatal("expected autotune Resume to fail on corrupt runs.jsonl")
	}
}

func TestExecuteTrainDryRunZeroSideEffectsAndInvalidHyperparams(t *testing.T) {
	dir := t.TempDir()
	dataPath := filepath.Join(dir, "train.csv")
	writeTinyRegressionCSV(t, dataPath, 20)

	dryOutDir := filepath.Join(dir, "never_created_dir")
	if _, _, err := autotune.ExecuteTrain(context.Background(), autotune.TrainRequest{
		DataPath:    dataPath,
		Objective:   "reg:squarederror",
		OutModel:    filepath.Join(dryOutDir, "m.leaves.json"),
		MetricsPath: filepath.Join(dryOutDir, "metrics.json"),
		DryRun:      true,
	}); err != nil {
		t.Fatalf("DryRun failed: %v", err)
	}
	if _, err := os.Stat(dryOutDir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("DryRun created output directory unexpectedly: stat err=%v", err)
	}

	if _, _, err := autotune.ExecuteTrain(context.Background(), autotune.TrainRequest{
		DataPath:  dataPath,
		Objective: "reg:squarederror",
		Booster:   "dart",
		RateDrop:  math.NaN(),
	}); err == nil {
		t.Fatal("expected error for NaN RateDrop")
	}
	if _, _, err := autotune.ExecuteTrain(context.Background(), autotune.TrainRequest{
		DataPath:  dataPath,
		Objective: "reg:squarederror",
		CV:        1,
	}); err == nil {
		t.Fatal("expected error for CV=1")
	}
}
