package dataset_test

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/internal/dataset"
)

func TestValidateLabelsForObjective(t *testing.T) {
	if err := dataset.ValidateLabelsForObjective([]float64{0, 1, 2}, "multi:softmax", 3); err != nil {
		t.Fatalf("unexpected error on valid multiclass labels: %v", err)
	}
	if err := dataset.ValidateLabelsForObjective([]float64{0, 3}, "multi:softmax", 3); err == nil {
		t.Fatal("expected out-of-range multiclass label error")
	}
	if err := dataset.ValidateLabelsForObjective([]float64{0.5, 1.0}, "multi:softprob", 2); err == nil {
		t.Fatal("expected non-integer multiclass label error")
	}
	if err := dataset.ValidateLabelsForObjective([]float64{1.0, math.NaN()}, "reg:squarederror", 1); err == nil {
		t.Fatal("expected NaN label error")
	}
}

func TestBuildSniffReportHandlesNonFiniteAndValidDenseVals(t *testing.T) {
	dir := t.TempDir()
	csvPath := filepath.Join(dir, "d.csv")
	if err := os.WriteFile(csvPath, []byte("f0,f1,y\n1,2,0\n3,4,1\n5,6,0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rep, err := dataset.BuildSniffReport(csvPath, "nan", "y", "", true)
	if err != nil {
		t.Fatalf("BuildSniffReport: %v", err)
	}
	if rep["suggested_objective"] != "binary:logistic" {
		t.Fatalf("suggested_objective=%v, want binary:logistic", rep["suggested_objective"])
	}

	dm, err := data.NewDense([]float64{1, 2, 3, 4}, 2, 2, []float64{0, 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	vals, err := dataset.DenseVals(dm)
	if err != nil || len(vals) != 4 {
		t.Fatalf("DenseVals: len=%d err=%v", len(vals), err)
	}
}
