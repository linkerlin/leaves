package linear_test

import (
	"testing"

	"github.com/linkerlin/leaves/v2/linear"
	"github.com/linkerlin/leaves/v2/tree"
)

func TestLinearCSRMatchesDenseAndArgmax(t *testing.T) {
	lin := &linear.LinearIR{
		NumFeatures:     4,
		NumOutputGroups: 3,
		BaseScore:       0.1,
		// weights layout: feature i, class k -> i*g + k; bias at nf*g + k
		Weights: []float64{
			1, 0, -1, // f0
			0, 2, 0, // f1
			-1, 1, 3, // f2
			0.5, 0.5, 0.5, // f3
			0.0, 0.2, -0.1, // bias
		},
	}
	eng := linear.NewNativeEngine(lin, tree.ApplyTransformArgmax, tree.TransformArgmax, 1)
	defer eng.Close()

	// Row 0: f1=2 -> class1 = 0.1+0.2+4 = 4.3 (argmax 1)
	// Row 1: f2=2 -> class2 = 0.1-0.1+6 = 6.0 (argmax 2)
	indptr := []int{0, 1, 2}
	cols := []int{1, 2}
	vals := []float64{2.0, 2.0}
	outCSR := make([]float64, 2)
	if err := eng.PredictCSR(indptr, cols, vals, outCSR, 0); err != nil {
		t.Fatal(err)
	}
	if outCSR[0] != 1 || outCSR[1] != 2 {
		t.Fatalf("CSR argmax got %v, want [1 2]", outCSR)
	}

	dense := []float64{
		0, 2, 0, 0,
		0, 0, 2, 0,
	}
	outDense := make([]float64, 2)
	if err := eng.PredictDense(dense, 2, 4, outDense, 0); err != nil {
		t.Fatal(err)
	}
	if outDense[0] != outCSR[0] || outDense[1] != outCSR[1] {
		t.Fatalf("Dense %v != CSR %v", outDense, outCSR)
	}
}

func BenchmarkLinearCSRSparseZeroAlloc(b *testing.B) {
	const nf = 1000
	weights := make([]float64, nf+1)
	for i := range weights {
		weights[i] = 0.01
	}
	lin := &linear.LinearIR{NumFeatures: nf, NumOutputGroups: 1, Weights: weights}
	eng := linear.NewNativeEngine(lin, tree.ApplyTransformRaw, tree.TransformRaw, 1)
	defer eng.Close()

	indptr := []int{0, 3, 6}
	cols := []int{5, 100, 999, 10, 200, 500}
	vals := []float64{1, 2, 3, 1, 2, 3}
	preds := make([]float64, 2)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := eng.PredictCSR(indptr, cols, vals, preds, 0); err != nil {
			b.Fatal(err)
		}
	}
}
