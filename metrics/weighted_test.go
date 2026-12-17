package metrics_test

import (
	"math"
	"testing"

	"github.com/linkerlin/leaves/v2/metrics"
)

func TestEvaluateWeightedUnitParityAndNonUniformWeights(t *testing.T) {
	yReg := []float64{1.0, 2.0, 4.0, 8.0}
	pReg := []float64{1.5, 2.0, 3.0, 6.0}
	unit4 := []float64{1, 1, 1, 1}
	weights4 := []float64{10.0, 1.0, 1.0, 0.1}

	for _, m := range []metrics.Metric{
		metrics.RMSE{},
		metrics.MAE{},
		metrics.MAPE{},
		metrics.RMSLE{},
	} {
		unw, err := metrics.Evaluate(m, yReg, pReg, nil)
		if err != nil {
			t.Fatalf("%s Evaluate: %v", m.Name(), err)
		}
		w1, err := metrics.EvaluateWeighted(m, yReg, pReg, unit4, nil)
		if err != nil {
			t.Fatalf("%s EvaluateWeighted(unit): %v", m.Name(), err)
		}
		if math.Abs(unw-w1) > 1e-12 {
			t.Fatalf("%s unit-weight parity mismatch: eval=%g weighted=%g", m.Name(), unw, w1)
		}
		wnu, err := metrics.EvaluateWeighted(m, yReg, pReg, weights4, nil)
		if err != nil {
			t.Fatalf("%s EvaluateWeighted(non-uniform): %v", m.Name(), err)
		}
		if math.Abs(wnu-unw) < 1e-4 {
			t.Fatalf("%s expected non-uniform weights to shift metric (%g vs %g)", m.Name(), wnu, unw)
		}
	}

	yBin := []float64{1, 0, 1, 0}
	pBin := []float64{0.9, 0.2, 0.3, 0.8}
	for _, m := range []metrics.Metric{
		metrics.LogLoss{},
		metrics.Error{},
		metrics.AUC{},
	} {
		unw, err := metrics.Evaluate(m, yBin, pBin, nil)
		if err != nil {
			t.Fatalf("%s Evaluate: %v", m.Name(), err)
		}
		w1, err := metrics.EvaluateWeighted(m, yBin, pBin, unit4, nil)
		if err != nil {
			t.Fatalf("%s EvaluateWeighted(unit): %v", m.Name(), err)
		}
		if math.Abs(unw-w1) > 1e-12 {
			t.Fatalf("%s unit-weight parity mismatch: eval=%g weighted=%g", m.Name(), unw, w1)
		}
		wnu, err := metrics.EvaluateWeighted(m, yBin, pBin, weights4, nil)
		if err != nil {
			t.Fatalf("%s EvaluateWeighted(non-uniform): %v", m.Name(), err)
		}
		if math.Abs(wnu-unw) < 1e-4 {
			t.Fatalf("%s expected non-uniform weights to shift metric (%g vs %g)", m.Name(), wnu, unw)
		}
	}

	yMulti := []float64{0, 1, 2, 0}
	pMulti := []float64{
		0.7, 0.2, 0.1,
		0.1, 0.8, 0.1,
		0.5, 0.4, 0.1, // wrong
		0.2, 0.7, 0.1, // wrong
	}
	for _, m := range []metrics.Metric{
		metrics.MLogLoss{NumClass: 3},
		metrics.MError{NumClass: 3},
	} {
		unw, err := metrics.Evaluate(m, yMulti, pMulti, nil)
		if err != nil {
			t.Fatalf("%s Evaluate: %v", m.Name(), err)
		}
		w1, err := metrics.EvaluateWeighted(m, yMulti, pMulti, unit4, nil)
		if err != nil {
			t.Fatalf("%s EvaluateWeighted(unit): %v", m.Name(), err)
		}
		if math.Abs(unw-w1) > 1e-12 {
			t.Fatalf("%s unit-weight parity mismatch: eval=%g weighted=%g", m.Name(), unw, w1)
		}
		wnu, err := metrics.EvaluateWeighted(m, yMulti, pMulti, []float64{1, 1, 0.1, 10}, nil)
		if err != nil {
			t.Fatalf("%s EvaluateWeighted(non-uniform): %v", m.Name(), err)
		}
		if math.Abs(wnu-unw) < 1e-4 {
			t.Fatalf("%s expected non-uniform weights to shift metric (%g vs %g)", m.Name(), wnu, unw)
		}
	}
}

func TestEvaluateWeightedGroupsAndValidation(t *testing.T) {
	yRank := []float64{2, 0, 1, 0, 1, 0}
	sRank := []float64{0.9, 0.1, 0.5, 0.8, 0.2, 0.1}
	groups := []int{3, 3}
	wRank := []float64{10, 10, 10, 1, 1, 1} // query 0 has 10x weight of query 1

	for _, m := range []metrics.Metric{
		metrics.NDCG{RankingMetric: metrics.RankingMetric{K: 3}},
		metrics.MAP{RankingMetric: metrics.RankingMetric{K: 3}},
	} {
		unw, err := metrics.Evaluate(m, yRank, sRank, groups)
		if err != nil {
			t.Fatalf("%s Evaluate: %v", m.Name(), err)
		}
		wt, err := metrics.EvaluateWeighted(m, yRank, sRank, wRank, groups)
		if err != nil {
			t.Fatalf("%s EvaluateWeighted: %v", m.Name(), err)
		}
		if wt <= unw {
			t.Fatalf("%s expected high weight on top query to raise score: unw=%g wt=%g", m.Name(), unw, wt)
		}
	}

	if _, err := metrics.EvaluateWeighted(metrics.RMSE{}, []float64{1, 2}, []float64{1, 2}, []float64{-1, 1}, nil); err == nil {
		t.Fatal("expected error for negative sample weight")
	}
	if _, err := metrics.EvaluateWeighted(metrics.RMSE{}, []float64{1, 2}, []float64{1, 2}, []float64{math.NaN(), 1}, nil); err == nil {
		t.Fatal("expected error for NaN sample weight")
	}
	if _, err := metrics.EvaluateWeighted(metrics.RMSE{}, []float64{1, 2}, []float64{1, 2}, []float64{1}, nil); err == nil {
		t.Fatal("expected error for weight length mismatch")
	}
}

func TestEvaluateWeightedLargeWeightAUCAndMErrorValidation(t *testing.T) {
	// Weights of 1e200 would overflow totalPosW * totalNegW in naive denominator multiplication.
	yBin := []float64{0, 1}
	pBin := []float64{0.1, 0.9}
	hugeW := []float64{1e200, 1e200}
	auc, err := metrics.EvaluateWeighted(metrics.AUC{}, yBin, pBin, hugeW, nil)
	if err != nil || math.IsNaN(auc) || math.Abs(auc-1.0) > 1e-12 {
		t.Fatalf("expected AUC=1.0 without overflow on 1e200 weights, got %v err=%v", auc, err)
	}

	if _, err := metrics.EvaluateWeighted(metrics.MError{NumClass: 3}, []float64{9}, []float64{0.5, 0.3, 0.2}, []float64{1}, nil); err == nil {
		t.Fatal("expected error on out-of-range class label in MError")
	}
	if _, err := metrics.EvaluateWeighted(metrics.MError{NumClass: 3}, []float64{0}, []float64{math.NaN(), 0.3, 0.2}, []float64{1}, nil); err == nil {
		t.Fatal("expected error on NaN prediction in MError")
	}

	// Reject non-finite inputs across scalar weighted metrics and fractional labels in multiclass metrics.
	for _, m := range []metrics.Metric{
		metrics.RMSE{},
		metrics.MAE{},
		metrics.MAPE{},
		metrics.RMSLE{},
		metrics.LogLoss{},
		metrics.Error{},
	} {
		if _, err := metrics.EvaluateWeighted(m, []float64{1}, []float64{math.NaN()}, []float64{1}, nil); err == nil {
			t.Fatalf("%s: expected error on NaN prediction", m.Name())
		}
		if _, err := metrics.EvaluateWeighted(m, []float64{1}, []float64{math.Inf(1)}, []float64{1}, nil); err == nil {
			t.Fatalf("%s: expected error on +Inf prediction", m.Name())
		}
	}
	if _, err := metrics.EvaluateWeighted(metrics.AUC{}, []float64{0, 1}, []float64{0.1, math.Inf(1)}, []float64{1, 1}, nil); err == nil {
		t.Fatal("auc: expected error on +Inf prediction")
	}
	if _, err := metrics.EvaluateWeighted(metrics.MLogLoss{NumClass: 3}, []float64{0.5}, []float64{0.5, 0.3, 0.2}, []float64{1}, nil); err == nil {
		t.Fatal("mlogloss: expected error on fractional label")
	}
	if _, err := metrics.EvaluateWeighted(metrics.MError{NumClass: 3}, []float64{0.5}, []float64{0.5, 0.3, 0.2}, []float64{1}, nil); err == nil {
		t.Fatal("merror: expected error on fractional label")
	}
}

func TestAUCPRDistinctFromAUCAndWeighted(t *testing.T) {
	m, err := metrics.Resolve("aucpr", metrics.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if m.Name() != "aucpr" || !m.HigherIsBetter() {
		t.Fatalf("unexpected aucpr meta: name=%q higher=%v", m.Name(), m.HigherIsBetter())
	}
	// Construct predictions where ROC-AUC != PR-AUC:
	// scores desc: 0.9(0), 0.8(1), 0.7(0), 0.6(1)
	// ROC-AUC = 0.5, PR-AUC (step/AP): at idx 1 (recall=0.5, prec=0.5), idx 3 (recall=1.0, prec=0.5) => 0.5
	// Use 0.9(1), 0.8(0), 0.7(0), 0.6(1): ROC-AUC = 0.75, AP = 0.5*(1/1 + 2/4) = 0.75; try 0.9(0), 0.8(0), 0.7(1), 0.6(0), 0.5(1):
	// ROC-AUC = (2 + 1) / (2*3) = 0.5; AP = 0.5*(1/3 + 2/5) = 11/30 = 0.366666...
	y := []float64{0, 0, 1, 0, 1}
	p := []float64{0.9, 0.8, 0.7, 0.6, 0.5}
	aucpr, err := m.Evaluate(y, p)
	if err != nil {
		t.Fatal(err)
	}
	auc, err := (metrics.AUC{}).Evaluate(y, p)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(aucpr-auc) < 0.05 {
		t.Fatalf("aucpr (%v) must not silently match ROC-AUC (%v)", aucpr, auc)
	}
	want := 0.5 * (1.0/3.0 + 2.0/5.0)
	if math.Abs(aucpr-want) > 1e-12 {
		t.Fatalf("aucpr=%v want %v", aucpr, want)
	}
	// Weighted check: upweighting sample 0 (neg with score 0.9) to 10 lowers precision at both positives.
	w := []float64{10, 1, 1, 1, 1}
	wVal, err := metrics.EvaluateWeighted(m, y, p, w, nil)
	if err != nil {
		t.Fatal(err)
	}
	if wVal >= aucpr {
		t.Fatalf("expected heavy top false positive to reduce weighted aucpr: got %v >= %v", wVal, aucpr)
	}
}

func TestCoxEvaluateWeightedRejectsGroups(t *testing.T) {
	m := metrics.CoxNLogLik{}
	if _, err := metrics.EvaluateWeighted(m, []float64{1, 2}, []float64{0.1, 0.2}, []float64{1, 1}, []int{1, 1}); err == nil {
		t.Fatal("expected error when EvaluateWeighted passes groups to CoxNLogLik")
	}
}

func TestAUCPRRejectsNonNilEmptyWeights(t *testing.T) {
	m := metrics.AUCPR{}
	if _, err := m.EvaluateWeighted([]float64{1, 0}, []float64{0.9, 0.1}, []float64{}); err == nil {
		t.Fatal("expected error when non-nil empty weights slice is passed to AUCPR.EvaluateWeighted")
	}
}
