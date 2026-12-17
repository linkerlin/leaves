package metrics_test

import (
	"math"
	"testing"

	"github.com/linkerlin/leaves/v2/metrics"
	"github.com/linkerlin/leaves/v2/objective"
)

func TestCoxNLogLikMatchesObjectiveAndRejectsTiesSplit(t *testing.T) {
	y := []float64{1, -2, 2, 2, -5, 8}
	p := []float64{0.1, -0.2, 0.4, -0.3, 0.0, 0.7}
	w := []float64{1, 2, 0.5, 1.5, 1, 0.25}

	m, err := metrics.Resolve("cox-nloglik", metrics.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if m.Name() != "cox-nloglik" || m.HigherIsBetter() {
		t.Fatalf("name=%q higher=%v", m.Name(), m.HigherIsBetter())
	}
	got, err := m.(metrics.WeightedMetric).EvaluateWeighted(y, p, w)
	if err != nil {
		t.Fatal(err)
	}
	want, err := (objective.Cox{}).PartialNLL(p, y, w)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("metric %v != objective %v", got, want)
	}
	if _, err := m.EvaluatePerGroup(y, p, []int{3, 3}); err == nil {
		t.Fatal("expected error when splitting a Cox risk set")
	}
	if _, err := metrics.Resolve("cox_nloglik", metrics.Options{}); err != nil {
		t.Fatal(err)
	}
}
