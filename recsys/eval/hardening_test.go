package eval

import (
	"math"
	"strings"
	"testing"

	"github.com/linkerlin/leaves/v2/recsys"
	"github.com/linkerlin/leaves/v2/recsys/contract"
)

func TestNDCGAtKPositivesBelowHitsAndBeyondK(t *testing.T) {
	// Labels = [0, 1, 0, 1] with k=3:
	// - totalPos = 2 (at indices 1 and 3; index 3 is beyond k=3)
	// - dcg@3 = 1/log2(1+2) = 1/log2(3)
	// - idcg@3 = 1/log2(2) + 1/log2(3) (both positives ideally at rank 0 and 1)
	groups := []RankGroup{
		{SubjectID: "u1", Labels: []float64{0, 1, 0, 1}},
	}
	got := NDCGAtK(groups, 3)
	dcg := 1.0 / math.Log2(3)
	idcg := 1.0/math.Log2(2) + 1.0/math.Log2(3)
	want := dcg / idcg
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("NDCGAtK([0,1,0,1], 3) = %.12f, want %.12f", got, want)
	}

	// Labels = [0, 0, 0, 1] with k=3 -> positive beyond k => dcg=0, idcg=1 => 0 (not NaN)
	gotZero := NDCGAtK([]RankGroup{{SubjectID: "u2", Labels: []float64{0, 0, 0, 1}}}, 3)
	if gotZero != 0 || math.IsNaN(gotZero) {
		t.Fatalf("expected 0, got %v", gotZero)
	}
}

func TestGateBlocksNonFiniteMetrics(t *testing.T) {
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		r := &Report{
			SchemaVersion: SchemaVersion,
			Metrics:       map[string]float64{"ndcg_at_k": bad},
		}
		cfg := Config{
			Thresholds: []Threshold{
				{Layer: LayerCandidateRank, Name: "ndcg_at_k", Min: minF(0.1), Level: contract.StatusWarn},
			},
		}
		Gate(cfg, r)
		if r.Status != contract.StatusBlock || len(r.Gates) != 1 || r.Gates[0].Status != contract.StatusBlock {
			t.Fatalf("non-finite %v must block regardless of warn level, got report=%+v", bad, r)
		}
	}
}

func TestEvalHardeningDedupMAPCapPositivesAndPlusInf(t *testing.T) {
	// Duplicate ranked item must not inflate RecallAtK > 1.0
	rel := map[string]map[string]bool{"u1": {"i1": true}}
	rk := map[string][]string{"u1": {"i1", "i1", "i2"}}
	if got := RecallAtK(rel, rk, 3); got != 1.0 {
		t.Fatalf("RecallAtK duplicate item got %v, want 1.0", got)
	}

	// MAP@2 on [1, 1, 1] has min(total=3, k=2)=2 denominator -> (1 + 1)/2 = 1.0
	if got := MAPAtK([]RankGroup{{SubjectID: "u1", Labels: []float64{1, 1, 1}}}, 2); math.Abs(got-1.0) > 1e-12 {
		t.Fatalf("MAPAtK([1,1,1], 2) = %v, want 1.0", got)
	}

	// Max == nil bound must format as +inf, not -inf
	r := &Report{SchemaVersion: SchemaVersion, Metrics: map[string]float64{"x": -10}}
	Gate(Config{Thresholds: []Threshold{{Layer: LayerDeal, Name: "x", Min: minF(0), Level: contract.StatusBlock}}}, r)
	if !strings.Contains(r.Gates[0].Reason, "+inf]") {
		t.Fatalf("expected +inf upper bound in reason, got %q", r.Gates[0].Reason)
	}

	// RankViews ignores Score <= 0 and deterministically puts NaN last
	samples := []recsys.Interaction{
		{User: "u1", Item: "pos", Score: 1.0},
		{User: "u1", Item: "neg", Score: 0.0},
	}
	scored := []recsys.ManifestRow{
		{User: "u1", Item: "neg", Score: math.NaN()},
		{User: "u1", Item: "pos", Score: 0.5},
	}
	rv, _, groups := RankViews(samples, scored)
	if rv["u1"]["neg"] || !rv["u1"]["pos"] {
		t.Fatalf("RankViews treated Score<=0 as relevant: %+v", rv)
	}
	if len(groups) != 1 || groups[0].Labels[0] != 1 {
		t.Fatalf("RankViews NaN sorting unstable: %+v", groups)
	}
}
