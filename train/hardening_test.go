package train_test

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/linkerlin/leaves/v2/booster"
	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/train"
)

func TestDARTNoPermanentZeroWeightTrees(t *testing.T) {
	vals := make([]float64, 40)
	labels := make([]float64, 40)
	for i := range vals {
		vals[i] = float64(i)
		labels[i] = float64(i%5) * 0.5
	}
	dm, err := data.NewDense(vals, 40, 1, labels, nil)
	if err != nil {
		t.Fatal(err)
	}
	l, err := train.NewLearner(train.Config{
		Objective:    train.ObjectiveSquaredError,
		NumRound:     10,
		MaxDepth:     2,
		LearningRate: 0.3,
		Seed:         7,
		DART: &booster.DARTConfig{
			RateDrop:      0.4,
			SkipDrop:      1,
			NormalizeType: "tree",
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Fit(dm); err != nil {
		t.Fatal(err)
	}
	f := l.Model().Forest
	if len(f.WeightDrop) != 10 {
		t.Fatalf("WeightDrop len=%d want 10", len(f.WeightDrop))
	}
	for i, w := range f.WeightDrop {
		if w <= 0 || math.IsNaN(w) {
			t.Fatalf("tree %d permanently zeroed/invalid WeightDrop=%v", i, w)
		}
	}
}

func TestScalePosWeightBinaryOnly(t *testing.T) {
	dm, err := data.NewDense([]float64{0, 1, 2, 3}, 4, 1, []float64{0, 1, 2, 3}, nil)
	if err != nil {
		t.Fatal(err)
	}
	l1, err := train.NewLearner(train.Config{
		Objective:      train.ObjectiveSquaredError,
		NumRound:       3,
		TreeMethod:     train.TreeMethodExact,
		ScalePosWeight: 10.0,
	})
	if err != nil {
		t.Fatal(err)
	}
	l2, err := train.NewLearner(train.Config{
		Objective:      train.ObjectiveSquaredError,
		NumRound:       3,
		TreeMethod:     train.TreeMethodExact,
		ScalePosWeight: 1.0,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := l1.Fit(dm); err != nil {
		t.Fatal(err)
	}
	if err := l2.Fit(dm); err != nil {
		t.Fatal(err)
	}
	p1 := make([]float64, 4)
	p2 := make([]float64, 4)
	_ = l1.PredictMargins(dm, p1)
	_ = l2.PredictMargins(dm, p2)
	for i := range p1 {
		if math.Abs(p1[i]-p2[i]) > 1e-12 {
			t.Fatalf("ScalePosWeight affected regression pred[%d]: %v vs %v", i, p1[i], p2[i])
		}
	}
}

func TestFitSurvivalRespectsAFT(t *testing.T) {
	dm, err := data.NewDense([]float64{1, 2, 3, 4}, 4, 1, []float64{2.0, -3.0, 5.0, -4.0}, nil)
	if err != nil {
		t.Fatal(err)
	}
	l, err := train.FitSurvival(train.Config{
		Objective:  train.ObjectiveSurvivalAFT,
		NumRound:   2,
		TreeMethod: train.TreeMethodExact,
	}, dm)
	if err != nil {
		t.Fatal(err)
	}
	if l.Model() == nil || len(l.Model().Forest.Trees) != 2 {
		t.Fatalf("unexpected AFT model")
	}
}

func TestCheckpointPreservesMetadataOnResume(t *testing.T) {
	dm, err := data.NewDense([]float64{0, 1, 2, 3, 4, 5}, 3, 2, []float64{0, 1, 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	dm.FNames = []string{"feat_a", "feat_b"}
	dm.CategoryMaps = map[string]map[string]float64{"feat_a": {"x": 0, "y": 1}}

	ckpt := filepath.Join(t.TempDir(), "ckpt.json")
	l, err := train.NewLearner(train.Config{
		Objective:       train.ObjectiveSquaredError,
		NumRound:        2,
		MaxDepth:        2,
		TreeMethod:      train.TreeMethodExact,
		CheckpointPath:  ckpt,
		CheckpointEvery: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Fit(dm); err != nil {
		t.Fatal(err)
	}

	resumed, err := train.LoadCheckpoint(ckpt, train.Config{NumRound: 4, TreeMethod: train.TreeMethodExact})
	if err != nil {
		t.Fatal(err)
	}
	m := resumed.Model()
	if len(m.FeatureNames) != 2 || m.FeatureNames[0] != "feat_a" {
		t.Fatalf("FeatureNames lost on resume: %+v", m.FeatureNames)
	}
	if len(m.CategoryMaps) == 0 {
		t.Fatal("CategoryMaps lost on resume")
	}
	if len(resumed.MetricHistory()) != 2 {
		t.Fatalf("MetricHistory len=%d want 2", len(resumed.MetricHistory()))
	}
}

func TestLearnerEvalAppliesSampleWeights(t *testing.T) {
	// Make row 0 error=0 (w=100) and row 1 error=2 (w=1) vs swapped weights.
	x := []float64{0, 1, 2, 3}
	y := []float64{0, 10, 0, 10}
	dm1, err := data.NewDense(x, 4, 1, y, []float64{100, 1, 100, 1})
	if err != nil {
		t.Fatal(err)
	}
	dm2, err := data.NewDense(x, 4, 1, y, []float64{1, 100, 1, 100})
	if err != nil {
		t.Fatal(err)
	}
	l, err := train.NewLearner(train.Config{
		Objective:  train.ObjectiveSquaredError,
		EvalMetric: "rmse",
		NumRound:   1,
		MaxDepth:   1,
		TreeMethod: train.TreeMethodExact,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Fit(dm1); err != nil {
		t.Fatal(err)
	}
	s1, err := l.Eval(dm1)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := l.Eval(dm2)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(s1-s2) < 1e-2 {
		t.Fatalf("Eval ignored sample weights: s1=%v s2=%v", s1, s2)
	}
}

func TestLoadCheckpointHistDoesNotPanicAndResumes(t *testing.T) {
	vals := make([]float64, 40)
	labels := make([]float64, 40)
	for i := range vals {
		vals[i] = float64(i)
		labels[i] = float64(i) * 0.25
	}
	dm, err := data.NewDense(vals, 40, 1, labels, nil)
	if err != nil {
		t.Fatal(err)
	}
	ckpt := filepath.Join(t.TempDir(), "ckpt_hist.json")
	l, err := train.NewLearner(train.Config{
		Objective:       train.ObjectiveSquaredError,
		NumRound:        3,
		MaxDepth:        2,
		TreeMethod:      train.TreeMethodHist,
		CheckpointPath:  ckpt,
		CheckpointEvery: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Fit(dm); err != nil {
		t.Fatal(err)
	}
	resumed, err := train.LoadCheckpoint(ckpt, train.Config{
		NumRound:   5,
		TreeMethod: train.TreeMethodHist,
	})
	if err != nil {
		t.Fatalf("LoadCheckpoint(hist): %v", err)
	}
	if err := resumed.Fit(dm); err != nil {
		t.Fatalf("resumed Fit(hist): %v", err)
	}
	if resumed.BoostRounds() != 5 {
		t.Fatalf("BoostRounds=%d want 5", resumed.BoostRounds())
	}
}

func TestNewLearnerFailFastAndNoEarlyStopMutation(t *testing.T) {
	badConfigs := []train.Config{
		{Objective: train.ObjectiveSquaredError, LearningRate: -0.1},
		{Objective: train.ObjectiveSquaredError, LearningRate: math.NaN()},
		{Objective: train.ObjectiveSquaredError, Subsample: 1.5},
		{Objective: train.ObjectiveSquaredError, ColsampleByTree: math.NaN()},
		{Objective: train.ObjectiveSquaredError, Lambda: -1},
		{Objective: train.ObjectiveSquaredError, Gamma: -0.5},
		{Objective: train.ObjectiveSquaredError, MinHessian: -1},
		{Objective: train.ObjectiveSquaredError, Booster: "typo_booster"},
		{Objective: train.ObjectiveSquaredError, TreeMethod: "typo_method"},
	}
	for i, cfg := range badConfigs {
		if _, err := train.NewLearner(cfg); err == nil {
			t.Fatalf("case %d: expected fail-fast error for %+v", i, cfg)
		}
	}

	es := &train.EarlyStopping{Rounds: 3}
	if _, err := train.NewLearner(train.Config{
		Objective: train.ObjectiveBinaryLogistic,
		EarlyStop: es,
	}); err != nil {
		t.Fatal(err)
	}
	if es.Maximize || es.BestScore != 0 {
		t.Fatalf("NewLearner mutated caller EarlyStopping: %+v", es)
	}

	ckpt := filepath.Join(t.TempDir(), "ckpt_round_guard.json")
	l, err := train.NewLearner(train.Config{
		Objective:       train.ObjectiveSquaredError,
		Booster:         train.BoosterGBLinear,
		NumRound:        3,
		CheckpointPath:  ckpt,
		CheckpointEvery: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	dm, _ := data.NewDense([]float64{0, 1, 2, 3}, 4, 1, []float64{0, 1, 2, 3}, nil)
	if err := l.Fit(dm); err != nil {
		t.Fatal(err)
	}
	if _, err := train.LoadCheckpoint(ckpt, train.Config{NumRound: 2}); err == nil {
		t.Fatal("expected error when NumRound <= checkpoint round")
	}
	resumed, err := train.LoadCheckpoint(ckpt, train.Config{NumRound: 5})
	if err != nil {
		t.Fatalf("LoadCheckpoint(gblinear): %v", err)
	}
	if err := resumed.Fit(dm); err != nil {
		t.Fatalf("resumed gblinear Fit: %v", err)
	}
}
