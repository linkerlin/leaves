// Package evolve manages experiment ledgers, Pareto selection, and evolutionary
// hyperparameter operators for iterative model optimization.
package evolve

import (
	"math"
)

// MetricsSchemaVersion is the schema version for metrics and CLI output documents.
const MetricsSchemaVersion = 1

// ParamsRecord holds all reproducible training knobs stored in metrics and runs ledgers.
type ParamsRecord struct {
	Rounds               int     `json:"rounds"`
	Depth                int     `json:"depth"`
	MaxLeaves            int     `json:"max_leaves,omitempty"`
	LR                   float64 `json:"lr"`
	Lambda               float64 `json:"lambda"`
	MinChildWeight       float64 `json:"min_child_weight"`
	Gamma                float64 `json:"gamma"`
	MaxBin               int     `json:"max_bin"`
	Subsample            float64 `json:"subsample"`
	Colsample            float64 `json:"colsample"`
	TreeMethod           string  `json:"tree_method"`
	Seed                 int64   `json:"seed"`
	NumClass             int     `json:"num_class,omitempty"`
	NumTarget            int     `json:"num_target,omitempty"`
	NDCGK                int     `json:"ndcg_k,omitempty"`
	EarlyStop            int     `json:"early_stop,omitempty"`
	CVFolds              int     `json:"cv_folds,omitempty"`
	Val                  string  `json:"val,omitempty"`
	EvalMetric           string  `json:"eval_metric,omitempty"`
	LabelCol             string  `json:"label_col,omitempty"`
	DropCols             string  `json:"drop_cols,omitempty"`
	Booster              string  `json:"booster,omitempty"`
	RateDrop             float64 `json:"rate_drop,omitempty"`
	SkipDrop             float64 `json:"skip_drop,omitempty"`
	Monotone             string  `json:"monotone,omitempty"`
	LRDecay              float64 `json:"lr_decay,omitempty"`
	BatchRows            int     `json:"batch_rows,omitempty"`
	NAPolicy             string  `json:"na_policy,omitempty"`
	AutoEncode           bool    `json:"auto_encode,omitempty"`
	WeightCol            string  `json:"weight_col,omitempty"`
	ScalePosWeight       float64 `json:"scale_pos_weight,omitempty"`
	TweedieVariancePower float64 `json:"tweedie_variance_power,omitempty"`
	MultiOutputTree      bool    `json:"multi_output_tree,omitempty"`
	NumParallelTree      int     `json:"num_parallel_tree,omitempty"`
}

// BinaryDiagnostics holds thresholded classification metrics for binary objectives.
type BinaryDiagnostics struct {
	AUC             float64        `json:"auc"`
	AccuracyAt05    float64        `json:"accuracy_at_05"`
	F1At05          float64        `json:"f1_at_05"`
	BestThreshold   float64        `json:"best_threshold"`
	BestF1          float64        `json:"best_f1"`
	BestPrecision   float64        `json:"best_precision"`
	BestRecall      float64        `json:"best_recall"`
	BestAccuracy    float64        `json:"best_accuracy"`
	ConfusionMatrix map[string]int `json:"confusion_matrix"`
}

// RegressionDiagnostics holds residual error distribution statistics.
type RegressionDiagnostics struct {
	R2           float64 `json:"r2"`
	MAE          float64 `json:"mae"`
	RMSE         float64 `json:"rmse"`
	MedAE        float64 `json:"medae"`
	P90AbsError  float64 `json:"p90_abs_error"`
	MaxAbsError  float64 `json:"max_abs_error"`
	MeanResidual float64 `json:"mean_residual"`
	OutlierRatio float64 `json:"outlier_ratio"`
}

// MulticlassDiagnostics holds per-class and macro metrics plus confusion matrix.
type MulticlassDiagnostics struct {
	Accuracy        float64   `json:"accuracy"`
	MacroF1         float64   `json:"macro_f1"`
	MacroPrecision  float64   `json:"macro_precision"`
	MacroRecall     float64   `json:"macro_recall"`
	PerClassF1      []float64 `json:"per_class_f1"`
	ConfusionMatrix [][]int   `json:"confusion_matrix"`
}

// RankingDiagnostics holds query-level ranking cutoffs and structure counts.
type RankingDiagnostics struct {
	NQueries            int     `json:"n_queries"`
	MeanGroupSize       float64 `json:"mean_group_size"`
	MinGroupSize        int     `json:"min_group_size"`
	MaxGroupSize        int     `json:"max_group_size"`
	ZeroRelevantQueries int     `json:"zero_relevant_queries"`
	NDCGAt1             float64 `json:"ndcg_at_1"`
	NDCGAt3             float64 `json:"ndcg_at_3"`
	NDCGAt5             float64 `json:"ndcg_at_5"`
	NDCGAt10            float64 `json:"ndcg_at_10"`
	MAP                 float64 `json:"map"`
	MRR                 float64 `json:"mrr"`
}

// MetricsDoc is the canonical JSON output contract for train and eval.
type MetricsDoc struct {
	SchemaVersion         int                    `json:"schema_version"`
	Objective             string                 `json:"objective"`
	Metric                string                 `json:"metric"`
	Value                 float64                `json:"value"`
	Maximize              bool                   `json:"maximize"`
	NRows                 int                    `json:"n_rows"`
	NFeatures             int                    `json:"n_features,omitempty"`
	CVFolds               int                    `json:"cv_folds,omitempty"`
	CVMean                float64                `json:"cv_mean,omitempty"`
	CVStd                 float64                `json:"cv_std,omitempty"`
	FoldMetrics           []float64              `json:"fold_metrics,omitempty"`
	CVBestRounds          []int                  `json:"cv_best_rounds,omitempty"`
	CVBestRoundMean       float64                `json:"cv_best_round_mean,omitempty"`
	TrainMetric           float64                `json:"train_metric,omitempty"`
	BestRound             int                    `json:"best_round,omitempty"`
	StoppedRound          int                    `json:"stopped_round,omitempty"`
	ModelRound            int                    `json:"model_round,omitempty"`
	TrainAccel            string                 `json:"train_accel,omitempty"`
	FinalModel            string                 `json:"final_model,omitempty"`
	FinalRound            int                    `json:"final_round,omitempty"`
	NTrees                int                    `json:"n_trees,omitempty"`
	ElapsedMS             int64                  `json:"elapsed_ms,omitempty"`
	BinaryDiagnostics     *BinaryDiagnostics     `json:"binary_diagnostics,omitempty"`
	RegressionDiagnostics *RegressionDiagnostics `json:"regression_diagnostics,omitempty"`
	MulticlassDiagnostics *MulticlassDiagnostics `json:"multiclass_diagnostics,omitempty"`
	RankingDiagnostics    *RankingDiagnostics    `json:"ranking_diagnostics,omitempty"`
	Params                *ParamsRecord          `json:"params,omitempty"`
}

// RunRecord is a single line in the JSONL experiment runs ledger.
type RunRecord struct {
	Tag         string        `json:"tag"`
	TS          string        `json:"ts"`
	Model       string        `json:"model,omitempty"`
	Objective   string        `json:"objective,omitempty"`
	Metric      string        `json:"metric"`
	Value       float64       `json:"value"`
	Maximize    bool          `json:"maximize"`
	CVMean      float64       `json:"cv_mean,omitempty"`
	CVStd       float64       `json:"cv_std,omitempty"`
	FoldMetrics []float64     `json:"fold_metrics,omitempty"`
	BestRound   int           `json:"best_round,omitempty"`
	ModelRound  int           `json:"model_round,omitempty"`
	NTrees      int           `json:"n_trees,omitempty"`
	ElapsedMS   int64         `json:"elapsed_ms"`
	Params      *ParamsRecord `json:"params,omitempty"`
}

// NewParamsRecord constructs a ParamsRecord from training flags.
func NewParamsRecord(
	rounds, depth, maxLeaves int,
	lr, lambda, minChildWeight, gamma float64,
	maxBin int,
	subsample, colsample float64,
	treeMethod string,
	seed int64,
	numClass, numTarget, ndcgK, earlyStop, cv int,
	evalMetric string,
) *ParamsRecord {
	p := &ParamsRecord{
		Rounds:         rounds,
		Depth:          depth,
		MaxLeaves:      maxLeaves,
		LR:             lr,
		Lambda:         lambda,
		MinChildWeight: minChildWeight,
		Gamma:          gamma,
		MaxBin:         maxBin,
		Subsample:      subsample,
		Colsample:      colsample,
		TreeMethod:     treeMethod,
		Seed:           seed,
		NumClass:       numClass,
		NumTarget:      numTarget,
		EarlyStop:      earlyStop,
		CVFolds:        cv,
		EvalMetric:     evalMetric,
	}
	if ndcgK > 0 {
		p.NDCGK = ndcgK
	}
	return p
}

// Round4 rounds finite values to 4 decimal places while preserving NaN/Inf.
func Round4(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return v
	}
	return math.Round(v*10000) / 10000
}
