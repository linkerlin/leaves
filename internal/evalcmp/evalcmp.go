package evalcmp

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"
	"time"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/internal/artifact"
	"github.com/linkerlin/leaves/v2/internal/dataset"
	"github.com/linkerlin/leaves/v2/internal/evolve"
	"github.com/linkerlin/leaves/v2/metrics"
)

// EvalOptions configures single-model evaluation.
type EvalOptions struct {
	ModelPath  string
	DataPath   string
	EvalMetric string
	Objective  string
	NAPolicy   string
	AutoEncode bool
	NumTarget  int
	LabelCol   string
	DropCols   string
	WeightCol  string
}

// Eval evaluates a loaded model in a single pass with sample weight support.
func Eval(opts EvalOptions) (evolve.MetricsDoc, error) {
	lm, err := artifact.LoadModel(opts.ModelPath, true)
	if err != nil {
		return evolve.MetricsDoc{}, fmt.Errorf("load model: %w", err)
	}
	defer lm.Close()

	obj := opts.Objective
	if obj == "" {
		obj = lm.Objective
	}
	metric := opts.EvalMetric
	if metric == "" {
		metric = DefaultMetric(obj)
	}

	nc := lm.Ensemble.NOutputGroups()
	if nc < 1 {
		nc = 1
	}
	nt := opts.NumTarget
	if nt < 2 && nc > 1 && !IsMulticlassObjective(obj) {
		nt = nc
	}

	res, err := dataset.LoadMatrix(dataset.LoadOptions{
		Path:             opts.DataPath,
		NAPolicy:         opts.NAPolicy,
		NumTarget:        nt,
		LabelCol:         opts.LabelCol,
		DropCols:         opts.DropCols,
		WeightCol:        opts.WeightCol,
		AutoEncode:       opts.AutoEncode,
		CategoryMaps:     lm.CategoryMaps,
		ExpectedFeatures: lm.FeatureNames,
	})
	if err != nil {
		return evolve.MetricsDoc{}, err
	}
	dm := res.Matrix
	if err := dataset.RequireLabelColumn(dm, opts.DataPath, nt); err != nil {
		return evolve.MetricsDoc{}, err
	}
	if err := dataset.ValidateLabelsForObjective(dm.Labels(), obj, nc); err != nil {
		return evolve.MetricsDoc{}, err
	}
	vals, err := dataset.DenseVals(dm)
	if err != nil {
		return evolve.MetricsDoc{}, err
	}

	preds := make([]float64, dm.NumRow()*nc)
	if err := lm.Ensemble.PredictDense(vals, dm.NumRow(), dm.NumCol(), preds, 0, 0); err != nil {
		return evolve.MetricsDoc{}, fmt.Errorf("predict: %w", err)
	}

	groups := dataset.GroupsOf(dm)
	mt, err := metrics.Resolve(metric, metrics.Options{NumClass: nc, Groups: groups})
	if err != nil {
		return evolve.MetricsDoc{}, fmt.Errorf("resolve metric %q: %w", metric, err)
	}
	metricPreds := MetricInputs(metric, obj, preds, nc)
	labels := dm.Labels()
	if nt >= 2 {
		if mtm, ok := data.AsMultiTarget(dm); ok {
			labels = mtm.Targets()
			if !IsMulticlassObjective(obj) {
				metricPreds = preds
			}
		}
	}

	weights := expandedWeights(dm.Weights(), dm.NumRow(), len(labels))
	var score float64
	if len(weights) > 0 {
		score, err = metrics.EvaluateWeighted(mt, labels, metricPreds, weights, groups)
	} else {
		score, err = metrics.Evaluate(mt, labels, metricPreds, groups)
	}
	if err != nil {
		return evolve.MetricsDoc{}, fmt.Errorf("evaluate: %w", err)
	}
	if math.IsNaN(score) || math.IsInf(score, 0) {
		return evolve.MetricsDoc{}, fmt.Errorf("evaluate %s produced non-finite score %v", metric, score)
	}

	doc := evolve.MetricsDoc{
		SchemaVersion: evolve.MetricsSchemaVersion,
		Objective:     obj,
		Metric:        metric,
		Value:         score,
		Maximize:      mt.HigherIsBetter(),
		NRows:         dm.NumRow(),
		NFeatures:     dm.NumCol(),
	}
	if obj == "binary:logistic" && nc == 1 {
		probs := make([]float64, len(preds))
		for i, raw := range preds {
			probs[i] = Sigmoid(raw)
		}
		doc.BinaryDiagnostics = ComputeBinaryDiagnostics(labels, probs)
	} else if IsMulticlassObjective(obj) && nc >= 2 {
		doc.MulticlassDiagnostics = ComputeMulticlassDiagnostics(labels, preds, nc)
	} else if nt < 2 && nc == 1 && (obj == "" || obj == "reg:squarederror" || obj == "reg:tweedie" || obj == "reg:gamma" || obj == "count:poisson") {
		if len(groups) > 0 && strings.HasPrefix(metric, "ndcg") {
			doc.RankingDiagnostics = ComputeRankingDiagnostics(labels, preds, groups)
		} else {
			regPreds := MetricInputs("rmse", obj, preds, 1)
			doc.RegressionDiagnostics = ComputeRegressionDiagnostics(labels, regPreds)
		}
	} else if len(groups) > 0 {
		doc.RankingDiagnostics = ComputeRankingDiagnostics(labels, preds, groups)
	}
	if nt >= 2 {
		doc.Params = &evolve.ParamsRecord{NumTarget: nt, EvalMetric: metric}
	}
	return doc, nil
}

func expandedWeights(w []float64, nRows, labelLen int) []float64 {
	if len(w) == 0 || len(w) != nRows {
		return nil
	}
	if labelLen == nRows {
		return w
	}
	if nRows > 0 && labelLen%nRows == 0 {
		nt := labelLen / nRows
		out := make([]float64, labelLen)
		for i := 0; i < nRows; i++ {
			for j := 0; j < nt; j++ {
				out[i*nt+j] = w[i]
			}
		}
		return out
	}
	return nil
}

// CompareOptions configures multi-model comparison with paired bootstrap significance.
type CompareOptions struct {
	ModelPaths []string
	DataPath   string
	EvalMetric string
	Objective  string
	Bootstrap  int
	Seed       int64
	NumTarget  int
	LabelCol   string
	DropCols   string
	NAPolicy   string
	AutoEncode bool
}

// CompareModelEntry holds per-model comparison statistics.
type CompareModelEntry struct {
	Model         string     `json:"model"`
	Format        string     `json:"format,omitempty"`
	Objective     string     `json:"objective"`
	Metric        string     `json:"metric"`
	Value         float64    `json:"value"`
	NTrees        int        `json:"n_trees"`
	InferUS       int64      `json:"infer_us"`
	DeltaVsBase   float64    `json:"delta_vs_baseline"`
	DeltaPct      float64    `json:"delta_pct"`
	Better        bool       `json:"better_than_baseline"`
	WinRate       float64    `json:"bootstrap_win_rate,omitempty"`
	ImprovementCI [2]float64 `json:"bootstrap_improvement_ci95,omitempty"`
	Significant   bool       `json:"significant"`
}

// Compare evaluates multiple models on the same dataset and runs paired bootstrap tests.
func Compare(opts CompareOptions) (map[string]any, error) {
	if len(opts.ModelPaths) < 2 {
		return nil, fmt.Errorf("at least 2 model paths required")
	}

	obj := opts.Objective
	var catMaps map[string]map[string]float64
	var expectedFeats []string
	loaded := make([]*artifact.LoadedModel, len(opts.ModelPaths))
	defer func() {
		for _, m := range loaded {
			if m != nil {
				_ = m.Close()
			}
		}
	}()

	for i, mp := range opts.ModelPaths {
		lm, err := artifact.LoadModel(mp, true)
		if err != nil {
			return nil, fmt.Errorf("load model %s: %w", mp, err)
		}
		loaded[i] = lm
		if obj == "" && lm.Objective != "" {
			obj = lm.Objective
		}
		if len(catMaps) == 0 && len(lm.CategoryMaps) > 0 {
			catMaps = lm.CategoryMaps
		}
		if len(expectedFeats) == 0 && len(lm.FeatureNames) > 0 {
			expectedFeats = lm.FeatureNames
		}
	}
	if obj == "" {
		obj = "reg:squarederror"
	}
	metric := opts.EvalMetric
	if metric == "" {
		metric = DefaultMetric(obj)
	}

	nc := loaded[0].Ensemble.NOutputGroups()
	if nc < 1 {
		nc = 1
	}
	for i := 1; i < len(loaded); i++ {
		inc := loaded[i].Ensemble.NOutputGroups()
		if inc < 1 {
			inc = 1
		}
		if inc != nc {
			return nil, fmt.Errorf("compare model output group mismatch: %s has %d, baseline %s has %d", loaded[i].Path, inc, loaded[0].Path, nc)
		}
	}
	nt := opts.NumTarget
	if nt < 2 && nc > 1 && !IsMulticlassObjective(obj) {
		nt = nc
	}

	res, err := dataset.LoadMatrix(dataset.LoadOptions{
		Path:             opts.DataPath,
		NAPolicy:         opts.NAPolicy,
		NumTarget:        nt,
		LabelCol:         opts.LabelCol,
		DropCols:         opts.DropCols,
		AutoEncode:       opts.AutoEncode,
		CategoryMaps:     catMaps,
		ExpectedFeatures: expectedFeats,
	})
	if err != nil {
		return nil, err
	}
	dm := res.Matrix
	if err := dataset.RequireLabelColumn(dm, opts.DataPath, nt); err != nil {
		return nil, err
	}
	if err := dataset.ValidateLabelsForObjective(dm.Labels(), obj, nc); err != nil {
		return nil, err
	}
	vals, err := dataset.DenseVals(dm)
	if err != nil {
		return nil, err
	}

	groups := dataset.GroupsOf(dm)
	mt, err := metrics.Resolve(metric, metrics.Options{NumClass: nc, Groups: groups})
	if err != nil {
		return nil, fmt.Errorf("resolve metric %q: %w", metric, err)
	}
	maximize := mt.HigherIsBetter()

	labels := dm.Labels()
	if nt >= 2 {
		if mtm, ok := data.AsMultiTarget(dm); ok {
			labels = mtm.Targets()
		}
	}

	nRows := dm.NumRow()
	nCols := dm.NumCol()
	entries := make([]CompareModelEntry, len(opts.ModelPaths))
	allMetricPreds := make([][]float64, len(opts.ModelPaths))

	for idx, lm := range loaded {
		nTrees := len(lm.Ensemble.NLeaves())
		if nTrees <= 0 {
			nTrees = lm.Ensemble.NEstimators() * lm.Ensemble.NRawOutputGroups()
		}
		modelVals := vals
		modelCols := nCols
		if !sameStringSlice(lm.FeatureNames, expectedFeats) || !sameCategoryMaps(lm.CategoryMaps, catMaps) {
			mRes, mErr := dataset.LoadMatrix(dataset.LoadOptions{
				Path:             opts.DataPath,
				NAPolicy:         opts.NAPolicy,
				NumTarget:        nt,
				LabelCol:         opts.LabelCol,
				DropCols:         opts.DropCols,
				AutoEncode:       opts.AutoEncode,
				CategoryMaps:     lm.CategoryMaps,
				ExpectedFeatures: lm.FeatureNames,
			})
			if mErr != nil {
				return nil, fmt.Errorf("align data for model %s: %w", lm.Path, mErr)
			}
			if mRes.Matrix.NumRow() != nRows {
				return nil, fmt.Errorf("row count mismatch for model %s: got %d, baseline %d", lm.Path, mRes.Matrix.NumRow(), nRows)
			}
			modelVals, mErr = dataset.DenseVals(mRes.Matrix)
			if mErr != nil {
				return nil, mErr
			}
			modelCols = mRes.Matrix.NumCol()
		}
		preds := make([]float64, nRows*nc)
		t0 := time.Now()
		if err := lm.Ensemble.PredictDense(modelVals, nRows, modelCols, preds, 0, 0); err != nil {
			return nil, fmt.Errorf("predict %s: %w", lm.Path, err)
		}
		inferUS := time.Since(t0).Microseconds()

		mPreds := MetricInputs(metric, obj, preds, nc)
		if nt >= 2 && !IsMulticlassObjective(obj) {
			mPreds = preds
		}
		score, err := metrics.Evaluate(mt, labels, mPreds, groups)
		if err != nil {
			return nil, fmt.Errorf("evaluate %s: %w", lm.Path, err)
		}
		if math.IsNaN(score) || math.IsInf(score, 0) {
			return nil, fmt.Errorf("evaluate %s produced non-finite score %v", lm.Path, score)
		}
		allMetricPreds[idx] = mPreds
		entries[idx] = CompareModelEntry{
			Model:     lm.Path,
			Format:    lm.FormatName,
			Objective: obj,
			Metric:    metric,
			Value:     score,
			NTrees:    nTrees,
			InferUS:   inferUS,
		}
	}

	baseScore := entries[0].Value
	basePreds := allMetricPreds[0]
	winnerIdx := 0

	for idx := range entries {
		if idx > 0 {
			diff := entries[idx].Value - baseScore
			entries[idx].DeltaVsBase = diff
			if math.Abs(baseScore) > 1e-12 {
				entries[idx].DeltaPct = (diff / math.Abs(baseScore)) * 100.0
			}
			if maximize {
				entries[idx].Better = entries[idx].Value > baseScore
			} else {
				entries[idx].Better = entries[idx].Value < baseScore
			}
			if opts.Bootstrap > 0 && len(groups) == 0 && nt < 2 {
				winRate, ciLow, ciHigh, sig := pairedBootstrap(
					mt, maximize, labels, basePreds, allMetricPreds[idx], nRows, nc, opts.Bootstrap, opts.Seed+int64(idx),
				)
				if !math.IsNaN(winRate) && !math.IsInf(winRate, 0) {
					entries[idx].WinRate = evolve.Round4(winRate)
				}
				if !math.IsNaN(ciLow) && !math.IsInf(ciLow, 0) && !math.IsNaN(ciHigh) && !math.IsInf(ciHigh, 0) {
					entries[idx].ImprovementCI = [2]float64{evolve.Round4(ciLow), evolve.Round4(ciHigh)}
				}
				entries[idx].Significant = sig
			}
		}
		if maximize {
			if entries[idx].Value > entries[winnerIdx].Value {
				winnerIdx = idx
			}
		} else if entries[idx].Value < entries[winnerIdx].Value {
			winnerIdx = idx
		}
	}

	return map[string]any{
		"schema_version": evolve.MetricsSchemaVersion,
		"data":           opts.DataPath,
		"n_rows":         nRows,
		"n_features":     nCols,
		"objective":      obj,
		"metric":         metric,
		"maximize":       maximize,
		"baseline_model": opts.ModelPaths[0],
		"winner_model":   opts.ModelPaths[winnerIdx],
		"winner_index":   winnerIdx,
		"models":         entries,
	}, nil
}

func pairedBootstrap(
	mt metrics.Metric,
	maximize bool,
	labels, basePreds, candPreds []float64,
	nRows, nc, iters int,
	seed int64,
) (winRate, ciLow, ciHigh float64, significant bool) {
	if nRows <= 1 || iters <= 0 {
		return 0, 0, 0, false
	}
	rng := rand.New(rand.NewSource(seed))
	subLabels := make([]float64, nRows)
	subBase := make([]float64, nRows*nc)
	subCand := make([]float64, nRows*nc)
	diffs := make([]float64, 0, iters)
	wins := 0

	for b := 0; b < iters; b++ {
		for i := 0; i < nRows; i++ {
			pick := rng.Intn(nRows)
			subLabels[i] = labels[pick]
			if nc == 1 {
				subBase[i] = basePreds[pick]
				subCand[i] = candPreds[pick]
			} else {
				copy(subBase[i*nc:(i+1)*nc], basePreds[pick*nc:(pick+1)*nc])
				copy(subCand[i*nc:(i+1)*nc], candPreds[pick*nc:(pick+1)*nc])
			}
		}
		sBase, err1 := mt.Evaluate(subLabels, subBase)
		sCand, err2 := mt.Evaluate(subLabels, subCand)
		if err1 != nil || err2 != nil ||
			math.IsNaN(sBase) || math.IsInf(sBase, 0) ||
			math.IsNaN(sCand) || math.IsInf(sCand, 0) {
			continue
		}
		var diff float64
		if maximize {
			diff = sCand - sBase
		} else {
			diff = sBase - sCand
		}
		diffs = append(diffs, diff)
		if diff > 0 {
			wins++
		}
	}
	if len(diffs) == 0 {
		return 0, 0, 0, false
	}
	sort.Float64s(diffs)
	winRate = float64(wins) / float64(len(diffs))
	lowIdx := int(float64(len(diffs)-1) * 0.025)
	highIdx := int(float64(len(diffs)-1) * 0.975)
	ciLow = diffs[lowIdx]
	ciHigh = diffs[highIdx]
	significant = ciLow > 0
	return winRate, ciLow, ciHigh, significant
}

func sameStringSlice(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func sameCategoryMaps(a, b map[string]map[string]float64) bool {
	if len(a) != len(b) {
		return false
	}
	for k, ma := range a {
		mb, ok := b[k]
		if !ok || len(ma) != len(mb) {
			return false
		}
		for ck, va := range ma {
			if vb, ok := mb[ck]; !ok || va != vb {
				return false
			}
		}
	}
	return true
}
