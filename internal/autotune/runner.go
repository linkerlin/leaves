// Package autotune implements strongly-typed training execution and the
// context-bounded, resumable, lesson-informed evolutionary search loop.
package autotune

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/linkerlin/leaves/v2/booster"
	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/internal/dataset"
	"github.com/linkerlin/leaves/v2/internal/evalcmp"
	"github.com/linkerlin/leaves/v2/internal/evolve"
	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	"github.com/linkerlin/leaves/v2/train"
)

// TrainRequest specifies a single strongly-typed training or CV execution.
type TrainRequest struct {
	DataPath        string
	ValPath         string
	Objective       string
	EvalMetric      string
	NumClass        int
	NumTarget       int
	Rounds          int
	Depth           int
	MaxLeaves       int
	LR              float64
	Lambda          float64
	MinChildWeight  float64
	Gamma           float64
	MaxBin          int
	Subsample       float64
	Colsample       float64
	TreeMethod      string
	NDCGK           int
	CV              int
	EarlyStop       int
	Seed            int64
	OutModel        string
	OutFinal        string
	MetricsPath     string
	RunsPath        string
	Tag             string
	EmitRounds      string
	SaveBest        bool
	NAPolicy        string
	AutoEncode      bool
	StrictFlags     bool
	LabelCol        string
	DropCols        string
	Booster         string
	RateDrop        float64
	SkipDrop        float64
	Monotone        string
	CheckpointPath  string
	CheckpointEvery int
	ResumePath      string
	BatchRows       int
	LRDecay         float64
	WeightCol       string
	ScalePosWeight  float64
	TweediePower    float64
	MultiOutputTree bool
	NumParallelTree int
	DryRun          bool
	SetFlags        map[string]bool
	// SuppressMetricsFile avoids writing stdout or metrics JSON directly when caller handles persistence.
	SuppressMetricsFile bool
}

func (r TrainRequest) flagSet(name string) bool {
	return len(r.SetFlags) > 0 && r.SetFlags[name]
}

// ExecuteTrain runs a single training/CV job and optionally persists model, metrics, and ledger rows.
func ExecuteTrain(ctx context.Context, req TrainRequest) (evolve.MetricsDoc, []string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return evolve.MetricsDoc{}, nil, err
	}
	normReq, metric, dartCfg, cfgBooster, monoVec, err := validateAndNormalizeTrainRequest(req)
	if err != nil {
		return evolve.MetricsDoc{}, nil, err
	}
	warnings := collectTrainConflictWarnings(normReq)
	if normReq.StrictFlags && len(warnings) > 0 {
		return evolve.MetricsDoc{}, nil, &dataset.LoadError{
			Code:    "cv_conflict",
			Message: strings.TrimSuffix(warnings[0], "（要强制失败请加 --strict-flags）"),
			Hint:    "基线用 --cv（可配 --early-stop 做折内早停）；独立验证集或逐轮诊断去掉 --cv 改用 --val",
		}
	}

	loadRes, err := dataset.LoadMatrix(dataset.LoadOptions{
		Path:       normReq.DataPath,
		NAPolicy:   normReq.NAPolicy,
		NumTarget:  normReq.NumTarget,
		LabelCol:   normReq.LabelCol,
		DropCols:   normReq.DropCols,
		WeightCol:  normReq.WeightCol,
		AutoEncode: normReq.AutoEncode,
	})
	if err != nil {
		return evolve.MetricsDoc{}, nil, err
	}
	if loadRes.SkippedRows > 0 {
		warnings = append(warnings, fmt.Sprintf("na-policy=skip-row 跳过 %d 行（缺失单元格）", loadRes.SkippedRows))
	}
	dm := loadRes.Matrix
	if err := dataset.RequireLabelColumn(dm, normReq.DataPath, normReq.NumTarget); err != nil {
		return evolve.MetricsDoc{}, nil, err
	}
	if err := dataset.ValidateLabelsForObjective(dm.Labels(), normReq.Objective, normReq.NumClass); err != nil {
		return evolve.MetricsDoc{}, nil, err
	}

	cfg := buildTrainConfig(normReq, metric, cfgBooster, dartCfg, monoVec)
	doc := buildInitialMetricsDoc(normReq, cfg, dm, metric)

	if normReq.DryRun {
		if _, err := loadValidationMatrix(ctx, normReq, dm); err != nil {
			return evolve.MetricsDoc{}, warnings, err
		}
		if _, err := train.NewLearner(cfg); err != nil {
			return evolve.MetricsDoc{}, warnings, err
		}
		return doc, warnings, nil
	}
	if err := ensureTrainOutputDirs(normReq); err != nil {
		return evolve.MetricsDoc{}, warnings, err
	}

	trainStart := time.Now()
	if normReq.CV >= 2 {
		return executeCVTrain(ctx, normReq, cfg, doc, dm, warnings, trainStart)
	}
	return executeSingleTrain(ctx, normReq, cfg, doc, dm, warnings, trainStart)
}

func validateAndNormalizeTrainRequest(req TrainRequest) (TrainRequest, string, *booster.DARTConfig, string, []int, error) {
	if req.DataPath == "" || req.Objective == "" {
		return req, "", nil, "", nil, fmt.Errorf("--data 与 --objective 必需")
	}
	if strings.TrimSpace(req.EmitRounds) == "-" {
		return req, "", nil, "", nil, fmt.Errorf("--emit-rounds does not support \"-\" stdout")
	}
	if err := checkDistinctOutputPaths(req); err != nil {
		return req, "", nil, "", nil, err
	}
	if (req.Objective == "multi:softmax" || req.Objective == "multi:softprob") && req.NumClass < 2 {
		return req, "", nil, "", nil, &dataset.LoadError{
			Code:    "objective_mismatch",
			Message: "multi:* 目标需要 --num-class >= 2",
			Hint:    "先 leaves sniff --data ... 取 label.n_unique 作为 --num-class",
		}
	}
	if req.NumTarget >= 2 && (strings.HasPrefix(req.Objective, "multi:") || strings.HasPrefix(req.Objective, "rank:")) {
		return req, "", nil, "", nil, &dataset.LoadError{
			Code:    "objective_mismatch",
			Message: "--num-target 不能与 multi:*/rank:* 同用",
			Hint:    "多目标回归用 reg:squarederror 等 + --num-target N",
		}
	}
	applyTrainDefaults(&req)
	if err := validateTrainHyperparams(req); err != nil {
		return req, "", nil, "", nil, err
	}
	monoVec, err := parseMonotoneConstraints(req.Monotone)
	if err != nil {
		return req, "", nil, "", nil, fmt.Errorf("--monotone: %w", err)
	}
	cfgBooster, dartCfg, err := resolveBoosterConfig(req)
	if err != nil {
		return req, "", nil, "", nil, err
	}
	metric := req.EvalMetric
	if metric == "" {
		metric = evalcmp.DefaultMetric(req.Objective)
	}
	return req, metric, dartCfg, cfgBooster, monoVec, nil
}

func applyTrainDefaults(req *TrainRequest) {
	if req.Rounds == 0 && !req.flagSet("rounds") {
		req.Rounds = 50
	}
	if req.Depth == 0 && !req.flagSet("depth") {
		req.Depth = 6
	}
	if req.LR == 0 && !req.flagSet("lr") {
		req.LR = 0.3
	}
	if req.Lambda == 0 && !req.flagSet("lambda") {
		req.Lambda = 1.0
	}
	if req.MinChildWeight == 0 && !req.flagSet("min-child-weight") {
		req.MinChildWeight = 1.0
	}
	if req.MaxBin == 0 && !req.flagSet("max-bin") {
		req.MaxBin = 256
	}
	if req.Subsample == 0 && !req.flagSet("subsample") {
		req.Subsample = 1.0
	}
	if req.Colsample == 0 && !req.flagSet("colsample") {
		req.Colsample = 1.0
	}
	if req.TreeMethod == "" {
		req.TreeMethod = "auto"
	}
	if req.NDCGK == 0 && !req.flagSet("ndcg-k") {
		req.NDCGK = 10
	}
	if req.NAPolicy == "" {
		req.NAPolicy = "error"
	}
}

func validateTrainHyperparams(req TrainRequest) error {
	finiteNonNeg := func(name string, v float64) error {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return fmt.Errorf("--%s=%v invalid (must be finite and >= 0)", name, v)
		}
		return nil
	}
	finitePos := func(name string, v float64) error {
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return fmt.Errorf("--%s=%v invalid (must be finite and > 0)", name, v)
		}
		return nil
	}
	finiteUnit := func(name string, v float64) error {
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 || v > 1.0 {
			return fmt.Errorf("--%s=%v invalid (must be finite in (0, 1])", name, v)
		}
		return nil
	}
	if req.Rounds <= 0 {
		return fmt.Errorf("--rounds=%d invalid (must be > 0)", req.Rounds)
	}
	if req.Depth < 0 {
		return fmt.Errorf("--depth=%d invalid (must be >= 0)", req.Depth)
	}
	if req.MaxLeaves < 0 {
		return fmt.Errorf("--max-leaves=%d invalid (must be >= 0)", req.MaxLeaves)
	}
	if req.MaxBin <= 0 {
		return fmt.Errorf("--max-bin=%d invalid (must be > 0)", req.MaxBin)
	}
	if req.CV < 0 || req.CV == 1 {
		return fmt.Errorf("--cv=%d invalid (must be 0 or >= 2)", req.CV)
	}
	if req.NDCGK <= 0 {
		return fmt.Errorf("--ndcg-k=%d invalid (must be > 0)", req.NDCGK)
	}
	if req.EarlyStop < 0 {
		return fmt.Errorf("--early-stop=%d invalid (must be >= 0)", req.EarlyStop)
	}
	if req.BatchRows < 0 {
		return fmt.Errorf("--batch-rows=%d invalid (must be >= 0)", req.BatchRows)
	}
	if req.CheckpointEvery < 0 {
		return fmt.Errorf("--checkpoint-every=%d invalid (must be >= 0)", req.CheckpointEvery)
	}
	if req.NumClass < 0 {
		return fmt.Errorf("--num-class=%d invalid (must be >= 0)", req.NumClass)
	}
	if req.NumTarget < 0 {
		return fmt.Errorf("--num-target=%d invalid (must be >= 0)", req.NumTarget)
	}
	if req.NumParallelTree < 0 {
		return fmt.Errorf("--num-parallel-tree=%d invalid (must be >= 0)", req.NumParallelTree)
	}
	for _, check := range []error{
		finitePos("lr", req.LR),
		finiteNonNeg("lambda", req.Lambda),
		finiteNonNeg("min-child-weight", req.MinChildWeight),
		finiteNonNeg("gamma", req.Gamma),
		finiteUnit("subsample", req.Subsample),
		finiteUnit("colsample", req.Colsample),
		finiteNonNeg("lr-decay", req.LRDecay),
		finiteNonNeg("scale-pos-weight", req.ScalePosWeight),
		finiteNonNeg("tweedie-variance-power", req.TweediePower),
	} {
		if check != nil {
			return check
		}
	}
	return nil
}

func resolveBoosterConfig(req TrainRequest) (string, *booster.DARTConfig, error) {
	bKind := strings.ToLower(strings.TrimSpace(req.Booster))
	switch bKind {
	case "", "gbtree":
		return train.BoosterGBTree, nil, nil
	case "gblinear":
		return train.BoosterGBLinear, nil, nil
	case "dart":
		if math.IsNaN(req.RateDrop) || math.IsInf(req.RateDrop, 0) || req.RateDrop < 0 || req.RateDrop > 1.0 {
			return "", nil, fmt.Errorf("--rate-drop=%v invalid (must be finite in [0, 1])", req.RateDrop)
		}
		if math.IsNaN(req.SkipDrop) || math.IsInf(req.SkipDrop, 0) || req.SkipDrop < 0 {
			return "", nil, fmt.Errorf("--skip-drop=%v invalid (must be >= 0)", req.SkipDrop)
		}
		rd := req.RateDrop
		if rd == 0 && !req.flagSet("rate-drop") {
			rd = 0.1
		}
		dartCfg := &booster.DARTConfig{
			RateDrop:      rd,
			NormalizeType: "tree",
		}
		if req.SkipDrop > 0 && req.SkipDrop <= 1.0 {
			dartCfg.SkipDropProb = req.SkipDrop
		} else if req.SkipDrop > 1.0 {
			dartCfg.SkipDrop = int(req.SkipDrop)
		}
		return train.BoosterGBTree, dartCfg, nil
	default:
		return "", nil, fmt.Errorf("未知 --booster %q（支持 gbtree|dart|gblinear）", req.Booster)
	}
}

func checkDistinctOutputPaths(req TrainRequest) error {
	canon := func(p string) string {
		p = strings.TrimSpace(p)
		if p == "" || p == "-" {
			return ""
		}
		if abs, err := filepath.Abs(p); err == nil {
			p = abs
		}
		if realP, err := filepath.EvalSymlinks(p); err == nil {
			p = realP
		} else if parentReal, perr := filepath.EvalSymlinks(filepath.Dir(p)); perr == nil {
			p = filepath.Join(parentReal, filepath.Base(p))
		}
		p = filepath.Clean(p)
		if runtime.GOOS == "windows" {
			return strings.ToLower(p)
		}
		return p
	}
	inputs := []struct {
		flag string
		val  string
	}{
		{"--data", canon(req.DataPath)},
		{"--val", canon(req.ValPath)},
		{"--resume", canon(req.ResumePath)},
	}
	named := []struct {
		flag string
		val  string
	}{
		{"--out-model", canon(req.OutModel)},
		{"--out-final", canon(req.OutFinal)},
		{"--metrics", canon(req.MetricsPath)},
		{"--runs", canon(req.RunsPath)},
		{"--emit-rounds", canon(req.EmitRounds)},
		{"--checkpoint", canon(req.CheckpointPath)},
	}
	seen := make(map[string]string, len(named))
	for _, item := range named {
		if item.val == "" {
			continue
		}
		for _, in := range inputs {
			if in.val != "" && item.val == in.val {
				return fmt.Errorf("%s 不能与输入路径 %s 重叠（%s）", item.flag, in.flag, item.val)
			}
		}
		if prev, dup := seen[item.val]; dup {
			return fmt.Errorf("%s 与 %s 不能是同一路径", item.flag, prev)
		}
		seen[item.val] = item.flag
	}
	return nil
}

func collectTrainConflictWarnings(req TrainRequest) []string {
	if req.CV < 2 {
		return nil
	}
	var conflicts []string
	if req.ValPath != "" {
		conflicts = append(conflicts, "--val")
	}
	if req.EmitRounds != "" {
		conflicts = append(conflicts, "--emit-rounds")
	}
	if req.ResumePath != "" {
		conflicts = append(conflicts, "--resume")
	}
	if req.BatchRows > 0 {
		conflicts = append(conflicts, "--batch-rows")
	}
	if len(conflicts) == 0 {
		return nil
	}
	return []string{fmt.Sprintf("--cv 与 %s 互斥：cv 路径忽略后者（要强制失败请加 --strict-flags）", strings.Join(conflicts, "/"))}
}

func ensureTrainOutputDirs(req TrainRequest) error {
	paths := []string{req.OutModel, req.OutFinal, req.MetricsPath, req.RunsPath, req.CheckpointPath}
	if req.CV < 2 {
		paths = append(paths, req.EmitRounds)
	}
	for _, raw := range paths {
		if strings.TrimSpace(raw) == "" || raw == "-" {
			continue
		}
		dir := filepath.Dir(raw)
		if dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return fmt.Errorf("mkdir %s: %w", dir, err)
			}
		}
	}
	return nil
}

func buildTrainConfig(req TrainRequest, metric, cfgBooster string, dartCfg *booster.DARTConfig, monoVec []int) train.Config {
	cfg := train.Config{
		Booster:              cfgBooster,
		Objective:            req.Objective,
		NumTarget:            req.NumTarget,
		NumRound:             req.Rounds,
		MaxDepth:             req.Depth,
		MaxLeaves:            req.MaxLeaves,
		LearningRate:         req.LR,
		Lambda:               req.Lambda,
		MinHessian:           req.MinChildWeight,
		Gamma:                req.Gamma,
		MaxBin:               req.MaxBin,
		Subsample:            req.Subsample,
		ColsampleByTree:      req.Colsample,
		TreeMethod:           req.TreeMethod,
		Seed:                 req.Seed,
		EvalMetric:           metric,
		NDCGK:                req.NDCGK,
		MonotoneConstraints:  monoVec,
		CheckpointPath:       req.CheckpointPath,
		CheckpointEvery:      req.CheckpointEvery,
		DART:                 dartCfg,
		ScalePosWeight:       req.ScalePosWeight,
		TweedieVariancePower: req.TweediePower,
		MultiOutputTree:      req.MultiOutputTree,
		NumParallelTree:      req.NumParallelTree,
	}
	if req.LRDecay > 0 {
		cfg.LRScheduler = train.ExponentialLRScheduler(req.LRDecay)
	}
	if req.NumClass > 0 {
		cfg.NumClass = req.NumClass
	}
	return cfg
}

func buildInitialMetricsDoc(req TrainRequest, cfg train.Config, dm data.Matrix, metric string) evolve.MetricsDoc {
	nc := cfg.NumClass
	if nc < 1 {
		nc = 1
	}
	ndcgKParam := 0
	if strings.HasPrefix(req.Objective, "rank:") {
		ndcgKParam = req.NDCGK
	}
	doc := evolve.MetricsDoc{
		SchemaVersion: evolve.MetricsSchemaVersion,
		Objective:     req.Objective,
		Metric:        metric,
		NRows:         dm.NumRow(),
		NFeatures:     dm.NumCol(),
		Maximize:      evalcmp.MetricMaximize(metric, nc, dataset.GroupsOf(dm)),
		Params: evolve.NewParamsRecord(
			req.Rounds, req.Depth, req.MaxLeaves,
			req.LR, req.Lambda, req.MinChildWeight, req.Gamma,
			req.MaxBin, req.Subsample, req.Colsample,
			req.TreeMethod, req.Seed,
			req.NumClass, req.NumTarget, ndcgKParam, req.EarlyStop, req.CV,
			metric,
		),
	}
	bKind := strings.ToLower(strings.TrimSpace(req.Booster))
	populateExtraParams(doc.Params, req, bKind)
	return doc
}

func executeCVTrain(
	ctx context.Context,
	req TrainRequest,
	cfg train.Config,
	doc evolve.MetricsDoc,
	dm data.Matrix,
	warnings []string,
	trainStart time.Time,
) (evolve.MetricsDoc, []string, error) {
	cfg.Callbacks = append(cfg.Callbacks, train.FuncCallback(func(_ *train.CallbackContext) error {
		return ctx.Err()
	}))
	if req.EarlyStop > 0 {
		cfg.EarlyStop = train.NewEarlyStopping(req.EarlyStop, doc.Maximize)
	}
	res, err := train.CrossValidate(cfg, dm, req.CV)
	if err != nil {
		if ctx.Err() != nil {
			return evolve.MetricsDoc{}, warnings, ctx.Err()
		}
		return evolve.MetricsDoc{}, warnings, fmt.Errorf("cv: %w", err)
	}
	doc.CVFolds = req.CV
	doc.CVMean = res.MeanMetric
	doc.CVStd = res.StdMetric
	doc.FoldMetrics = res.FoldMetrics
	doc.Value = res.MeanMetric
	if len(res.FoldBestRounds) > 0 {
		doc.CVBestRounds = res.FoldBestRounds
		doc.CVBestRoundMean = res.MeanBestRound
		doc.BestRound = int(math.Round(res.MeanBestRound))
	}
	if req.OutModel != "" {
		if ctx.Err() != nil {
			return evolve.MetricsDoc{}, warnings, ctx.Err()
		}
		fullCfg := cfg
		fullCfg.EarlyStop = nil
		fullCfg.EvalSet = nil
		fullCfg.CheckpointPath = ""
		fullCfg.CheckpointEvery = 0
		fullCfg.Callbacks = []train.TrainingCallback{
			train.FuncCallback(func(_ *train.CallbackContext) error { return ctx.Err() }),
		}
		if doc.BestRound > 0 {
			fullCfg.NumRound = doc.BestRound
		}
		full, err := train.NewLearner(fullCfg)
		if err != nil {
			return evolve.MetricsDoc{}, warnings, err
		}
		if err := full.Fit(dm); err != nil {
			return evolve.MetricsDoc{}, warnings, err
		}
		if ctx.Err() != nil {
			return evolve.MetricsDoc{}, warnings, ctx.Err()
		}
		doc.TrainAccel = full.EffectiveAccelMode()
		doc.ModelRound = full.BoostRounds()
		if err := full.Save(req.OutModel); err != nil {
			return evolve.MetricsDoc{}, warnings, err
		}
		if ir := full.Model(); ir != nil && ir.Forest != nil {
			doc.NTrees = len(ir.Forest.Trees)
		}
	}
	if ctx.Err() != nil {
		return evolve.MetricsDoc{}, warnings, ctx.Err()
	}
	doc.ElapsedMS = time.Since(trainStart).Milliseconds()
	if err := persistTrainOutputs(req, doc); err != nil {
		return evolve.MetricsDoc{}, warnings, err
	}
	return doc, warnings, nil
}

func executeSingleTrain(
	ctx context.Context,
	req TrainRequest,
	cfg train.Config,
	doc evolve.MetricsDoc,
	dm data.Matrix,
	warnings []string,
	trainStart time.Time,
) (evolve.MetricsDoc, []string, error) {
	valDM, err := loadValidationMatrix(ctx, req, dm)
	if err != nil {
		return evolve.MetricsDoc{}, warnings, err
	}
	if valDM != nil {
		cfg.EvalSet = valDM
		if req.EarlyStop > 0 {
			cfg.EarlyStop = train.NewEarlyStopping(req.EarlyStop, doc.Maximize)
		}
	}

	var roundsBuf bytes.Buffer
	cfg.Callbacks = append(cfg.Callbacks, train.FuncCallback(func(cbCtx *train.CallbackContext) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if req.EmitRounds != "" {
			rec := map[string]any{"round": cbCtx.Round, "lr": cbCtx.LearningRate}
			if cbCtx.TrainMetricOK {
				rec["train"] = cbCtx.TrainMetric
			}
			if cbCtx.EvalMetricOK {
				rec["val"] = cbCtx.EvalMetric
			}
			line, merr := json.Marshal(rec)
			if merr != nil {
				return merr
			}
			roundsBuf.Write(line)
			roundsBuf.WriteByte('\n')
		}
		return nil
	}))

	fitDM := dm
	if req.BatchRows > 0 {
		if d, ok := dm.(*data.Dense); ok {
			if cfg.TreeMethod == "" || cfg.TreeMethod == "auto" {
				cfg.TreeMethod = train.TreeMethodHist
			}
			bm, err := data.SplitDense(d, req.BatchRows)
			if err != nil {
				return evolve.MetricsDoc{}, warnings, err
			}
			fitDM = bm
		} else {
			warnings = append(warnings, "--batch-rows 仅支持 *data.Dense（ranking/CSR 已回退为全量内存训练）")
		}
	}

	var learner *train.Learner
	if req.ResumePath != "" {
		learner, err = train.LoadCheckpoint(req.ResumePath, cfg)
	} else {
		learner, err = train.NewLearner(cfg)
	}
	if err != nil {
		return evolve.MetricsDoc{}, warnings, err
	}
	if err := learner.Fit(fitDM); err != nil {
		return evolve.MetricsDoc{}, warnings, err
	}
	if ctx.Err() != nil {
		return evolve.MetricsDoc{}, warnings, ctx.Err()
	}
	if req.EmitRounds != "" {
		if werr := fsatomic.WriteFileAtomic(req.EmitRounds, roundsBuf.Bytes(), 0o644); werr != nil {
			return evolve.MetricsDoc{}, warnings, fmt.Errorf("emit-rounds: %w", werr)
		}
	}

	return finalizeSingleTrain(ctx, req, cfg, doc, dm, valDM, learner, warnings, trainStart)
}

func loadValidationMatrix(ctx context.Context, req TrainRequest, trainDM data.Matrix) (data.Matrix, error) {
	if req.ValPath == "" {
		return nil, nil
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	var trainCatMaps map[string]map[string]float64
	if d, ok := trainDM.(*data.Dense); ok {
		trainCatMaps = d.CategoryMaps
	} else if dwg, ok := trainDM.(*data.DenseWithGroups); ok && dwg.Dense != nil {
		trainCatMaps = dwg.CategoryMaps
	}
	vRes, err := dataset.LoadMatrix(dataset.LoadOptions{
		Path:             req.ValPath,
		NAPolicy:         req.NAPolicy,
		NumTarget:        req.NumTarget,
		LabelCol:         req.LabelCol,
		DropCols:         req.DropCols,
		WeightCol:        req.WeightCol,
		AutoEncode:       req.AutoEncode,
		CategoryMaps:     trainCatMaps,
		ExpectedFeatures: dataset.FeatureNamesOf(trainDM),
	})
	if err != nil {
		return nil, err
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	valDM := vRes.Matrix
	if err := dataset.RequireLabelColumn(valDM, req.ValPath, req.NumTarget); err != nil {
		return nil, err
	}
	if err := dataset.ValidateLabelsForObjective(valDM.Labels(), req.Objective, req.NumClass); err != nil {
		return nil, err
	}
	return valDM, nil
}

func finalizeSingleTrain(
	ctx context.Context,
	req TrainRequest,
	cfg train.Config,
	doc evolve.MetricsDoc,
	dm, valDM data.Matrix,
	learner *train.Learner,
	warnings []string,
	trainStart time.Time,
) (evolve.MetricsDoc, []string, error) {
	doc.TrainAccel = learner.EffectiveAccelMode()
	doc.StoppedRound = learner.BoostRounds()
	if cfg.EarlyStop != nil {
		doc.BestRound = learner.BestRound()
		if req.OutFinal != "" {
			if err := learner.Save(req.OutFinal); err != nil {
				return evolve.MetricsDoc{}, warnings, fmt.Errorf("save final model: %w", err)
			}
			doc.FinalModel = req.OutFinal
			doc.FinalRound = learner.BoostRounds()
		}
		if req.SaveBest && doc.BestRound > 0 {
			learner.ApplyBestRound()
			if bestScore, ok := learner.BestScore(); ok {
				doc.Value = bestScore
			}
		}
	} else if req.OutFinal != "" {
		if err := learner.Save(req.OutFinal); err != nil {
			return evolve.MetricsDoc{}, warnings, fmt.Errorf("save final model: %w", err)
		}
		doc.FinalModel = req.OutFinal
		doc.FinalRound = learner.BoostRounds()
	}

	doc.ModelRound = learner.BoostRounds()
	if ir := learner.Model(); ir != nil && ir.Forest != nil {
		doc.NTrees = len(ir.Forest.Trees)
	}
	doc.ElapsedMS = time.Since(trainStart).Milliseconds()

	if ctx.Err() != nil {
		return evolve.MetricsDoc{}, warnings, ctx.Err()
	}
	trainScore, err := learner.Eval(dm)
	if err != nil {
		return evolve.MetricsDoc{}, warnings, fmt.Errorf("eval train: %w", err)
	}
	doc.TrainMetric = trainScore
	if valDM == nil && (cfg.EarlyStop == nil || doc.BestRound <= 0 || !req.SaveBest) {
		doc.Value = trainScore
	}
	if valDM != nil && (cfg.EarlyStop == nil || doc.BestRound <= 0 || !req.SaveBest) {
		vScore, err := learner.Eval(valDM)
		if err != nil {
			return evolve.MetricsDoc{}, warnings, fmt.Errorf("eval val: %w", err)
		}
		doc.Value = vScore
	}

	diagDM := dm
	if valDM != nil {
		diagDM = valDM
	}
	if diagErr := populateDiagnostics(&doc, learner, diagDM, req); diagErr != nil {
		warnings = append(warnings, fmt.Sprintf("diagnostics skipped: %v", diagErr))
	}

	if ctx.Err() != nil {
		return evolve.MetricsDoc{}, warnings, ctx.Err()
	}
	if req.OutModel != "" {
		if err := learner.Save(req.OutModel); err != nil {
			return evolve.MetricsDoc{}, warnings, err
		}
	}
	if err := persistTrainOutputs(req, doc); err != nil {
		return evolve.MetricsDoc{}, warnings, err
	}
	return doc, warnings, nil
}

func populateExtraParams(p *evolve.ParamsRecord, req TrainRequest, bKind string) {
	if p == nil {
		return
	}
	if req.LabelCol != "" {
		p.LabelCol = req.LabelCol
	}
	if req.DropCols != "" {
		p.DropCols = req.DropCols
	}
	if bKind != "" && bKind != "gbtree" {
		p.Booster = bKind
		if bKind == "dart" {
			p.RateDrop = req.RateDrop
			p.SkipDrop = req.SkipDrop
		}
	}
	if req.Monotone != "" {
		p.Monotone = req.Monotone
	}
	if req.LRDecay > 0 {
		p.LRDecay = req.LRDecay
	}
	if req.BatchRows > 0 {
		p.BatchRows = req.BatchRows
	}
	if req.NAPolicy != "" && req.NAPolicy != "error" {
		p.NAPolicy = req.NAPolicy
	}
	if req.AutoEncode {
		p.AutoEncode = true
	}
	if req.WeightCol != "" {
		p.WeightCol = req.WeightCol
	}
	if req.ScalePosWeight > 0 {
		p.ScalePosWeight = req.ScalePosWeight
	}
	if req.TweediePower > 0 {
		p.TweedieVariancePower = req.TweediePower
	}
	if req.MultiOutputTree {
		p.MultiOutputTree = true
	}
	if req.NumParallelTree > 0 {
		p.NumParallelTree = req.NumParallelTree
	}
	if req.ValPath != "" && req.CV < 2 {
		p.Val = req.ValPath
	}
}

func populateDiagnostics(doc *evolve.MetricsDoc, learner *train.Learner, diagDM data.Matrix, req TrainRequest) error {
	if req.Objective == "binary:logistic" {
		diagMargins := make([]float64, diagDM.NumRow())
		if err := learner.PredictMargins(diagDM, diagMargins); err != nil {
			return err
		}
		probs := make([]float64, len(diagMargins))
		for i, m := range diagMargins {
			probs[i] = evalcmp.Sigmoid(m)
		}
		doc.BinaryDiagnostics = evalcmp.ComputeBinaryDiagnostics(diagDM.Labels(), probs)
	} else if evalcmp.IsMulticlassObjective(req.Objective) && req.NumClass >= 2 {
		diagMargins := make([]float64, diagDM.NumRow()*req.NumClass)
		if err := learner.PredictMargins(diagDM, diagMargins); err != nil {
			return err
		}
		doc.MulticlassDiagnostics = evalcmp.ComputeMulticlassDiagnostics(diagDM.Labels(), diagMargins, req.NumClass)
	} else if req.NumTarget < 2 && (strings.HasPrefix(req.Objective, "reg:") || strings.HasPrefix(req.Objective, "count:")) {
		diagMargins := make([]float64, diagDM.NumRow())
		if err := learner.PredictMargins(diagDM, diagMargins); err != nil {
			return err
		}
		preds := evalcmp.MetricInputs("rmse", req.Objective, diagMargins, 1)
		doc.RegressionDiagnostics = evalcmp.ComputeRegressionDiagnostics(diagDM.Labels(), preds)
	} else if strings.HasPrefix(req.Objective, "rank:") {
		if grps := dataset.GroupsOf(diagDM); len(grps) > 0 {
			diagMargins := make([]float64, diagDM.NumRow())
			if err := learner.PredictMargins(diagDM, diagMargins); err != nil {
				return err
			}
			doc.RankingDiagnostics = evalcmp.ComputeRankingDiagnostics(diagDM.Labels(), diagMargins, grps)
		}
	}
	return nil
}

func persistTrainOutputs(req TrainRequest, doc evolve.MetricsDoc) error {
	if !req.SuppressMetricsFile && req.MetricsPath != "" && req.MetricsPath != "-" {
		if err := fsatomic.WriteJSONAtomic(req.MetricsPath, doc, 0o644); err != nil {
			return err
		}
	}
	return evolve.AppendRun(req.RunsPath, req.Tag, req.OutModel, doc)
}

func parseMonotoneConstraints(spec string) ([]int, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, nil
	}
	spec = strings.TrimPrefix(strings.TrimSuffix(spec, ")"), "(")
	spec = strings.TrimPrefix(strings.TrimSuffix(spec, "]"), "[")
	parts := strings.Split(spec, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil || (v != -1 && v != 0 && v != 1) {
			return nil, fmt.Errorf("invalid monotone constraint %q (must be -1, 0, or 1)", p)
		}
		out = append(out, v)
	}
	return out, nil
}
