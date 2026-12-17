package autotune

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/linkerlin/leaves/v2/internal/dataset"
	"github.com/linkerlin/leaves/v2/internal/diag"
	"github.com/linkerlin/leaves/v2/internal/evalcmp"
	"github.com/linkerlin/leaves/v2/internal/evolve"
	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	"github.com/linkerlin/leaves/v2/internal/lessons"
)

// Config configures a bounded, resumable autotune evolution loop.
type Config struct {
	DataPath     string
	ValPath      string
	Objective    string
	EvalMetric   string
	NumClass     int
	NumTarget    int
	CV           int
	Budget       int
	Rounds       int
	EarlyStop    int
	LabelCol     string
	DropCols     string
	WeightCol    string
	NAPolicy     string
	AutoEncode   bool
	OutDir       string
	OutModel     string
	TaskName     string
	RecordLesson bool
	Resume       bool
	MaxDuration  time.Duration
	Seed         int64
	LessonsPath  string
}

// Run executes the sniff -> lesson prior recall -> baseline -> diagnose -> prior/crossover/propose loop.
func Run(ctx context.Context, cfg Config) (map[string]any, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if cfg.DataPath == "" {
		return nil, fmt.Errorf("autotune requires --data")
	}
	if cfg.Budget < 1 {
		cfg.Budget = 1
	}
	if cfg.Budget > 30 {
		cfg.Budget = 30
	}
	if cfg.Rounds <= 0 {
		cfg.Rounds = 30
	}

	if cfg.MaxDuration > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, cfg.MaxDuration)
		defer cancel()
	}

	workDir := strings.TrimSpace(cfg.OutDir)
	if workDir == "" {
		if cfg.OutModel != "" {
			workDir = filepath.Dir(cfg.OutModel)
		} else {
			workDir = "autotune_out"
		}
	}
	if err := os.MkdirAll(workDir, 0o755); err != nil {
		return nil, fmt.Errorf("mkdir %s: %w", workDir, err)
	}
	var outReport map[string]any
	lockErr := fsatomic.WithFileLock(filepath.Join(workDir, ".autotune.lock"), func() error {
		rep, err := runLocked(ctx, cfg, workDir)
		if err != nil {
			return err
		}
		outReport = rep
		return nil
	})
	return outReport, lockErr
}

func runLocked(ctx context.Context, cfg Config, workDir string) (map[string]any, error) {
	finalModelPath := strings.TrimSpace(cfg.OutModel)
	if finalModelPath == "" {
		finalModelPath = filepath.Join(workDir, "best.leaves.json")
	}

	effObj := strings.TrimSpace(cfg.Objective)
	effMetric := strings.TrimSpace(cfg.EvalMetric)
	effNumClass := cfg.NumClass
	effDrops := strings.TrimSpace(cfg.DropCols)
	effNA := strings.TrimSpace(cfg.NAPolicy)
	effAutoEncode := cfg.AutoEncode
	var scalePosWeight float64

	if cfg.NumTarget < 2 {
		rep, err := dataset.BuildSniffReport(cfg.DataPath, "nan", cfg.LabelCol, effDrops, true)
		if err != nil {
			return nil, err
		}
		if effObj == "" {
			if s, ok := rep["suggested_objective"].(string); ok && s != "" {
				effObj = s
			}
		}
		if effMetric == "" {
			if s, ok := rep["suggested_metric"].(string); ok && s != "" {
				effMetric = s
			}
		}
		if (effObj == "multi:softmax" || effObj == "multi:softprob") && effNumClass < 2 {
			if lm, ok := rep["label"].(map[string]any); ok && lm != nil {
				if nu, ok := asFloat(lm["n_unique"]); ok && int(nu) >= 2 {
					effNumClass = int(nu)
				}
			}
		}
		if cats, ok := rep["categorical_columns"].([]string); ok && len(cats) > 0 {
			effAutoEncode = true
		}
		if sdrops, ok := rep["suggested_drop_cols"].([]string); ok && len(sdrops) > 0 {
			effDrops = evolve.MergeDropCols(effDrops, sdrops)
		}
		if dq, ok := rep["data_quality"].(map[string]any); ok && dq != nil {
			if nCells, ok := asFloat(dq["nan_cells"]); ok && nCells > 0 && effNA == "" {
				effNA = "nan"
			}
			if cf, ok := dq["constant_features"].([]string); ok && len(cf) > 0 {
				effDrops = evolve.MergeDropCols(effDrops, cf)
			}
			if effObj == "binary:logistic" {
				if posRatio, ok := asFloat(dq["label_pos_ratio"]); ok && posRatio > 0 && posRatio < 1 {
					if posRatio < 0.25 || posRatio > 0.75 {
						spw := math.Round(((1.0-posRatio)/posRatio)*100) / 100
						if spw > 0 && spw != 1.0 {
							scalePosWeight = spw
						}
					}
				}
			}
		}
	}
	if effObj == "" {
		effObj = "reg:squarederror"
	}
	if effMetric == "" {
		effMetric = evalcmp.DefaultMetric(effObj)
	}
	if effNA == "" {
		effNA = "error"
	}
	effCV := cfg.CV
	if effCV == 0 && cfg.ValPath == "" && cfg.NumTarget < 2 {
		effCV = 3
	}

	taskSig := strings.TrimSpace(cfg.TaskName)
	if taskSig == "" {
		baseName := filepath.Base(cfg.DataPath)
		ext := filepath.Ext(baseName)
		taskSig = strings.TrimSuffix(baseName, ext)
		if taskSig == "" {
			taskSig = "autotune_task"
		}
	}
	lPath := cfg.LessonsPath
	if lPath == "" {
		lPath = lessons.DefaultPath()
	}
	priorLessons, _ := lessons.Search(lPath, taskSig+" "+effObj+" "+effMetric, 5)
	priors := lessons.ExtractParamPriors(priorLessons)

	runsPath := filepath.Join(workDir, "runs.jsonl")
	var existingRuns []evolve.RunRecord
	resumed := false
	if cfg.Resume {
		recs, err := evolve.ReadAll(runsPath)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				return nil, fmt.Errorf("autotune resume ledger %s: %w", runsPath, err)
			}
		} else if len(recs) > 0 {
			existingRuns = recs
			resumed = true
		}
	} else {
		_ = os.Remove(runsPath)
	}

	baseReq := TrainRequest{
		DataPath:       cfg.DataPath,
		ValPath:        cfg.ValPath,
		Objective:      effObj,
		EvalMetric:     effMetric,
		NumClass:       effNumClass,
		NumTarget:      cfg.NumTarget,
		Rounds:         cfg.Rounds,
		Depth:          6,
		LR:             0.2,
		Lambda:         1.0,
		MinChildWeight: 1.0,
		MaxBin:         256,
		Subsample:      1.0,
		Colsample:      1.0,
		TreeMethod:     "auto",
		CV:             effCV,
		EarlyStop:      cfg.EarlyStop,
		Seed:           cfg.Seed,
		LabelCol:       cfg.LabelCol,
		DropCols:       effDrops,
		WeightCol:      cfg.WeightCol,
		NAPolicy:       effNA,
		AutoEncode:     effAutoEncode,
		ScalePosWeight: scalePosWeight,
		RunsPath:       runsPath,
		SaveBest:       true,
	}

	var lastMetricsPath, lastModelPath, lastRoundsPath string
	startStep := 2
	if !resumed {
		baseReq.OutModel = filepath.Join(workDir, "step_1_baseline.leaves.json")
		baseReq.MetricsPath = filepath.Join(workDir, "step_1_metrics.json")
		if effCV < 2 {
			baseReq.EmitRounds = filepath.Join(workDir, "step_1_rounds.jsonl")
		}
		baseReq.Tag = "baseline"
		if _, _, err := ExecuteTrain(ctx, baseReq); err != nil {
			return nil, fmt.Errorf("autotune baseline train: %w", err)
		}
		lastMetricsPath = baseReq.MetricsPath
		lastModelPath = baseReq.OutModel
		if effCV < 2 {
			lastRoundsPath = baseReq.EmitRounds
		}
	} else {
		startStep = len(existingRuns) + 1
		best := existingRuns[0]
		for _, r := range existingRuns[1:] {
			if evolve.BetterRun(&r, &best) {
				best = r
			}
		}
		lastModelPath = best.Model
		lastMetricsPath, lastRoundsPath = stepArtifactsFromModel(workDir, best.Model, effCV)
	}

	timedOut := false
	var appliedPriors []string
	priorIdx := 0

	for step := startStep; step <= cfg.Budget; step++ {
		if ctx.Err() != nil {
			timedOut = true
			break
		}
		records, err := evolve.ReadAll(runsPath)
		if err != nil || len(records) == 0 {
			break
		}

		diagPath := filepath.Join(workDir, fmt.Sprintf("step_%d_diag.json", step))
		var diagRep *diag.Report
		if lastModelPath != "" || lastMetricsPath != "" || lastRoundsPath != "" {
			dRep, derr := diag.Analyze(diag.AnalyzeOptions{
				MetricsPath: lastMetricsPath,
				ModelPath:   lastModelPath,
				RoundsPath:  lastRoundsPath,
				DataPath:    cfg.DataPath,
				LabelCol:    cfg.LabelCol,
				DropCols:    effDrops,
			})
			if derr == nil && dRep != nil {
				diagRep = dRep
				if err := fsatomic.WriteJSONAtomic(diagPath, dRep.ToMap(), 0o644); err != nil {
					return nil, fmt.Errorf("write diag %s: %w", diagPath, err)
				}
			}
		}

		var prop *evolve.Proposal
		usedPrior := false
		// Consume recalled prior lessons directly into non-duplicate exploration candidates.
		for priorIdx < len(priors) {
			pr := priors[priorIdx]
			priorIdx++
			base := evolve.CloneParamsOrDefault(bestParamsOf(records))
			applyPriorToParams(&base, pr)
			if !evolve.IsDuplicateInLedger(&base, records) {
				suggTag := fmt.Sprintf("prior:step%d", step)
				prop = &evolve.Proposal{
					Tag:       suggTag,
					Objective: effObj,
					Params:    base,
					CLIArgs:   evolve.ParamsToCLIArgs(effObj, &base, suggTag),
				}
				appliedPriors = append(appliedPriors, pr.SourceTask)
				usedPrior = true
				break
			}
		}

		if !usedPrior {
			useCrossover := step >= 3 && len(records) >= 2 && step%3 == 0
			if useCrossover {
				prop, err = evolve.Crossover(records, "", "", cfg.Seed+int64(step))
			} else {
				diagName := ""
				var diagDrops []string
				var diagSPW float64
				if diagRep != nil {
					diagName = diagRep.Diagnosis
					diagDrops = diagRep.SuggestedDropCols
					diagSPW = diagRep.SuggestedScalePosWeight
				}
				prop, err = evolve.Propose(records, "", diagName, diagDrops, diagSPW, cfg.Seed+int64(step))
			}
			if err != nil {
				return nil, fmt.Errorf("autotune step %d plan: %w", step, err)
			}
		}

		planPath := filepath.Join(workDir, fmt.Sprintf("step_%d_plan.json", step))
		if err := fsatomic.WriteJSONAtomic(planPath, map[string]any{
			"schema_version":     evolve.MetricsSchemaVersion,
			"suggested_tag":      prop.Tag,
			"objective":          prop.Objective,
			"params":             prop.Params,
			"used_prior":         usedPrior,
			"suggested_cli_args": prop.CLIArgs,
		}, 0o644); err != nil {
			return nil, fmt.Errorf("write plan %s: %w", planPath, err)
		}

		stepModelPath := filepath.Join(workDir, fmt.Sprintf("step_%d_model.leaves.json", step))
		stepMetricsPath := filepath.Join(workDir, fmt.Sprintf("step_%d_metrics.json", step))
		stepRoundsPath := ""
		if effCV < 2 {
			stepRoundsPath = filepath.Join(workDir, fmt.Sprintf("step_%d_rounds.jsonl", step))
		}

		stepReq := trainReqFromParams(baseReq, prop.Params, prop.Tag, stepModelPath, stepMetricsPath, stepRoundsPath)
		if _, _, err := ExecuteTrain(ctx, stepReq); err != nil {
			if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
				timedOut = true
				break
			}
			return nil, fmt.Errorf("autotune step %d train: %w", step, err)
		}
		lastMetricsPath = stepMetricsPath
		lastModelPath = stepModelPath
		lastRoundsPath = stepRoundsPath
	}

	allRuns, err := evolve.ReadAll(runsPath)
	if err != nil || len(allRuns) == 0 {
		return nil, fmt.Errorf("autotune: empty runs ledger after execution")
	}
	baseRun := allRuns[0]
	bestRun := allRuns[0]
	lineage := make([]map[string]any, len(allRuns))
	for i, r := range allRuns {
		if evolve.BetterRun(&r, &bestRun) {
			bestRun = r
		}
		lineage[i] = map[string]any{
			"step":       i + 1,
			"tag":        r.Tag,
			"value":      r.Value,
			"n_trees":    r.NTrees,
			"elapsed_ms": r.ElapsedMS,
			"model":      r.Model,
		}
	}

	if bestRun.Model != "" && filepath.Clean(bestRun.Model) != filepath.Clean(finalModelPath) {
		raw, rerr := os.ReadFile(bestRun.Model)
		if rerr != nil {
			return nil, fmt.Errorf("read best model %s: %w", bestRun.Model, rerr)
		}
		if werr := fsatomic.WriteFileAtomic(finalModelPath, raw, 0o644); werr != nil {
			return nil, fmt.Errorf("copy best model: %w", werr)
		}
	}

	var impPct float64
	if !math.IsNaN(baseRun.Value) && !math.IsInf(baseRun.Value, 0) &&
		!math.IsNaN(bestRun.Value) && !math.IsInf(bestRun.Value, 0) &&
		math.Abs(baseRun.Value) > 1e-12 {
		if bestRun.Maximize {
			impPct = ((bestRun.Value - baseRun.Value) / math.Abs(baseRun.Value)) * 100.0
		} else {
			impPct = ((baseRun.Value - bestRun.Value) / math.Abs(baseRun.Value)) * 100.0
		}
	}
	impPctOut := 0.0
	if !math.IsNaN(impPct) && !math.IsInf(impPct, 0) {
		impPctOut = evolve.Round4(impPct)
	}

	var distilledLesson *lessons.Record
	if cfg.RecordLesson && bestRun.Tag != baseRun.Tag && impPct > 0 && bestRun.Params != nil {
		p := bestRun.Params
		rec := lessons.Record{
			Task:     fmt.Sprintf("%s (%s)", taskSig, effObj),
			Lesson:   fmt.Sprintf("最优变异 %s：depth=%d, lr=%g, rounds=%d, lambda=%g, min_child_weight=%g", bestRun.Tag, p.Depth, p.LR, p.Rounds, p.Lambda, p.MinChildWeight),
			Evidence: fmt.Sprintf("%s: %.4f -> %.4f (%+.2f%% via %s)", effMetric, baseRun.Value, bestRun.Value, impPct, bestRun.Tag),
			Tags:     []string{effObj, effMetric, "autotune"},
		}
		if saved, lerr := lessons.Add(lPath, rec); lerr == nil {
			distilledLesson = &saved
		}
	}

	report := map[string]any{
		"schema_version":  evolve.MetricsSchemaVersion,
		"task":            taskSig,
		"objective":       effObj,
		"metric":          effMetric,
		"maximize":        bestRun.Maximize,
		"budget":          cfg.Budget,
		"runs_executed":   len(allRuns),
		"baseline_tag":    baseRun.Tag,
		"baseline_value":  baseRun.Value,
		"best_tag":        bestRun.Tag,
		"best_value":      bestRun.Value,
		"improvement_pct": impPctOut,
		"best_model":      finalModelPath,
		"runs_ledger":     runsPath,
		"best_params":     bestRun.Params,
		"resumed":         resumed,
		"timed_out":       timedOut,
		"auto_adaptations": map[string]any{
			"auto_encode":      effAutoEncode,
			"na_policy":        effNA,
			"drop_cols":        effDrops,
			"scale_pos_weight": scalePosWeight,
			"cv_folds":         effCV,
		},
		"lineage": lineage,
	}
	if len(priorLessons) > 0 {
		report["prior_lessons"] = priorLessons
	}
	if len(appliedPriors) > 0 {
		report["applied_priors"] = appliedPriors
	}
	if distilledLesson != nil {
		report["distilled_lesson"] = distilledLesson
	}

	defaultReportPath := filepath.Join(workDir, "autotune_report.json")
	if err := fsatomic.WriteJSONAtomic(defaultReportPath, report, 0o644); err != nil {
		return nil, err
	}
	return report, nil
}

func stepArtifactsFromModel(workDir, modelPath string, effCV int) (string, string) {
	if modelPath == "" {
		return "", ""
	}
	base := filepath.Base(modelPath)
	var prefix string
	switch {
	case base == "step_1_baseline.leaves.json":
		prefix = "step_1"
	case strings.HasPrefix(base, "step_") && strings.HasSuffix(base, "_model.leaves.json"):
		prefix = strings.TrimSuffix(base, "_model.leaves.json")
	default:
		return "", ""
	}
	var mPath, rPath string
	candM := filepath.Join(workDir, prefix+"_metrics.json")
	if _, err := os.Stat(candM); err == nil {
		mPath = candM
	}
	if effCV < 2 {
		candR := filepath.Join(workDir, prefix+"_rounds.jsonl")
		if _, err := os.Stat(candR); err == nil {
			rPath = candR
		}
	}
	return mPath, rPath
}

func bestParamsOf(records []evolve.RunRecord) *evolve.ParamsRecord {
	best := records[0]
	for _, r := range records[1:] {
		if evolve.BetterRun(&r, &best) {
			best = r
		}
	}
	return best.Params
}

func applyPriorToParams(p *evolve.ParamsRecord, pr lessons.ParamPrior) {
	if pr.Depth != nil {
		p.Depth = *pr.Depth
	}
	if pr.LR != nil {
		p.LR = *pr.LR
	}
	if pr.Rounds != nil {
		p.Rounds = *pr.Rounds
	}
	if pr.Lambda != nil {
		p.Lambda = *pr.Lambda
	}
	if pr.MinChildWeight != nil {
		p.MinChildWeight = *pr.MinChildWeight
	}
	if pr.MaxBin != nil {
		p.MaxBin = *pr.MaxBin
	}
	if pr.Subsample != nil {
		p.Subsample = *pr.Subsample
	}
	if pr.Colsample != nil {
		p.Colsample = *pr.Colsample
	}
	if pr.Booster != "" {
		p.Booster = pr.Booster
	}
}

func trainReqFromParams(base TrainRequest, p evolve.ParamsRecord, tag, outModel, outMetrics, emitRounds string) TrainRequest {
	req := base
	req.Rounds = p.Rounds
	req.Depth = p.Depth
	req.MaxLeaves = p.MaxLeaves
	req.LR = p.LR
	req.Lambda = p.Lambda
	req.MinChildWeight = p.MinChildWeight
	req.Gamma = p.Gamma
	req.MaxBin = p.MaxBin
	req.Subsample = p.Subsample
	req.Colsample = p.Colsample
	if p.TreeMethod != "" {
		req.TreeMethod = p.TreeMethod
	}
	if p.Booster != "" {
		req.Booster = p.Booster
	}
	req.RateDrop = p.RateDrop
	req.SkipDrop = p.SkipDrop
	if p.DropCols != "" {
		req.DropCols = p.DropCols
	}
	if p.ScalePosWeight > 0 {
		req.ScalePosWeight = p.ScalePosWeight
	}
	req.Tag = tag
	req.OutModel = outModel
	req.MetricsPath = outMetrics
	req.EmitRounds = emitRounds
	return req
}

func asFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	default:
		return 0, false
	}
}
