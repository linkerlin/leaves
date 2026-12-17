package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/linkerlin/leaves/v2/internal/evolve"
)

func cmdRuns(args []string) error {
	sub := "status"
	rest := args
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		sub = strings.ToLower(strings.TrimSpace(args[0]))
		rest = args[1:]
	}
	switch sub {
	case "status", "summary":
		return cmdRunsStatus(rest)
	case "pareto":
		return cmdRunsPareto(rest)
	case "select-parent", "select_parent", "parent":
		return cmdRunsSelectParent(rest)
	case "check-dup", "check_dup", "dup":
		return cmdRunsCheckDup(rest)
	case "crossover", "merge":
		return cmdRunsCrossover(rest)
	case "propose", "mutate":
		return cmdRunsPropose(rest)
	default:
		return errUsage(fmt.Sprintf("未知 runs 子命令 %q（支持 status|pareto|select-parent|check-dup|crossover|propose）", sub))
	}
}

type runsStatusFlags struct {
	runsPath, metricsPath *string
	tol                   *float64
	patience              *int
}

func newRunsStatusFlags() (*flag.FlagSet, *runsStatusFlags) {
	fs := flag.NewFlagSet("runs status", flag.ContinueOnError)
	return fs, &runsStatusFlags{
		runsPath:    fs.String("runs", "", "runs.jsonl 路径（必需）"),
		metricsPath: fs.String("metrics", "", "输出 JSON 路径（空=stdout）"),
		tol:         fs.Float64("rel-tol", 0.001, "相对改进收敛阈值（默认 0.001 即 0.1%）"),
		patience:    fs.Int("patience", 2, "连续无显著改进轮数判停阈值（默认 2）"),
	}
}

func cmdRunsStatus(args []string) error {
	fs, f := newRunsStatusFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.runsPath == "" {
		return errUsage("leaves runs status 需要 --runs PATH")
	}
	records, err := evolve.ReadAll(*f.runsPath)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "确认 runs.jsonl 路径存在且由 train --runs 写出", false, err)
	}
	return writeJSON(*f.metricsPath, evolve.Status(records, *f.tol, *f.patience))
}

type runsParetoFlags struct {
	runsPath, metricsPath *string
}

func newRunsParetoFlags() (*flag.FlagSet, *runsParetoFlags) {
	fs := flag.NewFlagSet("runs pareto", flag.ContinueOnError)
	return fs, &runsParetoFlags{
		runsPath:    fs.String("runs", "", "runs.jsonl 路径（必需）"),
		metricsPath: fs.String("metrics", "", "输出 JSON 路径（空=stdout）"),
	}
}

func cmdRunsPareto(args []string) error {
	fs, f := newRunsParetoFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.runsPath == "" {
		return errUsage("leaves runs pareto 需要 --runs PATH")
	}
	records, err := evolve.ReadAll(*f.runsPath)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "确认 runs.jsonl 路径存在", false, err)
	}
	foldFront := evolve.ComputeFoldPareto(records)
	costFront := evolve.ComputeCostPareto(records)
	foldTags := make([]string, len(foldFront))
	for i, r := range foldFront {
		foldTags[i] = r.Tag
	}
	costTags := make([]string, len(costFront))
	for i, r := range costFront {
		costTags[i] = r.Tag
	}
	return writeJSON(*f.metricsPath, map[string]any{
		"schema_version":   metricsSchemaVersion,
		"total_runs":       len(records),
		"fold_pareto_tags": foldTags,
		"fold_pareto":      foldFront,
		"cost_pareto_tags": costTags,
		"cost_pareto":      costFront,
	})
}

type runsSelectParentFlags struct {
	runsPath, strategy, metricsPath *string
	seed                            *int64
}

func newRunsSelectParentFlags() (*flag.FlagSet, *runsSelectParentFlags) {
	fs := flag.NewFlagSet("runs select-parent", flag.ContinueOnError)
	return fs, &runsSelectParentFlags{
		runsPath:    fs.String("runs", "", "runs.jsonl 路径（必需）"),
		strategy:    fs.String("strategy", "pareto", "选父策略：pareto（默认）| top-k"),
		seed:        fs.Int64("seed", 42, "随机种子（确定性加权抽样）"),
		metricsPath: fs.String("metrics", "", "输出 JSON 路径（空=stdout）"),
	}
}

func cmdRunsSelectParent(args []string) error {
	fs, f := newRunsSelectParentFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.runsPath == "" {
		return errUsage("leaves runs select-parent 需要 --runs PATH")
	}
	records, err := evolve.ReadAll(*f.runsPath)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "确认 runs.jsonl 路径存在", false, err)
	}
	res, err := evolve.SelectParent(records, *f.strategy, *f.seed)
	if err != nil {
		return errAgent("data_load", err.Error(), "先执行至少一次 leaves train --runs", false)
	}
	return writeJSON(*f.metricsPath, res)
}

type runsCheckDupFlags struct {
	runsPath, paramsSpec, metricsPath *string
	rounds, depth, maxLeaves          *int
	lr, lambda, minChildWeight        *float64
	gamma, subsample, colsample       *float64
	dropCols, booster                 *string
}

func newRunsCheckDupFlags() (*flag.FlagSet, *runsCheckDupFlags) {
	fs := flag.NewFlagSet("runs check-dup", flag.ContinueOnError)
	return fs, &runsCheckDupFlags{
		runsPath:       fs.String("runs", "", "runs.jsonl 路径（必需）"),
		paramsSpec:     fs.String("params", "", "待检验超参 JSON 字符串或文件路径"),
		rounds:         fs.Int("rounds", 0, "candidate rounds"),
		depth:          fs.Int("depth", 0, "candidate depth"),
		maxLeaves:      fs.Int("max-leaves", 0, "candidate max_leaves"),
		lr:             fs.Float64("lr", 0, "candidate lr"),
		lambda:         fs.Float64("lambda", 0, "candidate lambda"),
		minChildWeight: fs.Float64("min-child-weight", 0, "candidate min_child_weight"),
		gamma:          fs.Float64("gamma", 0, "candidate gamma"),
		subsample:      fs.Float64("subsample", 0, "candidate subsample"),
		colsample:      fs.Float64("colsample", 0, "candidate colsample"),
		dropCols:       fs.String("drop-cols", "", "candidate drop_cols"),
		booster:        fs.String("booster", "", "candidate booster"),
		metricsPath:    fs.String("metrics", "", "输出 JSON 路径（空=stdout）"),
	}
}

func cmdRunsCheckDup(args []string) error {
	fs, f := newRunsCheckDupFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.runsPath == "" {
		return errUsage("leaves runs check-dup 需要 --runs PATH")
	}
	records, err := evolve.ReadAll(*f.runsPath)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "确认 runs.jsonl 路径存在", false, err)
	}

	cand := evolve.CloneParamsOrDefault(nil)
	explicit := map[string]bool{}
	if strings.TrimSpace(*f.paramsSpec) != "" {
		raw := strings.TrimSpace(*f.paramsSpec)
		var b []byte
		if strings.HasPrefix(raw, "{") {
			b = []byte(raw)
		} else {
			b, err = os.ReadFile(raw)
			if err != nil {
				return errAgentWrap("data_load", fmt.Sprintf("read --params %s: %v", raw, err), "传 JSON 字符串或有效 JSON 文件路径", false, err)
			}
		}
		var doc map[string]any
		if err := json.Unmarshal(b, &doc); err != nil {
			return errAgentWrap("usage", fmt.Sprintf("parse --params JSON: %v", err), "确认 --params 为合法 JSON 对象", false, err)
		}
		paramMap := doc
		if sub, ok := doc["params"].(map[string]any); ok && sub != nil {
			paramMap = sub
		}
		for k := range paramMap {
			explicit[strings.ReplaceAll(strings.ToLower(k), "_", "-")] = true
		}
		subB, merr := json.Marshal(paramMap)
		if merr != nil {
			return errAgentWrap("usage", fmt.Sprintf("encode --params object: %v", merr), "确认 --params 字段格式有效", false, merr)
		}
		var parsed paramsRecord
		if uerr := json.Unmarshal(subB, &parsed); uerr != nil {
			return errAgentWrap("usage", fmt.Sprintf("decode --params fields: %v", uerr), "确认 --params 中各超参类型正确", false, uerr)
		}
		cand = evolve.CloneParamsOrDefault(&parsed)
	}
	fs.Visit(func(fl *flag.Flag) {
		switch fl.Name {
		case "runs", "params", "metrics":
			return
		}
		explicit[fl.Name] = true
		switch fl.Name {
		case "rounds":
			cand.Rounds = *f.rounds
		case "depth":
			cand.Depth = *f.depth
		case "max-leaves":
			cand.MaxLeaves = *f.maxLeaves
		case "lr":
			cand.LR = *f.lr
		case "lambda":
			cand.Lambda = *f.lambda
		case "min-child-weight":
			cand.MinChildWeight = *f.minChildWeight
		case "gamma":
			cand.Gamma = *f.gamma
		case "subsample":
			cand.Subsample = *f.subsample
		case "colsample":
			cand.Colsample = *f.colsample
		case "drop-cols":
			cand.DropCols = *f.dropCols
		case "booster":
			cand.Booster = *f.booster
		}
	})

	dup := false
	matchedTag := ""
	for i := range records {
		if matchCandidateParams(cand, records[i].Params, explicit) {
			dup = true
			matchedTag = records[i].Tag
			break
		}
	}
	res := map[string]any{
		"schema_version": metricsSchemaVersion,
		"duplicate":      dup,
		"matched_tag":    matchedTag,
		"candidate":      cand,
	}
	if dup {
		sugg := cand
		evolve.EnsureNonDuplicateParams(&sugg, records)
		res["suggested_non_dup"] = sugg
	}
	return writeJSON(*f.metricsPath, res)
}

func matchCandidateParams(cand paramsRecord, target *paramsRecord, explicit map[string]bool) bool {
	if target == nil {
		return false
	}
	if len(explicit) == 0 {
		return evolve.ParamsEqual(&cand, target)
	}
	approxEq := func(a, b float64) bool { return a-b <= 1e-9 && b-a <= 1e-9 }
	t := evolve.CloneParamsOrDefault(target)
	for k := range explicit {
		switch k {
		case "rounds":
			if cand.Rounds != t.Rounds {
				return false
			}
		case "depth":
			if cand.Depth != t.Depth {
				return false
			}
		case "max-leaves":
			if cand.MaxLeaves != t.MaxLeaves {
				return false
			}
		case "lr":
			if !approxEq(cand.LR, t.LR) {
				return false
			}
		case "lambda":
			if !approxEq(cand.Lambda, t.Lambda) {
				return false
			}
		case "min-child-weight":
			if !approxEq(cand.MinChildWeight, t.MinChildWeight) {
				return false
			}
		case "gamma":
			if !approxEq(cand.Gamma, t.Gamma) {
				return false
			}
		case "max-bin":
			if cand.MaxBin != t.MaxBin {
				return false
			}
		case "subsample":
			if !approxEq(cand.Subsample, t.Subsample) {
				return false
			}
		case "colsample":
			if !approxEq(cand.Colsample, t.Colsample) {
				return false
			}
		case "tree-method":
			if !strings.EqualFold(cand.TreeMethod, t.TreeMethod) {
				return false
			}
		case "drop-cols":
			if cand.DropCols != t.DropCols {
				return false
			}
		case "booster":
			b1, b2 := cand.Booster, t.Booster
			if b1 == "" {
				b1 = "gbtree"
			}
			if b2 == "" {
				b2 = "gbtree"
			}
			if !strings.EqualFold(b1, b2) {
				return false
			}
		case "num-class":
			if cand.NumClass != t.NumClass {
				return false
			}
		case "num-target":
			if cand.NumTarget != t.NumTarget {
				return false
			}
		case "ndcg-k":
			if cand.NDCGK != t.NDCGK {
				return false
			}
		case "early-stop":
			if cand.EarlyStop != t.EarlyStop {
				return false
			}
		case "cv-folds", "cv":
			if cand.CVFolds != t.CVFolds {
				return false
			}
		case "eval-metric":
			if cand.EvalMetric != t.EvalMetric {
				return false
			}
		case "label-col":
			if cand.LabelCol != t.LabelCol {
				return false
			}
		case "weight-col":
			if cand.WeightCol != t.WeightCol {
				return false
			}
		case "na-policy":
			if cand.NAPolicy != t.NAPolicy {
				return false
			}
		case "auto-encode":
			if cand.AutoEncode != t.AutoEncode {
				return false
			}
		case "scale-pos-weight":
			if !approxEq(cand.ScalePosWeight, t.ScalePosWeight) {
				return false
			}
		case "tweedie-variance-power":
			if !approxEq(cand.TweedieVariancePower, t.TweedieVariancePower) {
				return false
			}
		case "multi-output-tree":
			if cand.MultiOutputTree != t.MultiOutputTree {
				return false
			}
		case "num-parallel-tree":
			if cand.NumParallelTree != t.NumParallelTree {
				return false
			}
		case "rate-drop":
			if !approxEq(cand.RateDrop, t.RateDrop) {
				return false
			}
		case "skip-drop":
			if !approxEq(cand.SkipDrop, t.SkipDrop) {
				return false
			}
		case "monotone":
			if cand.Monotone != t.Monotone {
				return false
			}
		case "lr-decay":
			if !approxEq(cand.LRDecay, t.LRDecay) {
				return false
			}
		case "batch-rows":
			if cand.BatchRows != t.BatchRows {
				return false
			}
		}
	}
	return true
}

type runsCrossoverFlags struct {
	runsPath, parentATag, parentBTag, metricsPath *string
	seed                                          *int64
}

func newRunsCrossoverFlags() (*flag.FlagSet, *runsCrossoverFlags) {
	fs := flag.NewFlagSet("runs crossover", flag.ContinueOnError)
	return fs, &runsCrossoverFlags{
		runsPath:    fs.String("runs", "", "runs.jsonl 路径（必需）"),
		parentATag:  fs.String("parent-a", "", "父代 A 标签（结构/步长提供方；空=自动从前沿选取）"),
		parentBTag:  fs.String("parent-b", "", "父代 B 标签（正则/采样提供方；空=自动从前沿选取）"),
		seed:        fs.Int64("seed", 42, "随机种子"),
		metricsPath: fs.String("metrics", "", "输出 JSON 路径（空=stdout）"),
	}
}

func cmdRunsCrossover(args []string) error {
	fs, f := newRunsCrossoverFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.runsPath == "" {
		return errUsage("leaves runs crossover 需要 --runs PATH")
	}
	records, err := evolve.ReadAll(*f.runsPath)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "确认 runs.jsonl 路径存在", false, err)
	}
	prop, err := evolve.Crossover(records, *f.parentATag, *f.parentBTag, *f.seed)
	if err != nil {
		return errUsage(err.Error())
	}
	return writeJSON(*f.metricsPath, map[string]any{
		"schema_version":      metricsSchemaVersion,
		"parent_a":            prop.ParentA,
		"parent_b":            prop.ParentB,
		"suggested_tag":       prop.Tag,
		"objective":           prop.Objective,
		"params":              prop.Params,
		"duplicate_in_ledger": prop.Duplicate,
		"suggested_cli_args":  prop.CLIArgs,
	})
}

type runsProposeFlags struct {
	runsPath, parentTag, diagPath, metricsPath *string
	seed                                       *int64
}

func newRunsProposeFlags() (*flag.FlagSet, *runsProposeFlags) {
	fs := flag.NewFlagSet("runs propose", flag.ContinueOnError)
	return fs, &runsProposeFlags{
		runsPath:    fs.String("runs", "", "runs.jsonl 路径（必需）"),
		parentTag:   fs.String("parent", "", "指定父代 tag（空=自动从 Pareto 前沿选优）"),
		diagPath:    fs.String("diagnose", "", "可选：leaves diagnose 产出的诊断 JSON 路径"),
		seed:        fs.Int64("seed", 42, "随机种子"),
		metricsPath: fs.String("metrics", "", "输出 JSON 路径（空=stdout）"),
	}
}

func cmdRunsPropose(args []string) error {
	fs, f := newRunsProposeFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.runsPath == "" {
		return errUsage("leaves runs propose 需要 --runs PATH")
	}
	records, err := evolve.ReadAll(*f.runsPath)
	if err != nil {
		return errAgentWrap("data_load", err.Error(), "确认 runs.jsonl 路径存在", false, err)
	}

	diagnosis := ""
	var diagDropCols []string
	var diagSPW float64
	if *f.diagPath != "" {
		b, err := os.ReadFile(*f.diagPath)
		if err != nil {
			return errAgentWrap("data_load", fmt.Sprintf("read --diagnose: %v", err), "检查诊断文件路径", false, err)
		}
		var ddoc map[string]any
		if err := json.Unmarshal(b, &ddoc); err != nil {
			return errAgentWrap("data_load", fmt.Sprintf("parse --diagnose: %v", err), "确认诊断文件 JSON 有效", false, err)
		}
		if d, ok := ddoc["diagnosis"].(string); ok {
			diagnosis = d
		}
		if sdc, ok := ddoc["suggested_drop_cols"].([]any); ok {
			for _, x := range sdc {
				if s, ok := x.(string); ok && s != "" {
					diagDropCols = append(diagDropCols, s)
				}
			}
		}
		if spw, ok := asFloat(ddoc["suggested_scale_pos_weight"]); ok && spw > 0 {
			diagSPW = spw
		}
	}

	prop, err := evolve.Propose(records, *f.parentTag, diagnosis, diagDropCols, diagSPW, *f.seed)
	if err != nil {
		return errUsage(err.Error())
	}
	return writeJSON(*f.metricsPath, map[string]any{
		"schema_version":      metricsSchemaVersion,
		"parent_tag":          prop.ParentTag,
		"parent_value":        prop.ParentVal,
		"diagnosis_used":      prop.Diagnosis,
		"mutation_summary":    prop.Mutation,
		"suggested_tag":       prop.Tag,
		"objective":           prop.Objective,
		"params":              prop.Params,
		"duplicate_in_ledger": prop.Duplicate,
		"suggested_cli_args":  prop.CLIArgs,
	})
}
