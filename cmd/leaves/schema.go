package main

import (
	"flag"
	"fmt"
	"sort"
	"strings"
)

type schemaFlags struct {
	cmdName     *string
	subcmdAlias *string
	metricsPath *string
}

func newSchemaFlags() (*flag.FlagSet, *schemaFlags) {
	fs := flag.NewFlagSet("schema", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "用法: leaves schema [--command NAME] [--metrics PATH]")
	}
	f := &schemaFlags{
		cmdName:     fs.String("command", "", "仅输出指定子命令 schema（空=输出全量）"),
		subcmdAlias: fs.String("subcommand", "", "--command 别名"),
		metricsPath: fs.String("metrics", "", "输出 JSON 路径（空=stdout）"),
	}
	return fs, f
}

func extractFlagsMeta(required []string, sets ...*flag.FlagSet) ([]string, []map[string]any) {
	reqNames := make(map[string]bool, len(required))
	for _, r := range required {
		// 支持诸如 "--objective (or --from-run / --resume)" 与 "--runs"
		for _, tok := range strings.Fields(strings.NewReplacer("(", " ", ")", " ", "/", " ", ",", " ").Replace(r)) {
			if strings.HasPrefix(tok, "--") {
				reqNames[strings.TrimPrefix(tok, "--")] = true
			}
		}
	}
	seen := make(map[string]*flag.Flag)
	for _, fs := range sets {
		if fs == nil {
			continue
		}
		fs.VisitAll(func(fl *flag.Flag) {
			if _, ok := seen[fl.Name]; !ok {
				seen[fl.Name] = fl
			}
		})
	}
	var names []string
	for name := range seen {
		names = append(names, name)
	}
	sort.Strings(names)

	optArgs := make([]string, 0, len(names))
	flagDocs := make([]map[string]any, 0, len(names))
	for _, name := range names {
		fl := seen[name]
		longName := "--" + fl.Name
		if !reqNames[fl.Name] {
			optArgs = append(optArgs, longName)
		}
		flagDocs = append(flagDocs, map[string]any{
			"name":      longName,
			"def_value": fl.DefValue,
			"usage":     fl.Usage,
		})
	}
	return optArgs, flagDocs
}

func fsOnly[T any](fn func() (*flag.FlagSet, T)) *flag.FlagSet {
	fs, _ := fn()
	return fs
}

func cmdSchema(args []string) error {
	fs, f := newSchemaFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.cmdName == "" && *f.subcmdAlias != "" {
		*f.cmdName = *f.subcmdAlias
	}

	buildSpec := func(desc string, req, outFields, subcmds []string, sets ...*flag.FlagSet) map[string]any {
		optArgs, flagDocs := extractFlagsMeta(req, sets...)
		m := map[string]any{
			"description":   desc,
			"optional_args": optArgs,
			"flags":         flagDocs,
		}
		if len(req) > 0 {
			m["required_args"] = req
		}
		if len(outFields) > 0 {
			m["output_fields"] = outFields
		}
		if len(subcmds) > 0 {
			m["subcommands"] = subcmds
		}
		return m
	}

	commands := map[string]any{
		"sniff": buildSpec(
			"数据画像、特征质量扫描与目标函数自动推荐",
			[]string{"--data"},
			[]string{"schema_version", "file", "format", "n_rows", "n_features", "has_label", "has_qid", "label", "suggested_objective", "suggested_metric", "data_quality"},
			nil,
			fsOnly(newSniffFlags),
		),
		"split": buildSpec(
			"零泄漏确定性数据切分（random|stratified|group|time，支持 --na-policy nan 与标签漂移审计）",
			[]string{"--data", "--out-dir"},
			[]string{"schema_version", "strategy", "ratios", "total_rows", "skipped_rows", "missing_cells", "leakage_ok", "train_path", "val_path", "test_path", "train_rows", "val_rows", "test_rows", "label_means", "max_label_drift"},
			nil,
			fsOnly(newSplitFlags),
		),
		"train": buildSpec(
			"训练或交叉验证 GBDT/DART/GBLinear 模型并记录账本",
			[]string{"--data", "--objective (or --from-run / --resume)"},
			[]string{"schema_version", "objective", "metric", "value", "maximize", "n_rows", "n_features", "cv_folds", "cv_mean", "cv_std", "fold_metrics", "cv_best_rounds", "cv_best_round_mean", "best_round", "stopped_round", "model_round", "n_trees", "elapsed_ms", "binary_diagnostics", "regression_diagnostics", "multiclass_diagnostics", "ranking_diagnostics", "params"},
			nil,
			fsOnly(newTrainFlags),
		),
		"autotune": buildSpec(
			"有界预算反射式演化自治闭环（自动串联 sniff -> lessons 召回 -> baseline -> diagnose -> propose/crossover -> 定稿 -> lessons 沉淀）",
			[]string{"--data"},
			[]string{"schema_version", "task", "objective", "metric", "maximize", "budget", "runs_executed", "baseline_tag", "baseline_value", "best_tag", "best_value", "improvement_pct", "best_model", "runs_ledger", "best_params", "resumed", "timed_out", "auto_adaptations", "prior_lessons", "applied_priors", "distilled_lesson", "lineage"},
			nil,
			fsOnly(newAutotuneFlags),
		),
		"runs": buildSpec(
			"实验账本查询、折级/成本 Pareto 前沿计算、加权选父、交叉重组、定向变异提议与超参去重",
			[]string{"--runs"},
			nil,
			[]string{"status", "pareto", "select-parent", "check-dup", "crossover", "propose"},
			fsOnly(newRunsStatusFlags),
			fsOnly(newRunsParetoFlags),
			fsOnly(newRunsSelectParentFlags),
			fsOnly(newRunsCheckDupFlags),
			fsOnly(newRunsCrossoverFlags),
			fsOnly(newRunsProposeFlags),
		),
		"diagnose": buildSpec(
			"全息 ASI 诊断引擎（学习曲线 + 模型零增益特征 + 数据质量 + 可执行变异 CLI 建议）",
			[]string{"--model or --rounds-log (--rounds) or --metrics or --data"},
			[]string{"schema_version", "diagnosis", "best_round", "best_val", "final_train", "final_val", "overfit_gap", "zero_gain_features", "top_features", "suggested_drop_cols", "suggested_mutations", "suggested_cli_args"},
			nil,
			fsOnly(newDiagnoseFlags),
		),
		"eval": buildSpec(
			"在独立数据集上评估模型（支持 leaves.json/XGB/LGB/sklearn/ONNX，自动输出分类/回归/排序扩展诊断）",
			[]string{"--model", "--data"},
			[]string{"schema_version", "objective", "metric", "value", "maximize", "n_rows", "n_features", "binary_diagnostics", "regression_diagnostics", "multiclass_diagnostics", "ranking_diagnostics"},
			nil,
			fsOnly(newEvalFlags),
		),
		"compare": buildSpec(
			"多模型同台评测与配对 Bootstrap 显著性检验（支持跨格式对比）",
			[]string{"--models", "--data"},
			[]string{"schema_version", "baseline_model", "winner_model", "winner_index", "models"},
			nil,
			fsOnly(newCompareFlags),
		),
		"predict": buildSpec(
			"批量模型推理（支持全目标 Link 逆变换、value/margin/leaf/contrib 输出、--id-col 透传与 --metrics 统计摘要）",
			[]string{"--model", "--data", "--out"},
			[]string{"schema_version", "model", "data", "out", "objective", "output_kind", "format", "n_rows", "n_features", "pred_min", "pred_max", "pred_mean", "pred_std", "positive_rate", "elapsed_ms"},
			nil,
			fsOnly(newPredictFlags),
		),
		"inspect": buildSpec(
			"查看模型深度结构画像（支持 leaves.json/.quant.json/XGB/LGB/sklearn/ONNX，含树深度、叶数分布与未使用特征列表）",
			[]string{"--model"},
			[]string{"schema_version", "file", "format", "objective", "kind", "num_features", "n_output_groups", "n_trees", "n_boost_rounds", "base_score", "max_depth_observed", "total_nodes", "total_leaves", "mean_leaves_per_tree", "used_features_count", "unused_features_count", "unused_features"},
			nil,
			fsOnly(newInspectFlags),
		),
		"explain": buildSpec(
			"多维特征重要性（gain|weight|cover）、Tree SHAP（逐行与全局 summary）、二阶交互 SHAP（interaction）与树结构导出（dump）",
			[]string{"--model"},
			nil,
			nil,
			fsOnly(newExplainFlags),
		),
		"publish": buildSpec(
			"打包发布产物目录（model.leaves.json、可选 XGB/ONNX 导出、int8 量化、manifest.json 与复现脚本）",
			[]string{"--model", "--out-dir"},
			nil,
			nil,
			fsOnly(newPublishFlags),
		),
		"lessons": buildSpec(
			"跨任务经验记忆库追加、关键词检索与列表（支持 JSONL stdout 与 --metrics 结构化 JSON）",
			nil,
			[]string{"schema_version", "action", "count", "lessons"},
			[]string{"add", "search", "list"},
			fsOnly(newLessonsAddFlags),
			fsOnly(newLessonsSearchFlags),
			fsOnly(newLessonsListFlags),
		),
		"schema": buildSpec(
			"CLI 机器可读参数与输出契约自省",
			nil,
			[]string{"schema_version", "cli", "global_flags", "error_codes", "commands"},
			nil,
			fsOnly(newSchemaFlags),
		),
		"version": buildSpec(
			"版本与构建元数据（Go 版本、SemVer、VCS commit）",
			nil,
			[]string{"go", "version", "commit", "build_date"},
			nil,
		),
	}

	target := strings.ToLower(strings.TrimSpace(*f.cmdName))
	if target != "" {
		c, ok := commands[target]
		if !ok {
			return errUsage(fmt.Sprintf("未知子命令 %q", target))
		}
		return writeJSON(*f.metricsPath, map[string]any{
			"schema_version": metricsSchemaVersion,
			"command":        target,
			"spec":           c,
		})
	}

	return writeJSON(*f.metricsPath, map[string]any{
		"schema_version": metricsSchemaVersion,
		"cli":            "leaves",
		"global_flags":   []string{"--error-format text|json"},
		"error_codes":    []string{"usage", "data_load", "non_numeric", "missing_value", "missing_label", "feature_mismatch", "objective_mismatch", "model_load", "cv_conflict", "internal"},
		"commands":       commands,
	})
}
