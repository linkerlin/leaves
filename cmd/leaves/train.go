package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/linkerlin/leaves/v2/internal/autotune"
	"github.com/linkerlin/leaves/v2/train"
)

type trainFlags struct {
	dataPath        *string
	objective       *string
	evalMetric      *string
	numClass        *int
	numTarget       *int
	rounds          *int
	depth           *int
	maxLeaves       *int
	lr              *float64
	lambda          *float64
	minChildWeight  *float64
	gamma           *float64
	maxBin          *int
	subsample       *float64
	colsample       *float64
	treeMethod      *string
	ndcgK           *int
	cv              *int
	valPath         *string
	earlyStop       *int
	seed            *int64
	outModel        *string
	outFinal        *string
	metricsPath     *string
	runsPath        *string
	tag             *string
	emitRounds      *string
	saveBest        *bool
	fromRun         *string
	naPolicy        *string
	autoEncode      *bool
	strictFlags     *bool
	labelCol        *string
	dropCols        *string
	boosterName     *string
	rateDrop        *float64
	skipDrop        *float64
	monotone        *string
	checkpointPath  *string
	checkpointEvery *int
	resumePath      *string
	batchRows       *int
	lrDecay         *float64
	weightCol       *string
	scalePosWeight  *float64
	tweediePower    *float64
	multiOutputTree *bool
	numParallelTree *int
	dryRun          *bool
}

func newTrainFlags() (*flag.FlagSet, *trainFlags) {
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "用法: leaves train --data PATH --objective NAME [flags]")
		fmt.Fprintln(fs.Output(), "      leaves train --data PATH --from-run runs.jsonl [--tag NAME] [覆盖 flags]")
	}
	f := &trainFlags{
		dataPath:        fs.String("data", "", "训练数据路径（必需，自动嗅探）"),
		objective:       fs.String("objective", "", "目标函数（必需；可由 --from-run 账本补全）"),
		evalMetric:      fs.String("eval-metric", "", "评估指标（默认按 objective）"),
		numClass:        fs.Int("num-class", 0, "多分类类数（multi:* 必需）"),
		numTarget:       fs.Int("num-target", 0, "多目标回归目标维（≥2；CSV 末 N 列为标签；one_output_per_tree）"),
		rounds:          fs.Int("rounds", 50, "boosting 轮数"),
		depth:           fs.Int("depth", 6, "最大深度"),
		maxLeaves:       fs.Int("max-leaves", 0, "lossguide 叶数（0=depthwise）"),
		lr:              fs.Float64("lr", 0.3, "学习率"),
		lambda:          fs.Float64("lambda", 1.0, "L2"),
		minChildWeight:  fs.Float64("min-child-weight", 1.0, "min_child_weight（MinHessian）"),
		gamma:           fs.Float64("gamma", 0, "分裂最小增益"),
		maxBin:          fs.Int("max-bin", 256, "hist 最大桶数"),
		subsample:       fs.Float64("subsample", 1.0, "行采样"),
		colsample:       fs.Float64("colsample", 1.0, "列采样"),
		treeMethod:      fs.String("tree-method", "auto", "hist|exact|auto"),
		ndcgK:           fs.Int("ndcg-k", 10, "排序 NDCG@k"),
		cv:              fs.Int("cv", 0, "K 折交叉验证（0=不交叉验证）"),
		valPath:         fs.String("val", "", "独立验证集路径"),
		earlyStop:       fs.Int("early-stop", 0, "N 轮无改进早停（建议配 --val）"),
		seed:            fs.Int64("seed", 42, "随机种子"),
		outModel:        fs.String("out-model", "", "输出 leaves.json 路径（早停+save-best 时为 best_round）"),
		outFinal:        fs.String("out-final", "", "早停时另存 final-round 模型（在截断前写出；POST-12）"),
		metricsPath:     fs.String("metrics", "", "输出 metrics.json（空=stdout）"),
		runsPath:        fs.String("runs", "", "运行账本 JSONL（追加本次记录，Agent 优化记忆）"),
		tag:             fs.String("tag", "", "本次运行标签（写入账本；与 --from-run 联用时兼作选行键）"),
		emitRounds:      fs.String("emit-rounds", "", "逐轮指标 JSONL（Agent 学习曲线诊断用）"),
		saveBest:        fs.Bool("save-best", true, "早停时截断并保存 best_round 模型（默认 true；false=保留 final-round）"),
		fromRun:         fs.String("from-run", "", "从 runs.jsonl 加载 params 作默认（CLI 覆盖优先；无 --tag 则取最优行）"),
		naPolicy:        fs.String("na-policy", "error", "缺失值策略：error（默认）| skip-row（丢行）| nan（转为 NaN 走树默认方向，WP-31）"),
		autoEncode:      fs.Bool("auto-encode", false, "将非数值字符串特征列自动按字典序编码并持久化进模型（WP-31）"),
		strictFlags:     fs.Bool("strict-flags", false, "严格模式：--cv 与 --val/--emit-rounds 并存时失败（默认仅警告）"),
		labelCol:        fs.String("label-col", "", "显式指定标签列名或 0-based 索引（WP-22）"),
		dropCols:        fs.String("drop-cols", "", "逗号分隔需丢弃的列名或索引（如 ID、时间戳）"),
		boosterName:     fs.String("booster", "gbtree", "基学习器：gbtree（默认）| dart | gblinear（WP-27）"),
		rateDrop:        fs.Float64("rate-drop", 0.1, "DART 树丢弃率（--booster dart 时生效）"),
		skipDrop:        fs.Float64("skip-drop", 0.0, "DART 跳过丢弃：(0,1] 为按轮跳过概率，>1 为跳过前 N 棵树"),
		monotone:        fs.String("monotone", "", "单调性约束，逗号分隔 -1/0/1（如 1,0,-1）"),
		checkpointPath:  fs.String("checkpoint", "", "checkpoint JSON 输出路径"),
		checkpointEvery: fs.Int("checkpoint-every", 0, "每 N 轮写出一次 checkpoint"),
		resumePath:      fs.String("resume", "", "从已有 checkpoint 恢复续训路径"),
		batchRows:       fs.Int("batch-rows", 0, "外存分批训练每批行数（>0 启用 BatchedMatrix）"),
		lrDecay:         fs.Float64("lr-decay", 0, "指数学习率衰减因子 gamma（0=不衰减）"),
		weightCol:       fs.String("weight-col", "", "样本权重列名或 0-based 索引（WP-41）"),
		scalePosWeight:  fs.Float64("scale-pos-weight", 0, "二分类正样本（y>0.5）梯度/Hessian 权重乘子（WP-41）"),
		tweediePower:    fs.Float64("tweedie-variance-power", 0, "reg:tweedie 方差幂参数 (1,2)，默认 1.5（WP-42）"),
		multiOutputTree: fs.Bool("multi-output-tree", false, "多分类/多目标使用向量叶单树（WP-42）"),
		numParallelTree: fs.Int("num-parallel-tree", 0, "每轮并行随机森林树数（默认 1，WP-42）"),
		dryRun:          fs.Bool("dry-run", false, "仅校验参数、数据、标签门禁与模型配置，不执行训练循环（WP-29）"),
	}
	return fs, f
}

func cmdTrain(args []string) error {
	fs, f := newTrainFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	setFlags := map[string]bool{}
	fs.Visit(func(fl *flag.Flag) { setFlags[fl.Name] = true })
	if *f.fromRun != "" {
		rec, notice, err := loadRunFromLedger(*f.fromRun, *f.tag)
		if err != nil {
			return err
		}
		if notice != "" {
			fmt.Fprintf(os.Stderr, "leaves: 注意：%s\n", notice)
		}
		applyParamsIfUnset(setFlags, rec.Params, f.objective, f.evalMetric,
			f.numClass, f.numTarget, f.rounds, f.depth, f.maxLeaves,
			f.lr, f.lambda, f.minChildWeight, f.gamma,
			f.maxBin, f.subsample, f.colsample, f.treeMethod,
			f.ndcgK, f.cv, f.earlyStop, f.seed, rec.Objective)
		applyExtraParamsIfUnset(setFlags, rec, f.rounds, f.valPath, f.cv,
			f.labelCol, f.dropCols, f.boosterName, f.rateDrop, f.skipDrop, f.monotone, f.lrDecay,
			f.batchRows, f.naPolicy, f.autoEncode)
		applyApexParamsIfUnset(setFlags, rec, f.weightCol, f.scalePosWeight, f.tweediePower, f.multiOutputTree, f.numParallelTree)
		if *f.tag == "" && rec.Tag != "" {
			*f.tag = rec.Tag + "_repro"
		}
		fmt.Fprintf(os.Stderr, "leaves: --from-run 已加载 tag=%q value=%g（CLI 显式 flag 优先）\n", rec.Tag, rec.Value)
	}
	if *f.resumePath != "" && *f.objective == "" {
		if _, obj, _, cerr := train.LoadCheckpointFile(*f.resumePath); cerr == nil && obj != "" {
			*f.objective = obj
		}
	}
	if *f.dataPath == "" || *f.objective == "" {
		return errUsage("--data 与 --objective 必需（--objective 也可由 --from-run 账本或 --resume 提供）")
	}
	if *f.outModel != "" && *f.metricsPath != "" && filepath.Clean(*f.outModel) == filepath.Clean(*f.metricsPath) {
		return errUsage("--out-model 与 --metrics 不能是同一路径（metrics 会覆盖模型文件）")
	}
	if *f.outFinal != "" && *f.outModel != "" && filepath.Clean(*f.outFinal) == filepath.Clean(*f.outModel) {
		return errUsage("--out-final 与 --out-model 不能是同一路径")
	}
	if *f.outFinal != "" && *f.metricsPath != "" && filepath.Clean(*f.outFinal) == filepath.Clean(*f.metricsPath) {
		return errUsage("--out-final 与 --metrics 不能是同一路径")
	}

	req := autotune.TrainRequest{
		DataPath:            *f.dataPath,
		ValPath:             *f.valPath,
		Objective:           *f.objective,
		EvalMetric:          *f.evalMetric,
		NumClass:            *f.numClass,
		NumTarget:           *f.numTarget,
		Rounds:              *f.rounds,
		Depth:               *f.depth,
		MaxLeaves:           *f.maxLeaves,
		LR:                  *f.lr,
		Lambda:              *f.lambda,
		MinChildWeight:      *f.minChildWeight,
		Gamma:               *f.gamma,
		MaxBin:              *f.maxBin,
		Subsample:           *f.subsample,
		Colsample:           *f.colsample,
		TreeMethod:          *f.treeMethod,
		NDCGK:               *f.ndcgK,
		CV:                  *f.cv,
		EarlyStop:           *f.earlyStop,
		Seed:                *f.seed,
		OutModel:            *f.outModel,
		OutFinal:            *f.outFinal,
		MetricsPath:         *f.metricsPath,
		RunsPath:            *f.runsPath,
		Tag:                 *f.tag,
		EmitRounds:          *f.emitRounds,
		SaveBest:            *f.saveBest,
		NAPolicy:            *f.naPolicy,
		AutoEncode:          *f.autoEncode,
		StrictFlags:         *f.strictFlags,
		LabelCol:            *f.labelCol,
		DropCols:            *f.dropCols,
		Booster:             *f.boosterName,
		RateDrop:            *f.rateDrop,
		SkipDrop:            *f.skipDrop,
		Monotone:            *f.monotone,
		CheckpointPath:      *f.checkpointPath,
		CheckpointEvery:     *f.checkpointEvery,
		ResumePath:          *f.resumePath,
		BatchRows:           *f.batchRows,
		LRDecay:             *f.lrDecay,
		WeightCol:           *f.weightCol,
		ScalePosWeight:      *f.scalePosWeight,
		TweediePower:        *f.tweediePower,
		MultiOutputTree:     *f.multiOutputTree,
		NumParallelTree:     *f.numParallelTree,
		DryRun:              *f.dryRun,
		SetFlags:            setFlags,
		SuppressMetricsFile: true,
	}

	doc, warnings, err := autotune.ExecuteTrain(context.Background(), req)
	for _, w := range warnings {
		fmt.Fprintf(os.Stderr, "leaves: 注意：%s\n", w)
	}
	if err != nil {
		return wrapLoadError(err)
	}
	if *f.dryRun {
		return writeJSON(*f.metricsPath, map[string]any{
			"schema_version": metricsSchemaVersion,
			"dry_run":        true,
			"valid":          true,
			"objective":      doc.Objective,
			"metric":         doc.Metric,
			"maximize":       doc.Maximize,
			"n_rows":         doc.NRows,
			"n_features":     doc.NFeatures,
			"params":         doc.Params,
		})
	}
	return writeMetrics(*f.metricsPath, doc)
}
