package main

import (
	"context"
	"flag"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/linkerlin/leaves/v2/internal/autotune"
)

type autotuneFlags struct {
	dataPath     *string
	valPath      *string
	objective    *string
	evalMetric   *string
	numClass     *int
	numTarget    *int
	cv           *int
	budget       *int
	rounds       *int
	earlyStop    *int
	labelCol     *string
	dropCols     *string
	weightCol    *string
	naPolicy     *string
	autoEncode   *bool
	outDir       *string
	outModel     *string
	metricsPath  *string
	taskName     *string
	recordLesson *bool
	resume       *bool
	maxDuration  *time.Duration
	seed         *int64
}

func newAutotuneFlags() (*flag.FlagSet, *autotuneFlags) {
	fs := flag.NewFlagSet("autotune", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "用法: leaves autotune --data PATH [--val PATH] [--cv K] [--budget N] [--out-dir DIR] [--out-model PATH] [--metrics PATH]")
	}
	f := &autotuneFlags{
		dataPath:     fs.String("data", "", "训练数据路径（必需）"),
		valPath:      fs.String("val", "", "可选独立验证集路径"),
		objective:    fs.String("objective", "", "目标函数（空=由 sniff 自动推断）"),
		evalMetric:   fs.String("eval-metric", "", "评估指标（空=由 sniff 自动推断）"),
		numClass:     fs.Int("num-class", 0, "多分类类别数（空=由 sniff 自动推断）"),
		numTarget:    fs.Int("num-target", 0, "多目标回归目标维（≥2）"),
		cv:           fs.Int("cv", 0, "K 折交叉验证（无 --val 且未设置时默认 3）"),
		budget:       fs.Int("budget", 4, "有界演化训练总轮次预算（1..30，默认 4）"),
		rounds:       fs.Int("rounds", 30, "基线 boosting 轮数（默认 30）"),
		earlyStop:    fs.Int("early-stop", 0, "早停耐心轮数"),
		labelCol:     fs.String("label-col", "", "显式指定标签列名或 0-based 索引"),
		dropCols:     fs.String("drop-cols", "", "逗号分隔需丢弃的列名或索引"),
		weightCol:    fs.String("weight-col", "", "样本权重列名或 0-based 索引"),
		naPolicy:     fs.String("na-policy", "", "缺失值策略：error|skip-row|nan（空=按 sniff 自动适配）"),
		autoEncode:   fs.Bool("auto-encode", false, "将非数值字符串特征列自动按字典序编码（sniff 检测到类别列时自动开启）"),
		outDir:       fs.String("out-dir", "", "演化工作目录（默认 autotune_out 或 --out-model 所在目录）"),
		outModel:     fs.String("out-model", "", "最优定稿模型输出路径（默认 <out-dir>/best.leaves.json）"),
		metricsPath:  fs.String("metrics", "", "输出 autotune 报告 JSON 路径（空=stdout 并在 <out-dir>/autotune_report.json 留存）"),
		taskName:     fs.String("task", "", "任务名称/签名（用于检索与沉淀跨任务 lessons 记忆；默认取数据集文件名，WP-48）"),
		recordLesson: fs.Bool("record-lesson", true, "当演化优于基线时自动将最优超参经验沉淀入 lessons 记忆库（默认 true，WP-48）"),
		resume:       fs.Bool("resume", false, "从 <out-dir>/runs.jsonl 恢复并继续演化预算"),
		maxDuration:  fs.Duration("max-duration", 0, "最长墙钟预算（0=不限；超时返回已评估最佳结果）"),
		seed:         fs.Int64("seed", 42, "随机种子"),
	}
	return fs, f
}

// cmdAutotune 委托 internal/autotune 执行有界预算演化闭环。
func cmdAutotune(args []string) error {
	fs, f := newAutotuneFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.dataPath == "" {
		return errUsage("leaves autotune 需要 --data PATH")
	}

	report, err := autotune.Run(context.Background(), autotune.Config{
		DataPath:     *f.dataPath,
		ValPath:      *f.valPath,
		Objective:    *f.objective,
		EvalMetric:   *f.evalMetric,
		NumClass:     *f.numClass,
		NumTarget:    *f.numTarget,
		CV:           *f.cv,
		Budget:       *f.budget,
		Rounds:       *f.rounds,
		EarlyStop:    *f.earlyStop,
		LabelCol:     *f.labelCol,
		DropCols:     *f.dropCols,
		WeightCol:    *f.weightCol,
		NAPolicy:     *f.naPolicy,
		AutoEncode:   *f.autoEncode,
		OutDir:       *f.outDir,
		OutModel:     *f.outModel,
		TaskName:     *f.taskName,
		RecordLesson: *f.recordLesson,
		Resume:       *f.resume,
		MaxDuration:  *f.maxDuration,
		Seed:         *f.seed,
	})
	if err != nil {
		return wrapLoadError(err)
	}

	workDir := strings.TrimSpace(*f.outDir)
	if workDir == "" {
		if *f.outModel != "" {
			workDir = filepath.Dir(*f.outModel)
		} else {
			workDir = "autotune_out"
		}
	}
	defaultReportPath := filepath.Join(workDir, "autotune_report.json")
	if *f.metricsPath != "" && filepath.Clean(*f.metricsPath) != filepath.Clean(defaultReportPath) {
		return writeJSON(*f.metricsPath, report)
	}
	if *f.metricsPath == "" {
		return writeJSON("", report)
	}
	return nil
}
