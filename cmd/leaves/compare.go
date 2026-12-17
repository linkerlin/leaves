package main

import (
	"flag"
	"fmt"
	"strings"

	"github.com/linkerlin/leaves/v2/internal/evalcmp"
)

type compareFlags struct {
	modelsSpec  *string
	dataPath    *string
	evalMetric  *string
	objective   *string
	bootstrapN  *int
	seed        *int64
	numTarget   *int
	labelCol    *string
	dropCols    *string
	naPolicy    *string
	autoEncode  *bool
	metricsPath *string
}

func newCompareFlags() (*flag.FlagSet, *compareFlags) {
	fs := flag.NewFlagSet("compare", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "用法: leaves compare --models M1,M2[,...] --data PATH [flags]")
	}
	f := &compareFlags{
		modelsSpec:  fs.String("models", "", "逗号分隔的模型路径列表（至少 2 个，首项为 baseline；支持 leaves.json/XGB/LGB/ONNX/.quant.json）"),
		dataPath:    fs.String("data", "", "评估数据路径（必需）"),
		evalMetric:  fs.String("eval-metric", "", "评估指标（默认按首个模型 objective 推断）"),
		objective:   fs.String("objective", "", "目标函数（默认按首个模型推断）"),
		bootstrapN:  fs.Int("bootstrap", 200, "配对 Bootstrap 重采样次数（0=不计算显著性；默认 200）"),
		seed:        fs.Int64("seed", 42, "Bootstrap 随机种子"),
		numTarget:   fs.Int("num-target", 0, "多目标评估：CSV 末 N 列标签"),
		labelCol:    fs.String("label-col", "", "显式指定标签列名或 0-based 索引"),
		dropCols:    fs.String("drop-cols", "", "逗号分隔需丢弃的列名或索引"),
		naPolicy:    fs.String("na-policy", "error", "缺失值策略：error|skip-row|nan"),
		autoEncode:  fs.Bool("auto-encode", false, "将非数值字符串特征列自动按字典序编码"),
		metricsPath: fs.String("metrics", "", "输出对比报告 JSON（空=stdout）"),
	}
	return fs, f
}

func cmdCompare(args []string) error {
	fs, f := newCompareFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if strings.TrimSpace(*f.modelsSpec) == "" || *f.dataPath == "" {
		return errUsage("--models 与 --data 必需")
	}
	var modelPaths []string
	for _, p := range strings.Split(*f.modelsSpec, ",") {
		p = strings.TrimSpace(p)
		if p != "" {
			modelPaths = append(modelPaths, p)
		}
	}
	if len(modelPaths) < 2 {
		return errUsage("--models 至少需要 2 个模型路径（逗号分隔）")
	}
	report, err := evalcmp.Compare(evalcmp.CompareOptions{
		ModelPaths: modelPaths,
		DataPath:   *f.dataPath,
		EvalMetric: *f.evalMetric,
		Objective:  *f.objective,
		Bootstrap:  *f.bootstrapN,
		Seed:       *f.seed,
		NumTarget:  *f.numTarget,
		LabelCol:   *f.labelCol,
		DropCols:   *f.dropCols,
		NAPolicy:   *f.naPolicy,
		AutoEncode: *f.autoEncode,
	})
	if err != nil {
		return wrapLoadError(err)
	}
	return writeJSON(*f.metricsPath, report)
}
