package main

import (
	"flag"
	"fmt"

	"github.com/linkerlin/leaves/v2/internal/evalcmp"
)

type evalFlags struct {
	modelPath   *string
	dataPath    *string
	evalMetric  *string
	objective   *string
	metricsPath *string
	naPolicy    *string
	autoEncode  *bool
	numTarget   *int
	labelCol    *string
	dropCols    *string
	weightCol   *string
}

func newEvalFlags() (*flag.FlagSet, *evalFlags) {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintln(fs.Output(), "用法: leaves eval --model PATH --data PATH [flags]") }
	f := &evalFlags{
		modelPath:   fs.String("model", "", "模型路径（必需）"),
		dataPath:    fs.String("data", "", "数据路径（必需）"),
		evalMetric:  fs.String("eval-metric", "", "评估指标（默认 rmse）"),
		objective:   fs.String("objective", "", "目标函数（margin→pred 变换；可从 metric 推断）"),
		metricsPath: fs.String("metrics", "", "输出 metrics.json（空=stdout）"),
		naPolicy:    fs.String("na-policy", "error", "缺失值策略：error|skip-row|nan"),
		autoEncode:  fs.Bool("auto-encode", false, "将非数值字符串特征列自动按字典序编码（默认优先复用模型内 category_maps）"),
		numTarget:   fs.Int("num-target", 0, "多目标评估：CSV 末 N 列标签（≥2；可从模型 n_output_groups 推断）"),
		labelCol:    fs.String("label-col", "", "显式指定标签列名或 0-based 索引（WP-22）"),
		dropCols:    fs.String("drop-cols", "", "逗号分隔需丢弃的列名或索引（如 ID、时间戳）"),
		weightCol:   fs.String("weight-col", "", "样本权重列名或 0-based 索引（WP-41）"),
	}
	return fs, f
}

func cmdEval(args []string) error {
	fs, f := newEvalFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.modelPath == "" || *f.dataPath == "" {
		return errUsage("--model 与 --data 必需")
	}
	doc, err := evalcmp.Eval(evalcmp.EvalOptions{
		ModelPath:  *f.modelPath,
		DataPath:   *f.dataPath,
		EvalMetric: *f.evalMetric,
		Objective:  *f.objective,
		NAPolicy:   *f.naPolicy,
		AutoEncode: *f.autoEncode,
		NumTarget:  *f.numTarget,
		LabelCol:   *f.labelCol,
		DropCols:   *f.dropCols,
		WeightCol:  *f.weightCol,
	})
	if err != nil {
		return wrapLoadError(err)
	}
	return writeMetrics(*f.metricsPath, doc)
}
