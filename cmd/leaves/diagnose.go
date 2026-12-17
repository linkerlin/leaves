package main

import (
	"flag"
	"fmt"

	"github.com/linkerlin/leaves/v2/internal/diag"
)

type diagnoseFlags struct {
	modelPath   *string
	roundsLog   *string
	roundsAlias *string
	metricsIn   *string
	dataPath    *string
	labelCol    *string
	dropCols    *string
	outPath     *string
}

func newDiagnoseFlags() (*flag.FlagSet, *diagnoseFlags) {
	fs := flag.NewFlagSet("diagnose", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "用法: leaves diagnose [--model PATH] [--rounds-log|--rounds rounds.jsonl] [--metrics metrics.json] [--data train.csv] [--out PATH]")
	}
	f := &diagnoseFlags{
		modelPath:   fs.String("model", "", "模型路径（计算特征增益与零增益特征，WP-35）"),
		roundsLog:   fs.String("rounds-log", "", "train --emit-rounds 产出的逐轮日志 JSONL"),
		roundsAlias: fs.String("rounds", "", "--rounds-log 别名（train --emit-rounds 产出的逐轮日志 JSONL）"),
		metricsIn:   fs.String("metrics", "", "train 产出的 metrics.json"),
		dataPath:    fs.String("data", "", "数据路径（联动 sniff 检查常数列、ID 列、缺失值与类别列，WP-35）"),
		labelCol:    fs.String("label-col", "", "显式指定标签列名或 0-based 索引（配合 --data 使用）"),
		dropCols:    fs.String("drop-cols", "", "逗号分隔已丢弃列名或索引（配合 --data 使用）"),
		outPath:     fs.String("out", "", "诊断报告 JSON 输出路径（空=stdout）"),
	}
	return fs, f
}

func cmdDiagnose(args []string) error {
	fs, f := newDiagnoseFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	rPath := *f.roundsLog
	if rPath == "" {
		rPath = *f.roundsAlias
	}
	if rPath == "" && *f.metricsIn == "" && *f.modelPath == "" && *f.dataPath == "" {
		return errUsage("leaves diagnose 至少需要 --model、--rounds-log（或 --rounds）、--metrics、--data 之一")
	}
	rep, err := diag.Analyze(diag.AnalyzeOptions{
		ModelPath:   *f.modelPath,
		RoundsPath:  rPath,
		MetricsPath: *f.metricsIn,
		DataPath:    *f.dataPath,
		LabelCol:    *f.labelCol,
		DropCols:    *f.dropCols,
	})
	if err != nil {
		return wrapLoadError(err)
	}
	return writeJSON(*f.outPath, rep.ToMap())
}
