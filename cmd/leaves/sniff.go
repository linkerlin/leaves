package main

import (
	"flag"
	"fmt"

	"github.com/linkerlin/leaves/v2/internal/dataset"
)

type sniffFlags struct {
	dataPath    *string
	metricsPath *string
	naPolicy    *string
	autoEncode  *bool
	labelCol    *string
	dropCols    *string
}

func newSniffFlags() (*flag.FlagSet, *sniffFlags) {
	fs := flag.NewFlagSet("sniff", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintln(fs.Output(), "用法: leaves sniff --data PATH [--metrics PATH]") }
	f := &sniffFlags{
		dataPath:    fs.String("data", "", "数据路径（必需）"),
		metricsPath: fs.String("metrics", "", "输出 JSON（空=stdout）"),
		naPolicy:    fs.String("na-policy", "error", "缺失值策略：error|skip-row|nan（影响画像行数）"),
		autoEncode:  fs.Bool("auto-encode", false, "将非数值字符串特征列自动按字典序编码（WP-31）"),
		labelCol:    fs.String("label-col", "", "显式指定标签列名或 0-based 索引（WP-22）"),
		dropCols:    fs.String("drop-cols", "", "逗号分隔需丢弃的列名或索引（如 ID、时间戳）"),
	}
	return fs, f
}

func cmdSniff(args []string) error {
	fs, f := newSniffFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.dataPath == "" {
		return errUsage("--data 必需")
	}
	doc, err := dataset.BuildSniffReport(*f.dataPath, *f.naPolicy, *f.labelCol, *f.dropCols, *f.autoEncode)
	if err != nil {
		return wrapLoadError(err)
	}
	return writeJSON(*f.metricsPath, doc)
}
