package main

import (
	"flag"
	"fmt"
	"strings"

	"github.com/linkerlin/leaves/v2/internal/artifact"
)

type publishFlags struct {
	modelPath   *string
	outDir      *string
	version     *string
	doQuantize  *bool
	exportXGB   *bool
	exportONNX  *bool
	metricsPath *string
	dataPath    *string
	emitRepro   *string
	printRepro  *bool
	labelCol    *string
	dropCols    *string
	naPolicy    *string
	parityTol   *float64
}

func newPublishFlags() (*flag.FlagSet, *publishFlags) {
	fs := flag.NewFlagSet("publish", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintln(fs.Output(), "用法: leaves publish --model PATH --out-dir DIR [flags]") }
	f := &publishFlags{
		modelPath:   fs.String("model", "", "模型 leaves.json 路径（必需）"),
		outDir:      fs.String("out-dir", "", "产物目录（必需）"),
		version:     fs.String("version", "1.0.0", "版本号"),
		doQuantize:  fs.Bool("quantize", false, "int8 量化并出 parity 报告"),
		exportXGB:   fs.Bool("export-xgb", false, "导出 XGBoost 3.x JSON"),
		exportONNX:  fs.Bool("export-onnx", false, "导出 ai.onnx.ml 标准 ONNX 模型（WP-39）"),
		metricsPath: fs.String("metrics", "", "训练 metrics.json（快照进 manifest）"),
		dataPath:    fs.String("data", "", "数据路径（量化 parity 用；可选）"),
		emitRepro:   fs.String("emit-repro-script", "", "生成复现脚本：ps1|sh|both（写入 out-dir；空=不生成）"),
		printRepro:  fs.Bool("print-repro", false, "将复现 train 命令打印到 stdout（需 --metrics 含 params；与 --emit-repro-script 可并用）"),
		labelCol:    fs.String("label-col", "", "显式指定标签列名或索引（量化 parity 用；省略时自动从 --metrics 继承，WP-30）"),
		dropCols:    fs.String("drop-cols", "", "逗号分隔需丢弃的列名或索引（量化 parity 用；省略时自动从 --metrics 继承，WP-30）"),
		naPolicy:    fs.String("na-policy", "", "缺失值策略：error|skip-row|nan（省略时自动从 --metrics 继承）"),
		parityTol:   fs.Float64("parity-tol", 1e-3, "XGB/ONNX/Quant 回读校验最大允许绝对误差阈值"),
	}
	return fs, f
}

func cmdPublish(args []string) error {
	fs, f := newPublishFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.modelPath == "" || *f.outDir == "" {
		return errUsage("--model 与 --out-dir 必需")
	}
	if *f.printRepro && strings.TrimSpace(*f.metricsPath) == "" {
		return errUsage("--print-repro 需要同时指定 --metrics PATH")
	}
	reproMode := strings.ToLower(strings.TrimSpace(*f.emitRepro))
	switch reproMode {
	case "", "ps1", "sh", "both":
	default:
		return errUsage("--emit-repro-script 须为 ps1|sh|both（或省略）")
	}

	rep, err := artifact.Publish(artifact.PublishOptions{
		ModelPath:   *f.modelPath,
		OutDir:      *f.outDir,
		Version:     *f.version,
		Quantize:    *f.doQuantize,
		ExportXGB:   *f.exportXGB,
		ExportONNX:  *f.exportONNX,
		MetricsPath: *f.metricsPath,
		DataPath:    *f.dataPath,
		ReproMode:   reproMode,
		LabelCol:    *f.labelCol,
		DropCols:    *f.dropCols,
		NAPolicy:    *f.naPolicy,
		CLIVersion:  cliVersionLabel(),
		ParityTol:   *f.parityTol,
	})
	if err != nil {
		return err
	}

	if *f.printRepro {
		if rep.ReproduceCmd == "" {
			return fmt.Errorf("--print-repro 需要 --metrics 含 params")
		}
		fmt.Println(rep.ReproduceCmd)
	}
	return nil
}
