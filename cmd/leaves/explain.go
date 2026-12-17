package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/linkerlin/leaves/v2/explain"
	"github.com/linkerlin/leaves/v2/internal/artifact"
	"github.com/linkerlin/leaves/v2/model"
)

type explainFlags struct {
	modelPath  *string
	kind       *string
	impType    *string
	summary    *bool
	dumpFormat *string
	dataPath   *string
	maxRows    *int
	metrics    *string
	labelCol   *string
	dropCols   *string
	naPolicy   *string
	autoEncode *bool
}

func newExplainFlags() (*flag.FlagSet, *explainFlags) {
	fs := flag.NewFlagSet("explain", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "用法: leaves explain --model PATH [--type importance|shap|shap-summary|interaction|dump] [--data PATH] [--max-rows N] [--metrics PATH]")
	}
	f := &explainFlags{
		modelPath:  fs.String("model", "", "模型路径（支持 leaves.json/XGB/LGB/sklearn/ONNX，必需）"),
		kind:       fs.String("type", "importance", "importance（无需数据）| shap | shap-summary | interaction | dump"),
		impType:    fs.String("importance-type", "gain", "importance 子类型：gain（默认）| weight | cover | total_gain | total_cover（WP-37）"),
		summary:    fs.Bool("summary", false, "--type shap 时输出全局 mean_abs_shap 排序汇总而非逐行数组（WP-37）"),
		dumpFormat: fs.String("dump-format", "json", "--type dump 时的格式：json（默认）| text | dot（WP-37）"),
		dataPath:   fs.String("data", "", "数据路径（--type shap/interaction 必需）"),
		maxRows:    fs.Int("max-rows", 100, "SHAP/interaction 最多样本数（默认 100，上限 500）"),
		metrics:    fs.String("metrics", "", "输出路径（空=stdout）"),
		labelCol:   fs.String("label-col", "", "显式指定标签列名或 0-based 索引（WP-22）"),
		dropCols:   fs.String("drop-cols", "", "逗号分隔需丢弃的列名或索引"),
		naPolicy:   fs.String("na-policy", "error", "缺失值策略：error|skip-row|nan"),
		autoEncode: fs.Bool("auto-encode", false, "将非数值字符串特征列自动按字典序编码（默认优先复用模型内 category_maps）"),
	}
	return fs, f
}

func cmdExplain(args []string) error {
	fs, f := newExplainFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.modelPath == "" {
		return errUsage("--model 必需")
	}
	if *f.maxRows <= 0 {
		return errUsage("--max-rows 须大于 0")
	}
	loaded, err := artifact.LoadModel(*f.modelPath, false)
	if err != nil {
		return fmt.Errorf("parse model: %w", err)
	}
	defer func() { _ = loaded.Close() }()
	ir := loaded.IR
	if ir == nil || ir.Forest == nil {
		return fmt.Errorf("model has no forest（仅树模型支持 explain）")
	}

	switch strings.ToLower(strings.TrimSpace(*f.kind)) {
	case "importance":
		return explainImportance(ir, *f.impType, *f.dataPath, *f.naPolicy, *f.labelCol, *f.dropCols, *f.autoEncode, *f.metrics)
	case "shap":
		return explainSHAP(ir, *f.dataPath, *f.naPolicy, *f.labelCol, *f.dropCols, *f.autoEncode, *f.maxRows, *f.summary, *f.metrics)
	case "shap-summary", "shap_summary":
		return explainSHAP(ir, *f.dataPath, *f.naPolicy, *f.labelCol, *f.dropCols, *f.autoEncode, *f.maxRows, true, *f.metrics)
	case "interaction", "interactions":
		return explainInteraction(ir, *f.dataPath, *f.naPolicy, *f.labelCol, *f.dropCols, *f.autoEncode, *f.maxRows, *f.metrics)
	case "dump":
		return explainDump(ir, *f.dumpFormat, *f.dataPath, *f.naPolicy, *f.labelCol, *f.dropCols, *f.autoEncode, *f.metrics)
	default:
		return errUsage("--type 仅支持 importance|shap|shap-summary|interaction|dump")
	}
}

func resolveExplainFeatureNames(ir *model.ModelIR, dataPath, naPolicy, labelCol, dropCols string, autoEncode bool) []string {
	names := ir.FeatureNames
	if len(names) == 0 && dataPath != "" {
		if dm, err := loadMatrixFull(dataPath, naPolicy, 0, labelCol, dropCols, "", "", autoEncode, ir.CategoryMaps, nil); err == nil {
			names = featureNamesOf(dm)
		}
	}
	return names
}

func loadExplainRows(ir *model.ModelIR, dataPath, naPolicy, labelCol, dropCols string, autoEncode bool, maxCap, maxRows int) ([][]float64, int, []string, error) {
	dm, err := loadMatrixFull(dataPath, naPolicy, 0, labelCol, dropCols, "", "", autoEncode, ir.CategoryMaps, ir.FeatureNames)
	if err != nil {
		return nil, 0, nil, err
	}
	vals, err := denseVals(dm)
	if err != nil {
		return nil, 0, nil, err
	}
	cols := dm.NumCol()
	if cols <= 0 {
		return nil, 0, nil, errAgent("feature_mismatch", "explain: 数据集特征列数为 0", "检查 --drop-cols 与 --label-col 是否误删了全部特征", false)
	}
	n := len(vals) / cols
	if n <= 0 {
		return nil, 0, nil, errAgent("data_load", "explain: 数据集有效样本数为 0", "检查 --data 文件或调整 --na-policy", false)
	}
	if maxCap > 0 && n > maxCap {
		n = maxCap
	}
	if maxRows > 0 && maxRows < n {
		n = maxRows
	}
	rows := make([][]float64, n)
	for i := 0; i < n; i++ {
		rows[i] = vals[i*cols : (i+1)*cols]
	}
	names := ir.FeatureNames
	if len(names) == 0 {
		names = featureNamesOf(dm)
	}
	return rows, cols, names, nil
}

func explainImportance(ir *model.ModelIR, impTypeStr, dataPath, naPolicy, labelCol, dropCols string, autoEncode bool, metricsPath string) error {
	names := resolveExplainFeatureNames(ir, dataPath, naPolicy, labelCol, dropCols, autoEncode)
	var primaryKind explain.ImportanceType
	normType := strings.ToLower(strings.TrimSpace(impTypeStr))
	switch normType {
	case "", "gain":
		primaryKind = explain.ImportanceGain
		normType = "gain"
	case "weight", "split", "splits":
		primaryKind = explain.ImportanceWeight
		normType = "weight"
	case "cover":
		primaryKind = explain.ImportanceCover
		normType = "cover"
	case "total_gain", "gain_pct":
		primaryKind = explain.ImportanceTotalGain
		normType = "total_gain"
	case "total_cover", "cover_pct":
		primaryKind = explain.ImportanceTotalCover
		normType = "total_cover"
	default:
		return errUsage(fmt.Sprintf("未知 --importance-type %q（支持 gain|weight|cover|total_gain|total_cover）", impTypeStr))
	}

	fiPrimary := explain.ComputeImportance(ir.Forest, primaryKind, names)
	fiGain := explain.ComputeImportance(ir.Forest, explain.ImportanceGain, names)
	fiWeight := explain.ComputeImportance(ir.Forest, explain.ImportanceWeight, names)
	fiCover := explain.ComputeImportance(ir.Forest, explain.ImportanceCover, names)
	fiTotalGain := explain.ComputeImportance(ir.Forest, explain.ImportanceTotalGain, names)
	fiTotalCover := explain.ComputeImportance(ir.Forest, explain.ImportanceTotalCover, names)

	nFeat := len(fiPrimary.Scores)
	feats := make([]map[string]any, nFeat)
	ranked := make([]map[string]any, nFeat)
	var zeroGain []string
	for j := 0; j < nFeat; j++ {
		nm := fiPrimary.Names[j]
		if fiGain.Scores[j] == 0 {
			zeroGain = append(zeroGain, nm)
		}
		entry := map[string]any{
			"name":        nm,
			"gain":        fiGain.Scores[j],
			"weight":      fiWeight.Scores[j],
			"cover":       fiCover.Scores[j],
			"total_gain":  fiTotalGain.Scores[j],
			"total_cover": fiTotalCover.Scores[j],
			"score":       fiPrimary.Scores[j],
		}
		feats[j] = entry
		ranked[j] = entry
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		return ranked[i]["score"].(float64) > ranked[j]["score"].(float64)
	})
	return writeJSON(metricsPath, map[string]any{
		"schema_version":     metricsSchemaVersion,
		"type":               normType,
		"n_features":         nFeat,
		"features":           feats,
		"ranked_features":    ranked,
		"zero_gain_features": zeroGain,
	})
}

func explainSHAP(ir *model.ModelIR, dataPath, naPolicy, labelCol, dropCols string, autoEncode bool, maxRows int, summary bool, metricsPath string) error {
	if dataPath == "" {
		return errUsage("--type shap 需要 --data")
	}
	rows, cols, names, err := loadExplainRows(ir, dataPath, naPolicy, labelCol, dropCols, autoEncode, 500, maxRows)
	if err != nil {
		return wrapLoadError(err)
	}
	n := len(rows)

	exp := explain.NewTreeExplainer(ir.Forest)
	featureNameAt := func(j int) string {
		if j < len(names) && names[j] != "" {
			return names[j]
		}
		return fmt.Sprintf("f%d", j)
	}

	if ir.NOutputGroups > 1 {
		shapMulti, err := exp.ShapleyValuesMulticlass(rows)
		if err != nil {
			return fmt.Errorf("shap multiclass: %w", err)
		}
		bases := exp.ExpectedValues()
		if summary {
			g := ir.NOutputGroups
			meanAbsGlobal := make([]float64, cols)
			perClass := make([]map[string]any, g)
			for cIdx := 0; cIdx < g; cIdx++ {
				meanAbsC := make([]float64, cols)
				meanC := make([]float64, cols)
				for i := 0; i < n; i++ {
					for j := 0; j < cols; j++ {
						v := shapMulti[i][cIdx][j]
						meanAbsC[j] += math.Abs(v) / float64(n)
						meanC[j] += v / float64(n)
						meanAbsGlobal[j] += math.Abs(v) / float64(n*g)
					}
				}
				cFeats := make([]map[string]any, cols)
				for j := 0; j < cols; j++ {
					cFeats[j] = map[string]any{
						"name":          featureNameAt(j),
						"mean_abs_shap": meanAbsC[j],
						"mean_shap":     meanC[j],
					}
				}
				sort.SliceStable(cFeats, func(i, j int) bool {
					return cFeats[i]["mean_abs_shap"].(float64) > cFeats[j]["mean_abs_shap"].(float64)
				})
				bVal := 0.0
				if cIdx < len(bases) {
					bVal = bases[cIdx]
				}
				perClass[cIdx] = map[string]any{
					"class":    cIdx,
					"base":     bVal,
					"features": cFeats,
				}
			}
			globalFeats := make([]map[string]any, cols)
			var zeroShap []string
			for j := 0; j < cols; j++ {
				nm := featureNameAt(j)
				if meanAbsGlobal[j] <= 0 {
					zeroShap = append(zeroShap, nm)
				}
				globalFeats[j] = map[string]any{
					"name":          nm,
					"mean_abs_shap": meanAbsGlobal[j],
				}
			}
			sort.SliceStable(globalFeats, func(i, j int) bool {
				return globalFeats[i]["mean_abs_shap"].(float64) > globalFeats[j]["mean_abs_shap"].(float64)
			})
			return writeJSON(metricsPath, map[string]any{
				"schema_version":     metricsSchemaVersion,
				"type":               "shap_summary_multiclass",
				"n_rows":             n,
				"n_features":         cols,
				"n_classes":          g,
				"base_values":        bases,
				"features":           globalFeats,
				"per_class":          perClass,
				"zero_shap_features": zeroShap,
			})
		}

		out := make([]map[string]any, len(rows))
		for i := range rows {
			classes := make([]map[string]any, len(shapMulti[i]))
			for cIdx, classVals := range shapMulti[i] {
				bVal := 0.0
				if cIdx < len(bases) {
					bVal = bases[cIdx]
				}
				feats := make([]map[string]any, len(classVals))
				for j, v := range classVals {
					feats[j] = map[string]any{"name": featureNameAt(j), "value": v}
				}
				classes[cIdx] = map[string]any{
					"class":    cIdx,
					"base":     bVal,
					"features": feats,
				}
			}
			out[i] = map[string]any{
				"row":     i,
				"bases":   bases,
				"classes": classes,
			}
		}
		return writeJSON(metricsPath, out)
	}

	shapRows, err := exp.ShapleyValues(rows)
	if err != nil {
		return fmt.Errorf("shap: %w", err)
	}
	base := exp.ExpectedValue()

	if summary {
		meanAbs := make([]float64, cols)
		meanSigned := make([]float64, cols)
		for i := 0; i < n; i++ {
			for j := 0; j < cols; j++ {
				v := shapRows[i][j]
				meanAbs[j] += math.Abs(v) / float64(n)
				meanSigned[j] += v / float64(n)
			}
		}
		feats := make([]map[string]any, cols)
		var zeroShap []string
		for j := 0; j < cols; j++ {
			nm := featureNameAt(j)
			if meanAbs[j] <= 0 {
				zeroShap = append(zeroShap, nm)
			}
			feats[j] = map[string]any{
				"name":          nm,
				"mean_abs_shap": meanAbs[j],
				"mean_shap":     meanSigned[j],
			}
		}
		sort.SliceStable(feats, func(i, j int) bool {
			return feats[i]["mean_abs_shap"].(float64) > feats[j]["mean_abs_shap"].(float64)
		})
		return writeJSON(metricsPath, map[string]any{
			"schema_version":     metricsSchemaVersion,
			"type":               "shap_summary",
			"n_rows":             n,
			"n_features":         cols,
			"base_value":         base,
			"features":           feats,
			"zero_shap_features": zeroShap,
		})
	}

	out := make([]map[string]any, len(rows))
	for i := range rows {
		row := map[string]any{"row": i, "base": base}
		feats := []map[string]any{}
		for j := range shapRows[i] {
			feats = append(feats, map[string]any{"name": featureNameAt(j), "value": shapRows[i][j]})
		}
		row["features"] = feats
		out[i] = row
	}
	return writeJSON(metricsPath, out)
}

func explainInteraction(ir *model.ModelIR, dataPath, naPolicy, labelCol, dropCols string, autoEncode bool, maxRows int, metricsPath string) error {
	if dataPath == "" {
		return errUsage("--type interaction 需要 --data")
	}
	rows, cols, names, err := loadExplainRows(ir, dataPath, naPolicy, labelCol, dropCols, autoEncode, 200, maxRows)
	if err != nil {
		return err
	}
	n := len(rows)

	exp := explain.NewTreeExplainer(ir.Forest)
	featureNameAt := func(j int) string {
		if j < len(names) && names[j] != "" {
			return names[j]
		}
		return fmt.Sprintf("f%d", j)
	}

	meanAbsMat := make([][]float64, cols)
	for j := 0; j < cols; j++ {
		meanAbsMat[j] = make([]float64, cols)
	}

	if ir.NOutputGroups > 1 {
		interMulti, err := exp.InteractionValuesMulticlass(rows)
		if err != nil {
			return fmt.Errorf("interaction multiclass: %w", err)
		}
		g := ir.NOutputGroups
		denom := float64(n * g)
		for i := 0; i < n; i++ {
			for c := 0; c < g; c++ {
				for j := 0; j < cols; j++ {
					for k := 0; k < cols; k++ {
						meanAbsMat[j][k] += math.Abs(interMulti[i][c][j][k]) / denom
					}
				}
			}
		}
	} else {
		inter, err := exp.InteractionValues(rows)
		if err != nil {
			return fmt.Errorf("interaction: %w", err)
		}
		denom := float64(n)
		for i := 0; i < n; i++ {
			for j := 0; j < cols; j++ {
				for k := 0; k < cols; k++ {
					meanAbsMat[j][k] += math.Abs(inter[i][j][k]) / denom
				}
			}
		}
	}

	var pairs []map[string]any
	for j := 0; j < cols; j++ {
		for k := j + 1; k < cols; k++ {
			strength := meanAbsMat[j][k] + meanAbsMat[k][j]
			pairs = append(pairs, map[string]any{
				"feature_a":            featureNameAt(j),
				"feature_b":            featureNameAt(k),
				"mean_abs_interaction": strength,
			})
		}
	}
	sort.SliceStable(pairs, func(i, j int) bool {
		return pairs[i]["mean_abs_interaction"].(float64) > pairs[j]["mean_abs_interaction"].(float64)
	})
	if len(pairs) > 20 {
		pairs = pairs[:20]
	}

	featNamesOut := make([]string, cols)
	for j := 0; j < cols; j++ {
		featNamesOut[j] = featureNameAt(j)
	}

	return writeJSON(metricsPath, map[string]any{
		"schema_version":   metricsSchemaVersion,
		"type":             "interaction",
		"n_rows":           n,
		"n_features":       cols,
		"feature_names":    featNamesOut,
		"top_interactions": pairs,
		"mean_abs_matrix":  meanAbsMat,
	})
}

func explainDump(ir *model.ModelIR, dumpFormat, dataPath, naPolicy, labelCol, dropCols string, autoEncode bool, metricsPath string) error {
	names := resolveExplainFeatureNames(ir, dataPath, naPolicy, labelCol, dropCols, autoEncode)
	fmtMode := strings.ToLower(strings.TrimSpace(dumpFormat))
	switch fmtMode {
	case "", "json":
		b, err := explain.DumpJSON(ir.Forest, names)
		if err != nil {
			return err
		}
		var parsed any
		if err := json.Unmarshal(b, &parsed); err != nil {
			return err
		}
		return writeJSON(metricsPath, parsed)
	case "text", "txt":
		txt := explain.DumpText(ir.Forest, names)
		return writeRawTextOrStdout(metricsPath, txt)
	case "dot", "graphviz":
		dot := explain.DumpDOT(ir.Forest, names)
		return writeRawTextOrStdout(metricsPath, dot)
	default:
		return errUsage(fmt.Sprintf("未知 --dump-format %q（支持 json|text|dot）", dumpFormat))
	}
}
