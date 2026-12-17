// Package dataset provides unified tabular/ranking/libsvm loading, schema
// alignment, label gating, and lightweight data quality profiling.
package dataset

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/internal/evolve"
	"github.com/linkerlin/leaves/v2/internal/safemath"
)

const sniffMaxScan = 5000

// LoadError classifies data loading failures with actionable error codes.
type LoadError struct {
	Code    string
	Message string
	Hint    string
	Cause   error
}

func (e *LoadError) Error() string { return e.Message }
func (e *LoadError) Unwrap() error { return e.Cause }

// LoadOptions configures matrix loading across train/eval/predict/explain/sniff.
type LoadOptions struct {
	Path             string
	NAPolicy         string
	NumTarget        int
	LabelCol         string
	DropCols         string
	IDCol            string
	WeightCol        string
	AutoEncode       bool
	CategoryMaps     map[string]map[string]float64
	ExpectedFeatures []string
}

// LoadResult bundles the loaded Matrix and non-fatal notices (e.g. skipped rows or schema projection).
type LoadResult struct {
	Matrix      data.Matrix
	SkippedRows int
	Reordered   bool
}

// LoadMatrix loads a dataset matrix and applies feature schema projection when expected features are provided.
func LoadMatrix(opts LoadOptions) (*LoadResult, error) {
	p, err := data.NormalizeNAPolicy(opts.NAPolicy)
	if err != nil {
		return nil, &LoadError{Code: "usage", Message: fmt.Sprintf("--na-policy: %v", err), Cause: err}
	}
	var dropList []string
	for _, part := range strings.Split(opts.DropCols, ",") {
		part = strings.TrimSpace(part)
		if part != "" {
			dropList = append(dropList, part)
		}
	}

	if opts.NumTarget >= 2 {
		fopts := data.DefaultFileLoadOptions()
		fopts.Format = data.FormatCSV
		fopts.CSV.NAPolicy = p
		fopts.CSV.NumTrailingTargets = opts.NumTarget
		fopts.CSV.HasHeader = true
		if sniff, serr := data.SniffFileFormat(opts.Path); serr == nil {
			if sniff.Format == data.FormatLIBSVM || sniff.Format == data.FormatRanking {
				return nil, &LoadError{
					Code:    "data_load",
					Message: "multi-target 仅支持数值 CSV/TSV（末 N 列标签）",
					Hint:    "用 CSV：f0,f1,...,y0,y1 并设 --num-target N",
				}
			}
			fopts.CSV.HasHeader = sniff.CSV.HasHeader
			if sniff.CSV.Delim != 0 {
				fopts.CSV.Delim = sniff.CSV.Delim
			}
		}
		fopts.CSV.NumTrailingTargets = opts.NumTarget
		fopts.CSV.HasLabelColumn = false
		dm, err := data.FromFile(opts.Path, fopts)
		if err != nil {
			return nil, &LoadError{
				Code:    "data_load",
				Message: fmt.Sprintf("load multi-target %s: %v", opts.Path, err),
				Hint:    "CSV 末 --num-target 列为标签，其余为特征；须全数值",
				Cause:   err,
			}
		}
		res := &LoadResult{Matrix: dm}
		if d, ok := dm.(*data.Dense); ok {
			res.SkippedRows = d.SkippedRows
		}
		return res, nil
	}

	fopts := data.DefaultFileLoadOptions()
	fopts.CSV.NAPolicy = p
	fopts.CSV.LabelColName = strings.TrimSpace(opts.LabelCol)
	fopts.CSV.DropColNames = dropList
	fopts.CSV.IDColName = strings.TrimSpace(opts.IDCol)
	fopts.CSV.WeightColName = strings.TrimSpace(opts.WeightCol)
	fopts.CSV.AutoEncodeCats = opts.AutoEncode
	fopts.CSV.CategoryMaps = opts.CategoryMaps
	fopts.CSV.ExpectedFeatures = opts.ExpectedFeatures

	dm, err := data.FromFile(opts.Path, fopts)
	if err != nil {
		var fmErr *data.FeatureMismatchError
		if errors.As(err, &fmErr) {
			return nil, &LoadError{
				Code:    "feature_mismatch",
				Message: fmt.Sprintf("load %s: %v", opts.Path, fmErr),
				Hint:    "检查数据表头是否包含模型期望的全部特征列，或核对 --label-col / --drop-cols",
				Cause:   err,
			}
		}
		return nil, &LoadError{
			Code:    "data_load",
			Message: fmt.Sprintf("load %s: %v", opts.Path, err),
			Hint:    "数值 CSV/LIBSVM/ranking TSV；缺失用 --na-policy skip-row|nan；非数值类别列用 --auto-encode 或 --drop-cols",
			Cause:   err,
		}
	}

	reordered := false
	if len(opts.ExpectedFeatures) > 0 {
		aligned, r, aerr := data.AlignMatrixToFeatures(dm, opts.ExpectedFeatures)
		if aerr != nil {
			return nil, &LoadError{
				Code:    "feature_mismatch",
				Message: fmt.Sprintf("align %s: %v", opts.Path, aerr),
				Hint:    "检查数据特征列与模型特征 Schema 是否一致",
				Cause:   aerr,
			}
		}
		dm = aligned
		reordered = r
	}
	res := &LoadResult{Matrix: dm, Reordered: reordered}
	if d, ok := dm.(*data.Dense); ok {
		res.SkippedRows = d.SkippedRows
	}
	return res, nil
}

// RequireLabelColumn verifies that single-target supervised inputs carry an explicit or detected label column.
func RequireLabelColumn(dm data.Matrix, path string, numTarget int) error {
	if numTarget >= 2 {
		return nil
	}
	if d, ok := dm.(*data.Dense); ok && d.MissingLabel {
		colsHint := ""
		if len(d.HeaderCols) > 0 {
			colsHint = fmt.Sprintf("（当前表头列：%s）", strings.Join(d.HeaderCols, ", "))
		}
		return &LoadError{
			Code:    "missing_label",
			Message: fmt.Sprintf("%s 未检测到标签列%s，禁止在全零伪标签上静默训练或评估", path, colsHint),
			Hint:    fmt.Sprintf("请使用 --label-col <列名或0-based索引> 显式指定标签列%s", colsHint),
		}
	}
	return nil
}

// GroupsOf returns ranking query group sizes if present.
func GroupsOf(dm data.Matrix) []int {
	g, err := data.GroupsFromRanking(dm)
	if err != nil || len(g) == 0 {
		return nil
	}
	return g
}

// DenseVals flattens any Dense/CSR Matrix to row-major float64 slice.
func DenseVals(dm data.Matrix) ([]float64, error) {
	n, c := dm.NumRow(), dm.NumCol()
	total, ok := safemath.CheckedMulInt(n, c)
	if !ok {
		return nil, fmt.Errorf("dataset: matrix dimensions %dx%d overflow allocation size", n, c)
	}
	vals := make([]float64, total)
	buf := make([]float64, c)
	for i := 0; i < n; i++ {
		if err := dm.Row(i, buf); err != nil {
			return nil, fmt.Errorf("row %d: %w", i, err)
		}
		copy(vals[i*c:(i+1)*c], buf)
	}
	return vals, nil
}

// FeatureNamesOf extracts feature column names from Dense or DenseWithGroups.
func FeatureNamesOf(dm data.Matrix) []string {
	switch m := dm.(type) {
	case *data.Dense:
		return m.FNames
	case *data.DenseWithGroups:
		return m.FNames
	default:
		return nil
	}
}

// BuildSniffReport scans a dataset file for schema, suggested objective/metric, and data quality flags.
func BuildSniffReport(dataPath, naPolicy, labelCol, dropCols string, autoEncode bool) (map[string]any, error) {
	sniff, err := data.SniffFileFormat(dataPath)
	if err != nil {
		return nil, &LoadError{
			Code:    "data_load",
			Message: fmt.Sprintf("sniff: %v", err),
			Hint:    "检查文件路径与可读性",
			Cause:   err,
		}
	}
	res, err := LoadMatrix(LoadOptions{
		Path:       dataPath,
		NAPolicy:   naPolicy,
		LabelCol:   labelCol,
		DropCols:   dropCols,
		AutoEncode: autoEncode,
	})
	autoFallbackNumeric := true
	if err != nil {
		res2, err2 := LoadMatrix(LoadOptions{
			Path:       dataPath,
			NAPolicy:   "nan",
			LabelCol:   labelCol,
			DropCols:   dropCols,
			AutoEncode: true,
		})
		if err2 != nil {
			return nil, err
		}
		res = res2
		autoFallbackNumeric = false
	}
	dm := res.Matrix

	nRows, nFeat := dm.NumRow(), dm.NumCol()
	isRank := sniff.Format == data.FormatRanking
	missingLabel := false
	if d, ok := dm.(*data.Dense); ok && d.MissingLabel && !isRank {
		missingLabel = true
	}
	hasLabel := (len(dm.Labels()) == nRows || isRank) && !missingLabel
	var ls map[string]any
	var suggObj, suggMetric string
	if missingLabel {
		ls = map[string]any{"detected": false}
	} else {
		ls = labelStats(dm.Labels())
		suggObj, suggMetric = suggestObjective(ls, sniff.Format)
	}
	featNames := FeatureNamesOf(dm)
	dq := scanDataQuality(dm, featNames)
	if !autoFallbackNumeric {
		dq["numeric"] = false
	}
	if missingLabel {
		if w, ok := dq["warnings"].([]string); ok {
			dq["warnings"] = append(w, "missing_label")
		}
	}

	var catCols, idLikeCols, suggestedDrops []string
	dropSeen := map[string]bool{}
	addSuggestedDrop := func(c string) {
		c = strings.TrimSpace(c)
		if c == "" || dropSeen[c] {
			return
		}
		dropSeen[c] = true
		suggestedDrops = append(suggestedDrops, c)
	}

	if d, ok := dm.(*data.Dense); ok {
		for colName := range d.CategoryMaps {
			catCols = append(catCols, colName)
		}
		sort.Strings(catCols)
		for _, nm := range featNames {
			lower := strings.ToLower(strings.TrimSpace(nm))
			isIDName := lower == "id" || lower == "uuid" || lower == "guid" ||
				strings.HasSuffix(lower, "_id") ||
				(strings.HasSuffix(lower, "id") && (strings.HasPrefix(lower, "user") || strings.HasPrefix(lower, "item") || strings.HasPrefix(lower, "row") || strings.HasPrefix(lower, "sample")))
			if isIDName {
				idLikeCols = append(idLikeCols, nm)
				addSuggestedDrop(nm)
				continue
			}
			if m, isCat := d.CategoryMaps[nm]; isCat && nRows >= 10 && len(m) == nRows {
				idLikeCols = append(idLikeCols, nm)
				addSuggestedDrop(nm)
			}
		}
	}
	if cf, ok := dq["constant_features"].([]string); ok {
		for _, c := range cf {
			addSuggestedDrop(c)
		}
	}
	if len(catCols) > 0 {
		if w, ok := dq["warnings"].([]string); ok {
			dq["warnings"] = append(w, fmt.Sprintf("categorical_columns=%d (use --auto-encode)", len(catCols)))
		}
	}
	if len(idLikeCols) > 0 {
		if w, ok := dq["warnings"].([]string); ok {
			dq["warnings"] = append(w, fmt.Sprintf("id_like_columns=%d", len(idLikeCols)))
		}
	}

	doc := map[string]any{
		"schema_version":      evolve.MetricsSchemaVersion,
		"file":                dataPath,
		"format":              formatName(sniff.Format),
		"n_rows":              nRows,
		"n_cols":              nFeat,
		"n_features":          nFeat,
		"has_label":           hasLabel,
		"has_qid":             isRank,
		"label":               ls,
		"suggested_objective": suggObj,
		"suggested_metric":    suggMetric,
		"data_quality":        dq,
	}
	if len(catCols) > 0 {
		doc["categorical_columns"] = catCols
	}
	if len(idLikeCols) > 0 {
		doc["id_like_columns"] = idLikeCols
	}
	if len(suggestedDrops) > 0 {
		doc["suggested_drop_cols"] = suggestedDrops
	}
	if d, ok := dm.(*data.Dense); ok {
		if d.LabelName != "" {
			doc["label_col"] = d.LabelName
		}
		if len(d.DroppedCols) > 0 {
			doc["dropped_cols"] = d.DroppedCols
		}
		if len(d.CategoryMaps) > 0 && (autoEncode || !autoFallbackNumeric) {
			doc["category_maps"] = d.CategoryMaps
		}
		if d.SkippedRows > 0 {
			doc["skipped_rows"] = d.SkippedRows
			dq["skipped_rows"] = d.SkippedRows
			doc["data_quality"] = dq
		}
	}
	if len(featNames) > 0 {
		doc["feature_names"] = featNames
	}
	return doc, nil
}

func scanDataQuality(dm data.Matrix, featureNames []string) map[string]any {
	n, c := dm.NumRow(), dm.NumCol()
	scanN := n
	if scanN > sniffMaxScan {
		scanN = sniffMaxScan
	}
	nanCells, infCells := 0, 0
	minF := make([]float64, c)
	maxF := make([]float64, c)
	for j := 0; j < c; j++ {
		minF[j] = math.Inf(1)
		maxF[j] = math.Inf(-1)
	}
	buf := make([]float64, c)
	for i := 0; i < scanN; i++ {
		if err := dm.Row(i, buf); err != nil {
			continue
		}
		for j := 0; j < c; j++ {
			v := buf[j]
			if math.IsNaN(v) {
				nanCells++
				continue
			}
			if math.IsInf(v, 0) {
				infCells++
				continue
			}
			if v < minF[j] {
				minF[j] = v
			}
			if v > maxF[j] {
				maxF[j] = v
			}
		}
	}
	var constant []string
	for j := 0; j < c; j++ {
		if minF[j] == maxF[j] && !math.IsInf(minF[j], 0) {
			name := "f" + strconv.Itoa(j)
			if j < len(featureNames) && featureNames[j] != "" {
				name = featureNames[j]
			}
			constant = append(constant, name)
		}
	}
	warnings := []string{}
	if nanCells > 0 {
		warnings = append(warnings, "nan_cells="+strconv.Itoa(nanCells))
	}
	if infCells > 0 {
		warnings = append(warnings, "inf_cells="+strconv.Itoa(infCells))
	}
	if len(constant) > 0 {
		warnings = append(warnings, "constant_features="+strconv.Itoa(len(constant)))
	}
	labels := dm.Labels()
	var imbalance any
	if len(labels) > 0 {
		pos, neg := 0, 0
		for _, y := range labels {
			if y == 1 {
				pos++
			} else if y == 0 {
				neg++
			}
		}
		if pos+neg == len(labels) && pos > 0 && neg > 0 {
			ratio := float64(pos) / float64(pos+neg)
			imbalance = ratio
			if ratio < 0.05 || ratio > 0.95 {
				warnings = append(warnings, fmt.Sprintf("label_imbalance_ratio=%.4f", ratio))
			}
		}
	}
	if n < 50 {
		warnings = append(warnings, "small_n_rows")
	}
	return map[string]any{
		"numeric":           true,
		"scanned_rows":      scanN,
		"total_rows":        n,
		"nan_cells":         nanCells,
		"inf_cells":         infCells,
		"constant_features": constant,
		"label_pos_ratio":   imbalance,
		"warnings":          warnings,
	}
}

// ValidateLabelsForObjective enforces finite labels and multiclass integer class index bounds.
func ValidateLabelsForObjective(labels []float64, objective string, numClass int) error {
	isMulticlass := objective == "multi:softmax" || objective == "multi:softprob"
	for i, y := range labels {
		if math.IsNaN(y) || math.IsInf(y, 0) {
			return &LoadError{
				Code:    "invalid_label",
				Message: fmt.Sprintf("non-finite label at row %d: %v", i, y),
				Hint:    "清理或过滤 NaN/Inf 标签行后再训练/评估",
			}
		}
		if isMulticlass {
			if math.Trunc(y) != y || y < 0 || (numClass >= 2 && int(y) >= numClass) {
				return &LoadError{
					Code:    "invalid_label",
					Message: fmt.Sprintf("multiclass label at row %d out of [0, %d): %v", i, numClass, y),
					Hint:    "multi:* 要求标签为 0..num_class-1 整数",
				}
			}
		}
	}
	return nil
}

func labelStats(labels []float64) map[string]any {
	if len(labels) == 0 {
		return map[string]any{"detected": false}
	}
	var minV, maxV float64
	uniq := map[float64]struct{}{}
	allInt := true
	finiteCount := 0
	nonFinite := 0
	for _, y := range labels {
		if math.IsNaN(y) || math.IsInf(y, 0) {
			nonFinite++
			continue
		}
		if finiteCount == 0 {
			minV, maxV = y, y
		} else {
			if y < minV {
				minV = y
			}
			if y > maxV {
				maxV = y
			}
		}
		finiteCount++
		uniq[y] = struct{}{}
		if y != float64(int64(y)) {
			allInt = false
		}
	}
	if finiteCount == 0 {
		return map[string]any{
			"detected":         true,
			"non_finite_count": nonFinite,
			"n_unique":         0,
			"kind":             "invalid",
		}
	}
	kind := "regression"
	if nonFinite == 0 && allInt {
		switch {
		case len(uniq) == 2 && minV >= 0 && maxV <= 1:
			kind = "binary"
		case len(uniq) <= 20 && minV >= 0:
			kind = "classification"
		}
	}
	out := map[string]any{
		"detected": true, "min": minV, "max": maxV,
		"n_unique": len(uniq), "kind": kind,
	}
	if nonFinite > 0 {
		out["non_finite_count"] = nonFinite
	}
	return out
}

func suggestObjective(ls map[string]any, format data.FileFormat) (string, string) {
	if format == data.FormatRanking {
		return "rank:ndcg", "ndcg@10"
	}
	kind, _ := ls["kind"].(string)
	switch kind {
	case "binary":
		return "binary:logistic", "logloss"
	case "classification":
		return "multi:softmax", "mlogloss"
	default:
		return "reg:squarederror", "rmse"
	}
}

func formatName(f data.FileFormat) string {
	switch f {
	case data.FormatCSV:
		return "csv"
	case data.FormatLIBSVM:
		return "libsvm"
	case data.FormatRanking:
		return "ranking"
	case data.FormatTSVLabelLast:
		return "tsv_label_last"
	default:
		return "auto"
	}
}
