package io

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/tree"
)

// ExportXGBoostJSON 将 ModelIR 导出为 XGBoost 3.x JSON 格式。
func ExportXGBoostJSON(w io.Writer, ir *model.ModelIR, objective string) error {
	if ir == nil || ir.Forest == nil {
		return fmt.Errorf("xgb export: nil forest")
	}
	doc, err := buildXGBExportDoc(ir, objective)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(doc)
}

// ExportXGBoostJSONFile 原子导出到文件。
func ExportXGBoostJSONFile(path string, ir *model.ModelIR, objective string) error {
	var buf bytes.Buffer
	if err := ExportXGBoostJSON(&buf, ir, objective); err != nil {
		return err
	}
	return fsatomic.WriteFileAtomic(path, buf.Bytes(), 0o644)
}

func buildXGBExportDoc(ir *model.ModelIR, objective string) (map[string]interface{}, error) {
	f := ir.Forest
	boosterName := "gbtree"
	if ir.Kind == model.KindDART || f.Name == "leaves.dart" || f.Name == "xgboost.dart" {
		boosterName = "dart"
	}
	numClass := ir.NRawOutputGroups
	if numClass <= 1 {
		numClass = 0
	}
	baseScoreStr := formatBaseScore(f, objective)
	trees := make([]map[string]interface{}, len(f.Trees))
	for i := range f.Trees {
		if f.Trees[i].OutputDim > 1 {
			return nil, fmt.Errorf("xgb export: tree %d vector leaves (OutputDim=%d) not supported in scalar flat export", i, f.Trees[i].OutputDim)
		}
		expTree, err := exportTreeJSON(&f.Trees[i], i)
		if err != nil {
			return nil, fmt.Errorf("xgb export tree %d: %w", i, err)
		}
		trees[i] = expTree
	}
	modelObj := map[string]interface{}{
		"gbtree_model_param": map[string]string{
			"num_trees":         strconv.Itoa(len(f.Trees)),
			"num_parallel_tree": strconv.Itoa(maxInt(1, f.NumParallelTree)),
		},
		"iteration_indptr": f.IterationIndptr,
		"tree_info":        f.TreeInfo,
		"trees":            trees,
	}
	if boosterName == "dart" && len(f.WeightDrop) > 0 {
		modelObj["weight_drop"] = f.WeightDrop
	}
	if len(f.XGBCatsRaw) > 0 {
		var cats interface{}
		if json.Unmarshal(f.XGBCatsRaw, &cats) == nil {
			modelObj["cats"] = cats
		}
	}
	names := ir.FeatureNames
	if names == nil {
		names = []string{}
	}
	types := ir.FeatureTypes
	if types == nil {
		types = make([]string, len(names))
		for i := range types {
			types[i] = "float"
		}
	}
	boostFromAvg := "0"
	if ir.XGBBoostFromAverage {
		boostFromAvg = "1"
	}
	version := []int{3, 2, 0}
	if len(ir.XGBVersion) > 0 {
		version = ir.XGBVersion
	}
	return map[string]interface{}{
		"version": version,
		"learner": map[string]interface{}{
			"attributes":    map[string]interface{}{},
			"feature_names": names,
			"feature_types": types,
			"gradient_booster": map[string]interface{}{
				"name":  boosterName,
				"model": modelObj,
			},
			"learner_model_param": map[string]string{
				"base_score":         baseScoreStr,
				"boost_from_average": boostFromAvg,
				"num_class":          strconv.Itoa(numClass),
				"num_feature":        strconv.Itoa(f.NumFeatures),
				"num_target":         strconv.Itoa(maxInt(1, ir.NRawOutputGroups)),
			},
			"objective": map[string]interface{}{
				"name": objective,
			},
		},
	}, nil
}

func formatBaseScore(f *tree.ForestIR, objective string) string {
	encodeScore := func(m float64) float64 {
		switch objective {
		case "binary:logistic", "reg:logistic":
			// Inverse of probabilityToLogit: margin -> probability in (0,1).
			if m >= 0 {
				return 1.0 / (1.0 + math.Exp(-m))
			}
			em := math.Exp(m)
			return em / (1.0 + em)
		case "reg:gamma", "count:poisson", "reg:tweedie":
			// Inverse of responseMeanToLogMargin: log(mean) -> mean.
			return math.Exp(m)
		default:
			return m
		}
	}
	if len(f.BaseScores) > 0 {
		parts := make([]string, len(f.BaseScores))
		for i, v := range f.BaseScores {
			parts[i] = formatSci(encodeScore(v))
		}
		s := "["
		for i, p := range parts {
			if i > 0 {
				s += ","
			}
			s += p
		}
		return s + "]"
	}
	return formatSci(encodeScore(f.BaseScore))
}

func formatSci(v float64) string {
	return strconv.FormatFloat(v, 'E', -1, 64)
}

func exportTreeJSON(t *tree.TreeIR, id int) (map[string]interface{}, error) {
	x, err := treeIRToXGBFlat(t)
	if err != nil {
		return nil, err
	}
	out := map[string]interface{}{
		"id": id,
		"tree_param": map[string]string{
			"num_nodes":        strconv.Itoa(x.numNodes),
			"num_feature":      strconv.Itoa(x.numFeature),
			"num_deleted":      "0",
			"size_leaf_vector": strconv.Itoa(maxInt(1, t.OutputDim)),
		},
		"left_children":    x.left,
		"right_children":   x.right,
		"split_indices":    x.splitIdx,
		"split_conditions": x.splitCond,
		"split_type":       x.splitType,
		"default_left":     x.defaultLeft,
		"base_weights":     x.baseWeights,
	}
	if len(x.lossChanges) > 0 {
		out["loss_changes"] = x.lossChanges
	}
	if len(x.sumHessian) > 0 {
		out["sum_hessian"] = x.sumHessian
	}
	if len(x.categories) > 0 {
		out["categories"] = x.categories
		out["categories_nodes"] = x.categoriesNodes
		out["categories_segments"] = x.categoriesSegments
		out["categories_sizes"] = x.categoriesSizes
	} else {
		out["categories"] = []int32{}
		out["categories_nodes"] = []int32{}
		out["categories_segments"] = []int64{}
		out["categories_sizes"] = []int64{}
	}
	return out, nil
}

type xgbFlatTree struct {
	numNodes           int
	numFeature         int
	left               []int32
	right              []int32
	splitIdx           []int32
	splitCond          []float64
	splitType          []int
	defaultLeft        []int
	baseWeights        []float64
	lossChanges        []float64
	sumHessian         []float64
	categories         []int32
	categoriesNodes    []int32
	categoriesSegments []int64
	categoriesSizes    []int64
}

func treeIRToXGBFlat(t *tree.TreeIR) (xgbFlatTree, error) {
	out := xgbFlatTree{}
	if t == nil {
		return out, nil
	}
	if t.NumNodes == 0 {
		lv := 0.0
		if len(t.LeafValue) > 0 {
			lv = t.LeafValue[0]
		}
		out.numNodes = 1
		out.left = []int32{-1}
		out.right = []int32{-1}
		out.splitIdx = []int32{0}
		out.splitCond = []float64{lv}
		out.splitType = []int{0}
		out.defaultLeft = []int{0}
		out.baseWeights = []float64{lv}
		return out, nil
	}
	if t.NumNodes < 0 ||
		len(t.SplitFeature) < t.NumNodes ||
		len(t.SplitThreshold) < t.NumNodes ||
		len(t.LeftChild) < t.NumNodes ||
		len(t.RightChild) < t.NumNodes {
		return out, fmt.Errorf("malformed tree IR arrays for NumNodes=%d", t.NumNodes)
	}

	var left, right []int32
	var splitIdx []int32
	var splitCond []float64
	var splitType []int
	var defaultLeft []int
	var baseWeights []float64
	var categories []int32
	var categoriesNodes []int32
	var categoriesSegments []int64
	var categoriesSizes []int64
	var lossChanges []float64
	var sumHessian []float64
	maxFeat := 0
	visited := make([]bool, t.NumNodes)

	statForNode := func(nodeIdx int) (float64, float64) {
		lc, sh := 0.0, 0.0
		if nodeIdx >= 0 && nodeIdx < len(t.SplitGain) {
			lc = t.SplitGain[nodeIdx]
		}
		if nodeIdx >= 0 && nodeIdx < len(t.SumHess) {
			sh = t.SumHess[nodeIdx]
		}
		return lc, sh
	}

	addLeaf := func(val float64) int32 {
		idx := int32(len(left))
		left = append(left, -1)
		right = append(right, -1)
		splitIdx = append(splitIdx, 0)
		splitCond = append(splitCond, val)
		splitType = append(splitType, 0)
		defaultLeft = append(defaultLeft, 0)
		baseWeights = append(baseWeights, val)
		lossChanges = append(lossChanges, 0)
		sumHessian = append(sumHessian, 0)
		return idx
	}

	var build func(nodeIdx int) (int32, error)
	build = func(nodeIdx int) (int32, error) {
		if nodeIdx < 0 || nodeIdx >= t.NumNodes {
			return 0, fmt.Errorf("tree node index %d out of range [0,%d)", nodeIdx, t.NumNodes)
		}
		if visited[nodeIdx] {
			return 0, fmt.Errorf("cycle detected at node %d", nodeIdx)
		}
		visited[nodeIdx] = true
		xgbIdx := int32(len(left))
		feat := int(t.SplitFeature[nodeIdx])
		if feat+1 > maxFeat {
			maxFeat = feat + 1
		}
		cond := t.SplitThreshold[nodeIdx]
		dfl := 0
		if nodeIdx < len(t.DefaultLeft) && t.DefaultLeft[nodeIdx] {
			dfl = 1
		}
		st := 0
		flipChildren := false
		if nodeIdx < len(t.IsCategorical) && t.IsCategorical[nodeIdx] {
			st = 1
			cond = 1e-45
			if err := appendXGBCatFromTreeIR(t, nodeIdx, xgbIdx, &categories, &categoriesNodes, &categoriesSegments, &categoriesSizes); err != nil {
				return 0, err
			}
			// XGBoost split_type=1 约定命中走右分支（XGBCatRight=true）；若源树为命中走左，则互换左右子节点并翻转默认方向。
			if !t.XGBCatRight {
				flipChildren = true
				dfl = 1 - dfl
			}
		} else if !t.SplitStrictLess && !math.IsNaN(cond) && !math.IsInf(cond, 0) {
			c32 := float32(cond)
			if !math.IsInf(float64(c32), 0) {
				if float64(c32) <= cond {
					c32 = math.Nextafter32(c32, float32(math.Inf(1)))
				}
				if !math.IsInf(float64(c32), 0) {
					cond = float64(c32)
				}
			}
		}
		left = append(left, 0)
		right = append(right, 0)
		splitIdx = append(splitIdx, int32(feat))
		splitCond = append(splitCond, cond)
		splitType = append(splitType, st)
		defaultLeft = append(defaultLeft, dfl)
		baseWeights = append(baseWeights, 0)
		lc, sh := statForNode(nodeIdx)
		lossChanges = append(lossChanges, lc)
		sumHessian = append(sumHessian, sh)

		lcChild := t.LeftChild[nodeIdx]
		rcChild := t.RightChild[nodeIdx]
		if flipChildren {
			lcChild, rcChild = rcChild, lcChild
		}
		if lcChild < 0 {
			left[xgbIdx] = addLeaf(leafScalar(t, lcChild))
		} else {
			childIdx, err := build(int(lcChild))
			if err != nil {
				return 0, err
			}
			left[xgbIdx] = childIdx
		}
		if rcChild < 0 {
			right[xgbIdx] = addLeaf(leafScalar(t, rcChild))
		} else {
			childIdx, err := build(int(rcChild))
			if err != nil {
				return 0, err
			}
			right[xgbIdx] = childIdx
		}
		return xgbIdx, nil
	}

	if _, err := build(0); err != nil {
		return out, err
	}
	out.numNodes = len(left)
	out.numFeature = maxFeat
	out.left = left
	out.right = right
	out.splitIdx = splitIdx
	out.splitCond = splitCond
	out.splitType = splitType
	out.defaultLeft = defaultLeft
	out.baseWeights = baseWeights
	out.lossChanges = lossChanges
	out.sumHessian = sumHessian
	out.categories = categories
	out.categoriesNodes = categoriesNodes
	out.categoriesSegments = categoriesSegments
	out.categoriesSizes = categoriesSizes
	return out, nil
}

func appendXGBCatFromTreeIR(
	t *tree.TreeIR,
	nodeIdx int,
	flatIdx int32,
	categories *[]int32,
	nodes *[]int32,
	segments *[]int64,
	sizes *[]int64,
) error {
	if nodeIdx < len(t.CatOneHot) && t.CatOneHot[nodeIdx] {
		v := t.SplitThreshold[nodeIdx]
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > float64(math.MaxInt32) {
			return fmt.Errorf("invalid one-hot categorical value %v at node %d", v, nodeIdx)
		}
		*segments = append(*segments, int64(len(*categories)))
		*categories = append(*categories, int32(v))
		*sizes = append(*sizes, 1)
		*nodes = append(*nodes, flatIdx)
		return nil
	}
	if nodeIdx < len(t.CatSmall) && t.CatSmall[nodeIdx] {
		v := t.SplitThreshold[nodeIdx]
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return fmt.Errorf("invalid cat-small bitset %v at node %d", v, nodeIdx)
		}
		word := uint32(v)
		*segments = append(*segments, int64(len(*categories)))
		var nCats int64
		for b := 0; b < 32; b++ {
			if (word>>uint(b))&1 != 0 {
				*categories = append(*categories, int32(b))
				nCats++
			}
		}
		*sizes = append(*sizes, nCats)
		*nodes = append(*nodes, flatIdx)
		return nil
	}
	thr := t.SplitThreshold[nodeIdx]
	if math.IsNaN(thr) || math.IsInf(thr, 0) || thr < 0 || thr > float64(len(t.CatBoundaries)) {
		return fmt.Errorf("invalid categorical boundary index %v at node %d", thr, nodeIdx)
	}
	catIdx := int(thr)
	if catIdx < 0 || catIdx+1 >= len(t.CatBoundaries) {
		return fmt.Errorf("categorical boundary %d out of range [0,%d)", catIdx, len(t.CatBoundaries)-1)
	}
	start := t.CatBoundaries[catIdx]
	end := t.CatBoundaries[catIdx+1]
	if end < start || int(end) > len(t.CatThresholds) {
		return fmt.Errorf("invalid categorical word span [%d,%d) for node %d", start, end, nodeIdx)
	}
	*segments = append(*segments, int64(len(*categories)))
	var nCats int64
	for wi := start; wi < end; wi++ {
		word := t.CatThresholds[wi]
		baseCat := int(wi-start) * 32
		for b := 0; b < 32; b++ {
			if (word>>uint(b))&1 != 0 {
				*categories = append(*categories, int32(baseCat+b))
				nCats++
			}
		}
	}
	*sizes = append(*sizes, nCats)
	*nodes = append(*nodes, flatIdx)
	return nil
}

func leafScalar(t *tree.TreeIR, leafRef int32) float64 {
	if leafRef >= 0 {
		return 0
	}
	idx := int(^leafRef)
	if idx < len(t.LeafValue) {
		return t.LeafValue[idx]
	}
	return 0
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
