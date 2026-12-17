package main

import (
	"flag"
	"fmt"

	"github.com/linkerlin/leaves/v2/internal/artifact"
	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/tree"
)

type inspectFlags struct {
	modelPath   *string
	metricsPath *string
}

func newInspectFlags() (*flag.FlagSet, *inspectFlags) {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintln(fs.Output(), "用法: leaves inspect --model PATH [--metrics PATH]") }
	f := &inspectFlags{
		modelPath:   fs.String("model", "", "模型路径（必需）"),
		metricsPath: fs.String("metrics", "", "输出 JSON（空=stdout）"),
	}
	return fs, f
}

func cmdInspect(args []string) error {
	fs, f := newInspectFlags()
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *f.modelPath == "" {
		return errUsage("--model 必需")
	}

	lm, err := artifact.LoadModel(*f.modelPath, false)
	if err != nil {
		return fmt.Errorf("parse model: %w", err)
	}
	defer func() { _ = lm.Close() }()
	ir := lm.IR
	if ir == nil {
		return fmt.Errorf("parse model: model IR is nil")
	}

	kind := "unknown"
	switch ir.Kind {
	case model.KindGBTree:
		kind = "gbtree"
	case model.KindDART:
		kind = "dart"
	case model.KindGBLinear:
		kind = "gblinear"
	case model.KindSklearnGBDT:
		kind = "sklearn_gbdt"
	}
	nTrees := 0
	if ir.Forest != nil {
		nTrees = len(ir.Forest.Trees)
	}

	doc := map[string]any{
		"schema_version":      metricsSchemaVersion,
		"file":                *f.modelPath,
		"format":              lm.FormatName,
		"objective":           lm.Objective,
		"kind":                kind,
		"num_features":        ir.NumFeatures,
		"n_output_groups":     ir.NOutputGroups,
		"n_raw_output_groups": ir.NRawOutputGroups,
		"n_trees":             nTrees,
		"name":                ir.Name,
	}
	if lm.QuantOverlay != nil {
		doc["quantized"] = true
		doc["base_model"] = lm.QuantOverlay.Base
		doc["quant_levels"] = lm.QuantOverlay.Levels
	}
	if len(ir.FeatureNames) > 0 {
		doc["feature_names"] = ir.FeatureNames
	}
	if len(ir.CategoryMaps) > 0 {
		doc["category_maps"] = ir.CategoryMaps
	}

	if ir.Forest != nil {
		ft := ir.Forest
		doc["n_boost_rounds"] = ft.NEstimators()
		doc["base_score"] = ft.BaseScore
		if len(ft.BaseScores) > 0 {
			doc["base_scores"] = ft.BaseScores
		}
		if ft.NumParallelTree > 1 {
			doc["num_parallel_tree"] = ft.NumParallelTree
		}
		maxDepth, totalNodes, totalLeaves, minLeaves, maxLeaves := 0, 0, 0, 0, 0
		usedFeat := make(map[int]bool)

		for ti := range ft.Trees {
			tr := &ft.Trees[ti]
			d := tr.MaxDepth
			if d <= 0 && tr.NumNodes > 0 {
				d = computeTreeObservedDepth(tr)
			}
			if d > maxDepth {
				maxDepth = d
			}
			totalNodes += tr.NumNodes
			totalLeaves += tr.NumLeaves
			if ti == 0 || tr.NumLeaves < minLeaves {
				minLeaves = tr.NumLeaves
			}
			if tr.NumLeaves > maxLeaves {
				maxLeaves = tr.NumLeaves
			}
			for ni := 0; ni < tr.NumNodes && ni < len(tr.SplitFeature); ni++ {
				fi := int(tr.SplitFeature[ni])
				if fi >= 0 {
					usedFeat[fi] = true
				}
			}
		}

		meanLeaves := 0.0
		if nTrees > 0 {
			meanLeaves = round4(float64(totalLeaves) / float64(nTrees))
		}
		doc["max_depth_observed"] = maxDepth
		doc["total_nodes"] = totalNodes
		doc["total_leaves"] = totalLeaves
		doc["min_leaves"] = minLeaves
		doc["max_leaves"] = maxLeaves
		doc["mean_leaves_per_tree"] = meanLeaves

		if ir.NumFeatures > 0 {
			var unusedNames []string
			for fi := 0; fi < ir.NumFeatures; fi++ {
				if !usedFeat[fi] {
					name := fmt.Sprintf("f%d", fi)
					if fi < len(ir.FeatureNames) && ir.FeatureNames[fi] != "" {
						name = ir.FeatureNames[fi]
					}
					unusedNames = append(unusedNames, name)
				}
			}
			doc["used_features_count"] = len(usedFeat)
			doc["unused_features_count"] = len(unusedNames)
			if len(unusedNames) > 0 {
				doc["unused_features"] = unusedNames
			}
		}
	}

	if ir.Linear != nil {
		doc["base_score"] = ir.Linear.BaseScore
		doc["linear_weights"] = ir.Linear.Weights
	}
	return writeJSON(*f.metricsPath, doc)
}

func computeTreeObservedDepth(t *tree.TreeIR) int {
	if t == nil || t.NumNodes <= 0 {
		return 0
	}
	color := make([]uint8, t.NumNodes)
	memo := make([]int, t.NumNodes)
	var walk func(node int) int
	walk = func(node int) int {
		if node < 0 || node >= t.NumNodes {
			return 0
		}
		if color[node] == 2 {
			return memo[node]
		}
		if color[node] == 1 {
			return 0
		}
		color[node] = 1
		ld, rd := 0, 0
		if node < len(t.LeftChild) && t.LeftChild[node] >= 0 {
			ld = walk(int(t.LeftChild[node]))
		}
		if node < len(t.RightChild) && t.RightChild[node] >= 0 {
			rd = walk(int(t.RightChild[node]))
		}
		best := ld
		if rd > best {
			best = rd
		}
		memo[node] = best + 1
		color[node] = 2
		return memo[node]
	}
	return walk(0)
}
