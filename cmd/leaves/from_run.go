package main

import (
	"github.com/linkerlin/leaves/v2/internal/evolve"
)

func loadRunFromLedger(path, tag string) (*runRecord, string, error) {
	return evolve.LoadRunFromLedger(path, tag)
}

func applyParamsIfUnset(
	set map[string]bool,
	p *paramsRecord,
	objective *string,
	evalMetric *string,
	numClass, numTarget, rounds, depth, maxLeaves *int,
	lr, lambda, minChildWeight, gamma *float64,
	maxBin *int,
	subsample, colsample *float64,
	treeMethod *string,
	ndcgK *int,
	cv, earlyStop *int,
	seed *int64,
	runObjective string,
) {
	if p == nil {
		if !set["objective"] && runObjective != "" && *objective == "" {
			*objective = runObjective
		}
		return
	}
	if !set["objective"] && *objective == "" && runObjective != "" {
		*objective = runObjective
	}
	setInt := func(name string, dst *int, v int, skipZero bool) {
		if set[name] || (skipZero && v == 0) {
			return
		}
		*dst = v
	}
	setF64 := func(name string, dst *float64, v float64) {
		if !set[name] {
			*dst = v
		}
	}
	setStr := func(name string, dst *string, v string) {
		if !set[name] && v != "" {
			*dst = v
		}
	}
	setInt("rounds", rounds, p.Rounds, true)
	setInt("depth", depth, p.Depth, true)
	setInt("max-leaves", maxLeaves, p.MaxLeaves, false)
	setF64("lr", lr, p.LR)
	setF64("lambda", lambda, p.Lambda)
	setF64("min-child-weight", minChildWeight, p.MinChildWeight)
	setF64("gamma", gamma, p.Gamma)
	setInt("max-bin", maxBin, p.MaxBin, true)
	setF64("subsample", subsample, p.Subsample)
	setF64("colsample", colsample, p.Colsample)
	setStr("tree-method", treeMethod, p.TreeMethod)
	if !set["seed"] && p.Seed != 0 {
		*seed = p.Seed
	}
	setInt("num-class", numClass, p.NumClass, true)
	setInt("num-target", numTarget, p.NumTarget, true)
	setInt("ndcg-k", ndcgK, p.NDCGK, true)
	setInt("early-stop", earlyStop, p.EarlyStop, true)
	setInt("cv", cv, p.CVFolds, true)
	if !set["eval-metric"] && p.EvalMetric != "" {
		*evalMetric = p.EvalMetric
	}
}

func applyExtraParamsIfUnset(
	set map[string]bool,
	rec *runRecord,
	rounds *int,
	valPath *string,
	cv *int,
	labelCol, dropCols, boosterName *string,
	rateDrop, skipDrop *float64,
	monotone *string,
	lrDecay *float64,
	batchRows *int,
	naPolicy *string,
	autoEncode *bool,
) {
	if rec == nil {
		return
	}
	if p := rec.Params; p != nil {
		if !set["label-col"] && p.LabelCol != "" {
			*labelCol = p.LabelCol
		}
		if !set["drop-cols"] && p.DropCols != "" {
			*dropCols = p.DropCols
		}
		if !set["booster"] && p.Booster != "" {
			*boosterName = p.Booster
		}
		if !set["rate-drop"] && p.RateDrop > 0 {
			*rateDrop = p.RateDrop
		}
		if !set["skip-drop"] && p.SkipDrop > 0 {
			*skipDrop = p.SkipDrop
		}
		if !set["monotone"] && p.Monotone != "" {
			*monotone = p.Monotone
		}
		if !set["lr-decay"] && p.LRDecay > 0 {
			*lrDecay = p.LRDecay
		}
		if batchRows != nil && !set["batch-rows"] && p.BatchRows > 0 {
			*batchRows = p.BatchRows
		}
		if naPolicy != nil && !set["na-policy"] && p.NAPolicy != "" {
			*naPolicy = p.NAPolicy
		}
		if autoEncode != nil && !set["auto-encode"] && p.AutoEncode {
			*autoEncode = true
		}
	}
	if !set["rounds"] && *valPath == "" && *cv < 2 && rec.BestRound > 0 {
		*rounds = rec.BestRound
	}
}

func applyApexParamsIfUnset(
	set map[string]bool,
	rec *runRecord,
	weightCol *string,
	scalePosWeight, tweediePower *float64,
	multiOutputTree *bool,
	numParallelTree *int,
) {
	if rec == nil || rec.Params == nil {
		return
	}
	p := rec.Params
	if weightCol != nil && !set["weight-col"] && p.WeightCol != "" {
		*weightCol = p.WeightCol
	}
	if scalePosWeight != nil && !set["scale-pos-weight"] && p.ScalePosWeight > 0 {
		*scalePosWeight = p.ScalePosWeight
	}
	if tweediePower != nil && !set["tweedie-variance-power"] && p.TweedieVariancePower > 0 {
		*tweediePower = p.TweedieVariancePower
	}
	if multiOutputTree != nil && !set["multi-output-tree"] && p.MultiOutputTree {
		*multiOutputTree = true
	}
	if numParallelTree != nil && !set["num-parallel-tree"] && p.NumParallelTree > 0 {
		*numParallelTree = p.NumParallelTree
	}
}
