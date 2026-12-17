package train

import (
	"bytes"
	"fmt"

	"github.com/linkerlin/leaves/v2/booster"
	"github.com/linkerlin/leaves/v2/data"
	leavesio "github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/model"
)

// LoadCheckpoint 从 checkpoint JSON 恢复 Learner，完整还原配置、元信息与已完成轮次并从断点续训。
func LoadCheckpoint(path string, cfg Config) (*Learner, error) {
	ckpt, err := loadFullCheckpoint(path)
	if err != nil {
		return nil, err
	}
	if ckpt.Round < 0 {
		return nil, fmt.Errorf("train: invalid checkpoint round %d", ckpt.Round)
	}
	if cfg.Objective == "" && ckpt.Objective != "" {
		cfg.Objective = ckpt.Objective
	}
	if cfg.Booster == "" && ckpt.Booster != "" {
		cfg.Booster = ckpt.Booster
	}
	if cfg.NumClass == 0 && ckpt.NumClass > 0 {
		cfg.NumClass = ckpt.NumClass
	}
	if cfg.NumTarget == 0 && ckpt.NumTarget > 0 {
		cfg.NumTarget = ckpt.NumTarget
	}
	if !cfg.MultiOutputTree && ckpt.MultiOutputTree {
		cfg.MultiOutputTree = ckpt.MultiOutputTree
	}
	if cfg.TweedieVariancePower == 0 && ckpt.TweedieVariancePower > 0 {
		cfg.TweedieVariancePower = ckpt.TweedieVariancePower
	}
	if cfg.ScalePosWeight == 0 && ckpt.ScalePosWeight > 0 {
		cfg.ScalePosWeight = ckpt.ScalePosWeight
	}
	if len(cfg.MonotoneConstraints) == 0 && len(ckpt.MonotoneConstraints) > 0 {
		cfg.MonotoneConstraints = append([]int(nil), ckpt.MonotoneConstraints...)
	}
	if cfg.DART == nil && ckpt.DART != nil {
		cp := *ckpt.DART
		cfg.DART = &cp
	}
	if cfg.LearningRate == 0 && ckpt.BaseLearningRate > 0 {
		cfg.LearningRate = ckpt.BaseLearningRate
	}

	ir, _, err := leavesio.ParseLeavesJSON(bytes.NewReader(ckpt.Model))
	if err != nil {
		return nil, fmt.Errorf("train: checkpoint model: %w", err)
	}
	if ir.Kind == model.KindGBLinear && cfg.Booster == "" {
		cfg.Booster = BoosterGBLinear
	}

	if cfg.NumRound == 0 {
		return nil, fmt.Errorf("train: checkpoint at round %d requires positive target NumRound > %d", ckpt.Round, ckpt.Round)
	}
	if cfg.NumRound <= ckpt.Round {
		return nil, fmt.Errorf("train: checkpoint already at round %d >= target NumRound %d", ckpt.Round, cfg.NumRound)
	}

	learner, err := NewLearner(cfg)
	if err != nil {
		return nil, err
	}
	if ckpt.BaseLearningRate > 0 {
		learner.baseLearningRate = ckpt.BaseLearningRate
	}
	if learner.cfg.EarlyStop != nil && ckpt.EarlyBestRound > 0 && ckpt.EarlyBestScore != nil {
		learner.cfg.EarlyStop.bestRound = ckpt.EarlyBestRound
		learner.cfg.EarlyStop.BestScore = *ckpt.EarlyBestScore
		learner.cfg.EarlyStop.noImprove = ckpt.EarlyNoImprove
		learner.cfg.EarlyStop.initialized = true
	}

	switch {
	case ir.Kind == model.KindGBLinear || learner.cfg.Booster == BoosterGBLinear:
		if ir.Linear == nil {
			return nil, fmt.Errorf("train: checkpoint requires gblinear model")
		}
		learner.booster = booster.NewGBLinearFromIR(ir.Linear, booster.GBLinearConfig{
			LearningRate: learner.cfg.LearningRate,
			Lambda:       learner.cfg.Lambda,
		})
	default:
		if ir.Forest == nil {
			return nil, fmt.Errorf("train: checkpoint requires gbtree model")
		}
		tbCfg := learner.treebuilderCfg(nil)
		method := learner.resolvedTreeMethod
		if method == "" {
			method = learner.cfg.TreeMethod
		}
		// 推进 seed 避免续训重复第 0 轮抽样序列。
		resumeSeed := learner.cfg.Seed + int64(ckpt.Round)*1000003
		trainParams := booster.TrainParams{
			Subsample:       learner.cfg.Subsample,
			ColsampleByTree: learner.cfg.ColsampleByTree,
			Seed:            resumeSeed,
			NumParallelTree: learner.cfg.NumParallelTree,
			DART:            learner.cfg.DART,
			MultiOutputTree: learner.cfg.MultiOutputTree,
		}
		learner.booster = booster.NewGBTreeFromForest(ir.Forest, tbCfg, method, trainParams)
	}

	learner.resumeFromRound = ckpt.Round
	if len(ckpt.FeatureNames) > 0 {
		learner.featureNames = append([]string(nil), ckpt.FeatureNames...)
	} else if len(ir.FeatureNames) > 0 {
		learner.featureNames = append([]string(nil), ir.FeatureNames...)
	}
	if len(ckpt.CategoryMaps) > 0 {
		learner.categoryMaps = ckpt.CategoryMaps
	} else if len(ir.CategoryMaps) > 0 {
		learner.categoryMaps = ir.CategoryMaps
	}
	if len(ckpt.MetricHistory) > 0 {
		learner.metricHistory = append([]float64(nil), ckpt.MetricHistory...)
	}
	return learner, nil
}

// ResumeFit 加载 checkpoint 并继续训练。
func ResumeFit(path string, cfg Config, dm data.Matrix) (*Learner, error) {
	learner, err := LoadCheckpoint(path, cfg)
	if err != nil {
		return nil, err
	}
	if err := learner.Fit(dm); err != nil {
		return nil, err
	}
	return learner, nil
}
