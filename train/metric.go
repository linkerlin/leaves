package train

import (
	"fmt"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/metrics"
)

func evalMetricFor(cfg Config, numGroups int) (metrics.Metric, error) {
	name := cfg.EvalMetric
	if name == "" {
		switch cfg.Objective {
		case ObjectiveBinaryLogistic:
			name = EvalAUC
		case ObjectiveMultiSoftmax, ObjectiveMultiSoftprob:
			name = EvalMLogLoss
		case ObjectiveRankPairwise, ObjectiveRankNDCG, ObjectiveRankListwise:
			if cfg.NDCGK > 0 {
				name = fmt.Sprintf("ndcg@%d", cfg.NDCGK)
			} else {
				name = EvalNDCG
			}
		case ObjectivePoisson, ObjectiveGamma:
			name = EvalRMSE
		case ObjectiveSurvivalCox:
			name = EvalCoxNLogLik
		default:
			name = EvalRMSE
		}
	}
	groups := metricGroups(cfg)
	opt := metrics.Options{NumClass: numGroups, Groups: groups, NDCGK: cfg.NDCGK}
	return metrics.Resolve(name, opt)
}

func metricGroups(cfg Config) []int {
	if cfg.EvalSet == nil {
		return nil
	}
	if gm, ok := cfg.EvalSet.(data.GroupedMatrix); ok {
		return gm.Groups()
	}
	return nil
}

func evaluateTrainMetric(l *Learner, labels, preds []float64, dm data.Matrix) (float64, error) {
	if l.metric == nil {
		return 0, nil
	}
	groups := groupsFromMatrix(dm)
	if _, isCox := l.metric.(metrics.CoxNLogLik); isCox && len(groups) > 0 {
		return 0, fmt.Errorf("train: cox-nloglik is defined on the whole risk set, not per group")
	}
	if dm != nil && len(dm.Weights()) > 0 {
		return metrics.EvaluateWeighted(l.metric, labels, preds, dm.Weights(), groups)
	}
	return metrics.Evaluate(l.metric, labels, preds, groups)
}

func groupsFromMatrix(dm data.Matrix) []int {
	if gm, ok := dm.(data.GroupedMatrix); ok {
		return gm.Groups()
	}
	return nil
}
