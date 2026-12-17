package train

import (
	"fmt"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/objective"
)

func isRankObjective(name string) bool {
	switch name {
	case ObjectiveRankPairwise, ObjectiveRankNDCG, ObjectiveRankListwise:
		return true
	default:
		return false
	}
}

// lambdaRankNormDefault 对标 XGBoost：rank:ndcg 默认 lambdarank_norm=1，pairwise/listwise 不使用。
func lambdaRankNormDefault(cfg Config) bool {
	if cfg.LambdaRankNorm {
		return true
	}
	return cfg.Objective == ObjectiveRankNDCG
}

func (l *Learner) fitRanking(dm data.Matrix, rankObj objective.RankFunc) error {
	labels := dm.Labels()
	n := dm.NumRow()
	groups, err := data.GroupsFromRanking(dm)
	if err != nil {
		return err
	}

	if err := l.initBooster(dm, labels); err != nil {
		return err
	}
	if l.resumeFromRound == 0 {
		l.metricHistory = nil
	}

	preds := make([]float64, n)
	grad := make([]float64, n)
	hess := make([]float64, n)
	evalPreds := make([]float64, n)

	activeRank := rankObj
	for round := l.resumeFromRound; round < l.cfg.NumRound; round++ {
		l.onRoundStart(round)
		l.obj = objective.SetRankBoostRound(l.obj, round)
		if r2, ok := objective.IsRanking(l.obj); ok {
			activeRank = r2
		}
		l.predictTrainRoundMargins(dm, preds)
		if err := objective.GradHessRanking(activeRank, dm, groups, preds, grad, hess); err != nil {
			return err
		}
		l.booster.Boost(dm, grad, hess)
		stop, err := l.finishRound(dm, labels, round, evalPreds, 1)
		if err != nil {
			return err
		}
		if stop {
			break
		}
	}
	return nil
}

// FitRanking 显式排序训练入口（需 GroupedMatrix）。
func FitRanking(cfg Config, dm data.GroupedMatrix) (*Learner, error) {
	if cfg.Objective == "" {
		cfg.Objective = ObjectiveRankNDCG
	} else if !isRankObjective(cfg.Objective) {
		return nil, fmt.Errorf("train: FitRanking requires ranking objective, got %q", cfg.Objective)
	}
	learner, err := NewLearner(cfg)
	if err != nil {
		return nil, err
	}
	if err := learner.Fit(dm); err != nil {
		return nil, err
	}
	return learner, nil
}

// ValidateRankingData 校验 groups 与 qid 连续性语义。
func ValidateRankingData(dm data.GroupedMatrix) error {
	if dm == nil {
		return fmt.Errorf("train: nil ranking matrix")
	}
	_, err := data.GroupsFromRanking(dm)
	return err
}
