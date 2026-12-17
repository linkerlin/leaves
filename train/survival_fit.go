package train

import (
	"fmt"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/objective"
)

func (l *Learner) fitSurvival(dm data.Matrix, survObj objective.SurvivalFunc) error {
	labels := dm.Labels()
	n := dm.NumRow()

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

	for round := l.resumeFromRound; round < l.cfg.NumRound; round++ {
		l.onRoundStart(round)
		l.predictTrainRoundMargins(dm, preds)
		var err error
		if intervals, ok := data.AFTIntervalsOf(dm); ok {
			aft, isAFT := objective.IsAFT(l.obj)
			if !isAFT {
				return fmt.Errorf("train: interval censoring requires survival:aft")
			}
			err = aft.GradHessInterval(preds, dm.Weights(), intervals, grad, hess)
		} else {
			err = objective.GradHessSurvival(survObj, preds, labels, dm.Weights(), grad, hess)
		}
		if err != nil {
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

// FitSurvival 显式生存分析训练入口（支持 survival:cox 与 survival:aft）。
func FitSurvival(cfg Config, dm data.Matrix) (*Learner, error) {
	if cfg.Objective == "" {
		cfg.Objective = ObjectiveSurvivalCox
	} else if cfg.Objective != ObjectiveSurvivalCox && cfg.Objective != ObjectiveSurvivalAFT {
		return nil, fmt.Errorf("train: FitSurvival requires survival objective, got %q", cfg.Objective)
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

// ValidateSurvivalData 校验 Cox 标签（可含删失）。
func ValidateSurvivalData(dm data.Matrix) error {
	if dm == nil {
		return fmt.Errorf("train: nil survival matrix")
	}
	if dm.NumRow() == 0 {
		return fmt.Errorf("train: empty survival matrix")
	}
	return nil
}
