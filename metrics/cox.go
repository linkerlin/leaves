package metrics

import (
	"fmt"

	"github.com/linkerlin/leaves/v2/objective"
)

// CoxNLogLik 是 survival:cox 的平均加权 Breslow 负偏对数似然。
// yPred 是 log 风险比（训练 margin），不是 hazard ratio。
type CoxNLogLik struct{}

func (CoxNLogLik) Name() string         { return "cox-nloglik" }
func (CoxNLogLik) HigherIsBetter() bool { return false }

func (CoxNLogLik) Evaluate(yTrue, yPred []float64) (float64, error) {
	return (CoxNLogLik{}).EvaluateWeighted(yTrue, yPred, nil)
}

func (CoxNLogLik) EvaluateWeighted(yTrue, yPred, weights []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("cox-nloglik: length mismatch or empty")
	}
	v, err := (objective.Cox{}).PartialNLL(yPred, yTrue, weights)
	if err != nil {
		return 0, fmt.Errorf("cox-nloglik: %w", err)
	}
	return v, nil
}

func (CoxNLogLik) EvaluatePerGroup(yTrue, yPred []float64, groups []int) (float64, error) {
	if len(groups) > 0 {
		return 0, fmt.Errorf("cox-nloglik: partial likelihood is defined on the whole risk set, not per group")
	}
	return (CoxNLogLik{}).Evaluate(yTrue, yPred)
}
