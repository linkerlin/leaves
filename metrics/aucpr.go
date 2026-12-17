package metrics

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// AUCPR Precision-Recall 曲线下面积（Average Precision）。
// yTrue > 0.5 视为正类，支持无权与加权评估。
type AUCPR struct{}

func (AUCPR) Name() string         { return "aucpr" }
func (AUCPR) HigherIsBetter() bool { return true }

func (AUCPR) EvaluatePerGroup(yTrue, yPred []float64, groups []int) (float64, error) {
	return EvaluatePerGroupSplit(AUCPR{}, yTrue, yPred, groups)
}

func (AUCPR) Evaluate(yTrue, yPred []float64) (float64, error) {
	return evalWeightedAUCPR(yTrue, yPred, nil)
}

// EvaluateWeighted 计算带权 AUCPR。nil 权重表示等权；非 nil 时长度须与 yTrue 相同。
func (AUCPR) EvaluateWeighted(yTrue, yPred, weights []float64) (float64, error) {
	if weights == nil {
		return evalWeightedAUCPR(yTrue, yPred, nil)
	}
	if len(weights) != len(yTrue) {
		return 0, fmt.Errorf("aucpr: weight length %d != label length %d", len(weights), len(yTrue))
	}
	return evalWeightedAUCPR(yTrue, yPred, weights)
}

func evalWeightedAUCPR(yTrue, yPred, w []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("aucpr: length mismatch or empty")
	}
	type item struct {
		score  float64
		label  float64
		weight float64
	}
	items := make([]item, 0, len(yTrue))
	var maxW float64
	for i := range yTrue {
		if !isFiniteMetricVal(yPred[i]) || !isFiniteMetricVal(yTrue[i]) {
			return 0, fmt.Errorf("aucpr: non-finite input at %d", i)
		}
		wi := 1.0
		if w != nil {
			wi = w[i]
			if !isFiniteMetricVal(wi) || wi < 0 {
				return 0, fmt.Errorf("aucpr: invalid sample weight at %d: %v", i, wi)
			}
		}
		if wi == 0 {
			continue
		}
		if wi > maxW {
			maxW = wi
		}
		items = append(items, item{score: yPred[i], label: yTrue[i], weight: wi})
	}
	if maxW == 0 {
		return 0, fmt.Errorf("aucpr: total positive weight is zero")
	}

	var totalPosW float64
	for i := range items {
		items[i].weight /= maxW
		if items[i].label > 0.5 {
			totalPosW += items[i].weight
		}
	}
	if totalPosW == 0 || !isFiniteMetricVal(totalPosW) {
		return 0, fmt.Errorf("aucpr: no positive labels")
	}

	// 按预测分降序排序；相等分数合并为 tie 组。
	slices.SortFunc(items, func(a, b item) int {
		return cmp.Compare(b.score, a.score)
	})

	var aucpr, cumPosW, cumNegW float64
	for i := 0; i < len(items); {
		j := i + 1
		for j < len(items) && items[j].score == items[i].score {
			j++
		}
		var groupPosW, groupNegW float64
		for k := i; k < j; k++ {
			if items[k].label > 0.5 {
				groupPosW += items[k].weight
			} else {
				groupNegW += items[k].weight
			}
		}
		cumPosW += groupPosW
		cumNegW += groupNegW
		if groupPosW > 0 {
			denom := cumPosW + cumNegW
			if denom > 0 && !math.IsNaN(denom) {
				precision := cumPosW / denom
				aucpr += (groupPosW / totalPosW) * precision
			}
		}
		i = j
	}
	if aucpr > 1.0 {
		aucpr = 1.0
	}
	return aucpr, nil
}
