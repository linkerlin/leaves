package metrics

import (
	"fmt"
	"math"
	"sort"
)

// WeightedMetric 支持样本权重的评估指标扩展接口。
type WeightedMetric interface {
	EvaluateWeighted(yTrue, yPred, weights []float64) (float64, error)
}

func isFiniteMetricVal(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func sumWeightedGroupsSafe(groups []int) (int, error) {
	sum := 0
	for _, g := range groups {
		if g <= 0 {
			return 0, fmt.Errorf("invalid group size %d", g)
		}
		if sum > math.MaxInt-g {
			return 0, fmt.Errorf("group size sum overflow")
		}
		sum += g
	}
	return sum, nil
}

// EvaluateWeighted 使用样本权重评估指标；当 weights 为空时回退到无权 Evaluate。
func EvaluateWeighted(m Metric, yTrue, yPred, weights []float64, groups []int) (float64, error) {
	if len(weights) == 0 {
		return Evaluate(m, yTrue, yPred, groups)
	}
	if len(weights) != len(yTrue) {
		return 0, fmt.Errorf("%s: weight length %d != label length %d", m.Name(), len(weights), len(yTrue))
	}
	for i, w := range weights {
		if !isFiniteMetricVal(w) || w < 0 {
			return 0, fmt.Errorf("%s: invalid sample weight at %d: %v", m.Name(), i, w)
		}
	}

	if len(groups) > 0 {
		if _, isCox := m.(CoxNLogLik); isCox {
			return 0, fmt.Errorf("%s: partial likelihood is defined on the whole risk set, not per group", m.Name())
		}
		totalG, err := sumWeightedGroupsSafe(groups)
		if err != nil {
			return 0, fmt.Errorf("%s: %w", m.Name(), err)
		}
		if totalG != len(yTrue) {
			return 0, fmt.Errorf("%s: per-group length mismatch", m.Name())
		}
		if len(yPred) != len(yTrue) {
			return 0, fmt.Errorf("%s: per-group prediction length mismatch", m.Name())
		}
		var weightedSum, weightSum float64
		start := 0
		for _, g := range groups {
			if g <= 0 {
				return 0, fmt.Errorf("%s: invalid group size", m.Name())
			}
			end := start + g
			gw := meanWeight(weights[start:end])
			if gw == 0 {
				start = end
				continue
			}
			v, err := evalWeightedGroup(m, yTrue[start:end], yPred[start:end], weights[start:end], g)
			if err != nil {
				return 0, err
			}
			weightedSum += gw * v
			weightSum += gw
			start = end
		}
		if weightSum == 0 {
			return 0, fmt.Errorf("%s: total group weight is zero", m.Name())
		}
		return weightedSum / weightSum, nil
	}

	return evalWeightedGroup(m, yTrue, yPred, weights, 0)
}

func evalWeightedGroup(m Metric, yTrue, yPred, weights []float64, groupSize int) (float64, error) {
	if wm, ok := m.(WeightedMetric); ok {
		return wm.EvaluateWeighted(yTrue, yPred, weights)
	}

	switch t := m.(type) {
	case RMSE:
		return evalWeightedRMSE(yTrue, yPred, weights)
	case MAE:
		return evalWeightedMAE(yTrue, yPred, weights)
	case MAPE:
		return evalWeightedMAPE(yTrue, yPred, weights)
	case RMSLE:
		return evalWeightedRMSLE(yTrue, yPred, weights)
	case LogLoss:
		return evalWeightedLogLoss(yTrue, yPred, weights)
	case Error:
		return evalWeightedError(yTrue, yPred, weights)
	case AUC:
		return evalWeightedAUC(yTrue, yPred, weights)
	case AUCPR:
		return evalWeightedAUCPR(yTrue, yPred, weights)
	case MLogLoss:
		return evalWeightedMLogLoss(t.NumClass, yTrue, yPred, weights)
	case MError:
		return evalWeightedMError(t.NumClass, yTrue, yPred, weights)
	default:
		if groupSize > 0 {
			return m.EvaluatePerGroup(yTrue, yPred, []int{groupSize})
		}
		return m.Evaluate(yTrue, yPred)
	}
}

func meanWeight(ws []float64) float64 {
	if len(ws) == 0 {
		return 0
	}
	sum := 0.0
	for _, w := range ws {
		sum += w
	}
	return sum / float64(len(ws))
}

func evalWeightedRMSE(yTrue, yPred, w []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("rmse: length mismatch or empty")
	}
	var sumSq, sumW float64
	for i := range yTrue {
		if !isFiniteMetricVal(yTrue[i]) || !isFiniteMetricVal(yPred[i]) {
			return 0, fmt.Errorf("rmse: non-finite input at %d", i)
		}
		if w[i] == 0 {
			continue
		}
		d := yTrue[i] - yPred[i]
		sumSq += w[i] * d * d
		sumW += w[i]
	}
	if sumW == 0 {
		return 0, fmt.Errorf("rmse: total weight is zero")
	}
	return math.Sqrt(sumSq / sumW), nil
}

func evalWeightedMAE(yTrue, yPred, w []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("mae: length mismatch or empty")
	}
	var sumAbs, sumW float64
	for i := range yTrue {
		if !isFiniteMetricVal(yTrue[i]) || !isFiniteMetricVal(yPred[i]) {
			return 0, fmt.Errorf("mae: non-finite input at %d", i)
		}
		if w[i] == 0 {
			continue
		}
		sumAbs += w[i] * math.Abs(yTrue[i]-yPred[i])
		sumW += w[i]
	}
	if sumW == 0 {
		return 0, fmt.Errorf("mae: total weight is zero")
	}
	return sumAbs / sumW, nil
}

func evalWeightedMAPE(yTrue, yPred, w []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("mape: length mismatch or empty")
	}
	var sum, sumW float64
	for i := range yTrue {
		if !isFiniteMetricVal(yTrue[i]) || !isFiniteMetricVal(yPred[i]) {
			return 0, fmt.Errorf("mape: non-finite input at %d", i)
		}
		if w[i] == 0 || yTrue[i] == 0 {
			continue
		}
		sum += w[i] * math.Abs((yTrue[i]-yPred[i])/yTrue[i])
		sumW += w[i]
	}
	if sumW == 0 {
		return 0, fmt.Errorf("mape: total non-zero label weight is zero")
	}
	return sum / sumW, nil
}

func evalWeightedRMSLE(yTrue, yPred, w []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("rmsle: length mismatch or empty")
	}
	var sum, sumW float64
	for i := range yTrue {
		if !isFiniteMetricVal(yTrue[i]) || !isFiniteMetricVal(yPred[i]) {
			return 0, fmt.Errorf("rmsle: non-finite input at %d", i)
		}
		if yTrue[i] < 0 || yPred[i] < 0 {
			return 0, fmt.Errorf("rmsle: negative value at %d", i)
		}
		if w[i] == 0 {
			continue
		}
		d := math.Log1p(yTrue[i]) - math.Log1p(yPred[i])
		sum += w[i] * d * d
		sumW += w[i]
	}
	if sumW == 0 {
		return 0, fmt.Errorf("rmsle: total weight is zero")
	}
	return math.Sqrt(sum / sumW), nil
}

func evalWeightedLogLoss(yTrue, yPred, w []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("logloss: length mismatch or empty")
	}
	const eps = 1e-15
	var sum, sumW float64
	for i := range yTrue {
		if !isFiniteMetricVal(yTrue[i]) || !isFiniteMetricVal(yPred[i]) {
			return 0, fmt.Errorf("logloss: non-finite input at %d", i)
		}
		if w[i] == 0 {
			continue
		}
		p := clampProb(yPred[i], eps)
		y := yTrue[i]
		sum -= w[i] * (y*math.Log(p) + (1-y)*math.Log(1-p))
		sumW += w[i]
	}
	if sumW == 0 {
		return 0, fmt.Errorf("logloss: total weight is zero")
	}
	return sum / sumW, nil
}

func evalWeightedError(yTrue, yPred, w []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("error: length mismatch or empty")
	}
	var wrongW, sumW float64
	for i := range yTrue {
		if !isFiniteMetricVal(yTrue[i]) || !isFiniteMetricVal(yPred[i]) {
			return 0, fmt.Errorf("error: non-finite input at %d", i)
		}
		if w[i] == 0 {
			continue
		}
		pred := 0.0
		if yPred[i] > 0.5 {
			pred = 1.0
		}
		if pred != yTrue[i] {
			wrongW += w[i]
		}
		sumW += w[i]
	}
	if sumW == 0 {
		return 0, fmt.Errorf("error: total weight is zero")
	}
	return wrongW / sumW, nil
}

func evalWeightedAUC(yTrue, yPred, w []float64) (float64, error) {
	if len(yTrue) != len(yPred) || len(yTrue) == 0 {
		return 0, fmt.Errorf("auc: length mismatch or empty")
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
			return 0, fmt.Errorf("auc: non-finite input at %d", i)
		}
		if w[i] == 0 {
			continue
		}
		if w[i] > maxW {
			maxW = w[i]
		}
		items = append(items, item{score: yPred[i], label: yTrue[i], weight: w[i]})
	}
	if maxW == 0 {
		return 0, fmt.Errorf("auc: need both positive and negative weighted labels")
	}
	// Scale weights by maxW so sums remain strictly finite even near math.MaxFloat64.
	var totalPosW, totalNegW float64
	for i := range items {
		items[i].weight /= maxW
		if items[i].label > 0.5 {
			totalPosW += items[i].weight
		} else {
			totalNegW += items[i].weight
		}
	}
	if totalPosW == 0 || totalNegW == 0 || !isFiniteMetricVal(totalPosW) || !isFiniteMetricVal(totalNegW) {
		return 0, fmt.Errorf("auc: need both positive and negative weighted labels")
	}
	sort.SliceStable(items, func(i, j int) bool { return items[i].score < items[j].score })

	var auc, cumNegW float64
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
		// Normalize each term into [0, 1] before multiplying so extreme sample weights never overflow.
		auc += (groupPosW / totalPosW) * ((cumNegW + 0.5*groupNegW) / totalNegW)
		cumNegW += groupNegW
		i = j
	}
	return auc, nil
}

func evalWeightedMLogLoss(numClass int, yTrue, yPred, w []float64) (float64, error) {
	if numClass <= 0 {
		return 0, fmt.Errorf("mlogloss: invalid num class")
	}
	n := len(yTrue)
	if n == 0 || len(yPred) != n*numClass {
		return 0, fmt.Errorf("mlogloss: length mismatch")
	}
	const eps = 1e-15
	var sum, sumW float64
	for i := 0; i < n; i++ {
		if !isFiniteMetricVal(yTrue[i]) || math.Trunc(yTrue[i]) != yTrue[i] {
			return 0, fmt.Errorf("mlogloss: non-integer label at %d: %v", i, yTrue[i])
		}
		c := int(yTrue[i])
		if c < 0 || c >= numClass {
			return 0, fmt.Errorf("mlogloss: invalid label %d", c)
		}
		base := i * numClass
		for col := 0; col < numClass; col++ {
			if !isFiniteMetricVal(yPred[base+col]) {
				return 0, fmt.Errorf("mlogloss: non-finite prediction at %d", base+col)
			}
		}
		if w[i] == 0 {
			continue
		}
		p := clampProb(yPred[base+c], eps)
		sum -= w[i] * math.Log(p)
		sumW += w[i]
	}
	if sumW == 0 {
		return 0, fmt.Errorf("mlogloss: total weight is zero")
	}
	return sum / sumW, nil
}

func evalWeightedMError(numClass int, yTrue, yPred, w []float64) (float64, error) {
	if numClass <= 0 {
		return 0, fmt.Errorf("merror: invalid num class")
	}
	n := len(yTrue)
	if n == 0 || len(yPred) != n*numClass {
		return 0, fmt.Errorf("merror: length mismatch")
	}
	var wrongW, sumW float64
	for i := 0; i < n; i++ {
		if !isFiniteMetricVal(yTrue[i]) || math.Trunc(yTrue[i]) != yTrue[i] {
			return 0, fmt.Errorf("merror: non-integer label at %d: %v", i, yTrue[i])
		}
		trueClass := int(yTrue[i])
		if trueClass < 0 || trueClass >= numClass {
			return 0, fmt.Errorf("merror: invalid label %d", trueClass)
		}
		base := i * numClass
		if !isFiniteMetricVal(yPred[base]) {
			return 0, fmt.Errorf("merror: non-finite prediction at %d", base)
		}
		predClass := 0
		best := yPred[base]
		for c := 1; c < numClass; c++ {
			v := yPred[base+c]
			if !isFiniteMetricVal(v) {
				return 0, fmt.Errorf("merror: non-finite prediction at %d", base+c)
			}
			if v > best {
				best = v
				predClass = c
			}
		}
		if w[i] == 0 {
			continue
		}
		if predClass != trueClass {
			wrongW += w[i]
		}
		sumW += w[i]
	}
	if sumW == 0 {
		return 0, fmt.Errorf("merror: total weight is zero")
	}
	return wrongW / sumW, nil
}
