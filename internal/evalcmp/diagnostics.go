// Package evalcmp implements model evaluation, weighted metric calculation,
// extended diagnostics, and paired bootstrap model comparison.
package evalcmp

import (
	"math"
	"sort"

	"github.com/linkerlin/leaves/v2/internal/evolve"
	"github.com/linkerlin/leaves/v2/metrics"
	"github.com/linkerlin/leaves/v2/util"
)

// DefaultMetric returns the default evaluation metric for objective.
func DefaultMetric(objective string) string {
	switch objective {
	case "binary:logistic":
		return "logloss"
	case "multi:softmax", "multi:softprob":
		return "mlogloss"
	case "rank:ndcg", "rank:pairwise", "rank:listwise":
		return "ndcg@10"
	case "survival:cox":
		return "cox-nloglik"
	default:
		return "rmse"
	}
}

// IsMulticlassObjective reports whether objective produces class probabilities/scores.
func IsMulticlassObjective(obj string) bool {
	return obj == "multi:softmax" || obj == "multi:softprob"
}

// MetricMaximize resolves HigherIsBetter for metric name.
func MetricMaximize(name string, numClass int, groups []int) bool {
	m, err := metrics.Resolve(name, metrics.Options{NumClass: numClass, Groups: groups})
	if err != nil {
		return false
	}
	return m.HigherIsBetter()
}

// MetricInputs transforms raw margins into the domain expected by metric/objective.
func MetricInputs(metric, objective string, margins []float64, numClass int) []float64 {
	switch objective {
	case "binary:logistic":
		out := make([]float64, len(margins))
		for i, x := range margins {
			out[i] = Sigmoid(x)
		}
		return out
	case "multi:softmax", "multi:softprob":
		return SoftmaxRows(margins, numClass)
	case "count:poisson", "reg:gamma", "reg:tweedie":
		out := make([]float64, len(margins))
		for i, x := range margins {
			out[i] = math.Exp(x)
		}
		return out
	}
	switch metrics.NormalizeName(metric) {
	case "logloss", "auc", "error":
		out := make([]float64, len(margins))
		for i, x := range margins {
			out[i] = Sigmoid(x)
		}
		return out
	case "mlogloss", "merror":
		if numClass > 1 {
			return SoftmaxRows(margins, numClass)
		}
	}
	return margins
}

// Sigmoid returns numerically stable 1/(1+exp(-x)).
func Sigmoid(x float64) float64 {
	return util.Sigmoid(x)
}

// SoftmaxRows applies row-wise softmax across [n * numClass] flattened margins.
func SoftmaxRows(margins []float64, numClass int) []float64 {
	if numClass <= 1 || len(margins)%numClass != 0 {
		return margins
	}
	n := len(margins) / numClass
	out := make([]float64, len(margins))
	for i := 0; i < n; i++ {
		util.SoftmaxFloat64Slice(margins[i*numClass:(i+1)*numClass], out, i*numClass)
	}
	return out
}

// Argmax returns the index of the maximum element in row.
func Argmax(row []float64) int {
	best := 0
	for i := 1; i < len(row); i++ {
		if row[i] > row[best] {
			best = i
		}
	}
	return best
}

func allFinite(xs []float64) bool {
	for _, v := range xs {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

// ComputeBinaryDiagnostics computes thresholded classification stats and F1-optimal threshold.
func ComputeBinaryDiagnostics(labels, probs []float64) *evolve.BinaryDiagnostics {
	n := len(labels)
	if n == 0 || len(probs) != n || !allFinite(labels) || !allFinite(probs) {
		return nil
	}
	aucVal, err := (metrics.AUC{}).Evaluate(labels, probs)
	if err != nil || math.IsNaN(aucVal) || math.IsInf(aucVal, 0) {
		aucVal = 0.5
	}

	evalAt := func(th float64) (tp, fp, tn, fn int, prec, rec, f1, acc float64) {
		for i := 0; i < n; i++ {
			y := labels[i] >= 0.5
			p := probs[i] >= th
			switch {
			case y && p:
				tp++
			case !y && p:
				fp++
			case !y && !p:
				tn++
			case y && !p:
				fn++
			}
		}
		if tp+fp > 0 {
			prec = float64(tp) / float64(tp+fp)
		}
		if tp+fn > 0 {
			rec = float64(tp) / float64(tp+fn)
		}
		if prec+rec > 0 {
			f1 = 2 * prec * rec / (prec + rec)
		}
		acc = float64(tp+tn) / float64(n)
		return
	}

	_, _, _, _, _, _, f105, acc05 := evalAt(0.5)
	bestTh := 0.5
	bestTP, bestFP, bestTN, bestFN, bestPrec, bestRec, bestF1, bestAcc := evalAt(0.5)
	for step := 5; step <= 95; step++ {
		th := float64(step) / 100.0
		tp, fp, tn, fn, prec, rec, f1, acc := evalAt(th)
		if f1 > bestF1+1e-9 || (math.Abs(f1-bestF1) <= 1e-9 && acc > bestAcc+1e-9) {
			bestTh = th
			bestTP, bestFP, bestTN, bestFN = tp, fp, tn, fn
			bestPrec, bestRec, bestF1, bestAcc = prec, rec, f1, acc
		}
	}

	return &evolve.BinaryDiagnostics{
		AUC:           evolve.Round4(aucVal),
		AccuracyAt05:  evolve.Round4(acc05),
		F1At05:        evolve.Round4(f105),
		BestThreshold: evolve.Round4(bestTh),
		BestF1:        evolve.Round4(bestF1),
		BestPrecision: evolve.Round4(bestPrec),
		BestRecall:    evolve.Round4(bestRec),
		BestAccuracy:  evolve.Round4(bestAcc),
		ConfusionMatrix: map[string]int{
			"tp": bestTP, "fp": bestFP, "tn": bestTN, "fn": bestFN,
		},
	}
}

// ComputeRegressionDiagnostics computes R2, MAE, RMSE, MedAE, P90, MaxAE, and outlier ratio.
func ComputeRegressionDiagnostics(labels, preds []float64) *evolve.RegressionDiagnostics {
	n := len(labels)
	if n == 0 || len(preds) != n || !allFinite(labels) || !allFinite(preds) {
		return nil
	}
	meanY := 0.0
	for _, y := range labels {
		meanY += y
	}
	meanY /= float64(n)

	absErrs := make([]float64, n)
	var sumAbs, sumSq, ssTot, sumRes float64
	for i := 0; i < n; i++ {
		res := labels[i] - preds[i]
		ae := math.Abs(res)
		absErrs[i] = ae
		sumAbs += ae
		sumSq += res * res
		sumRes += res
		dy := labels[i] - meanY
		ssTot += dy * dy
	}
	mae := sumAbs / float64(n)
	rmse := math.Sqrt(sumSq / float64(n))
	meanRes := sumRes / float64(n)
	r2 := 0.0
	if ssTot > 1e-12 {
		r2 = 1.0 - (sumSq / ssTot)
	}

	sort.Float64s(absErrs)
	medAE := absErrs[n/2]
	if n%2 == 0 && n >= 2 {
		medAE = 0.5 * (absErrs[n/2-1] + absErrs[n/2])
	}
	p90Idx := int(math.Floor(0.90 * float64(n-1)))
	if p90Idx < 0 {
		p90Idx = 0
	}
	p90AE := absErrs[p90Idx]
	maxAE := absErrs[n-1]

	outliers := 0
	if rmse > 1e-12 {
		thresh := 3.0 * rmse
		for _, ae := range absErrs {
			if ae > thresh {
				outliers++
			}
		}
	}

	return &evolve.RegressionDiagnostics{
		R2:           evolve.Round4(r2),
		MAE:          evolve.Round4(mae),
		RMSE:         evolve.Round4(rmse),
		MedAE:        evolve.Round4(medAE),
		P90AbsError:  evolve.Round4(p90AE),
		MaxAbsError:  evolve.Round4(maxAE),
		MeanResidual: evolve.Round4(meanRes),
		OutlierRatio: evolve.Round4(float64(outliers) / float64(n)),
	}
}

// ComputeMulticlassDiagnostics computes accuracy, macro F1/precision/recall, and confusion matrix.
func ComputeMulticlassDiagnostics(labels, rawMargins []float64, numClass int) *evolve.MulticlassDiagnostics {
	n := len(labels)
	if n == 0 || numClass < 2 || len(rawMargins) < n*numClass || !allFinite(labels) || !allFinite(rawMargins[:n*numClass]) {
		return nil
	}
	cm := make([][]int, numClass)
	for c := 0; c < numClass; c++ {
		cm[c] = make([]int, numClass)
	}
	correct := 0
	for i := 0; i < n; i++ {
		trueC := int(math.Round(labels[i]))
		predC := Argmax(rawMargins[i*numClass : (i+1)*numClass])
		if trueC >= 0 && trueC < numClass && predC >= 0 && predC < numClass {
			cm[trueC][predC]++
		}
		if trueC == predC {
			correct++
		}
	}

	perClassF1 := make([]float64, numClass)
	var sumPrec, sumRec, sumF1 float64
	for c := 0; c < numClass; c++ {
		tp := cm[c][c]
		fp, fn := 0, 0
		for k := 0; k < numClass; k++ {
			if k != c {
				fp += cm[k][c]
				fn += cm[c][k]
			}
		}
		var prec, rec, f1 float64
		if tp+fp > 0 {
			prec = float64(tp) / float64(tp+fp)
		}
		if tp+fn > 0 {
			rec = float64(tp) / float64(tp+fn)
		}
		if prec+rec > 0 {
			f1 = 2 * prec * rec / (prec + rec)
		}
		perClassF1[c] = evolve.Round4(f1)
		sumPrec += prec
		sumRec += rec
		sumF1 += f1
	}

	kFloat := float64(numClass)
	return &evolve.MulticlassDiagnostics{
		Accuracy:        evolve.Round4(float64(correct) / float64(n)),
		MacroF1:         evolve.Round4(sumF1 / kFloat),
		MacroPrecision:  evolve.Round4(sumPrec / kFloat),
		MacroRecall:     evolve.Round4(sumRec / kFloat),
		PerClassF1:      perClassF1,
		ConfusionMatrix: cm,
	}
}

// ComputeRankingDiagnostics computes query-level NDCG@{1,3,5,10}, MAP, and MRR.
func ComputeRankingDiagnostics(labels, preds []float64, groups []int) *evolve.RankingDiagnostics {
	if len(groups) == 0 || len(labels) == 0 || len(labels) != len(preds) {
		return nil
	}
	var validGroups []int
	var minG, maxG, totalRows, zeroRel int
	var mrrSum float64
	offset := 0
	for _, gSize := range groups {
		if gSize <= 0 || offset+gSize > len(labels) {
			break
		}
		gLabels := labels[offset : offset+gSize]
		gPreds := preds[offset : offset+gSize]
		if !allFinite(gLabels) || !allFinite(gPreds) {
			return nil
		}
		if len(validGroups) == 0 {
			minG, maxG = gSize, gSize
		} else {
			if gSize < minG {
				minG = gSize
			}
			if gSize > maxG {
				maxG = gSize
			}
		}
		validGroups = append(validGroups, gSize)
		totalRows += gSize
		offset += gSize

		hasRel := false
		for _, y := range gLabels {
			if y > 0 {
				hasRel = true
				break
			}
		}
		if !hasRel {
			zeroRel++
			continue
		}
		order := make([]int, gSize)
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(i, j int) bool {
			ai, aj := gPreds[order[i]], gPreds[order[j]]
			na, nb := math.IsNaN(ai), math.IsNaN(aj)
			if na != nb {
				return !na
			}
			return ai > aj
		})
		for rankIdx, docIdx := range order {
			if gLabels[docIdx] > 0 {
				mrrSum += 1.0 / float64(rankIdx+1)
				break
			}
		}
	}
	processedQ := len(validGroups)
	if processedQ == 0 {
		return nil
	}
	validLabels := labels[:offset]
	validPreds := preds[:offset]

	evalNDCG := func(k int) float64 {
		m := metrics.NDCG{RankingMetric: metrics.RankingMetric{Groups: validGroups, K: k}}
		v, err := metrics.Evaluate(m, validLabels, validPreds, validGroups)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return 0
		}
		return evolve.Round4(v)
	}
	mapM := metrics.MAP{RankingMetric: metrics.RankingMetric{Groups: validGroups, K: 10}}
	mapVal, mapErr := metrics.Evaluate(mapM, validLabels, validPreds, validGroups)
	if mapErr != nil || math.IsNaN(mapVal) || math.IsInf(mapVal, 0) {
		mapVal = 0
	}
	mrr := 0.0
	if relQ := processedQ - zeroRel; relQ > 0 {
		mrr = mrrSum / float64(relQ)
	}

	return &evolve.RankingDiagnostics{
		NQueries:            processedQ,
		MeanGroupSize:       evolve.Round4(float64(totalRows) / float64(processedQ)),
		MinGroupSize:        minG,
		MaxGroupSize:        maxG,
		ZeroRelevantQueries: zeroRel,
		NDCGAt1:             evalNDCG(1),
		NDCGAt3:             evalNDCG(3),
		NDCGAt5:             evalNDCG(5),
		NDCGAt10:            evalNDCG(10),
		MAP:                 evolve.Round4(mapVal),
		MRR:                 evolve.Round4(mrr),
	}
}
