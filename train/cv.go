package train

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"

	"github.com/linkerlin/leaves/v2/data"
)

// CVResult 交叉验证结果。
type CVResult struct {
	FoldMetrics    []float64
	MeanMetric     float64
	StdMetric      float64
	FoldBestRounds []int
	MeanBestRound  float64
}

// CrossValidate K 折交叉验证（支持回归 KFold、分类 StratifiedKFold、排序 GroupKFold 及折内早停）。
func CrossValidate(cfg Config, dm data.Matrix, folds int) (*CVResult, error) {
	if dm == nil {
		return nil, fmt.Errorf("train: nil matrix")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if folds == 0 {
		folds = 5
	} else if folds < 2 {
		return nil, fmt.Errorf("train: folds must be >= 2 (got %d)", folds)
	}
	n := dm.NumRow()
	if n < folds {
		return nil, fmt.Errorf("train: not enough rows %d for %d folds", n, folds)
	}
	rng := rand.New(rand.NewSource(cfg.Seed))

	gm, isGrouped := dm.(data.GroupedMatrix)
	var foldTrainSets []data.Matrix
	var foldValSets []data.Matrix

	if isGrouped {
		groups := gm.Groups()
		ng := len(groups)
		if ng < folds {
			return nil, fmt.Errorf("train: not enough groups %d for %d folds", ng, folds)
		}
		gIdx := make([]int, ng)
		for i := range gIdx {
			gIdx[i] = i
		}
		rng.Shuffle(ng, func(i, j int) { gIdx[i], gIdx[j] = gIdx[j], gIdx[i] })
		foldStarts := balancedFoldOffsets(ng, folds)
		for f := 0; f < folds; f++ {
			start, end := foldStarts[f], foldStarts[f+1]
			valG := append([]int(nil), gIdx[start:end]...)
			trainG := append([]int(nil), gIdx[:start]...)
			trainG = append(trainG, gIdx[end:]...)
			sort.Ints(valG)
			sort.Ints(trainG)
			trDM, err := data.SliceMatrixGroups(gm, trainG)
			if err != nil {
				return nil, err
			}
			vaDM, err := data.SliceMatrixGroups(gm, valG)
			if err != nil {
				return nil, err
			}
			foldTrainSets = append(foldTrainSets, trDM)
			foldValSets = append(foldValSets, vaDM)
		}
	} else {
		var foldValIndices [][]int
		if isClassificationObjective(cfg.Objective) {
			foldValIndices = buildStratifiedFolds(dm.Labels(), folds, rng)
		} else {
			indices := make([]int, n)
			for i := range indices {
				indices[i] = i
			}
			rng.Shuffle(n, func(i, j int) { indices[i], indices[j] = indices[j], indices[i] })
			foldStarts := balancedFoldOffsets(n, folds)
			foldValIndices = make([][]int, folds)
			for f := 0; f < folds; f++ {
				foldValIndices[f] = indices[foldStarts[f]:foldStarts[f+1]]
			}
		}
		for f := 0; f < folds; f++ {
			valIdx := foldValIndices[f]
			valSet := make(map[int]bool, len(valIdx))
			for _, vi := range valIdx {
				valSet[vi] = true
			}
			trainIdx := make([]int, 0, n-len(valIdx))
			for f2 := 0; f2 < folds; f2++ {
				if f2 == f {
					continue
				}
				trainIdx = append(trainIdx, foldValIndices[f2]...)
			}
			if len(trainIdx) == 0 {
				for i := 0; i < n; i++ {
					if !valSet[i] {
						trainIdx = append(trainIdx, i)
					}
				}
			}
			trDM, err := data.SliceMatrix(dm, trainIdx)
			if err != nil {
				return nil, err
			}
			vaDM, err := data.SliceMatrix(dm, valIdx)
			if err != nil {
				return nil, err
			}
			foldTrainSets = append(foldTrainSets, trDM)
			foldValSets = append(foldValSets, vaDM)
		}
	}

	metrics := make([]float64, 0, folds)
	var foldBestRounds []int
	hasEarlyStop := cfg.EarlyStop != nil && cfg.EarlyStop.Rounds > 0

	for f := 0; f < folds; f++ {
		trainDM := foldTrainSets[f]
		valDM := foldValSets[f]

		learnerCfg := cfg
		learnerCfg.EvalSet = nil
		learnerCfg.EarlyStop = nil
		learnerCfg.CheckpointPath = ""
		learnerCfg.CheckpointEvery = 0
		var foldES *EarlyStopping
		if hasEarlyStop {
			foldES = NewEarlyStopping(cfg.EarlyStop.Rounds, cfg.EarlyStop.Maximize)
			learnerCfg.EvalSet = valDM
			learnerCfg.EarlyStop = foldES
		}

		learner, err := NewLearner(learnerCfg)
		if err != nil {
			return nil, err
		}
		fitErr := learner.Fit(trainDM)
		if fitErr != nil {
			_ = learner.Close()
			return nil, fitErr
		}
		if hasEarlyStop && learner.cfg.Booster != BoosterGBLinear {
			learner.ApplyBestRound()
			br := learner.BestRound()
			if br <= 0 {
				br = learner.BoostRounds()
			}
			foldBestRounds = append(foldBestRounds, br)
		}
		score, err := evalMetricOnSet(learner, valDM)
		_ = learner.Close()
		if err != nil {
			return nil, err
		}
		metrics = append(metrics, score)
	}

	// Welford 数值稳定单遍均值与总体标准差。
	var mean, m2 float64
	for i, x := range metrics {
		delta := x - mean
		mean += delta / float64(i+1)
		delta2 := x - mean
		m2 += delta * delta2
	}
	variance := m2 / float64(len(metrics))
	if variance < 0 {
		variance = 0
	}
	var meanBestRound float64
	if len(foldBestRounds) > 0 {
		var bsum int
		for _, b := range foldBestRounds {
			bsum += b
		}
		meanBestRound = float64(bsum) / float64(len(foldBestRounds))
	}
	return &CVResult{
		FoldMetrics:    metrics,
		MeanMetric:     mean,
		StdMetric:      math.Sqrt(variance),
		FoldBestRounds: foldBestRounds,
		MeanBestRound:  meanBestRound,
	}, nil
}

func balancedFoldOffsets(total, folds int) []int {
	offs := make([]int, folds+1)
	base := total / folds
	rem := total % folds
	cur := 0
	for f := 0; f < folds; f++ {
		offs[f] = cur
		cur += base
		if f < rem {
			cur++
		}
	}
	offs[folds] = total
	return offs
}

func isClassificationObjective(obj string) bool {
	s := strings.ToLower(strings.TrimSpace(obj))
	return strings.HasPrefix(s, "binary:") || strings.HasPrefix(s, "multi:")
}

func buildStratifiedFolds(labels []float64, folds int, rng *rand.Rand) [][]int {
	buckets := make(map[int][]int)
	var keys []int
	for i, y := range labels {
		k := int(y)
		if _, ok := buckets[k]; !ok {
			keys = append(keys, k)
		}
		buckets[k] = append(buckets[k], i)
	}
	sort.Ints(keys)
	out := make([][]int, folds)
	rr := 0
	for _, k := range keys {
		b := buckets[k]
		rng.Shuffle(len(b), func(i, j int) { b[i], b[j] = b[j], b[i] })
		for _, idx := range b {
			out[rr%folds] = append(out[rr%folds], idx)
			rr++
		}
	}
	return out
}
