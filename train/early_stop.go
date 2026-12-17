package train

import (
	"fmt"
	"math"

	"github.com/linkerlin/leaves/v2/booster"
	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/metrics"
)

// EarlyStopping 早停配置。
type EarlyStopping struct {
	Rounds      int
	Maximize    bool
	BestScore   float64
	bestRound   int
	noImprove   int
	initialized bool
}

// NewEarlyStopping 创建早停器。
func NewEarlyStopping(rounds int, maximize bool) *EarlyStopping {
	if rounds <= 0 {
		rounds = 10
	}
	es := &EarlyStopping{Rounds: rounds, Maximize: maximize}
	if maximize {
		es.BestScore = math.Inf(-1)
	} else {
		es.BestScore = math.Inf(1)
	}
	return es
}

func cloneEarlyStopping(src *EarlyStopping, maximize bool) *EarlyStopping {
	if src == nil {
		return nil
	}
	rounds := src.Rounds
	if rounds <= 0 {
		rounds = 10
	}
	cp := &EarlyStopping{
		Rounds:      rounds,
		Maximize:    maximize,
		BestScore:   src.BestScore,
		bestRound:   src.bestRound,
		noImprove:   src.noImprove,
		initialized: src.initialized,
	}
	if !cp.initialized && cp.bestRound == 0 {
		if maximize {
			cp.BestScore = math.Inf(-1)
		} else {
			cp.BestScore = math.Inf(1)
		}
	}
	return cp
}

func (es *EarlyStopping) update(score float64, round int) bool {
	if es == nil {
		return false
	}
	if math.IsNaN(score) || math.IsInf(score, 0) {
		es.noImprove++
		return es.noImprove >= es.Rounds
	}
	improved := false
	if !es.initialized && es.bestRound == 0 {
		es.BestScore = score
		es.bestRound = round
		es.noImprove = 0
		es.initialized = true
		return false
	}
	if es.Maximize {
		if score > es.BestScore {
			es.BestScore = score
			es.bestRound = round
			es.noImprove = 0
			improved = true
		}
	} else if score < es.BestScore {
		es.BestScore = score
		es.bestRound = round
		es.noImprove = 0
		improved = true
	}
	if !improved {
		es.noImprove++
	}
	return es.noImprove >= es.Rounds
}

// BestRound 返回最优轮次（1-based）。
func (es *EarlyStopping) BestRound() int { return es.bestRound }

// BestScore 返回早停期间记录的最优评估分；尚未记录时返回 (0, false)。
func (l *Learner) BestScore() (float64, bool) {
	if l == nil || l.cfg.EarlyStop == nil || l.cfg.EarlyStop.bestRound <= 0 {
		return 0, false
	}
	s := l.cfg.EarlyStop.BestScore
	if math.IsNaN(s) || math.IsInf(s, 0) {
		return 0, false
	}
	return s, true
}

// ApplyBestRound 将 GBTree 森林截断到早停 best_round（就地修改 booster 内 ForestIR）。
// 无早停、best_round<=0 或非树模型时为 no-op，返回实际保留的 boosting 轮数。
func (l *Learner) ApplyBestRound() int {
	br := l.BestRound()
	if br <= 0 || l.booster == nil {
		return 0
	}
	if b, ok := l.booster.(*booster.GBTree); ok {
		f := b.Forest()
		if f == nil {
			return 0
		}
		f.TruncateToNEstimators(br)
		return f.NEstimators()
	}
	return 0
}

// BoostRounds 返回当前模型 boosting 轮数（树模型）；线性模型返回 0。
func (l *Learner) BoostRounds() int {
	if l == nil || l.booster == nil {
		return 0
	}
	if b, ok := l.booster.(*booster.GBTree); ok {
		if f := b.Forest(); f != nil {
			return f.NEstimators()
		}
	}
	return 0
}

func evalMetricOnSet(l *Learner, dm data.Matrix) (float64, error) {
	if l.metric == nil || dm == nil {
		return 0, fmt.Errorf("no metric or eval set")
	}
	n := dm.NumRow()
	g := l.numGroups
	preds := make([]float64, n*g)
	if err := l.PredictMargins(dm, preds); err != nil {
		return 0, err
	}
	labels, metricPreds := metricInputs(l.cfg, labelsForMetric(l.cfg, dm), preds, g)
	return evaluateTrainMetric(l, labels, metricPreds, dm)
}

func metricMaximize(m metrics.Metric) bool {
	if m == nil {
		return false
	}
	return m.HigherIsBetter()
}
