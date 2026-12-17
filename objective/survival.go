package objective

import (
	"fmt"
	"math"
	"sort"
)

// SurvivalFunc 生存分析目标：全批梯度（Cox 等）。
type SurvivalFunc interface {
	Func
	GradHessBatch(preds, labels, weights, grad, hess []float64) error
}

// Cox survival:cox。正值为事件时间，非正值（<=0）按右删失时间 |label| 处理。
// 梯度与 Hessian 是加权 Breslow 偏似然对 log 风险比的导数。
// 同一 |time| 的样本共用一个风险集分母，hazard 增量按时间桶一次计入，
// 因此结果不随桶内输入顺序变化。
// GradHessBatch 为保持训练循环稳定性对非有限预测值做零值保护并下限钳位 Hessian；
// PartialNLL 为评估契约对任何非有限预测值立即报错。
type Cox struct{}

func (Cox) Name() string { return "survival:cox" }

func (Cox) GradHess(pred, label, weight float64) (float64, float64) {
	_ = pred
	_ = label
	_ = weight
	return 0, 0
}

func (Cox) InitialPred(_ []float64, _ []float64) float64 { return 0 }

// GradHessBatch 计算加权 Breslow 偏似然对 log 风险比的一阶梯度与对角 Hessian。
// 每个风险集按局部最大值分段重标度，消除溢出、下溢及人为 -30 截断误差。
func (Cox) GradHessBatch(preds, labels, weights, grad, hess []float64) error {
	n := len(preds)
	if len(labels) != n || len(grad) != n || len(hess) != n {
		return fmt.Errorf("objective: cox length mismatch")
	}
	for i := range grad {
		grad[i] = 0
		hess[i] = 0
	}
	prep, err := prepareCox(preds, labels, weights, true)
	if err != nil || prep == nil || len(prep.order) == 0 {
		return err
	}

	// 正序遍历时间桶，维护以当前桶局部最大值 M_b 为基准的累计 hazard：
	// rTilde = exp(M_b) * Σ_{k<=b} W_k / risk_k
	// sTilde = exp(2*M_b) * Σ_{k<=b} W_k / risk_k^2
	// 因 M_b <= M_{b-1}，跨桶衰减因子 exp(M_b - M_{b-1}) <= 1 绝不上溢。
	var rTilde, sTilde, prevMax float64
	for bIdx, b := range prep.buckets {
		if bIdx > 0 {
			decay := math.Exp(b.maxPred - prevMax)
			rTilde *= decay
			sTilde *= decay * decay
		}
		prevMax = b.maxPred
		if b.scaledRisk > 0 && b.eventW > 0 {
			inc := b.eventW / b.scaledRisk
			if !math.IsNaN(inc) && !math.IsInf(inc, 0) {
				rTilde += inc
				sInc := inc / b.scaledRisk
				if !math.IsNaN(sInc) && !math.IsInf(sInc, 0) {
					sTilde += sInc
				}
			}
		}
		for j := b.start; j < b.end; j++ {
			idx := prep.order[j]
			wNorm := prep.w[idx]
			u := wNorm * math.Exp(prep.cleanP[idx]-b.maxPred)
			ev := 0.0
			if labels[idx] > 0 {
				ev = 1
			}
			g := (u*rTilde - wNorm*ev) * prep.maxW
			if math.IsNaN(g) || math.IsInf(g, 0) {
				g = 0
			}
			grad[idx] = g
			h := (u*rTilde - u*u*sTilde) * prep.maxW
			// 单事件行和全删失行的对角 Hessian 可以是精确 0。
			// 分裂增益用 hessian 做除数，0 会把该行变成不可用分裂。下限与 booster 的最小 hessian 一致。
			if math.IsNaN(h) || math.IsInf(h, 0) || h < 1e-16 {
				h = 1e-16
			}
			hess[idx] = h
		}
	}
	return nil
}

// PartialNLL 返回加权 Breslow 负偏对数似然的事件权重均值。
// preds 是 log 风险比（margin），不是 exp(margin)。没有事件时返回错误。
func (Cox) PartialNLL(preds, labels, weights []float64) (float64, error) {
	n := len(preds)
	if len(labels) != n {
		return 0, fmt.Errorf("objective: cox length mismatch")
	}
	if n == 0 {
		return 0, fmt.Errorf("objective: cox empty input")
	}
	prep, err := prepareCox(preds, labels, weights, false)
	if err != nil {
		return 0, err
	}
	if prep == nil || len(prep.order) == 0 {
		return 0, fmt.Errorf("objective: cox has no positive-weight rows")
	}
	var nll, eventW float64
	for _, b := range prep.buckets {
		if b.eventW == 0 {
			continue
		}
		if b.scaledRisk <= 0 || math.IsNaN(b.scaledRisk) || math.IsInf(b.scaledRisk, 0) {
			return 0, fmt.Errorf("objective: cox risk set is not finite at time %v", math.Abs(labels[prep.order[b.start]]))
		}
		logRisk := math.Log(b.scaledRisk) + b.maxPred
		if prep.maxW > 0 {
			logRisk += math.Log(prep.maxW)
		}
		for j := b.start; j < b.end; j++ {
			idx := prep.order[j]
			if labels[idx] <= 0 {
				continue
			}
			w := prep.w[idx]
			term := w * (prep.cleanP[idx] - logRisk)
			if math.IsNaN(term) || math.IsInf(term, 0) {
				return 0, fmt.Errorf("objective: cox partial likelihood is not finite at %d", idx)
			}
			nll -= term
			eventW += w
		}
	}
	if eventW == 0 || math.IsNaN(eventW) || math.IsInf(eventW, 0) {
		return 0, fmt.Errorf("objective: cox has no events")
	}
	return nll / eventW, nil
}

type coxBucket struct {
	start      int
	end        int
	maxPred    float64
	scaledRisk float64
	eventW     float64
}

type coxPrepared struct {
	order   []int
	buckets []coxBucket
	cleanP  []float64
	w       []float64
	maxW    float64
}

func prepareCox(preds, labels, weights []float64, coercePred bool) (*coxPrepared, error) {
	n := len(preds)
	if len(labels) != n {
		return nil, fmt.Errorf("objective: cox length mismatch")
	}
	// nil 表示等权。空切片不是等权：行数大于 0 时长度对不上，直接报错。
	if weights != nil && len(weights) != n {
		return nil, fmt.Errorf("objective: cox weights length %d != rows %d", len(weights), n)
	}

	cleanP := make([]float64, n)
	w := make([]float64, n)
	order := make([]int, 0, n)
	maxW := 0.0
	for i := 0; i < n; i++ {
		if math.IsNaN(labels[i]) || math.IsInf(labels[i], 0) {
			return nil, fmt.Errorf("objective: non-finite cox label at %d", i)
		}
		wi := 1.0
		if weights != nil {
			wi = weights[i]
			if math.IsNaN(wi) || math.IsInf(wi, 0) || wi < 0 {
				return nil, fmt.Errorf("objective: invalid cox weight at %d", i)
			}
		}
		p := preds[i]
		if math.IsNaN(p) || math.IsInf(p, 0) {
			if !coercePred {
				return nil, fmt.Errorf("objective: non-finite cox prediction at %d", i)
			}
			p = 0
		}
		if wi == 0 {
			continue
		}
		if wi > maxW {
			maxW = wi
		}
		w[i] = wi
		cleanP[i] = p
		order = append(order, i)
	}
	if len(order) == 0 {
		return &coxPrepared{cleanP: cleanP, w: w}, nil
	}
	// 按全局 maxW 归一化正权重：防 1e308 量级权重累加与比值上溢/下溢；
	// 梯度的线性部分按 maxW 同比例缩放，PartialNLL 对数风险项须加回 math.Log(maxW)。
	for _, idx := range order {
		w[idx] /= maxW
	}

	sort.Slice(order, func(i, j int) bool {
		ai := math.Abs(labels[order[i]])
		aj := math.Abs(labels[order[j]])
		if ai != aj {
			return ai < aj
		}
		return order[i] < order[j]
	})

	m := len(order)
	var buckets []coxBucket
	for pos := 0; pos < m; {
		end := pos + 1
		t := math.Abs(labels[order[pos]])
		for end < m && math.Abs(labels[order[end]]) == t {
			end++
		}
		bMax := math.Inf(-1)
		evW := 0.0
		for j := pos; j < end; j++ {
			idx := order[j]
			if cleanP[idx] > bMax {
				bMax = cleanP[idx]
			}
			if labels[idx] > 0 {
				evW += w[idx]
			}
		}
		buckets = append(buckets, coxBucket{
			start:   pos,
			end:     end,
			maxPred: bMax,
			eventW:  evW,
		})
		pos = end
	}

	// 逆序传播各风险集局部最大值并累计重标度风险集和：保证 M_b >= M_{b+1} 且无上溢/下溢截断。
	runningMax := math.Inf(-1)
	acc := 0.0
	for bIdx := len(buckets) - 1; bIdx >= 0; bIdx-- {
		b := &buckets[bIdx]
		prevMax := runningMax
		if b.maxPred > runningMax {
			runningMax = b.maxPred
		}
		b.maxPred = runningMax
		if bIdx < len(buckets)-1 {
			acc *= math.Exp(prevMax - runningMax)
		}
		for j := b.start; j < b.end; j++ {
			idx := order[j]
			acc += w[idx] * math.Exp(cleanP[idx]-runningMax)
		}
		b.scaledRisk = acc
	}

	return &coxPrepared{
		order:   order,
		buckets: buckets,
		cleanP:  cleanP,
		w:       w,
		maxW:    maxW,
	}, nil
}

// IsSurvival 判断是否为生存分析目标。
func IsSurvival(obj Func) (SurvivalFunc, bool) {
	sf, ok := obj.(SurvivalFunc)
	return sf, ok
}

// GradHessSurvival 计算生存目标全批梯度。
func GradHessSurvival(s SurvivalFunc, preds, labels, weights, grad, hess []float64) error {
	return s.GradHessBatch(preds, labels, weights, grad, hess)
}
