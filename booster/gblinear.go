package booster

import (
	"math"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/linear"
)

// GBLinearConfig 线性 booster 超参。
type GBLinearConfig struct {
	LearningRate float64
	Lambda       float64
}

// GBLinear 梯度提升线性模型。
type GBLinear struct {
	linear *linear.LinearIR
	cfg    GBLinearConfig
}

// NewGBLinear 创建空 gblinear booster。
func NewGBLinear(numFeatures, numOutputs int, baseScore float64, cfg GBLinearConfig) *GBLinear {
	if numOutputs <= 0 {
		numOutputs = 1
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 0.5
	}
	w := make([]float64, numFeatures*numOutputs+numOutputs)
	return &GBLinear{
		cfg: cfg,
		linear: &linear.LinearIR{
			NumFeatures:     numFeatures,
			NumOutputGroups: numOutputs,
			BaseScore:       baseScore,
			Weights:         w,
			Name:            "leaves.gblinear",
		},
	}
}

// NewGBLinearFromIR 从已有 LinearIR 恢复 booster（checkpoint 续训）。
func NewGBLinearFromIR(ir *linear.LinearIR, cfg GBLinearConfig) *GBLinear {
	if ir == nil {
		return NewGBLinear(0, 1, 0, cfg)
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 0.5
	}
	return &GBLinear{
		cfg:    cfg,
		linear: ir,
	}
}

func (b *GBLinear) Linear() *linear.LinearIR { return b.linear }

func (b *GBLinear) setLearningRate(lr float64) { b.cfg.LearningRate = lr }

func (b *GBLinear) NumOutputGroups() int { return b.linear.NumOutputGroups }

// Boost 一轮真逐坐标下降权重更新（含 L2 正则梯度项 + 增量残差更新）。
func (b *GBLinear) Boost(dm data.Matrix, grad, hess []float64) {
	lin := b.linear
	g := lin.NumOutputGroups
	nf := lin.NumFeatures
	n := dm.NumRow()
	if n <= 0 {
		return
	}
	lr := b.cfg.LearningRate
	lambda := b.cfg.Lambda

	// 单遍读取稠密工作视图，避免 O(N*F^2*G) 次 dm.Row 拷贝。
	feats := make([]float64, n*nf)
	row := make([]float64, nf)
	for i := 0; i < n; i++ {
		_ = dm.Row(i, row)
		copy(feats[i*nf:(i+1)*nf], row)
	}
	gWork := make([]float64, n*g)
	hWork := make([]float64, n*g)
	for i := 0; i < n; i++ {
		for k := 0; k < g; k++ {
			gi, hi := gradHessAt(grad, hess, i, k, g)
			gWork[i*g+k] = gi
			hWork[i*g+k] = hi
		}
	}

	for f := 0; f < nf; f++ {
		for k := 0; k < g; k++ {
			idx := g*f + k
			var sumG, sumH float64
			for i := 0; i < n; i++ {
				x := feats[i*nf+f]
				if math.IsNaN(x) || math.IsInf(x, 0) {
					continue
				}
				off := i*g + k
				sumG += gWork[off] * x
				sumH += hWork[off] * x * x
			}
			denom := sumH + lambda
			if denom <= 0 || math.IsNaN(denom) || math.IsInf(denom, 0) {
				continue
			}
			wCur := 0.0
			if idx < len(lin.Weights) {
				wCur = lin.Weights[idx]
			}
			delta := -(sumG + lambda*wCur) / denom * lr
			if math.IsNaN(delta) || math.IsInf(delta, 0) || delta == 0 {
				continue
			}
			if idx < len(lin.Weights) {
				lin.Weights[idx] += delta
			}
			// 立即更新局部一阶线性近似梯度，防止共线性特征步长放大发散。
			for i := 0; i < n; i++ {
				x := feats[i*nf+f]
				if math.IsNaN(x) || math.IsInf(x, 0) {
					continue
				}
				off := i*g + k
				gWork[off] += hWork[off] * delta * x
			}
		}
	}
	// 截距偏置更新（不加 L2 惩罚）。
	for k := 0; k < g; k++ {
		var sumG, sumH float64
		for i := 0; i < n; i++ {
			off := i*g + k
			sumG += gWork[off]
			sumH += hWork[off]
		}
		if sumH <= 0 || math.IsNaN(sumH) || math.IsInf(sumH, 0) {
			continue
		}
		idx := nf*g + k
		delta := -sumG / sumH * lr
		if !math.IsNaN(delta) && !math.IsInf(delta, 0) && idx < len(lin.Weights) {
			lin.Weights[idx] += delta
		}
	}
}

// PredictMargins 批量 raw margin；多输出时 out 为 [n*groups] 行优先，跳过非有限特征值。
func (b *GBLinear) PredictMargins(dm data.Matrix, out []float64) {
	lin := b.linear
	g := lin.NumOutputGroups
	nf := lin.NumFeatures
	n := dm.NumRow()
	row := make([]float64, nf)
	biasOff := nf * g

	for i := 0; i < n; i++ {
		_ = dm.Row(i, row)
		base := i * g
		for k := 0; k < g; k++ {
			sum := lin.BaseScore
			if biasOff+k < len(lin.Weights) {
				sum += lin.Weights[biasOff+k]
			}
			for f := 0; f < nf && f < len(row); f++ {
				x := row[f]
				if math.IsNaN(x) || math.IsInf(x, 0) {
					continue
				}
				idx := g*f + k
				if idx < len(lin.Weights) {
					sum += x * lin.Weights[idx]
				}
			}
			if base+k < len(out) {
				out[base+k] = sum
			}
		}
	}
}
