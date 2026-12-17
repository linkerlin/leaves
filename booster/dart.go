package booster

import (
	"math/rand"

	"github.com/linkerlin/leaves/v2/tree"
)

// DARTConfig DART 训练参数。
type DARTConfig struct {
	RateDrop      float64 // 丢弃已有树概率
	SkipDrop      int     // 前 N 棵树不参与丢弃
	SkipDropProb  float64 // 按轮跳过 dropout 的概率（[0,1]，对标 XGBoost skip_drop）
	NormalizeType string  // "tree" 或 "forest"
}

func ensureWeightDropInitialized(f *tree.ForestIR) {
	if f == nil {
		return
	}
	if len(f.WeightDrop) < len(f.Trees) {
		prev := len(f.WeightDrop)
		f.WeightDrop = append(f.WeightDrop, make([]float64, len(f.Trees)-prev)...)
		for i := prev; i < len(f.WeightDrop); i++ {
			f.WeightDrop[i] = 1.0
		}
	}
}

// SampleDARTDrops 按 RateDrop 从历史树中抽样本轮临时丢弃的树索引（不修改 WeightDrop）。
func SampleDARTDrops(f *tree.ForestIR, dart DARTConfig, end int, rng *rand.Rand) []int {
	if f == nil || dart.RateDrop <= 0 || end <= dart.SkipDrop || rng == nil {
		return nil
	}
	if dart.SkipDropProb > 0 && rng.Float64() < dart.SkipDropProb {
		return nil
	}
	start := dart.SkipDrop
	if start < 0 {
		start = 0
	}
	if end > len(f.Trees) {
		end = len(f.Trees)
	}
	var dropped []int
	for i := start; i < end; i++ {
		if rng.Float64() < dart.RateDrop {
			dropped = append(dropped, i)
		}
	}
	return dropped
}

// MaskDroppedTrees 临时将 dropped 索引的树权重置 0 以供 DART 残差预测，并返回原权重以便恢复。
func MaskDroppedTrees(f *tree.ForestIR, dropped []int) []float64 {
	if f == nil || len(dropped) == 0 {
		return nil
	}
	ensureWeightDropInitialized(f)
	saved := make([]float64, len(dropped))
	for j, idx := range dropped {
		if idx >= 0 && idx < len(f.WeightDrop) {
			saved[j] = f.WeightDrop[idx]
			f.WeightDrop[idx] = 0
		}
	}
	return saved
}

// RestoreDroppedTrees 恢复被 MaskDroppedTrees 临时屏蔽的树权重。
func RestoreDroppedTrees(f *tree.ForestIR, dropped []int, saved []float64) {
	if f == nil || len(dropped) == 0 || len(saved) != len(dropped) {
		return
	}
	for j, idx := range dropped {
		if idx >= 0 && idx < len(f.WeightDrop) {
			f.WeightDrop[idx] = saved[j]
		}
	}
}

func treeGroupOf(f *tree.ForestIR, treeIdx int) int {
	if f == nil || f.NumOutputGroups <= 1 {
		return 0
	}
	if treeIdx >= 0 && treeIdx < len(f.Trees) && f.Trees[treeIdx].OutputDim > 1 {
		return 0
	}
	if treeIdx >= 0 && treeIdx < len(f.TreeInfo) {
		return f.TreeInfo[treeIdx]
	}
	return treeIdx % f.NumOutputGroups
}

// ApplyDARTNormalization 在新增 numNewTrees 棵树后，按 tree/forest 模式对被临时丢弃的树及新树做权重归一化。
// 未被丢弃的历史树保持原权重不变；所有树权重均保持严格正值。
func ApplyDARTNormalization(f *tree.ForestIR, dart DARTConfig, dropped []int, numNewTrees int) {
	if f == nil || dart.RateDrop <= 0 || len(f.Trees) <= numNewTrees || numNewTrees <= 0 {
		return
	}
	ensureWeightDropInitialized(f)
	if len(dropped) == 0 {
		return
	}
	end := len(f.Trees) - numNewTrees
	if end <= 0 {
		return
	}

	// 按 output group 分别统计本组被丢弃树数，避免多分类按全局树数混缩。
	droppedByGroup := make(map[int][]int)
	for _, idx := range dropped {
		if idx >= 0 && idx < end {
			g := treeGroupOf(f, idx)
			droppedByGroup[g] = append(droppedByGroup[g], idx)
		}
	}
	if len(droppedByGroup) == 0 {
		return
	}

	isForest := dart.NormalizeType == "forest"
	denomOffset := 1.0
	if isForest && dart.RateDrop > 0 && dart.RateDrop <= 1.0 {
		denomOffset = dart.RateDrop
	}

	for g, idxs := range droppedByGroup {
		k := float64(len(idxs))
		sc := 1.0 / (k + denomOffset)
		dropScale := k * sc
		for _, idx := range idxs {
			f.WeightDrop[idx] *= dropScale
		}
		for i := end; i < len(f.Trees); i++ {
			if treeGroupOf(f, i) == g {
				f.WeightDrop[i] = sc
			}
		}
	}
	f.Name = "leaves.dart"
}

// ApplyDARTDrop 本轮新增树后对历史树做 DART 抽样归一化（保留向后兼容签名，不再将历史树永久置零）。
func ApplyDARTDrop(f *tree.ForestIR, dart DARTConfig, numNewTrees int, rng *rand.Rand) {
	if f == nil || dart.RateDrop <= 0 || len(f.Trees) <= numNewTrees {
		return
	}
	end := len(f.Trees) - numNewTrees
	dropped := SampleDARTDrops(f, dart, end, rng)
	ApplyDARTNormalization(f, dart, dropped, numNewTrees)
}
