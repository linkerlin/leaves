package tree

import (
	"fmt"
	"math"
)

// BuildTreeIR 将 LeafNode/DecisionNode 风格的数据转为 TreeIR。
// nodes: 节点数组，叶子值数组分开存储。
// 这是通用的转换函数，与具体框架无关。
func BuildTreeIR(
	nodes []LgNodeData,
	leafValues []float64,
	catBoundaries []uint32,
	catThresholds []uint32,
	nCategorical uint32,
) *TreeIR {
	nNodes := len(nodes)
	if nNodes == 0 {
		t := &TreeIR{
			NumLeaves: 1,
			NumNodes:  0,
			MaxDepth:  0,
			LeafValue: leafValues,
		}
		return t
	}

	t := &TreeIR{
		NumLeaves:      nNodes + 1,
		NumNodes:       nNodes,
		SplitFeature:   make([]int32, nNodes),
		SplitThreshold: make([]float64, nNodes),
		DefaultLeft:    make([]bool, nNodes),
		MissingZero:    make([]bool, nNodes),
		MissingNan:     make([]bool, nNodes),
		LeftChild:      make([]int32, nNodes),
		RightChild:     make([]int32, nNodes),
		IsCategorical:  make([]bool, nNodes),
		CatOneHot:      make([]bool, nNodes),
		CatSmall:       make([]bool, nNodes),
	}

	// 计算深度
	t.MaxDepth = computeTreeDepth(nodes)

	for i, node := range nodes {
		t.SplitFeature[i] = int32(node.Feature)
		t.SplitThreshold[i] = node.Threshold
		t.DefaultLeft[i] = node.Flags&flagDefaultLeft != 0
		t.MissingZero[i] = node.Flags&flagMissingZero != 0
		t.MissingNan[i] = node.Flags&flagMissingNan != 0

		if node.Flags&flagCategorical != 0 {
			t.IsCategorical[i] = true
			if node.Flags&flagCatOneHot != 0 {
				t.CatOneHot[i] = true
			} else if node.Flags&flagCatSmall != 0 {
				t.CatSmall[i] = true
			}
		}

		// 处理子节点
		if node.Flags&flagLeftLeaf != 0 {
			t.LeftChild[i] = int32(^node.Left) // 负值表示叶子索引
		} else {
			t.LeftChild[i] = int32(node.Left)
		}

		if node.Flags&flagRightLeaf != 0 {
			t.RightChild[i] = int32(^node.Right)
		} else {
			t.RightChild[i] = int32(node.Right)
		}
	}

	t.LeafValue = leafValues
	t.CatBoundaries = catBoundaries
	t.CatThresholds = catThresholds

	return t
}

// LgNodeData 传递 lgNode 的数据（因为 lgNode 是未导出类型）。
type LgNodeData struct {
	Threshold float64
	Left      uint32
	Right     uint32
	Feature   uint32
	Flags     uint8
}

// ---- lgTree 节点标志常量（与 lgtree.go 保持一致）----
const (
	flagCategorical = 1 << 0
	flagDefaultLeft = 1 << 1
	flagLeftLeaf    = 1 << 2
	flagRightLeaf   = 1 << 3
	flagMissingZero = 1 << 4
	flagMissingNan  = 1 << 5
	flagCatOneHot   = 1 << 6
	flagCatSmall    = 1 << 7
)

// computeTreeDepth 通过 BFS 计算树的最大深度。
func computeTreeDepth(nodes []LgNodeData) int {
	if len(nodes) == 0 {
		return 0
	}
	type queueItem struct {
		index uint32
		depth int
	}
	visited := make([]bool, len(nodes))
	queue := []queueItem{{index: 0, depth: 1}}
	maxDepth := 0
	for len(queue) > 0 {
		item := queue[0]
		queue = queue[1:]
		idx := item.index
		if int(idx) >= len(nodes) || visited[idx] {
			continue
		}
		visited[idx] = true
		if item.depth > maxDepth {
			maxDepth = item.depth
		}
		node := nodes[idx]
		if node.Flags&flagLeftLeaf == 0 && node.Left < uint32(len(nodes)) && !visited[node.Left] {
			queue = append(queue, queueItem{index: node.Left, depth: item.depth + 1})
		}
		if node.Flags&flagRightLeaf == 0 && node.Right < uint32(len(nodes)) && !visited[node.Right] {
			queue = append(queue, queueItem{index: node.Right, depth: item.depth + 1})
		}
	}
	return maxDepth
}

// ---- 批量预测辅助函数 ----

// BatchSize 并行批预测的默认批次大小。
const BatchSize = 16

// PredictDenseWithEngine 使用 Engine 在稠密矩阵上做批量预测，含多线程支持。
func PredictDenseWithEngine(
	engine Engine,
	vals []float64, nrows int, ncols int,
	predictions []float64,
	nEstimators int,
	nThreads int,
) error {
	if engine == nil {
		return fmt.Errorf("tree: nil engine")
	}
	if nrows <= BatchSize || nThreads <= 1 {
		return engine.PredictDense(vals, nrows, ncols, predictions, nEstimators)
	}
	if nrows < 0 || ncols <= 0 || len(vals) < nrows*ncols {
		return fmt.Errorf("tree: invalid dense matrix shape")
	}
	g := engine.NOutputGroups()
	if len(predictions) < g*nrows {
		return fmt.Errorf("tree: predictions slice too short")
	}
	if nThreads > nrows {
		nThreads = nrows
	}
	chunk := (nrows + nThreads - 1) / nThreads
	errCh := make(chan error, nThreads)
	var active int
	for start := 0; start < nrows; start += chunk {
		end := start + chunk
		if end > nrows {
			end = nrows
		}
		active++
		s, e := start, end
		go func() {
			errCh <- engine.PredictDense(vals[s*ncols:e*ncols], e-s, ncols, predictions[s*g:e*g], nEstimators)
		}()
	}
	var firstErr error
	for i := 0; i < active; i++ {
		if err := <-errCh; err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// PredictCSRWithEngine 使用 Engine 在 CSR 稀疏矩阵上做批量预测。
func PredictCSRWithEngine(
	engine Engine,
	indptr []int, cols []int, vals []float64,
	predictions []float64,
	nEstimators int,
	nThreads int,
) error {
	if engine == nil {
		return fmt.Errorf("tree: nil engine")
	}
	_ = nThreads
	return engine.PredictCSR(indptr, cols, vals, predictions, nEstimators)
}

// ---- 变换函数 ----

// ApplyTransformRaw 恒等变换。
func ApplyTransformRaw(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	for i := range rawPredictions {
		outputPredictions[startIndex+i] = rawPredictions[i]
	}
	return nil
}

// ApplyTransformLogistic Sigmoid 变换。
func ApplyTransformLogistic(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	for i := range rawPredictions {
		outputPredictions[startIndex+i] = 1.0 / (1.0 + math.Exp(-rawPredictions[i]))
	}
	return nil
}

// ApplyTransformSoftmax Softmax 变换（max-shift 数值稳定版）。
func ApplyTransformSoftmax(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	if len(rawPredictions) == 0 {
		return nil
	}
	maxV := rawPredictions[0]
	for _, v := range rawPredictions[1:] {
		if v > maxV {
			maxV = v
		}
	}
	sum := 0.0
	for i, v := range rawPredictions {
		exp := math.Exp(v - maxV)
		outputPredictions[startIndex+i] = exp
		sum += exp
	}
	if sum != 0.0 {
		invSum := 1.0 / sum
		for i := range rawPredictions {
			outputPredictions[startIndex+i] *= invSum
		}
	}
	return nil
}

// ApplyTransformExponential Exp 变换。
func ApplyTransformExponential(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	for i := range rawPredictions {
		outputPredictions[startIndex+i] = math.Exp(rawPredictions[i])
	}
	return nil
}

// ApplyTransformArgmax multi:softmax 类索引输出。
func ApplyTransformArgmax(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	if len(rawPredictions) == 0 {
		return nil
	}
	best := 0
	bestVal := rawPredictions[0]
	for i := 1; i < len(rawPredictions); i++ {
		if rawPredictions[i] > bestVal {
			bestVal = rawPredictions[i]
			best = i
		}
	}
	outputPredictions[startIndex] = float64(best)
	return nil
}
