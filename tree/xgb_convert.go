package tree

import (
	"fmt"

	"github.com/linkerlin/leaves/v2/internal/xgbin"
)

// TreeIRFromXGBModel 将 XGBoost 树模型（二进制或 JSON 解析结果）转为 TreeIR。
func TreeIRFromXGBModel(origTree *xgbin.TreeModel, numFeatures uint32) (*TreeIR, error) {
	t, _, err := TreeIRFromXGBModelWithMap(origTree, numFeatures)
	return t, err
}

// TreeIRFromXGBModelWithMap 将 XGBoost 树模型转为 TreeIR，并返回从原节点编号到 TreeIR 压缩内部节点下标的映射表（-1 表示非内部节点/不可达）。
func TreeIRFromXGBModelWithMap(origTree *xgbin.TreeModel, numFeatures uint32) (*TreeIR, []int32, error) {
	nodes, leafValues, leafOrigNodes, origIdxs, err := xgbNodesFromTreeModel(origTree, numFeatures)
	if err != nil {
		return nil, nil, err
	}
	t := BuildTreeIR(nodes, leafValues, nil, nil, 0)
	t.SplitStrictLess = true
	if origTree.Param.SizeLeafVector > 1 {
		t.OutputDim = int(origTree.Param.SizeLeafVector)
	}
	if len(origTree.LeafWeights) > 0 && t.OutputDim > 1 {
		t.LeafValue = xgbVectorLeafValues(origTree, leafOrigNodes, t.OutputDim)
	}
	if origTree.Stats != nil && len(origIdxs) == len(nodes) {
		t.SplitGain = make([]float64, len(nodes))
		t.SumHess = make([]float64, len(nodes))
		for i, oi := range origIdxs {
			if int(oi) < len(origTree.Stats) {
				t.SplitGain[i] = float64(origTree.Stats[oi].LossChg)
				t.SumHess[i] = float64(origTree.Stats[oi].SumHess)
			}
		}
	}
	if origTree.Stats != nil && len(leafOrigNodes) > 0 {
		t.LeafSumHess = make([]float64, len(leafOrigNodes))
		for li, oi := range leafOrigNodes {
			if int(oi) >= 0 && int(oi) < len(origTree.Stats) {
				t.LeafSumHess[li] = float64(origTree.Stats[oi].SumHess)
			}
		}
	}
	origToCompact := make([]int32, len(origTree.Nodes))
	for i := range origToCompact {
		origToCompact[i] = -1
	}
	for compactIdx, origIdx := range origIdxs {
		if int(origIdx) < len(origToCompact) {
			origToCompact[origIdx] = int32(compactIdx)
		}
	}
	return t, origToCompact, nil
}

func xgbSplitIndex(origNode *xgbin.Node) uint32 {
	return origNode.SIndex & ((1 << 31) - 1)
}

func xgbDefaultLeft(origNode *xgbin.Node) bool {
	return (origNode.SIndex >> 31) != 0
}

func xgbVectorLeafValues(origTree *xgbin.TreeModel, leafOrigNodes []int32, dim int) []float64 {
	if dim <= 0 {
		dim = 1
	}
	out := make([]float64, len(leafOrigNodes)*dim)
	for li, nodeIdx := range leafOrigNodes {
		base := int(nodeIdx) * dim
		for d := 0; d < dim; d++ {
			if base+d < len(origTree.LeafWeights) {
				out[li*dim+d] = origTree.LeafWeights[base+d]
			}
		}
	}
	return out
}

func xgbNodesFromTreeModel(origTree *xgbin.TreeModel, numFeatures uint32) ([]LgNodeData, []float64, []int32, []uint32, error) {
	if origTree.Param.NumFeature > int32(numFeatures) {
		return nil, nil, nil, nil, fmt.Errorf(
			"tree number of features %d, but header number of features %d",
			origTree.Param.NumFeature, numFeatures,
		)
	}
	if origTree.Param.NumRoots != 1 {
		return nil, nil, nil, nil, fmt.Errorf("support only trees with 1 root (got %d)", origTree.Param.NumRoots)
	}
	if origTree.Param.NumNodes <= 0 || int(origTree.Param.NumNodes) > len(origTree.Nodes) {
		return nil, nil, nil, nil, fmt.Errorf("invalid num_nodes %d (nodes=%d)", origTree.Param.NumNodes, len(origTree.Nodes))
	}

	numNodes := origTree.Param.NumNodes
	leafValues := make([]float64, 0, numNodes)
	leafOrigNodes := make([]int32, 0, numNodes)

	if numNodes == 1 {
		lv := []float64{float64(origTree.Nodes[0].Info)}
		if origTree.Param.SizeLeafVector > 1 && len(origTree.LeafWeights) > 0 {
			lv = xgbVectorLeafValues(origTree, []int32{0}, int(origTree.Param.SizeLeafVector))
		}
		return nil, lv, []int32{0}, nil, nil
	}

	nodes := make([]LgNodeData, 0, numNodes)
	origIdxs := make([]uint32, 0, numNodes)

	createNode := func(origNode *xgbin.Node) (LgNodeData, error) {
		missingType := uint8(flagMissingNan)
		defaultType := uint8(0)
		if xgbDefaultLeft(origNode) {
			defaultType = flagDefaultLeft
		}
		node := LgNodeData{
			Threshold: float64(origNode.Info),
			Feature:   xgbSplitIndex(origNode),
			Flags:     missingType | defaultType,
		}

		if origNode.CLeft < 0 || int(origNode.CLeft) >= len(origTree.Nodes) {
			return node, fmt.Errorf("invalid origNode.CLeft %d (nodes=%d)", origNode.CLeft, len(origTree.Nodes))
		}
		if origNode.CRight < 0 || int(origNode.CRight) >= len(origTree.Nodes) {
			return node, fmt.Errorf("invalid origNode.CRight %d (nodes=%d)", origNode.CRight, len(origTree.Nodes))
		}
		if origTree.Nodes[origNode.CLeft].CLeft == -1 {
			node.Flags |= flagLeftLeaf
			node.Left = uint32(len(leafValues))
			leafOrigNodes = append(leafOrigNodes, origNode.CLeft)
			leafValues = append(leafValues, float64(origTree.Nodes[origNode.CLeft].Info))
		} else {
			node.Left = uint32(origNode.CLeft)
		}
		if origTree.Nodes[origNode.CRight].CLeft == -1 {
			node.Flags |= flagRightLeaf
			node.Right = uint32(len(leafValues))
			leafOrigNodes = append(leafOrigNodes, origNode.CRight)
			leafValues = append(leafValues, float64(origTree.Nodes[origNode.CRight].Info))
		} else {
			node.Right = uint32(origNode.CRight)
		}
		return node, nil
	}

	origNodeIdxStack := make([]uint32, 0, numNodes)
	convNodeIdxStack := make([]uint32, 0, numNodes)
	stepStack := make([]uint8, 0, numNodes)
	visited := make([]bool, len(origTree.Nodes))

	node, err := createNode(&origTree.Nodes[0])
	if err != nil {
		return nil, nil, nil, nil, err
	}
	visited[0] = true
	nodes = append(nodes, node)
	origIdxs = append(origIdxs, 0)
	origNodeIdxStack = append(origNodeIdxStack, 0)
	convNodeIdxStack = append(convNodeIdxStack, 0)
	stepStack = append(stepStack, 0)

	for len(origNodeIdxStack) > 0 {
		top := len(origNodeIdxStack) - 1
		convIdx := convNodeIdxStack[top]
		step := stepStack[top]
		if step == 0 {
			stepStack[top] = 1
			if nodes[convIdx].Flags&flagRightLeaf == 0 {
				origIdx := uint32(origTree.Nodes[origNodeIdxStack[top]].CRight)
				if int(origIdx) >= len(origTree.Nodes) {
					return nil, nil, nil, nil, fmt.Errorf("xgb tree node %d out of bounds (%d)", origIdx, len(origTree.Nodes))
				}
				if visited[origIdx] {
					return nil, nil, nil, nil, fmt.Errorf("xgb tree cycle or shared node at %d", origIdx)
				}
				node, err := createNode(&origTree.Nodes[origIdx])
				if err != nil {
					return nil, nil, nil, nil, err
				}
				nodes = append(nodes, node)
				origIdxs = append(origIdxs, origIdx)
				convNewIdx := len(nodes) - 1
				convNodeIdxStack = append(convNodeIdxStack, uint32(convNewIdx))
				origNodeIdxStack = append(origNodeIdxStack, origIdx)
				stepStack = append(stepStack, 0)
				visited[origIdx] = true
				nodes[convIdx].Right = uint32(convNewIdx)
				continue
			}
		}
		if stepStack[top] == 1 {
			stepStack[top] = 2
			if nodes[convIdx].Flags&flagLeftLeaf == 0 {
				origIdx := uint32(origTree.Nodes[origNodeIdxStack[top]].CLeft)
				if int(origIdx) >= len(origTree.Nodes) {
					return nil, nil, nil, nil, fmt.Errorf("xgb tree node %d out of bounds (%d)", origIdx, len(origTree.Nodes))
				}
				if visited[origIdx] {
					return nil, nil, nil, nil, fmt.Errorf("xgb tree cycle or shared node at %d", origIdx)
				}
				node, err := createNode(&origTree.Nodes[origIdx])
				if err != nil {
					return nil, nil, nil, nil, err
				}
				nodes = append(nodes, node)
				origIdxs = append(origIdxs, origIdx)
				convNewIdx := len(nodes) - 1
				convNodeIdxStack = append(convNodeIdxStack, uint32(convNewIdx))
				origNodeIdxStack = append(origNodeIdxStack, origIdx)
				stepStack = append(stepStack, 0)
				visited[origIdx] = true
				nodes[convIdx].Left = uint32(convNewIdx)
				continue
			}
		}
		origNodeIdxStack = origNodeIdxStack[:top]
		convNodeIdxStack = convNodeIdxStack[:top]
		stepStack = stepStack[:top]
	}

	return nodes, leafValues, leafOrigNodes, origIdxs, nil
}
