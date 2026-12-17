package io

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/linkerlin/leaves/v2/tree"
)

const maxONNXTreeDepth = 1024

func checkedInt32FromInt64(name string, v int64) (int, error) {
	if v < math.MinInt32 || v > math.MaxInt32 {
		return 0, fmt.Errorf("onnx TreeEnsemble: %s value %d out of int32 range", name, v)
	}
	return int(v), nil
}

// treeEnsembleAttrs 从 ONNX ai.onnx.ml TreeEnsembleRegressor 抽取的字段。
type treeEnsembleAttrs struct {
	nodesTreeids      []int64
	nodesNodeids      []int64
	nodesFeatureids   []int64
	nodesValues       []float64
	nodesModes        []string
	nodesTruenodeids  []int64
	nodesFalsenodeids []int64
	nodesMissing      []int64
	targetTreeids     []int64
	targetNodeids     []int64
	targetIds         []int64
	targetWeights     []float64
	nTargets          int
	baseValues        []float64
	aggregate         string
	postTransform     string
}

type onnxNodeRec struct {
	id, feat, trueID, falseID int
	value                     float64
	mode                      string
	missingTrue               bool
}

type onnxTKey struct{ tree, node int }

func attrsFromNode(n onnxNode) (treeEnsembleAttrs, error) {
	var a treeEnsembleAttrs
	getInts := func(name string) []int64 {
		if x, ok := n.attrs[name]; ok {
			return x.ints
		}
		return nil
	}
	getFloats := func(name string) []float64 {
		if x, ok := n.attrs[name]; ok {
			return x.floats
		}
		return nil
	}
	getStrings := func(name string) []string {
		if x, ok := n.attrs[name]; ok {
			return x.strings
		}
		return nil
	}
	a.nodesTreeids = getInts("nodes_treeids")
	a.nodesNodeids = getInts("nodes_nodeids")
	a.nodesFeatureids = getInts("nodes_featureids")
	a.nodesValues = getFloats("nodes_values")
	a.nodesModes = getStrings("nodes_modes")
	a.nodesTruenodeids = getInts("nodes_truenodeids")
	a.nodesFalsenodeids = getInts("nodes_falsenodeids")
	a.nodesMissing = getInts("nodes_missing_value_tracks_true")
	a.targetTreeids = getInts("target_treeids")
	a.targetNodeids = getInts("target_nodeids")
	a.targetIds = getInts("target_ids")
	a.targetWeights = getFloats("target_weights")
	a.nTargets = 1
	if x, ok := n.attrs["n_targets"]; ok {
		nt, err := checkedInt32FromInt64("n_targets", x.i)
		if err != nil {
			return a, err
		}
		if nt <= 0 {
			return a, fmt.Errorf("onnx TreeEnsemble: invalid n_targets %d (must be > 0)", nt)
		}
		a.nTargets = nt
	}
	a.baseValues = getFloats("base_values")
	if x, ok := n.attrs["aggregate_function"]; ok {
		a.aggregate = x.stringValue()
	}
	if a.aggregate == "" {
		a.aggregate = "SUM"
	}
	if x, ok := n.attrs["post_transform"]; ok {
		a.postTransform = x.stringValue()
	}
	if a.postTransform == "" {
		a.postTransform = "NONE"
	}

	nn := len(a.nodesTreeids)
	if nn == 0 {
		return a, fmt.Errorf("onnx TreeEnsemble: empty nodes")
	}
	if len(a.nodesNodeids) != nn || len(a.nodesModes) != nn ||
		len(a.nodesFeatureids) != nn || len(a.nodesValues) != nn ||
		len(a.nodesTruenodeids) != nn || len(a.nodesFalsenodeids) != nn {
		return a, fmt.Errorf("onnx TreeEnsemble: nodes_* length mismatch")
	}
	if len(a.nodesMissing) > 0 && len(a.nodesMissing) != nn {
		return a, fmt.Errorf("onnx TreeEnsemble: nodes_missing_value_tracks_true length mismatch")
	}
	if len(a.targetTreeids) == 0 ||
		len(a.targetNodeids) != len(a.targetTreeids) ||
		len(a.targetWeights) != len(a.targetTreeids) ||
		(len(a.targetIds) > 0 && len(a.targetIds) != len(a.targetTreeids)) {
		return a, fmt.Errorf("onnx TreeEnsemble: target_* incomplete or length mismatch")
	}
	return a, nil
}

// forestFromTreeEnsemble 转为 ForestIR。
// 支持：BRANCH_LEQ / BRANCH_LT + LEAF、SUM / AVERAGE、post_transform=NONE、连续特征、标量叶。
func forestFromTreeEnsemble(a treeEnsembleAttrs) (*tree.ForestIR, error) {
	agg := strings.ToUpper(strings.TrimSpace(a.aggregate))
	// Some legacy ONNX exporters stringify proto enum SUM(0) and post_transform NONE(0) as "0".
	if agg != "SUM" && agg != "AVERAGE" && agg != "0" {
		return nil, fmt.Errorf("onnx TreeEnsemble: only SUM/AVERAGE aggregate supported, got %q", a.aggregate)
	}
	pt := strings.ToUpper(strings.TrimSpace(a.postTransform))
	if pt != "NONE" && pt != "0" && pt != "" {
		return nil, fmt.Errorf("onnx TreeEnsemble: only post_transform=NONE supported, got %q", a.postTransform)
	}

	byTree := map[int][]onnxNodeRec{}
	maxFeat := 0
	for i := range a.nodesTreeids {
		tid, err := checkedInt32FromInt64("nodes_treeids", a.nodesTreeids[i])
		if err != nil {
			return nil, err
		}
		nid, err := checkedInt32FromInt64("nodes_nodeids", a.nodesNodeids[i])
		if err != nil {
			return nil, err
		}
		feat, err := checkedInt32FromInt64("nodes_featureids", a.nodesFeatureids[i])
		if err != nil {
			return nil, err
		}
		trueID, err := checkedInt32FromInt64("nodes_truenodeids", a.nodesTruenodeids[i])
		if err != nil {
			return nil, err
		}
		falseID, err := checkedInt32FromInt64("nodes_falsenodeids", a.nodesFalsenodeids[i])
		if err != nil {
			return nil, err
		}
		missTrue := true // ONNX/leaves default when omitted
		if len(a.nodesMissing) > i {
			missTrue = a.nodesMissing[i] != 0
		}
		mode := strings.ToUpper(strings.TrimSpace(a.nodesModes[i]))
		rec := onnxNodeRec{
			id:          nid,
			feat:        feat,
			trueID:      trueID,
			falseID:     falseID,
			value:       a.nodesValues[i],
			mode:        mode,
			missingTrue: missTrue,
		}
		if mode != "LEAF" && rec.feat >= 0 && rec.feat+1 > maxFeat {
			maxFeat = rec.feat + 1
		}
		byTree[tid] = append(byTree[tid], rec)
	}

	nTargets := a.nTargets
	leafW := map[onnxTKey]map[int]float64{}
	for i := range a.targetTreeids {
		tid, err := checkedInt32FromInt64("target_treeids", a.targetTreeids[i])
		if err != nil {
			return nil, err
		}
		nid, err := checkedInt32FromInt64("target_nodeids", a.targetNodeids[i])
		if err != nil {
			return nil, err
		}
		oid := 0
		if i < len(a.targetIds) {
			oid, err = checkedInt32FromInt64("target_ids", a.targetIds[i])
			if err != nil {
				return nil, err
			}
		}
		if oid < 0 || oid >= nTargets {
			return nil, fmt.Errorf("onnx TreeEnsemble: target_id %d out of [0, %d)", oid, nTargets)
		}
		k := onnxTKey{tid, nid}
		if leafW[k] == nil {
			leafW[k] = map[int]float64{}
		}
		if _, dup := leafW[k][oid]; dup {
			return nil, fmt.Errorf("onnx TreeEnsemble: duplicate target entry (%d, %d, %d)", tid, nid, oid)
		}
		leafW[k][oid] = a.targetWeights[i]
	}

	treeIDs := make([]int, 0, len(byTree))
	for tid := range byTree {
		treeIDs = append(treeIDs, tid)
	}
	sort.Ints(treeIDs)

	forest := &tree.ForestIR{
		NumFeatures:     maxFeat,
		NumOutputGroups: nTargets,
		AverageOutput:   agg == "AVERAGE",
		Name:            "onnx.tree_ensemble",
		IterationIndptr: []int{0},
		BaseScore:       0,
	}
	if len(a.baseValues) > 0 {
		for i, bv := range a.baseValues {
			if math.IsNaN(bv) || math.IsInf(bv, 0) {
				return nil, fmt.Errorf("onnx TreeEnsemble: non-finite base_value at %d", i)
			}
		}
		if len(a.baseValues) != 1 && len(a.baseValues) != nTargets {
			return nil, fmt.Errorf("onnx TreeEnsemble: base_values length %d != n_targets %d", len(a.baseValues), nTargets)
		}
		forest.BaseScore = a.baseValues[0]
		if len(a.baseValues) == nTargets {
			forest.BaseScores = append([]float64(nil), a.baseValues...)
		} else if nTargets > 1 && len(a.baseValues) == 1 {
			forest.BaseScores = make([]float64, nTargets)
			for i := range forest.BaseScores {
				forest.BaseScores[i] = a.baseValues[0]
			}
		}
	}

	usedTargets := make(map[onnxTKey]struct{}, len(leafW))
	for _, tid := range treeIDs {
		tir, classIdx, err := buildONNXTreeIR(byTree[tid], leafW, usedTargets, tid)
		if err != nil {
			return nil, fmt.Errorf("onnx tree %d: %w", tid, err)
		}
		forest.Trees = append(forest.Trees, *tir)
		forest.WeightDrop = append(forest.WeightDrop, 1)
		forest.TreeInfo = append(forest.TreeInfo, classIdx)
	}
	if len(usedTargets) != len(leafW) {
		return nil, fmt.Errorf("onnx TreeEnsemble: %d target entries do not match any LEAF node", len(leafW)-len(usedTargets))
	}
	roundRobin := nTargets > 1 && len(forest.Trees) > 0 && len(forest.Trees)%nTargets == 0
	if roundRobin {
		for i, g := range forest.TreeInfo {
			if g != i%nTargets {
				roundRobin = false
				break
			}
		}
	}
	if roundRobin {
		for r := 1; r <= len(forest.Trees)/nTargets; r++ {
			forest.IterationIndptr = append(forest.IterationIndptr, r*nTargets)
		}
	} else {
		for i := 1; i <= len(forest.Trees); i++ {
			forest.IterationIndptr = append(forest.IterationIndptr, i)
		}
	}
	if err := tree.ValidateForestIR(forest); err != nil {
		return nil, fmt.Errorf("onnx TreeEnsemble: %w", err)
	}
	return forest, nil
}

func buildONNXTreeIR(nodes []onnxNodeRec, leafW map[onnxTKey]map[int]float64, usedTargets map[onnxTKey]struct{}, tid int) (*tree.TreeIR, int, error) {
	if len(nodes) == 0 {
		return nil, 0, fmt.Errorf("empty nodes")
	}
	byID := make(map[int]onnxNodeRec, len(nodes))
	hasParent := make(map[int]bool, len(nodes))
	minID := nodes[0].id
	for _, n := range nodes {
		if _, dup := byID[n.id]; dup {
			return nil, 0, fmt.Errorf("duplicate node id %d", n.id)
		}
		byID[n.id] = n
		if n.id < minID {
			minID = n.id
		}
	}
	for _, n := range nodes {
		if n.mode != "LEAF" {
			hasParent[n.trueID] = true
			hasParent[n.falseID] = true
		}
	}
	rootID := minID
	rootFound := false
	for _, n := range nodes {
		if !hasParent[n.id] {
			if !rootFound || n.id < rootID {
				rootID = n.id
				rootFound = true
			}
		}
	}
	if !rootFound {
		return nil, 0, fmt.Errorf("no root node (cycle at root)")
	}

	classIdx := -1
	leafVal := map[int]float64{}
	var branches []onnxNodeRec
	var strictMode int8 // 0=unset, 1=BRANCH_LEQ, 2=BRANCH_LT

	for _, n := range nodes {
		switch n.mode {
		case "LEAF":
			tk := onnxTKey{tid, n.id}
			wmap := leafW[tk]
			if len(wmap) == 0 {
				leafVal[n.id] = 0
				continue
			}
			if len(wmap) > 1 {
				return nil, 0, fmt.Errorf("multi-target leaf (n_targets=%d) not supported on scalar node %d", len(wmap), n.id)
			}
			if usedTargets != nil {
				usedTargets[tk] = struct{}{}
			}
			for t, v := range wmap {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					return nil, 0, fmt.Errorf("non-finite target weight at node %d", n.id)
				}
				if classIdx >= 0 && t != classIdx {
					return nil, 0, fmt.Errorf("conflicting target_id %d vs %d in tree %d", t, classIdx, tid)
				}
				classIdx = t
				leafVal[n.id] = v
			}
		case "BRANCH_LEQ", "BRANCH_LT":
			if n.feat < 0 || n.feat > math.MaxInt32 {
				return nil, 0, fmt.Errorf("invalid feature index %d at node %d", n.feat, n.id)
			}
			if math.IsNaN(n.value) || math.IsInf(n.value, 0) {
				return nil, 0, fmt.Errorf("non-finite split threshold at node %d", n.id)
			}
			wantMode := int8(1)
			if n.mode == "BRANCH_LT" {
				wantMode = 2
			}
			if strictMode != 0 && strictMode != wantMode {
				return nil, 0, fmt.Errorf("mixed BRANCH_LEQ and BRANCH_LT in tree %d", tid)
			}
			strictMode = wantMode
			branches = append(branches, n)
		default:
			return nil, 0, fmt.Errorf("unsupported node mode %q (only BRANCH_LEQ/BRANCH_LT/LEAF supported)", n.mode)
		}
	}
	if classIdx < 0 {
		classIdx = 0
	}

	// Validate graph reachability, absence of cycles, bounded depth, and non-dangling child links.
	state := make(map[int]uint8, len(nodes)) // 1=visiting, 2=visited
	subH := make(map[int]int, len(nodes))
	var checkCycle func(id, depth int) (int, error)
	checkCycle = func(id, depth int) (int, error) {
		switch state[id] {
		case 1:
			return 0, fmt.Errorf("cycle detected at node %d", id)
		case 2:
			h := subH[id]
			if depth+h > maxONNXTreeDepth {
				return 0, fmt.Errorf("onnx tree %d exceeds max depth %d", tid, maxONNXTreeDepth)
			}
			return h, nil
		}
		if depth > maxONNXTreeDepth {
			return 0, fmt.Errorf("onnx tree %d exceeds max depth %d", tid, maxONNXTreeDepth)
		}
		rec, ok := byID[id]
		if !ok {
			return 0, fmt.Errorf("dangling child reference node %d", id)
		}
		if rec.mode == "LEAF" {
			state[id] = 2
			subH[id] = 0
			return 0, nil
		}
		state[id] = 1
		lh, err := checkCycle(rec.trueID, depth+1)
		if err != nil {
			return 0, err
		}
		rh, err := checkCycle(rec.falseID, depth+1)
		if err != nil {
			return 0, err
		}
		if rh > lh {
			lh = rh
		}
		subH[id] = lh + 1
		state[id] = 2
		return subH[id], nil
	}
	if _, err := checkCycle(rootID, 0); err != nil {
		return nil, 0, err
	}
	if len(state) != len(nodes) {
		return nil, 0, fmt.Errorf("onnx tree %d has unreachable/disconnected nodes (%d/%d)", tid, len(state), len(nodes))
	}

	if len(branches) == 0 {
		v := 0.0
		if w, ok := leafVal[rootID]; ok {
			v = w
		}
		return &tree.TreeIR{
			NumLeaves: 1,
			NumNodes:  0,
			MaxDepth:  0,
			LeafValue: []float64{v},
			OutputDim: 1,
		}, classIdx, nil
	}

	branchIdx := map[int]int{}
	for i, b := range branches {
		branchIdx[b.id] = i
	}
	leafIDs := make([]int, 0)
	leafIndex := map[int]int{}
	addLeaf := func(id int) int {
		if idx, ok := leafIndex[id]; ok {
			return idx
		}
		idx := len(leafIDs)
		leafIDs = append(leafIDs, id)
		leafIndex[id] = idx
		return idx
	}
	for _, b := range branches {
		if _, isB := branchIdx[b.trueID]; !isB {
			addLeaf(b.trueID)
		}
		if _, isB := branchIdx[b.falseID]; !isB {
			addLeaf(b.falseID)
		}
	}

	nb := len(branches)
	tir := &tree.TreeIR{
		NumNodes:        nb,
		NumLeaves:       len(leafIDs),
		SplitFeature:    make([]int32, nb),
		SplitThreshold:  make([]float64, nb),
		DefaultLeft:     make([]bool, nb),
		MissingZero:     make([]bool, nb),
		MissingNan:      make([]bool, nb),
		LeftChild:       make([]int32, nb),
		RightChild:      make([]int32, nb),
		LeafValue:       make([]float64, len(leafIDs)),
		OutputDim:       1,
		MaxDepth:        0,
		SplitStrictLess: strictMode == 2,
	}
	for i, id := range leafIDs {
		tir.LeafValue[i] = leafVal[id]
	}

	childRef := func(id int) int32 {
		if bi, ok := branchIdx[id]; ok {
			return int32(bi)
		}
		li := leafIndex[id]
		return int32(^li)
	}

	rootBranch := 0
	if bi, ok := branchIdx[rootID]; ok {
		rootBranch = bi
	}
	if rootBranch != 0 {
		branches[0], branches[rootBranch] = branches[rootBranch], branches[0]
		branchIdx = map[int]int{}
		for i, b := range branches {
			branchIdx[b.id] = i
		}
	}

	for i, b := range branches {
		tir.SplitFeature[i] = int32(b.feat)
		tir.SplitThreshold[i] = b.value
		tir.DefaultLeft[i] = b.missingTrue
		tir.MissingNan[i] = true
		tir.LeftChild[i] = childRef(b.trueID)
		tir.RightChild[i] = childRef(b.falseID)
	}
	depthVal, err := computeONNXTreeDepth(tir)
	if err != nil {
		return nil, 0, err
	}
	tir.MaxDepth = depthVal
	return tir, classIdx, nil
}

func computeONNXTreeDepth(t *tree.TreeIR) (int, error) {
	if t == nil || t.NumNodes == 0 {
		return 0, nil
	}
	state := make([]uint8, t.NumNodes)
	memo := make([]int, t.NumNodes)
	var walk func(idx int32, depth int) (int, error)
	walk = func(idx int32, depth int) (int, error) {
		if idx < 0 || int(idx) >= t.NumNodes {
			return 0, nil
		}
		switch state[idx] {
		case 1:
			return 0, fmt.Errorf("onnx tree cycle detected at node %d", idx)
		case 2:
			h := memo[idx]
			if depth+h > maxONNXTreeDepth {
				return 0, fmt.Errorf("onnx tree exceeds max depth %d", maxONNXTreeDepth)
			}
			return h, nil
		}
		if depth > maxONNXTreeDepth {
			return 0, fmt.Errorf("onnx tree exceeds max depth %d", maxONNXTreeDepth)
		}
		state[idx] = 1
		ld, err := walk(t.LeftChild[idx], depth+1)
		if err != nil {
			return 0, err
		}
		rd, err := walk(t.RightChild[idx], depth+1)
		if err != nil {
			return 0, err
		}
		if rd > ld {
			ld = rd
		}
		memo[idx] = ld + 1
		state[idx] = 2
		return memo[idx], nil
	}
	return walk(0, 0)
}
