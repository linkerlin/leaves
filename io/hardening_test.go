package io_test

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/linkerlin/leaves/v2/internal/xgbin"
	"github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/tree"
)

func TestONNXWireFormatStandardTagsAndRoundTrip(t *testing.T) {
	// Export a regression forest with AverageOutput, DART zero-weight tree, and SplitStrictLess.
	t0 := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: 1<<1 | 1<<2 | 1<<3 | 1<<5, Left: 0, Right: 1},
	}, []float64{1.5, -0.5}, nil, nil, 0)
	t0.SplitStrictLess = true
	t1 := tree.BuildTreeIR(nil, []float64{99.0}, nil, nil, 0) // WeightDrop=0 must stay 0!
	ir := &model.ModelIR{
		Kind:             model.KindDART,
		NumFeatures:      2,
		NRawOutputGroups: 1,
		NOutputGroups:    1,
		Forest: &tree.ForestIR{
			NumFeatures:     2,
			NumOutputGroups: 1,
			BaseScore:       0.25,
			AverageOutput:   true,
			WeightDrop:      []float64{1.0, 0.0},
			Trees:           []tree.TreeIR{*t0, *t1},
		},
	}

	raw, err := io.ExportONNX(ir, "reg:squarederror")
	if err != nil {
		t.Fatalf("ExportONNX: %v", err)
	}

	// Verify generated ModelProto can be loaded back by io.ParseONNXTreeEnsemble with exact parity.
	parsed, err := io.ParseONNXTreeEnsemble(raw)
	if err != nil {
		t.Fatalf("ParseONNXTreeEnsemble: %v", err)
	}
	if !parsed.AverageOutput {
		t.Fatal("expected AverageOutput preserved via ONNX aggregate_function=AVERAGE")
	}
	if !parsed.Trees[0].SplitStrictLess {
		t.Fatal("expected BRANCH_LT preserved as SplitStrictLess=true")
	}

	// Check prediction parity: t0(x0=0.5 -> false -> -0.5), t1(weight=0 -> 0), AverageOutput(/2) + base(0.25) = 0.0
	mOrig, err := model.NewEnsembleFromIR(ir, tree.ApplyTransformRaw, tree.TransformRaw, tree.BackendNative)
	if err != nil {
		t.Fatal(err)
	}
	defer mOrig.Close()
	mONNX, err := model.NewEnsembleFromIR(&model.ModelIR{
		Kind: model.KindGBTree, NumFeatures: 2, NRawOutputGroups: 1, NOutputGroups: 1, Forest: parsed,
	}, tree.ApplyTransformRaw, tree.TransformRaw, tree.BackendNative)
	if err != nil {
		t.Fatal(err)
	}
	defer mONNX.Close()

	for _, x := range [][]float64{{0.4, 0}, {0.5, 0}, {0.6, 0}} {
		p0 := mOrig.PredictSingle(x, 0)
		p1 := mONNX.PredictSingle(x, 0)
		if math.Abs(p0-p1) > 1e-5 {
			t.Fatalf("ONNX round-trip mismatch at x=%v: orig=%g onnx=%g", x, p0, p1)
		}
	}
}

func TestXGBoostExportPreservesLessEqualThresholdParity(t *testing.T) {
	tr := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 0.25, Flags: 1<<1 | 1<<2 | 1<<3 | 1<<5, Left: 0, Right: 1},
	}, []float64{-1.5, 2.25}, nil, nil, 0)
	tr.SplitStrictLess = false

	ir := &model.ModelIR{
		Kind:             model.KindGBTree,
		NumFeatures:      1,
		NRawOutputGroups: 1,
		NOutputGroups:    1,
		Forest: &tree.ForestIR{
			NumFeatures:     1,
			NumOutputGroups: 1,
			Trees:           []tree.TreeIR{*tr},
		},
	}

	var buf bytes.Buffer
	if err := io.ExportXGBoostJSON(&buf, ir, "reg:squarederror"); err != nil {
		t.Fatalf("ExportXGBoostJSON: %v", err)
	}
	res, err := io.ParseXGBoostJSON(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("reload XGBoostJSON: %v", err)
	}

	mOrig, err := model.NewEnsembleFromIR(ir, tree.ApplyTransformRaw, tree.TransformRaw, tree.BackendNative)
	if err != nil {
		t.Fatal(err)
	}
	defer mOrig.Close()
	mXGB, err := model.NewEnsembleFromIR(res.IR, tree.ApplyTransformRaw, tree.TransformRaw, tree.BackendNative)
	if err != nil {
		t.Fatal(err)
	}
	defer mXGB.Close()

	for _, x := range [][]float64{{0.24}, {0.25}, {0.26}} {
		p0 := mOrig.PredictSingle(x, 0)
		p1 := mXGB.PredictSingle(x, 0)
		if math.Abs(p0-p1) > 1e-12 {
			t.Fatalf("XGB boundary parity mismatch at x=%v: orig=%g xgb=%g", x, p0, p1)
		}
	}
}

func TestONNXMalformedVarintLengthNoPanic(t *testing.T) {
	// Field 7 (graph, wire=2) with length 0xffffffffffffffff (negative int64) must return error cleanly.
	malformed := []byte{0x3a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01}
	if _, err := io.ParseONNXTreeEnsemble(malformed); err == nil {
		t.Fatal("expected error for truncated/overflow protobuf length")
	}
}

func TestXGBoostExportInverseBaseScoreAndBaseWeights(t *testing.T) {
	for _, tc := range []struct {
		obj       string
		baseScore float64 // margin space
	}{
		{"binary:logistic", math.Log(0.3 / 0.7)},
		{"count:poisson", math.Log(2.5)},
		{"reg:squarederror", 1.25},
	} {
		t.Run(tc.obj, func(t *testing.T) {
			tr := tree.BuildTreeIR([]tree.LgNodeData{
				{Feature: 0, Threshold: 0.5, Flags: 1<<1 | 1<<2 | 1<<3 | 1<<5, Left: 0, Right: 1},
			}, []float64{-0.2, 0.4}, nil, nil, 0)
			tr.SplitStrictLess = true
			ir := &model.ModelIR{
				Kind:             model.KindGBTree,
				NumFeatures:      2,
				NRawOutputGroups: 1,
				NOutputGroups:    1,
				FeatureNames:     []string{"f0", "f1"},
				Forest: &tree.ForestIR{
					NumFeatures:     2,
					NumOutputGroups: 1,
					BaseScore:       tc.baseScore,
					Trees:           []tree.TreeIR{*tr},
				},
			}
			var buf bytes.Buffer
			if err := io.ExportXGBoostJSON(&buf, ir, tc.obj); err != nil {
				t.Fatalf("ExportXGBoostJSON: %v", err)
			}

			// Verify base_weights length == num_nodes in exported JSON.
			var doc map[string]any
			if err := json.Unmarshal(buf.Bytes(), &doc); err != nil {
				t.Fatal(err)
			}
			trees := doc["learner"].(map[string]any)["gradient_booster"].(map[string]any)["model"].(map[string]any)["trees"].([]any)
			t0 := trees[0].(map[string]any)
			bw := t0["base_weights"].([]any)
			lc := t0["left_children"].([]any)
			if len(bw) != len(lc) {
				t.Fatalf("len(base_weights)=%d != len(left_children)=%d", len(bw), len(lc))
			}

			// Round-trip via ParseXGBoostJSON and check prediction parity!
			reloaded, err := io.ParseXGBoostJSON(bytes.NewReader(buf.Bytes()))
			if err != nil {
				t.Fatalf("ParseXGBoostJSON: %v", err)
			}
			outType, trFn := io.ObjectiveToTransform(tc.obj, true)
			mOrig, _ := model.NewEnsembleFromIR(ir, trFn, outType, tree.BackendNative)
			mReload, _ := model.NewEnsembleFromIR(reloaded.IR, trFn, outType, tree.BackendNative)
			defer mOrig.Close()
			defer mReload.Close()

			for _, x := range [][]float64{{0.1, 0}, {0.9, 0}} {
				p0 := mOrig.PredictSingle(x, 0)
				p1 := mReload.PredictSingle(x, 0)
				if math.Abs(p0-p1) > 1e-6 {
					t.Fatalf("XGB round-trip mismatch (%s) at %v: orig=%g reload=%g", tc.obj, x, p0, p1)
				}
			}
		})
	}
}

func TestLeavesJSONCategoricalRoundTrip(t *testing.T) {
	tr := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 2, Flags: 1<<0 | 1<<2 | 1<<3 | 1<<7, Left: 0, Right: 1},
	}, []float64{3.5, -1.5}, nil, nil, 1)
	tr.XGBCatRight = true
	ir := &model.ModelIR{
		Kind:             model.KindGBTree,
		NumFeatures:      1,
		NRawOutputGroups: 1,
		NOutputGroups:    1,
		Forest: &tree.ForestIR{
			NumFeatures:       1,
			NumOutputGroups:   1,
			SparseMissingZero: true,
			Trees:             []tree.TreeIR{*tr},
		},
	}
	path := filepath.Join(t.TempDir(), "cat.leaves.json")
	if err := io.SaveLeavesJSONFile(path, ir, "reg:squarederror"); err != nil {
		t.Fatal(err)
	}
	res, err := io.LoadLeavesJSONFile(path)
	if err != nil {
		t.Fatal(err)
	}
	rt := &res.IR.Forest.Trees[0]
	if len(rt.IsCategorical) == 0 || !rt.IsCategorical[0] || !rt.CatSmall[0] || !rt.XGBCatRight {
		t.Fatalf("categorical fields lost in leaves.json round-trip: %+v", rt)
	}
	if !res.IR.Forest.SparseMissingZero {
		t.Fatal("SparseMissingZero lost in leaves.json round-trip")
	}
}

func TestXGBoostCategoricalDeepTreeSemantics(t *testing.T) {
	path := filepath.Join("..", "testdata", "xgboost_categorical_smoke.json")
	m, err := io.LoadFromFile(path, &io.LoadOptions{LoadTransformation: true, Backend: io.BackendNative})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	// Verify tree 2 internal node mappings (nodes 5 and 6 mapped to compact 3 and 4) are marked categorical.
	f := m.Forest()
	if len(f.Trees) < 3 {
		t.Fatalf("expected >=3 trees")
	}
	if len(f.Trees[2].IsCategorical) < 5 || !f.Trees[2].IsCategorical[3] || !f.Trees[2].IsCategorical[4] {
		t.Fatalf("tree 2 compact nodes 3,4 should be categorical, got %v", f.Trees[2].IsCategorical)
	}
	// Rule from gen_xgb_categorical.py: y = (f0 > 0) ^ (cat in {1, 3})
	// For f0 = -1.0 (< 0): cat=0 -> y=0 (p<0.5), cat=1 -> y=1 (p>0.5)
	pCat0 := m.PredictSingle([]float64{-1.0, 0.0}, 0)
	pCat1 := m.PredictSingle([]float64{-1.0, 1.0}, 0)
	if pCat0 >= 0.5 || pCat1 <= 0.5 {
		t.Fatalf("XGB categorical semantics inverted! f0=-1 cat=0 -> p=%g (<0.5), cat=1 -> p=%g (>0.5)", pCat0, pCat1)
	}
}

func TestXGBinOOMGuardAndUnknownJSONRejected(t *testing.T) {
	// Craft binary header claiming 4GB NameObj string length -> must fail cleanly without OOM.
	var buf bytes.Buffer
	var param xgbin.LearnerModelParam
	param.NumFeatures = 4
	_ = binary.Write(&buf, binary.LittleEndian, param)
	_ = binary.Write(&buf, binary.LittleEndian, uint64(4<<30)) // 4 GiB string length
	p := filepath.Join(t.TempDir(), "oom.model")
	if err := os.WriteFile(p, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := io.ParseXGBoostBinaryFile(p); err == nil {
		t.Fatal("expected error for oversized binary string")
	}

	// Non-model JSON must be rejected as FormatUnknown rather than guessed LightGBMJSON.
	jp := filepath.Join(t.TempDir(), "random.json")
	if err := os.WriteFile(jp, []byte(`{"hello":"world"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if fmtDetected, err := io.DetectFormat(jp); err == nil || fmtDetected != io.FormatUnknown {
		t.Fatalf("expected FormatUnknown + error for arbitrary JSON, got %v err=%v", fmtDetected, err)
	}
}

func TestXGBExportCycleAndONNXValidationErrors(t *testing.T) {
	// Cyclic TreeIR must fail cleanly in ExportXGBoostJSON rather than stack-overflowing.
	cycTree := tree.TreeIR{
		NumNodes:       2,
		NumLeaves:      1,
		SplitFeature:   []int32{0, 0},
		SplitThreshold: []float64{0.5, 0.5},
		LeftChild:      []int32{1, 0}, // cycle 0 <-> 1
		RightChild:     []int32{-1, -1},
		LeafValue:      []float64{0},
	}
	var buf bytes.Buffer
	if err := io.ExportXGBoostJSON(&buf, &model.ModelIR{
		Kind:             model.KindGBTree,
		NumFeatures:      1,
		NRawOutputGroups: 1,
		Forest:           &tree.ForestIR{NumFeatures: 1, NumOutputGroups: 1, Trees: []tree.TreeIR{cycTree}},
	}, "reg:squarederror"); err == nil {
		t.Fatal("expected cycle error in ExportXGBoostJSON")
	}

	// Disconnected subgraph (0->1,2 reachable; 3<->4 unreachable cycle each with in-degree 1) must fail cleanly.
	rawDisconnected := io.WriteONNXTreeEnsembleClassifier(
		[]int64{0, 0, 0, 0, 0},
		[]int64{0, 1, 2, 3, 4},
		[]int64{0, 0, 0, 0, 0},
		[]int64{1, 0, 0, 4, 3},
		[]int64{2, 0, 0, 4, 3},
		[]float64{0.5, 0, 0, 0.5, 0.5},
		[]string{"BRANCH_LEQ", "LEAF", "LEAF", "BRANCH_LEQ", "BRANCH_LEQ"},
		[]int64{0, 0},
		[]int64{1, 2},
		[]int64{0, 0},
		[]float64{-1, 1},
		[]int64{0, 1},
		"SUM",
		"LOGISTIC",
	)
	if _, err := io.ParseONNXTreeEnsemble(rawDisconnected); err == nil {
		t.Fatal("expected error for ONNX disconnected cyclic subgraph")
	}
}

func TestSklearnPickleMalformedInputsDoNotPanic(t *testing.T) {
	for _, raw := range []string{"", ".", "a", "t", "s", "(\n."} {
		if _, err := io.ParseSklearnPickleReader(bufio.NewReader(strings.NewReader(raw))); err == nil {
			t.Fatalf("expected error for malformed pickle %q", raw)
		}
	}
}

func TestLeavesJSONRejectsOversizedAndCyclicForest(t *testing.T) {
	oversized := `{"leaves_version":1,"objective":"reg:squarederror","model":{"kind":"gbtree","num_features":1,"n_raw_output_groups":1,"n_output_groups":1,"forest":{"num_features":1,"num_output_groups":1,"trees":[{"num_nodes":1000000000,"num_leaves":2}]}}}`
	if _, _, err := io.ParseLeavesJSON(strings.NewReader(oversized)); err == nil {
		t.Fatal("expected validation error for oversized num_nodes in leaves.json")
	}
	cyclic := `{"leaves_version":1,"objective":"reg:squarederror","model":{"kind":"gbtree","num_features":1,"n_raw_output_groups":1,"n_output_groups":1,"forest":{"num_features":1,"num_output_groups":1,"trees":[{"num_nodes":2,"num_leaves":1,"split_feature":[0,0],"split_threshold":[0.5,0.5],"left_child":[1,0],"right_child":[-1,-1],"leaf_value":[1.0]}]}}}`
	if _, _, err := io.ParseLeavesJSON(strings.NewReader(cyclic)); err == nil {
		t.Fatal("expected validation error for cyclic tree in leaves.json")
	}
}

func TestONNXExportMultiSoftmaxUsesRawOutputGroups(t *testing.T) {
	mk := func(v float64) tree.TreeIR {
		return *tree.BuildTreeIR(nil, []float64{v}, nil, nil, 0)
	}
	ir := &model.ModelIR{
		Kind:             model.KindGBTree,
		NumFeatures:      2,
		NRawOutputGroups: 3,
		NOutputGroups:    1, // multi:softmax post-transform outputs 1 class id
		Forest: &tree.ForestIR{
			NumFeatures:     2,
			NumOutputGroups: 3,
			Trees:           []tree.TreeIR{mk(0.1), mk(0.2), mk(0.3)},
		},
	}
	raw, err := io.ExportONNX(ir, "multi:softmax")
	if err != nil {
		t.Fatalf("ExportONNX(multi:softmax): %v", err)
	}
	if !bytes.Contains(raw, []byte("TreeEnsembleClassifier")) {
		t.Fatalf("expected TreeEnsembleClassifier in exported ONNX for multi:softmax, got regressor")
	}
}
