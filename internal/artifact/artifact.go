// Package artifact handles single-pass model loading and staged atomic
// artifact bundle publishing with parity gates and safe reproduction scripts.
package artifact

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/linkerlin/leaves/v2/internal/dataset"
	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	leavesio "github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/quantize"
	"github.com/linkerlin/leaves/v2/tree"
)

// LoadedModel encapsulates all parsed model representations obtained in a single load pass.
type LoadedModel struct {
	Path         string
	Format       leavesio.Format
	FormatName   string
	Objective    string
	IR           *model.ModelIR
	QuantOverlay *quantize.Overlay
	Ensemble     *model.Ensemble
	CategoryMaps map[string]map[string]float64
	FeatureNames []string
}

// Close releases the underlying inference ensemble if instantiated.
func (m *LoadedModel) Close() error {
	if m == nil || m.Ensemble == nil {
		return nil
	}
	err := m.Ensemble.Close()
	m.Ensemble = nil
	return err
}

// LoadModel loads model metadata, IR, and optionally the inference Ensemble in a single pass.
func LoadModel(modelPath string, needEnsemble bool) (*LoadedModel, error) {
	if modelPath == "" {
		return nil, fmt.Errorf("artifact: empty model path")
	}
	res := &LoadedModel{Path: modelPath}
	if strings.HasSuffix(modelPath, ".quant.json") {
		ov, err := quantize.LoadOverlayFile(modelPath)
		if err != nil {
			return nil, fmt.Errorf("load overlay: %w", err)
		}
		base := ov.Base
		if base == "" {
			base = "model.leaves.json"
		}
		overlayDir := filepath.Clean(filepath.Dir(modelPath))
		if filepath.IsAbs(base) {
			return nil, fmt.Errorf("invalid overlay base %q: absolute paths disallowed", base)
		}
		basePath := filepath.Clean(filepath.Join(overlayDir, base))
		rel, relErr := filepath.Rel(overlayDir, basePath)
		if relErr != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
			return nil, fmt.Errorf("invalid overlay base %q: escapes overlay directory", base)
		}
		realDir, dErr := filepath.EvalSymlinks(overlayDir)
		if dErr != nil {
			return nil, fmt.Errorf("resolve overlay dir %s: %w", overlayDir, dErr)
		}
		realBase, bErr := filepath.EvalSymlinks(basePath)
		if bErr != nil {
			return nil, fmt.Errorf("resolve overlay base %q: %w", base, bErr)
		}
		realRel, rErr := filepath.Rel(realDir, realBase)
		if rErr != nil || realRel == ".." || strings.HasPrefix(realRel, ".."+string(filepath.Separator)) || filepath.IsAbs(realRel) {
			return nil, fmt.Errorf("invalid overlay base %q: symlink escapes overlay directory", base)
		}
		ir, obj, fmtKind, err := leavesio.LoadModelIR(realBase)
		if err != nil {
			return nil, fmt.Errorf("load base model %s: %w", basePath, err)
		}
		res.Format = fmtKind
		res.FormatName = "leaves.quant.json"
		res.Objective = obj
		res.IR = ir
		res.QuantOverlay = &ov
		if ir != nil {
			res.CategoryMaps = ir.CategoryMaps
			res.FeatureNames = ir.FeatureNames
		}
		if needEnsemble {
			if ir == nil || ir.Forest == nil {
				return nil, fmt.Errorf("base model has no forest")
			}
			qf, err := quantize.FromOverlay(ir.Forest, ov)
			if err != nil {
				return nil, err
			}
			eng, err := quantize.NewEngine(qf, nil, tree.TransformRaw, 0)
			if err != nil {
				return nil, err
			}
			res.Ensemble = model.NewEnsemble(eng)
		}
		return res, nil
	}

	ir, obj, fmtKind, err := leavesio.LoadModelIR(modelPath)
	if err != nil {
		return nil, err
	}
	res.Format = fmtKind
	res.FormatName = leavesio.SupportOf(fmtKind).Name
	res.Objective = obj
	res.IR = ir
	if ir != nil {
		res.CategoryMaps = ir.CategoryMaps
		res.FeatureNames = ir.FeatureNames
	}
	if needEnsemble {
		var ens *model.Ensemble
		var eErr error
		if ir != nil && (ir.Forest != nil || ir.Linear != nil) {
			ens, eErr = model.NewEnsembleFromIRWithHint(ir, tree.ApplyTransformRaw, tree.TransformRaw, tree.BackendAuto, tree.WorkloadHint{})
		}
		if ens == nil || eErr != nil {
			ens, eErr = leavesio.LoadFromFile(modelPath, &leavesio.LoadOptions{LoadTransformation: false})
		}
		if eErr != nil {
			return nil, eErr
		}
		res.Ensemble = ens
	}
	return res, nil
}

// PublishOptions configures atomic staged artifact bundling and verification.
type PublishOptions struct {
	ModelPath   string
	OutDir      string
	Version     string
	Quantize    bool
	ExportXGB   bool
	ExportONNX  bool
	MetricsPath string
	DataPath    string
	ReproMode   string // "" | "ps1" | "sh" | "both"
	LabelCol    string
	DropCols    string
	NAPolicy    string
	CLIVersion  string
	ParityTol   float64 // Max abs diff allowed on XGB/ONNX smoke verification (default 1e-3)
}

// PublishReport summarizes staged publish manifest and generated commands.
type PublishReport struct {
	Manifest       map[string]any
	ReproduceCmd   string
	ReproduceArgs  []string
	Verification   map[string]any
	WrittenScripts []string
}

// Publish writes model artifacts into a sibling staging directory, runs full
// readback parity verification, and atomically commits to opts.OutDir.
func Publish(opts PublishOptions) (*PublishReport, error) {
	if opts.ModelPath == "" || opts.OutDir == "" {
		return nil, fmt.Errorf("artifact: model and out-dir required")
	}
	if opts.ParityTol <= 0 {
		opts.ParityTol = 1e-3
	}
	switch opts.ReproMode {
	case "", "ps1", "sh", "both":
	default:
		return nil, fmt.Errorf("invalid repro mode %q (want ps1|sh|both)", opts.ReproMode)
	}
	loaded, err := LoadModel(opts.ModelPath, false)
	if err != nil {
		return nil, fmt.Errorf("parse model: %w", err)
	}
	defer func() { _ = loaded.Close() }()
	ir, objective, format := loaded.IR, loaded.Objective, loaded.Format

	var metricsSnap map[string]any
	if opts.MetricsPath != "" {
		b, rerr := os.ReadFile(opts.MetricsPath)
		if rerr != nil {
			return nil, fmt.Errorf("read metrics %s: %w", opts.MetricsPath, rerr)
		}
		if err := json.Unmarshal(b, &metricsSnap); err != nil {
			return nil, fmt.Errorf("parse metrics %s: %w", opts.MetricsPath, err)
		}
	}

	effLabelCol := opts.LabelCol
	effDropCols := opts.DropCols
	effNAPolicy := opts.NAPolicy
	effNumTarget := 0
	effAutoEncode := false
	if metricsSnap != nil {
		if params, ok := metricsSnap["params"].(map[string]any); ok && params != nil {
			if effLabelCol == "" {
				if v, ok := params["label_col"].(string); ok {
					effLabelCol = v
				}
			}
			if effDropCols == "" {
				if v, ok := params["drop_cols"].(string); ok {
					effDropCols = v
				}
			}
			if effNAPolicy == "" {
				if v, ok := params["na_policy"].(string); ok {
					effNAPolicy = v
				}
			}
			if nt, ok := asFloat(params["num_target"]); ok && nt >= 2 {
				effNumTarget = int(nt)
			}
			if ae, ok := params["auto_encode"].(bool); ok && ae {
				effAutoEncode = true
			}
		}
	}
	if effNAPolicy == "" {
		effNAPolicy = "error"
	}

	reproArgs, reproCmd := BuildReproduceCommand(metricsSnap, opts.DataPath, objective)

	var reportOut *PublishReport
	err = fsatomic.StageDir(opts.OutDir, func(stageDir string) error {
		var files []map[string]any
		addFile := func(name, path string) error {
			sum, sz, serr := sha256File(path)
			if serr != nil {
				return serr
			}
			files = append(files, map[string]any{"name": name, "sha256": sum, "size": sz})
			return nil
		}

		mainName := "model.leaves.json"
		mainPath := filepath.Join(stageDir, mainName)
		if format == leavesio.FormatLeavesJSON && loaded.QuantOverlay == nil {
			raw, rerr := os.ReadFile(opts.ModelPath)
			if rerr != nil {
				return fmt.Errorf("read source model: %w", rerr)
			}
			if werr := fsatomic.WriteFileAtomic(mainPath, raw, 0o644); werr != nil {
				return fmt.Errorf("copy model: %w", werr)
			}
		} else {
			if serr := leavesio.SaveLeavesJSONFile(mainPath, ir, objective); serr != nil {
				return fmt.Errorf("save leaves.json from %s: %w", loaded.FormatName, serr)
			}
		}
		if err := addFile(mainName, mainPath); err != nil {
			return err
		}

		if opts.ExportXGB {
			xgbName := "model.xgb.json"
			xgbPath := filepath.Join(stageDir, xgbName)
			if err := leavesio.ExportXGBoostJSONFile(xgbPath, ir, objective); err != nil {
				return fmt.Errorf("export xgb: %w", err)
			}
			if err := addFile(xgbName, xgbPath); err != nil {
				return err
			}
		}
		if opts.ExportONNX {
			onnxName := "model.onnx"
			onnxPath := filepath.Join(stageDir, onnxName)
			if err := leavesio.ExportONNXFile(onnxPath, ir, objective); err != nil {
				return fmt.Errorf("export onnx: %w", err)
			}
			if err := addFile(onnxName, onnxPath); err != nil {
				return err
			}
		}
		if opts.Quantize && ir.Forest != nil {
			qf, qReport, qerr := buildQuantizeReport(ir.Forest, opts.DataPath, effNAPolicy, effNumTarget, effLabelCol, effDropCols, effAutoEncode, ir.CategoryMaps, ir.FeatureNames)
			if qerr != nil {
				return fmt.Errorf("quantize: %w", qerr)
			}
			quantName := "model.quant.json"
			quantPath := filepath.Join(stageDir, quantName)
			if err := quantize.SaveOverlayFile(quantPath, "model.leaves.json", qf); err != nil {
				return fmt.Errorf("save quant overlay: %w", err)
			}
			if err := addFile(quantName, quantPath); err != nil {
				return err
			}
			qRepPath := filepath.Join(stageDir, "quantize_report.json")
			if err := fsatomic.WriteJSONAtomic(qRepPath, qReport, 0o644); err != nil {
				return err
			}
			if err := addFile("quantize_report.json", qRepPath); err != nil {
				return err
			}
		}

		var writtenScripts []string
		if opts.ReproMode != "" {
			if len(reproArgs) == 0 {
				return fmt.Errorf("--emit-repro-script requires --metrics with params")
			}
			var serr error
			writtenScripts, serr = writeReproduceScripts(stageDir, opts.ReproMode, reproArgs)
			if serr != nil {
				return serr
			}
			for _, nm := range writtenScripts {
				if err := addFile(nm, filepath.Join(stageDir, nm)); err != nil {
					return err
				}
			}
		}

		verification, verr := verifyPublishedArtifacts(stageDir, mainPath, opts.ExportXGB, opts.ExportONNX, opts.Quantize && ir.Forest != nil, ir.NumFeatures, opts.ParityTol)
		if verr != nil {
			return fmt.Errorf("publish verification failed: %w", verr)
		}

		nTrees, nBoost := 0, 0
		if ir.Forest != nil {
			nTrees = len(ir.Forest.Trees)
			nBoost = ir.Forest.NEstimators()
		}
		cliVer := opts.CLIVersion
		if cliVer == "" {
			cliVer = "unknown"
		}
		manifest := map[string]any{
			"version":        opts.Version,
			"objective":      objective,
			"num_features":   ir.NumFeatures,
			"n_trees":        nTrees,
			"n_boost_rounds": nBoost,
			"base_learners":  nTrees,
			"files":          files,
			"metrics":        metricsSnap,
			"created_at":     time.Now().UTC().Format(time.RFC3339),
			"schema_version": 1,
			"leaves_cli":     cliVer,
			"verification":   verification,
			"publish_note":   "本地工件包；推送 registry/S3/镜像由用户 CI 完成（leaves 不内置 serving/registry）",
		}
		if reproCmd != "" {
			manifest["reproduce"] = reproCmd
		}
		if err := fsatomic.WriteJSONAtomic(filepath.Join(stageDir, "manifest.json"), manifest, 0o644); err != nil {
			return err
		}
		reportOut = &PublishReport{
			Manifest:       manifest,
			ReproduceCmd:   reproCmd,
			ReproduceArgs:  reproArgs,
			Verification:   verification,
			WrittenScripts: writtenScripts,
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return reportOut, nil
}

// BuildReproduceCommand builds injection-safe leaves train argument list and formatted command.
func BuildReproduceCommand(metricsSnap map[string]any, dataPath, objective string) (args []string, cmdLine string) {
	if metricsSnap == nil {
		return nil, ""
	}
	obj := objective
	if o, ok := metricsSnap["objective"].(string); ok && o != "" {
		obj = o
	}
	dataArg := dataPath
	if dataArg == "" {
		if d, ok := metricsSnap["data"].(string); ok && d != "" {
			dataArg = d
		} else {
			dataArg = "TRAIN.csv"
		}
	}
	cleanCLI := func(s string) string {
		return strings.NewReplacer("\r", "", "\n", "", "\x00", "").Replace(s)
	}
	dataArg = cleanCLI(dataArg)
	obj = cleanCLI(obj)
	formatCLIVal := func(v any) string {
		switch x := v.(type) {
		case float64:
			if !math.IsNaN(x) && !math.IsInf(x, 0) && math.Trunc(x) == x && math.Abs(x) < 1e15 {
				return strconv.FormatInt(int64(x), 10)
			}
			return strconv.FormatFloat(x, 'g', -1, 64)
		case int64:
			return strconv.FormatInt(x, 10)
		case int:
			return strconv.Itoa(x)
		default:
			return cleanCLI(fmt.Sprintf("%v", v))
		}
	}
	params, _ := metricsSnap["params"].(map[string]any)
	if params == nil {
		args = []string{"leaves", "train", "--data", dataArg, "--objective", obj, "--out-model", "model.leaves.json"}
		return args, fsatomic.FormatCommandPOSIX(args)
	}
	args = []string{"leaves", "train", "--data", dataArg, "--objective", obj}
	addVal := func(flagName, key string) {
		if v, ok := params[key]; ok && v != nil {
			args = append(args, "--"+flagName, formatCLIVal(v))
		}
	}
	addVal("rounds", "rounds")
	addVal("depth", "depth")
	addVal("lr", "lr")
	addVal("lambda", "lambda")
	addVal("min-child-weight", "min_child_weight")
	addVal("gamma", "gamma")
	addVal("max-bin", "max_bin")
	addVal("subsample", "subsample")
	addVal("colsample", "colsample")
	addVal("tree-method", "tree_method")
	addVal("seed", "seed")
	addVal("max-leaves", "max_leaves")
	addVal("num-target", "num_target")
	addVal("label-col", "label_col")
	addVal("drop-cols", "drop_cols")
	addVal("booster", "booster")
	addVal("rate-drop", "rate_drop")
	addVal("skip-drop", "skip_drop")
	addVal("monotone", "monotone")
	addVal("lr-decay", "lr_decay")
	addVal("batch-rows", "batch_rows")
	addVal("na-policy", "na_policy")
	addVal("weight-col", "weight_col")
	addVal("scale-pos-weight", "scale_pos_weight")
	addVal("tweedie-variance-power", "tweedie_variance_power")
	addVal("num-parallel-tree", "num_parallel_tree")
	if ae, ok := params["auto_encode"].(bool); ok && ae {
		args = append(args, "--auto-encode")
	}
	if mot, ok := params["multi_output_tree"].(bool); ok && mot {
		args = append(args, "--multi-output-tree")
	}
	if cv, ok := asFloat(params["cv_folds"]); ok && cv >= 2 {
		args = append(args, "--cv", strconv.Itoa(int(cv)))
		if es, ok := asFloat(params["early_stop"]); ok && es > 0 {
			args = append(args, "--early-stop", strconv.Itoa(int(es)))
		}
	} else {
		if vp, ok := params["val"].(string); ok && vp != "" {
			args = append(args, "--val", cleanCLI(vp))
		}
		if es, ok := asFloat(params["early_stop"]); ok && es > 0 {
			args = append(args, "--early-stop", strconv.Itoa(int(es)))
		}
	}
	if em, ok := params["eval_metric"].(string); ok && em != "" {
		args = append(args, "--eval-metric", cleanCLI(em))
	} else if em, ok := metricsSnap["metric"].(string); ok && em != "" {
		args = append(args, "--eval-metric", cleanCLI(em))
	}
	if nc, ok := asFloat(params["num_class"]); ok && nc >= 2 {
		args = append(args, "--num-class", strconv.Itoa(int(nc)))
	}
	if k, ok := asFloat(params["ndcg_k"]); ok && k > 0 {
		args = append(args, "--ndcg-k", strconv.Itoa(int(k)))
	}
	args = append(args, "--out-model", "model.leaves.json", "--metrics", "metrics.json")
	return args, fsatomic.FormatCommandPOSIX(args)
}

func writeReproduceScripts(outDir, mode string, reproArgs []string) ([]string, error) {
	var names []string
	if mode == "ps1" || mode == "both" {
		name := "reproduce.ps1"
		cmdLine := fsatomic.FormatCommandPowerShell(reproArgs)
		body := "# Generated by leaves publish --emit-repro-script\n" +
			"# Requires: leaves on PATH, or replace with: go run ./cmd/leaves ...\n" +
			"$ErrorActionPreference = 'Stop'\n" +
			cmdLine + "\n"
		if err := fsatomic.WriteFileAtomic(filepath.Join(outDir, name), []byte(body), 0o644); err != nil {
			return nil, fmt.Errorf("write %s: %w", name, err)
		}
		names = append(names, name)
	}
	if mode == "sh" || mode == "both" {
		name := "reproduce.sh"
		cmdLine := fsatomic.FormatCommandPOSIX(reproArgs)
		body := "#!/usr/bin/env bash\n" +
			"# Generated by leaves publish --emit-repro-script\n" +
			"# Requires: leaves on PATH, or replace with: go run ./cmd/leaves ...\n" +
			"set -euo pipefail\n" +
			cmdLine + "\n"
		if err := fsatomic.WriteFileAtomic(filepath.Join(outDir, name), []byte(body), 0o755); err != nil {
			return nil, fmt.Errorf("write %s: %w", name, err)
		}
		names = append(names, name)
	}
	return names, nil
}

func buildQuantizeReport(
	forest *tree.ForestIR,
	dataPath, naPolicy string,
	numTarget int,
	labelCol, dropCols string,
	autoEncode bool,
	catMaps map[string]map[string]float64,
	expectedFeats []string,
) (*quantize.QuantizedForest, map[string]any, error) {
	qf, err := quantize.QuantizeForest(forest, quantize.Config{})
	if err != nil {
		return nil, nil, err
	}
	report := map[string]any{
		"levels":            quantize.Levels,
		"num_features":      forest.NumFeatures,
		"max_threshold_err": qf.MaxThresholdQuantError(),
		"parity":            nil,
		"parity_note":       "未提供 --data，跳过 parity",
	}
	if dataPath == "" {
		return qf, report, nil
	}
	res, err := dataset.LoadMatrix(dataset.LoadOptions{
		Path:             dataPath,
		NAPolicy:         naPolicy,
		NumTarget:        numTarget,
		LabelCol:         labelCol,
		DropCols:         dropCols,
		AutoEncode:       autoEncode,
		CategoryMaps:     catMaps,
		ExpectedFeatures: expectedFeats,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("load --data for quantize parity: %w", err)
	}
	dm := res.Matrix
	n, cols := dm.NumRow(), dm.NumCol()
	if cols <= 0 || n <= 0 {
		return nil, nil, fmt.Errorf("empty dataset for quantize parity")
	}
	if n > 5000 {
		n = 5000
	}
	rows := make([][]float64, n)
	buf := make([]float64, cols)
	for i := 0; i < n; i++ {
		if err := dm.Row(i, buf); err != nil {
			return nil, nil, err
		}
		rCopy := make([]float64, cols)
		copy(rCopy, buf)
		rows[i] = rCopy
	}
	gate := quantize.DefaultGate()
	parityRes, err := quantize.CheckParityWithGate(forest, qf, rows, 0, gate)
	if err != nil {
		return nil, nil, fmt.Errorf("quantize parity check: %w", err)
	}
	pass := parityRes.Pass(gate)
	delete(report, "parity_note")
	report["parity"] = map[string]any{
		"samples":          parityRes.Samples,
		"max_margin_diff":  parityRes.MaxMarginDiff,
		"mean_margin_diff": parityRes.MeanMarginDiff,
		"failures":         parityRes.Failures,
		"pass":             pass,
	}
	if !pass {
		return nil, nil, fmt.Errorf("quantize parity gate failed: max_diff=%.6f > tol=%.6f (failures=%d)",
			parityRes.MaxMarginDiff, gate.MaxMarginDiff, parityRes.Failures)
	}
	return qf, report, nil
}

func verifyPublishedArtifacts(outDir, mainPath string, exportXGB, exportONNX, hasQuant bool, numFeatures int, parityTol float64) (map[string]any, error) {
	cols := numFeatures
	if cols <= 0 {
		cols = 1
	}
	const smokeRows = 4
	smokeVals := make([]float64, smokeRows*cols)
	for r := 0; r < smokeRows; r++ {
		for c := 0; c < cols; c++ {
			smokeVals[r*cols+c] = float64(r-1)*0.75 + float64(c)*0.25
		}
	}

	mainLM, err := LoadModel(mainPath, true)
	if err != nil {
		return nil, fmt.Errorf("reload main model: %w", err)
	}
	defer mainLM.Close()

	nc := mainLM.Ensemble.NOutputGroups()
	if nc < 1 {
		nc = 1
	}
	basePreds := make([]float64, smokeRows*nc)
	if err := mainLM.Ensemble.PredictDense(smokeVals, smokeRows, cols, basePreds, 0, 0); err != nil {
		return nil, fmt.Errorf("smoke predict main model: %w", err)
	}
	res := map[string]any{
		"verified":     true,
		"main_load_ok": true,
		"smoke_rows":   smokeRows,
		"num_features": cols,
	}

	checkArtifact := func(label, artifactPath string, tol float64) (float64, error) {
		lm, lerr := LoadModel(artifactPath, true)
		if lerr != nil {
			return 0, fmt.Errorf("reload exported %s: %w", label, lerr)
		}
		defer lm.Close()
		preds := make([]float64, smokeRows*nc)
		if perr := lm.Ensemble.PredictDense(smokeVals, smokeRows, cols, preds, 0, 0); perr != nil {
			return 0, fmt.Errorf("smoke predict exported %s: %w", label, perr)
		}
		mx := maxAbsDiff(basePreds, preds)
		if math.IsNaN(mx) || math.IsInf(mx, 0) || mx > tol {
			return mx, fmt.Errorf("%s parity max_diff=%v exceeds tolerance=%v", label, mx, tol)
		}
		return round4(mx), nil
	}

	if exportXGB {
		diff, err := checkArtifact("xgb", filepath.Join(outDir, "model.xgb.json"), parityTol)
		if err != nil {
			return nil, err
		}
		res["xgb_load_ok"] = true
		res["xgb_parity_max_diff"] = diff
	}
	if exportONNX {
		diff, err := checkArtifact("onnx", filepath.Join(outDir, "model.onnx"), parityTol)
		if err != nil {
			return nil, err
		}
		res["onnx_load_ok"] = true
		res["onnx_parity_max_diff"] = diff
	}
	if hasQuant {
		lm, lerr := LoadModel(filepath.Join(outDir, "model.quant.json"), true)
		if lerr != nil {
			return nil, fmt.Errorf("reload exported quant: %w", lerr)
		}
		defer lm.Close()
		preds := make([]float64, smokeRows*nc)
		if perr := lm.Ensemble.PredictDense(smokeVals, smokeRows, cols, preds, 0, 0); perr != nil {
			return nil, fmt.Errorf("smoke predict exported quant: %w", perr)
		}
		mx := maxAbsDiff(basePreds, preds)
		if math.IsNaN(mx) || math.IsInf(mx, 0) {
			return nil, fmt.Errorf("quant smoke prediction produced non-finite diff=%v", mx)
		}
		res["quant_load_ok"] = true
		res["quant_smoke_max_diff"] = round4(mx)
	}
	return res, nil
}

func maxAbsDiff(a, b []float64) float64 {
	var mx float64
	for i := range a {
		if i >= len(b) {
			break
		}
		d := math.Abs(a[i] - b[i])
		if math.IsNaN(d) || d > mx {
			mx = d
		}
	}
	return mx
}

func sha256File(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func asFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	default:
		return 0, false
	}
}
