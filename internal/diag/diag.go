// Package diag performs holographic model, learning-curve, and dataset
// diagnostics to guide iterative hyperparameter mutations.
package diag

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"

	"github.com/linkerlin/leaves/v2/explain"
	"github.com/linkerlin/leaves/v2/internal/artifact"
	"github.com/linkerlin/leaves/v2/internal/dataset"
	"github.com/linkerlin/leaves/v2/internal/evolve"
)

type roundLogItem struct {
	Round int      `json:"round"`
	LR    float64  `json:"lr"`
	Train *float64 `json:"train"`
	Val   *float64 `json:"val"`
}

// AnalyzeOptions configures holographic ASI diagnostics.
type AnalyzeOptions struct {
	ModelPath   string
	RoundsPath  string
	MetricsPath string
	DataPath    string
	LabelCol    string
	DropCols    string
}

// TopFeature summarizes feature gain importance.
type TopFeature struct {
	Name    string  `json:"name"`
	Gain    float64 `json:"gain"`
	GainPct float64 `json:"gain_pct"`
}

// Report captures structured ASI diagnostic outputs and actionable mutation recommendations.
type Report struct {
	SchemaVersion           int          `json:"schema_version"`
	Diagnosis               string       `json:"diagnosis"`
	SecondaryDiagnoses      []string     `json:"secondary_diagnoses,omitempty"`
	Maximize                bool         `json:"maximize"`
	NRoundsLogged           int          `json:"n_rounds_logged"`
	BestRound               int          `json:"best_round"`
	BestVal                 float64      `json:"best_val"`
	FinalTrain              float64      `json:"final_train"`
	FinalVal                float64      `json:"final_val"`
	OverfitGap              float64      `json:"overfit_gap"`
	ZeroGainFeatures        []string     `json:"zero_gain_features,omitempty"`
	HasModel                bool         `json:"-"`
	TopFeatures             []TopFeature `json:"top_features,omitempty"`
	SuggestedDropCols       []string     `json:"suggested_drop_cols,omitempty"`
	SuggestedScalePosWeight float64      `json:"suggested_scale_pos_weight,omitempty"`
	DataWarnings            []string     `json:"data_warnings,omitempty"`
	ConstantFeatures        []string     `json:"constant_features,omitempty"`
	IDLikeColumns           []string     `json:"id_like_columns,omitempty"`
	CategoricalColumns      []string     `json:"categorical_columns,omitempty"`
	HasData                 bool         `json:"-"`
	SuggestedMutations      []string     `json:"suggested_mutations"`
	SuggestedCLIArgs        []string     `json:"suggested_cli_args"`
}

// ToMap converts Report into the backward-compatible CLI JSON map contract.
func (r *Report) ToMap() map[string]any {
	doc := map[string]any{
		"schema_version":      r.SchemaVersion,
		"diagnosis":           r.Diagnosis,
		"maximize":            r.Maximize,
		"n_rounds_logged":     r.NRoundsLogged,
		"best_round":          r.BestRound,
		"best_val":            r.BestVal,
		"final_train":         r.FinalTrain,
		"final_val":           r.FinalVal,
		"overfit_gap":         r.OverfitGap,
		"suggested_mutations": r.SuggestedMutations,
		"suggested_cli_args":  r.SuggestedCLIArgs,
	}
	if len(r.SecondaryDiagnoses) > 0 {
		doc["secondary_diagnoses"] = r.SecondaryDiagnoses
	}
	if r.HasModel {
		doc["zero_gain_features"] = r.ZeroGainFeatures
		doc["top_features"] = r.TopFeatures
	}
	if len(r.SuggestedDropCols) > 0 {
		doc["suggested_drop_cols"] = r.SuggestedDropCols
	}
	if r.HasData {
		doc["data_warnings"] = r.DataWarnings
		if len(r.ConstantFeatures) > 0 {
			doc["constant_features"] = r.ConstantFeatures
		}
		if len(r.IDLikeColumns) > 0 {
			doc["id_like_columns"] = r.IDLikeColumns
		}
		if len(r.CategoricalColumns) > 0 {
			doc["categorical_columns"] = r.CategoricalColumns
		}
		if r.SuggestedScalePosWeight > 0 {
			doc["suggested_scale_pos_weight"] = r.SuggestedScalePosWeight
		}
	}
	return doc
}

// Analyze runs learning-curve, feature-gain, and dataset quality diagnostics.
func Analyze(opts AnalyzeOptions) (*Report, error) {
	if opts.RoundsPath == "" && opts.MetricsPath == "" && opts.ModelPath == "" && opts.DataPath == "" {
		return nil, fmt.Errorf("diagnose requires at least one of model, rounds, metrics, or data")
	}

	var mdoc evolve.MetricsDoc
	hasMetrics := false
	if opts.MetricsPath != "" {
		b, err := os.ReadFile(opts.MetricsPath)
		if err != nil {
			return nil, &dataset.LoadError{Code: "data_load", Message: fmt.Sprintf("read --metrics: %v", err), Hint: "检查 metrics.json 路径", Cause: err}
		}
		if err := json.Unmarshal(b, &mdoc); err != nil {
			return nil, &dataset.LoadError{Code: "data_load", Message: fmt.Sprintf("parse --metrics: %v", err), Hint: "确认 JSON 格式有效", Cause: err}
		}
		hasMetrics = true
	}

	var items []roundLogItem
	if opts.RoundsPath != "" {
		f, err := os.Open(opts.RoundsPath)
		if err != nil {
			return nil, &dataset.LoadError{Code: "data_load", Message: fmt.Sprintf("open --rounds-log: %v", err), Hint: "检查 rounds.jsonl 路径（由 train --emit-rounds 生成）", Cause: err}
		}
		defer f.Close()
		sc := bufio.NewScanner(f)
		lineNo := 0
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			lineNo++
			var it roundLogItem
			if err := json.Unmarshal([]byte(line), &it); err != nil {
				return nil, &dataset.LoadError{Code: "data_load", Message: fmt.Sprintf("rounds.jsonl line %d invalid: %v", lineNo, err), Hint: "确认文件由 leaves train --emit-rounds 生成", Cause: err}
			}
			items = append(items, it)
		}
		if err := sc.Err(); err != nil {
			return nil, err
		}
	}

	maximize := mdoc.Maximize
	if !hasMetrics && len(items) >= 2 && items[0].Train != nil && items[len(items)-1].Train != nil {
		if *items[len(items)-1].Train > *items[0].Train {
			maximize = true
		}
	}

	rep := &Report{
		SchemaVersion: evolve.MetricsSchemaVersion,
		Diagnosis:     "healthy",
		Maximize:      maximize,
		NRoundsLogged: len(items),
	}

	if len(items) > 0 {
		last := items[len(items)-1]
		if last.Train != nil {
			rep.FinalTrain = *last.Train
		}
		bestIdx, signFlips := -1, 0
		prevDelta := 0.0
		hasVal := false
		for i, it := range items {
			if it.Val == nil {
				continue
			}
			hasVal = true
			v := *it.Val
			rep.FinalVal = v
			if bestIdx < 0 {
				bestIdx = i
				rep.BestVal = v
				rep.BestRound = it.Round + 1
			} else if (!maximize && v < rep.BestVal) || (maximize && v > rep.BestVal) {
				bestIdx = i
				rep.BestVal = v
				rep.BestRound = it.Round + 1
			}
			if i > 0 && items[i-1].Val != nil {
				d := v - *items[i-1].Val
				if prevDelta != 0 && ((d > 0 && prevDelta < 0) || (d < 0 && prevDelta > 0)) {
					signFlips++
				}
				if d != 0 {
					prevDelta = d
				}
			}
		}

		if hasVal {
			if maximize {
				rep.OverfitGap = rep.FinalTrain - rep.FinalVal
			} else {
				rep.OverfitGap = rep.FinalVal - rep.FinalTrain
			}
			scale := math.Max(math.Abs(rep.BestVal), 1e-12)
			valDegraded := (!maximize && rep.FinalVal > rep.BestVal+0.02*scale) || (maximize && rep.FinalVal < rep.BestVal-0.02*scale)
			earlyPeak := rep.BestRound > 0 && rep.BestRound <= (len(items)*2)/3
			switch {
			case earlyPeak && (valDegraded || rep.OverfitGap > math.Abs(rep.BestVal)*0.15):
				rep.Diagnosis = "overfitting"
				rep.SuggestedMutations = []string{
					fmt.Sprintf("enable --early-stop (peak at round %d of %d)", rep.BestRound, len(items)),
					"reduce --depth (e.g. -1 or -2) or increase --min-child-weight / --lambda",
					"set --subsample 0.8 --colsample 0.8",
				}
			case len(items) >= 6 && signFlips >= (len(items)*2)/3:
				rep.Diagnosis = "oscillating"
				rep.SuggestedMutations = []string{
					"reduce --lr (e.g. halve learning rate) and increase --rounds proportionally",
					"increase --min-child-weight to stabilize leaf weights",
				}
			case rep.BestRound >= len(items)-1 && rep.OverfitGap < math.Abs(rep.BestVal)*0.05:
				rep.Diagnosis = "underfitting"
				rep.SuggestedMutations = []string{
					"increase --rounds (model still improving at final round)",
					"increase --depth or reduce --lambda / --min-child-weight",
				}
			}
		} else if len(items) >= 4 && items[0].Train != nil && last.Train != nil {
			initT := *items[0].Train
			relImp := math.Abs(rep.FinalTrain-initT) / math.Max(math.Abs(initT), 1e-9)
			if relImp < 0.01 {
				rep.Diagnosis = "underfitting"
				rep.SuggestedMutations = []string{
					"increase --lr or --depth (training metric barely moved)",
					"check feature quality with leaves sniff",
				}
			}
		}
	}

	if hasMetrics && rep.Diagnosis == "healthy" {
		if mdoc.BestRound > 0 && mdoc.StoppedRound > mdoc.BestRound {
			rep.Diagnosis = "overfitting"
			rep.BestRound = mdoc.BestRound
			rep.SuggestedMutations = []string{
				fmt.Sprintf("use best_round=%d for full-data finalization", mdoc.BestRound),
				"increase regularization (--lambda, --min-child-weight) or lower --depth",
			}
		} else if mdoc.CVFolds >= 2 && mdoc.CVMean != 0 && mdoc.CVStd/math.Max(math.Abs(mdoc.CVMean), 1e-9) > 0.15 {
			rep.Diagnosis = "high_variance"
			rep.SuggestedMutations = []string{
				"high fold variance (cv_std / cv_mean > 15%): lower --depth or increase --min-child-weight",
				"use leaves runs pareto for fold-level non-dominated parent selection",
			}
		}
	}

	rep.SuggestedCLIArgs = buildDiagnoseCLIArgs(rep.Diagnosis, rep.BestRound, mdoc.Params)

	dropSet := map[string]bool{}
	addDropCol := func(c string) {
		c = strings.TrimSpace(c)
		if c == "" || dropSet[c] {
			return
		}
		dropSet[c] = true
		rep.SuggestedDropCols = append(rep.SuggestedDropCols, c)
	}

	var sniffFeatureNames []string
	if opts.DataPath != "" {
		rep.HasData = true
		effLabel := opts.LabelCol
		effDrops := opts.DropCols
		if hasMetrics && mdoc.Params != nil {
			if effLabel == "" {
				effLabel = mdoc.Params.LabelCol
			}
			if effDrops == "" {
				effDrops = mdoc.Params.DropCols
			}
		}
		srep, err := dataset.BuildSniffReport(opts.DataPath, "nan", effLabel, effDrops, true)
		if err != nil {
			return nil, err
		}
		if fn, ok := srep["feature_names"].([]string); ok {
			sniffFeatureNames = fn
		}
		if ids, ok := srep["id_like_columns"].([]string); ok {
			rep.IDLikeColumns = ids
		}
		if cats, ok := srep["categorical_columns"].([]string); ok {
			rep.CategoricalColumns = cats
		}
		if sdrops, ok := srep["suggested_drop_cols"].([]string); ok {
			for _, c := range sdrops {
				addDropCol(c)
			}
		}
		if dq, ok := srep["data_quality"].(map[string]any); ok && dq != nil {
			if w, ok := dq["warnings"].([]string); ok {
				rep.DataWarnings = w
			}
			if cf, ok := dq["constant_features"].([]string); ok {
				rep.ConstantFeatures = cf
				for _, c := range cf {
					addDropCol(c)
				}
			}
			if nCells, ok := dq["nan_cells"].(int); ok && nCells > 0 {
				rep.SuggestedMutations = append(rep.SuggestedMutations, fmt.Sprintf("data contains %d missing cells: pass --na-policy nan or --na-policy skip-row", nCells))
				if !hasMetrics || mdoc.Params == nil || mdoc.Params.NAPolicy == "" || mdoc.Params.NAPolicy == "error" {
					rep.SuggestedCLIArgs = append(rep.SuggestedCLIArgs, "--na-policy", "nan")
				}
			}
			if posRatio, ok := asFloat(dq["label_pos_ratio"]); ok && posRatio > 0 && posRatio < 1 {
				if posRatio < 0.25 || posRatio > 0.75 {
					spw := math.Round(((1.0-posRatio)/posRatio)*100) / 100
					if spw > 0 && spw != 1.0 {
						rep.SuggestedScalePosWeight = spw
						rep.SuggestedMutations = append(rep.SuggestedMutations, fmt.Sprintf("imbalanced binary label (pos_ratio=%.3f): pass --scale-pos-weight %.2f", posRatio, spw))
						if !hasMetrics || mdoc.Params == nil || mdoc.Params.ScalePosWeight <= 0 {
							rep.SuggestedCLIArgs = append(rep.SuggestedCLIArgs, "--scale-pos-weight", strconv.FormatFloat(spw, 'f', -1, 64))
						}
					}
				}
			}
		}
		if len(rep.CategoricalColumns) > 0 {
			rep.SuggestedMutations = append(rep.SuggestedMutations, fmt.Sprintf("categorical columns detected (%s): pass --auto-encode", strings.Join(rep.CategoricalColumns, ",")))
			if !hasMetrics || mdoc.Params == nil || !mdoc.Params.AutoEncode {
				rep.SuggestedCLIArgs = append(rep.SuggestedCLIArgs, "--auto-encode")
			}
		}
	}

	if opts.ModelPath != "" {
		rep.HasModel = true
		lm, err := artifact.LoadModel(opts.ModelPath, false)
		if err != nil {
			return nil, fmt.Errorf("load model %s: %w", opts.ModelPath, err)
		}
		defer func() { _ = lm.Close() }()
		if lm.IR != nil && lm.IR.Forest != nil {
			names := lm.IR.FeatureNames
			if len(names) == 0 && len(sniffFeatureNames) > 0 {
				names = sniffFeatureNames
			}
			fi := explain.ComputeImportance(lm.IR.Forest, explain.ImportanceGain, names)
			if fi != nil {
				totalGain := 0.0
				for _, s := range fi.Scores {
					totalGain += s
				}
				ranked := make([]TopFeature, 0, len(fi.Scores))
				for i, s := range fi.Scores {
					nm := fi.Names[i]
					if s <= 0 {
						rep.ZeroGainFeatures = append(rep.ZeroGainFeatures, nm)
						addDropCol(nm)
					}
					pct := 0.0
					if totalGain > 0 {
						pct = s / totalGain
					}
					ranked = append(ranked, TopFeature{Name: nm, Gain: s, GainPct: pct})
				}
				sort.SliceStable(ranked, func(i, j int) bool {
					return ranked[i].Gain > ranked[j].Gain
				})
				limit := len(ranked)
				if limit > 10 {
					limit = 10
				}
				rep.TopFeatures = ranked[:limit]
			}
		}
		if len(rep.ZeroGainFeatures) > 0 {
			if rep.Diagnosis == "healthy" {
				rep.Diagnosis = "feature_noise"
			} else {
				rep.SecondaryDiagnoses = append(rep.SecondaryDiagnoses, "feature_noise")
			}
			rep.SuggestedMutations = append(rep.SuggestedMutations, fmt.Sprintf("zero-gain features detected (%s): prune with --drop-cols %s",
				strings.Join(rep.ZeroGainFeatures, ","), strings.Join(rep.SuggestedDropCols, ",")))
		}
	}

	if len(rep.SuggestedDropCols) > 0 {
		rep.SuggestedCLIArgs = append(rep.SuggestedCLIArgs, "--drop-cols", strings.Join(rep.SuggestedDropCols, ","))
	}
	if len(rep.SuggestedMutations) == 0 {
		rep.SuggestedMutations = []string{"curve is healthy; proceed to fine-tune around current parent or publish"}
	}
	return rep, nil
}

const maxDiagRounds = 1000

func clampDiagRounds(r int) int {
	if r < 50 {
		return 50
	}
	if r > maxDiagRounds {
		return maxDiagRounds
	}
	return r
}

func buildDiagnoseCLIArgs(diagnosis string, bestRound int, p *evolve.ParamsRecord) []string {
	var args []string
	switch diagnosis {
	case "overfitting":
		if bestRound > 0 && (p == nil || p.EarlyStop <= 0) {
			args = append(args, "--early-stop", "20")
		}
		newDepth := 4
		newLambda := 3.0
		if p != nil {
			if p.Depth > 2 {
				newDepth = p.Depth - 1
			} else {
				newDepth = p.Depth
			}
			if p.Lambda >= 1.0 {
				newLambda = p.Lambda * 2.0
			}
		}
		args = append(args, "--depth", strconv.Itoa(newDepth), "--lambda", strconv.FormatFloat(newLambda, 'f', -1, 64))
		if p == nil || p.Subsample >= 1.0 {
			args = append(args, "--subsample", "0.8", "--colsample", "0.8")
		}
	case "underfitting":
		newDepth := 8
		newRounds := 100
		if p != nil {
			newDepth = p.Depth + 2
			if newDepth > 12 {
				newDepth = 12
			}
			newRounds = clampDiagRounds(p.Rounds * 2)
		}
		args = append(args, "--depth", strconv.Itoa(newDepth), "--rounds", strconv.Itoa(newRounds))
	case "oscillating":
		newLR := 0.05
		newRounds := 100
		if p != nil {
			if p.LR > 0 {
				newLR = math.Max(0.01, p.LR*0.5)
			}
			newRounds = clampDiagRounds(p.Rounds * 2)
		}
		args = append(args, "--lr", strconv.FormatFloat(newLR, 'f', -1, 64), "--rounds", strconv.Itoa(newRounds))
	case "high_variance":
		newDepth := 4
		newMCW := 5.0
		if p != nil && p.Depth > 3 {
			newDepth = p.Depth - 2
		}
		if p != nil && p.MinChildWeight >= 1.0 {
			newMCW = p.MinChildWeight * 2.0
		}
		args = append(args, "--depth", strconv.Itoa(newDepth), "--min-child-weight", strconv.FormatFloat(newMCW, 'f', -1, 64))
	}
	return args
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
