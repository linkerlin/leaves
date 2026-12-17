package diag_test

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/linkerlin/leaves/v2/internal/diag"
	"github.com/linkerlin/leaves/v2/internal/evolve"
	leavesio "github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/tree"
)

func writeRoundsJSONL(t *testing.T, path string, items []string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(strings.Join(items, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestAnalyzeNegativeMetricOverfitting(t *testing.T) {
	dir := t.TempDir()
	metricsPath := filepath.Join(dir, "metrics.json")
	roundsPath := filepath.Join(dir, "rounds.jsonl")

	// Minimized negative metric (e.g., negative log-likelihood / custom cost):
	// BestVal = -10.0 at round 2 of 6, FinalVal = -9.5 -> degraded (+0.5 > 0.2), NOT improved!
	if err := os.WriteFile(metricsPath, []byte(`{
		"schema_version": 1,
		"objective": "survival:cox",
		"metric": "cox-nloglik",
		"maximize": false,
		"params": {"rounds": 600, "depth": 6, "lr": 0.015, "lambda": 1.0}
	}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var lines []string
	vals := []float64{-8.0, -10.0, -9.9, -9.8, -9.6, -9.5}
	for i, v := range vals {
		lines = append(lines, fmt.Sprintf(`{"round":%d,"lr":0.015,"train":-12.0,"val":%g}`, i, v))
	}
	writeRoundsJSONL(t, roundsPath, lines)

	rep, err := diag.Analyze(diag.AnalyzeOptions{
		MetricsPath: metricsPath,
		RoundsPath:  roundsPath,
	})
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if rep.Diagnosis != "overfitting" {
		t.Fatalf("expected overfitting on degraded negative minimized metric, got %q (best=%v final=%v)",
			rep.Diagnosis, rep.BestVal, rep.FinalVal)
	}
}

func TestAnalyzeZeroGainAndCapsUnderfitRounds(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "m.leaves.json")
	metricsPath := filepath.Join(dir, "metrics.json")
	roundsPath := filepath.Join(dir, "rounds.jsonl")

	// Build 2-feature tree that only ever splits feature 0 -> feature 1 has zero gain.
	t0 := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: 1<<1 | 1<<2 | 1<<3 | 1<<5, Left: 0, Right: 1},
	}, []float64{-1.0, 1.0}, nil, nil, 0)
	t0.SplitGain = []float64{5.0}
	ir := &model.ModelIR{
		Kind:             model.KindGBTree,
		NumFeatures:      2,
		NRawOutputGroups: 1,
		NOutputGroups:    1,
		FeatureNames:     []string{"f0", "unused_noise"},
		Forest: &tree.ForestIR{
			NumFeatures:     2,
			NumOutputGroups: 1,
			Trees:           []tree.TreeIR{*t0},
		},
	}
	if err := leavesio.SaveLeavesJSONFile(modelPath, ir, "reg:squarederror"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(metricsPath, []byte(`{
		"schema_version": 1,
		"objective": "reg:squarederror",
		"metric": "rmse",
		"maximize": false,
		"params": {"rounds": 800, "depth": 6, "lr": 0.1, "lambda": 1.0}
	}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var lines []string
	for i := 0; i < 6; i++ {
		lines = append(lines, fmt.Sprintf(`{"round":%d,"lr":0.1,"train":%g,"val":%g}`, i, 10.0-float64(i), 10.0-float64(i)))
	}
	writeRoundsJSONL(t, roundsPath, lines)

	rep, err := diag.Analyze(diag.AnalyzeOptions{
		ModelPath:   modelPath,
		MetricsPath: metricsPath,
		RoundsPath:  roundsPath,
	})
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if len(rep.ZeroGainFeatures) != 1 || rep.ZeroGainFeatures[0] != "unused_noise" {
		t.Fatalf("expected unused_noise zero-gain feature, got %v", rep.ZeroGainFeatures)
	}
	if rep.Diagnosis != "underfitting" {
		t.Fatalf("expected underfitting, got %q", rep.Diagnosis)
	}
	for i := 0; i+1 < len(rep.SuggestedCLIArgs); i++ {
		if rep.SuggestedCLIArgs[i] == "--rounds" && rep.SuggestedCLIArgs[i+1] != "1000" {
			t.Fatalf("expected --rounds capped at 1000, got %s", rep.SuggestedCLIArgs[i+1])
		}
	}
	_ = evolve.MetricsSchemaVersion
}
