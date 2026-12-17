package artifact_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/linkerlin/leaves/v2/internal/artifact"
	leavesio "github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/model"
	"github.com/linkerlin/leaves/v2/tree"
)

func saveFixtureModel(t *testing.T, path string) {
	t.Helper()
	t0 := tree.BuildTreeIR([]tree.LgNodeData{
		{Feature: 0, Threshold: 0.5, Flags: 1<<1 | 1<<2 | 1<<3 | 1<<5, Left: 0, Right: 1},
	}, []float64{-1.0, 1.0}, nil, nil, 0)
	t0.SplitStrictLess = false
	ir := &model.ModelIR{
		Kind:             model.KindGBTree,
		NumFeatures:      2,
		NRawOutputGroups: 1,
		NOutputGroups:    1,
		FeatureNames:     []string{"f0", "f1"},
		Forest: &tree.ForestIR{
			NumFeatures:     2,
			NumOutputGroups: 1,
			Trees:           []tree.TreeIR{*t0},
		},
	}
	if err := leavesio.SaveLeavesJSONFile(path, ir, "reg:squarederror"); err != nil {
		t.Fatalf("SaveLeavesJSONFile: %v", err)
	}
}

func TestStagedPublishPreservesExistingDirOnFailure(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "m.leaves.json")
	saveFixtureModel(t, modelPath)

	outDir := filepath.Join(dir, "published")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatal(err)
	}
	sentinelPath := filepath.Join(outDir, "sentinel.txt")
	if err := os.WriteFile(sentinelPath, []byte("keep-intact"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Missing --data CSV path inside Quantize parity check must abort publish cleanly
	// without overwriting or deleting the pre-existing outDir.
	_, err := artifact.Publish(artifact.PublishOptions{
		ModelPath:  modelPath,
		OutDir:     outDir,
		Version:    "1.0.0",
		Quantize:   true,
		DataPath:   filepath.Join(dir, "does_not_exist.csv"),
		ExportXGB:  true,
		ExportONNX: true,
		CLIVersion: "test",
	})
	if err == nil {
		t.Fatal("expected Publish error when quantize --data does not exist")
	}

	got, rerr := os.ReadFile(sentinelPath)
	if rerr != nil || string(got) != "keep-intact" {
		t.Fatalf("expected existing outDir sentinel preserved on failed publish, got %q err=%v", string(got), rerr)
	}
	if _, statErr := os.Stat(filepath.Join(outDir, "manifest.json")); !os.IsNotExist(statErr) {
		t.Fatalf("did not expect partial manifest.json in outDir after failed staged publish")
	}
}

func TestPublishReproScriptsQuoteMetacharactersSafely(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "m.leaves.json")
	saveFixtureModel(t, modelPath)

	metricsPath := filepath.Join(dir, "metrics.json")
	if err := os.WriteFile(metricsPath, []byte(`{"objective":"reg:squarederror","params":{"rounds":10,"drop_cols":"id,ts"}}`), 0o644); err != nil {
		t.Fatal(err)
	}

	// Tricky path with space, single quote, and shell command-substitution characters.
	nastyDataPath := filepath.Join(dir, `tricky 'data' $(whoami) `+"`id`.csv")
	outDir := filepath.Join(dir, "bundle")

	rep, err := artifact.Publish(artifact.PublishOptions{
		ModelPath:   modelPath,
		OutDir:      outDir,
		Version:     "1.2.3",
		MetricsPath: metricsPath,
		DataPath:    nastyDataPath,
		ReproMode:   "both",
		CLIVersion:  "v2.test",
	})
	if err != nil {
		t.Fatalf("Publish: %v", err)
	}
	if len(rep.WrittenScripts) != 2 {
		t.Fatalf("expected both reproduce.ps1 and reproduce.sh, got %v", rep.WrittenScripts)
	}

	shRaw, err := os.ReadFile(filepath.Join(outDir, "reproduce.sh"))
	if err != nil {
		t.Fatal(err)
	}
	sh := string(shRaw)
	if !strings.Contains(sh, `'\''`) {
		t.Fatalf("expected POSIX single-quote escaping in reproduce.sh, got:\n%s", sh)
	}

	ps1Raw, err := os.ReadFile(filepath.Join(outDir, "reproduce.ps1"))
	if err != nil {
		t.Fatal(err)
	}
	ps1 := string(ps1Raw)
	if !strings.Contains(ps1, `''data''`) {
		t.Fatalf("expected PowerShell doubled single-quote escaping in reproduce.ps1, got:\n%s", ps1)
	}
}

func TestPublishFromQuantOverlayPreservesLeavesBaseModel(t *testing.T) {
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.leaves.json")
	saveFixtureModel(t, basePath)

	lm, err := artifact.LoadModel(basePath, false)
	if err != nil {
		t.Fatalf("LoadModel base: %v", err)
	}
	defer func() { _ = lm.Close() }()

	// Build a quant overlay referencing base.leaves.json and publish from the overlay.
	outDir := filepath.Join(dir, "pub_from_quant")
	// First publish with Quantize:true to produce valid model.quant.json alongside model.leaves.json.
	preDir := filepath.Join(dir, "pre")
	if _, err := artifact.Publish(artifact.PublishOptions{
		ModelPath:  basePath,
		OutDir:     preDir,
		Version:    "1.0.0",
		Quantize:   true,
		CLIVersion: "test",
	}); err != nil {
		t.Fatalf("pre Publish: %v", err)
	}
	ovPath := filepath.Join(preDir, "model.quant.json")
	if _, err := artifact.Publish(artifact.PublishOptions{
		ModelPath:  ovPath,
		OutDir:     outDir,
		Version:    "1.0.1",
		Quantize:   true,
		CLIVersion: "test",
	}); err != nil {
		t.Fatalf("Publish from overlay: %v", err)
	}
	// Reload published model.leaves.json directly to ensure overlay bytes did NOT overwrite it.
	reloaded, err := artifact.LoadModel(filepath.Join(outDir, "model.leaves.json"), true)
	if err != nil {
		t.Fatalf("reload published model.leaves.json: %v", err)
	}
	defer func() { _ = reloaded.Close() }()
	if reloaded.QuantOverlay != nil || reloaded.FormatName == "leaves.quant.json" {
		t.Fatalf("published model.leaves.json was corrupted with quant overlay")
	}
}

func TestLoadModelRejectsSymlinkEscapeOverlay(t *testing.T) {
	outside := t.TempDir()
	outsideModel := filepath.Join(outside, "escape.leaves.json")
	saveFixtureModel(t, outsideModel)

	overlayDir := t.TempDir()
	linkPath := filepath.Join(overlayDir, "link.leaves.json")
	if err := os.Symlink(outsideModel, linkPath); err != nil {
		t.Skipf("os.Symlink unavailable on host: %v", err)
	}
	ovPath := filepath.Join(overlayDir, "evil.quant.json")
	if err := os.WriteFile(ovPath, []byte(`{"leaves_quant_version":1,"base":"link.leaves.json","levels":256,"trees":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := artifact.LoadModel(ovPath, false); err == nil {
		t.Fatal("expected symlink escape error in LoadModel")
	}
}
