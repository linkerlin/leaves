package handler

import (
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestFlattenRowsRejectsOversizedProduct(t *testing.T) {
	rows := [][]float64{{1}}
	_, err := flattenRows(rows, maxPredictFloats+1, maxPredictFloats)
	if err == nil {
		t.Fatal("expected the feature product to be rejected before allocation")
	}
}

func TestMatrixCapRejectsFlatProduct(t *testing.T) {
	if err := matrixWithinCap(4096, 257, maxPredictFloats); err == nil {
		t.Fatal("expected 4096*257 to exceed the prediction cap")
	}
	if err := matrixWithinCap(1, 8, maxPredictFloats); err != nil {
		t.Fatal(err)
	}
}

func TestLexicalWithinDoesNotWalk(t *testing.T) {
	base := filepath.Clean(filepath.FromSlash("/models"))
	if err := lexicalWithin(base, filepath.Join(base, "a.json")); err != nil {
		t.Fatal(err)
	}
	outside := filepath.Clean(filepath.FromSlash("/other/a.json"))
	if err := lexicalWithin(base, outside); err == nil {
		t.Fatal("expected a path outside the allow dir to be rejected")
	}
	if err := lexicalWithin(base, base); err == nil {
		t.Fatal("the allow dir itself is not a model file")
	}
	sibling := filepath.Clean(filepath.FromSlash("/models-evil/a.json"))
	if err := lexicalWithin(base, sibling); err == nil {
		t.Fatal("expected a prefixed sibling directory to be rejected")
	}
}

func TestLexicalWithinAcceptsVolumeRoot(t *testing.T) {
	root := string(filepath.Separator)
	inside := filepath.Join(root, "models", "a.json")
	if err := lexicalWithin(root, inside); err != nil {
		t.Fatal(err)
	}
	err := lexicalWithin(root, root)
	if err == nil {
		t.Fatal("expected the root directory itself to be rejected")
	}
	if strings.Contains(err.Error(), inside) {
		t.Fatalf("error discloses a resolved path: %v", err)
	}
}

func TestLexicalWithinKeepsTrailingBackslashInName(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("backslash is a path separator on windows")
	}
	base := "/var/models\\"
	if err := lexicalWithin(base, "/var/models\\/legit.json"); err != nil {
		t.Fatal(err)
	}
	err := lexicalWithin(base, "/var/models/secret.bin")
	if err == nil {
		t.Fatal("sibling directory was accepted after stripping a trailing backslash")
	}
	if strings.Contains(err.Error(), "secret.bin") || strings.Contains(err.Error(), "/var/models/") {
		t.Fatalf("error discloses the outside path: %v", err)
	}
}

func TestFlattenRowsChecksWidthBeforeAllocating(t *testing.T) {
	_, err := flattenRows([][]float64{{1, 2}}, 3, maxPredictFloats)
	if err == nil {
		t.Fatal("expected a row-width error")
	}
}
