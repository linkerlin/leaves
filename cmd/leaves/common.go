// Package main: leaves CLI 薄适配层共享别名与 IO 辅助。
package main

import (
	"encoding/json"
	"os"
	"path/filepath"

	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/internal/dataset"
	"github.com/linkerlin/leaves/v2/internal/evalcmp"
	"github.com/linkerlin/leaves/v2/internal/evolve"
	"github.com/linkerlin/leaves/v2/internal/fsatomic"
)

type (
	paramsRecord = evolve.ParamsRecord
	metricsDoc   = evolve.MetricsDoc
	runRecord    = evolve.RunRecord
)

const metricsSchemaVersion = evolve.MetricsSchemaVersion

func writeMetrics(path string, doc metricsDoc) error {
	if doc.SchemaVersion == 0 {
		doc.SchemaVersion = metricsSchemaVersion
	}
	return writeJSON(path, doc)
}

func writeJSON(path string, v any) error {
	if path == "" || path == "-" {
		b, err := json.MarshalIndent(v, "", "  ")
		if err != nil {
			return err
		}
		_, err = os.Stdout.Write(append(b, '\n'))
		return err
	}
	return fsatomic.WriteJSONAtomic(path, v, 0o644)
}

func writeRawTextOrStdout(path, content string) error {
	if len(content) == 0 || content[len(content)-1] != '\n' {
		content += "\n"
	}
	if path == "" || path == "-" {
		_, err := os.Stdout.WriteString(content)
		return err
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return fsatomic.WriteFileAtomic(path, []byte(content), 0o644)
}

func denseVals(dm data.Matrix) ([]float64, error)     { return dataset.DenseVals(dm) }
func featureNamesOf(dm data.Matrix) []string          { return dataset.FeatureNamesOf(dm) }
func isMulticlassObjective(obj string) bool           { return evalcmp.IsMulticlassObjective(obj) }
func sigmoid(x float64) float64                       { return evalcmp.Sigmoid(x) }
func softmaxRows(margins []float64, nc int) []float64 { return evalcmp.SoftmaxRows(margins, nc) }
func argmax(row []float64) int                        { return evalcmp.Argmax(row) }
func round4(v float64) float64                        { return evolve.Round4(v) }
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
