package main

import (
	"encoding/csv"
	"errors"
	"flag"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSchemaMatchesRealFlags(t *testing.T) {
	out := filepath.Join(t.TempDir(), "schema.json")
	if err := cmdSchema([]string{"--metrics", out}); err != nil {
		t.Fatalf("cmdSchema: %v", err)
	}
	var doc map[string]any
	mustJSON(t, out, &doc)
	cmds, ok := doc["commands"].(map[string]any)
	if !ok {
		t.Fatalf("missing commands map: %+v", doc)
	}

	singleSetCommands := map[string]*flag.FlagSet{
		"sniff":    fsOnly(newSniffFlags),
		"split":    fsOnly(newSplitFlags),
		"train":    fsOnly(newTrainFlags),
		"autotune": fsOnly(newAutotuneFlags),
		"diagnose": fsOnly(newDiagnoseFlags),
		"eval":     fsOnly(newEvalFlags),
		"compare":  fsOnly(newCompareFlags),
		"predict":  fsOnly(newPredictFlags),
		"inspect":  fsOnly(newInspectFlags),
		"explain":  fsOnly(newExplainFlags),
		"publish":  fsOnly(newPublishFlags),
		"schema":   fsOnly(newSchemaFlags),
	}
	for name, fs := range singleSetCommands {
		spec, ok := cmds[name].(map[string]any)
		if !ok {
			t.Fatalf("schema missing command %q", name)
		}
		listed := map[string]bool{}
		if req, ok := spec["required_args"].([]any); ok {
			for _, r := range req {
				for _, tok := range strings.Fields(strings.NewReplacer("(", " ", ")", " ", "/", " ", ",", " ").Replace(r.(string))) {
					if strings.HasPrefix(tok, "--") {
						listed[strings.TrimPrefix(tok, "--")] = true
					}
				}
			}
		}
		if opt, ok := spec["optional_args"].([]any); ok {
			for _, o := range opt {
				listed[strings.TrimPrefix(o.(string), "--")] = true
			}
		}
		fs.VisitAll(func(fl *flag.Flag) {
			if !listed[fl.Name] {
				t.Errorf("command %q schema missing real flag --%s", name, fl.Name)
			}
		})
	}
}

func TestEvalWeightColChangesMetric(t *testing.T) {
	dir := t.TempDir()
	// 4 rows: row 3 has weight=100 vs others weight=1, shifting weighted RMSE significantly.
	dataPath := filepath.Join(dir, "weighted.csv")
	writeCSV(t, dataPath, "x0,x1,w,label", []string{
		"0.0,0.0,1.0,0.0",
		"1.0,0.0,1.0,1.0",
		"2.0,0.0,1.0,2.0",
		"3.0,0.0,1.0,3.0",
		"3.0,1.0,100.0,10.0",
		"0.0,1.0,1.0,0.0",
	})

	modelPath := filepath.Join(dir, "m.leaves.json")
	if err := cmdTrain([]string{
		"--data", dataPath,
		"--objective", "reg:squarederror",
		"--weight-col", "w",
		"--rounds", "5", "--depth", "2",
		"--out-model", modelPath,
	}); err != nil {
		t.Fatalf("train: %v", err)
	}

	evalUnw := filepath.Join(dir, "unw.json")
	if err := cmdEval([]string{
		"--model", modelPath, "--data", dataPath,
		"--drop-cols", "w", "--metrics", evalUnw,
	}); err != nil {
		t.Fatalf("eval unweighted: %v", err)
	}
	evalW := filepath.Join(dir, "w.json")
	if err := cmdEval([]string{
		"--model", modelPath, "--data", dataPath,
		"--weight-col", "w", "--metrics", evalW,
	}); err != nil {
		t.Fatalf("eval weighted: %v", err)
	}

	var uDoc, wDoc metricsDoc
	mustJSON(t, evalUnw, &uDoc)
	mustJSON(t, evalW, &wDoc)
	if math.IsNaN(uDoc.Value) || math.IsNaN(wDoc.Value) {
		t.Fatalf("unexpected NaN metrics: unweighted=%v weighted=%v", uDoc.Value, wDoc.Value)
	}
	if math.Abs(uDoc.Value-wDoc.Value) < 1e-4 {
		t.Fatalf("expected --weight-col to change eval RMSE, got unweighted=%g weighted=%g", uDoc.Value, wDoc.Value)
	}
}

func TestPredictCSVQuotesSpecialIDs(t *testing.T) {
	dir := t.TempDir()
	trPath := filepath.Join(dir, "tr.csv")
	writeCSV(t, trPath, `uid,x0,x1,label`, []string{
		`"plain_1",0.1,0.2,1.0`,
		`"user, ""quoted"" 2",0.8,0.9,5.0`,
		`"id,with,commas",0.4,0.5,3.0`,
		`"row4",0.2,0.1,1.2`,
	})
	modelPath := filepath.Join(dir, "m.leaves.json")
	if err := cmdTrain([]string{
		"--data", trPath,
		"--objective", "reg:squarederror",
		"--drop-cols", "uid",
		"--rounds", "5", "--depth", "2",
		"--out-model", modelPath,
	}); err != nil {
		t.Fatalf("train: %v", err)
	}

	outCSV := filepath.Join(dir, "pred.csv")
	if err := cmdPredict([]string{
		"--model", modelPath,
		"--data", trPath,
		"--id-col", "uid",
		"--format", "csv",
		"--out", outCSV,
	}); err != nil {
		t.Fatalf("predict csv: %v", err)
	}

	f, err := os.Open(outCSV)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	recs, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatalf("valid RFC-4180 CSV expected, got read error: %v", err)
	}
	if len(recs) != 5 || len(recs[0]) != 2 || recs[0][0] != "uid" {
		t.Fatalf("unexpected CSV header/rows: %+v", recs)
	}
	if recs[2][0] != `user, "quoted" 2` || recs[3][0] != `id,with,commas` {
		t.Fatalf("ID column unquoting mismatch: row2=%q row3=%q", recs[2][0], recs[3][0])
	}
}

func TestAutotuneResumeAndMaxDurationAndPriors(t *testing.T) {
	dir := t.TempDir()
	dataPath := filepath.Join(dir, "reg.csv")
	writeCSV(t, dataPath, "x0,x1,label", []string{
		"0.1,0.2,0.5", "0.2,0.4,0.8", "0.3,0.6,1.1", "0.4,0.8,1.4",
		"0.5,1.0,1.7", "0.6,1.2,2.0", "0.7,1.4,2.3", "0.8,1.6,2.6",
		"0.9,1.8,2.9", "1.0,2.0,3.2", "1.1,2.2,3.5", "1.2,2.4,3.8",
	})

	// Seed a cross-task lesson store and point LEAVES_LESSONS_PATH to it.
	lessonsPath := filepath.Join(dir, "lessons.jsonl")
	t.Setenv("LEAVES_LESSONS_PATH", lessonsPath)
	if err := cmdLessons([]string{
		"add", "--task", "reg", "--lesson", "Use depth=3, lr=0.2, lambda=2.5 on reg",
	}); err != nil {
		t.Fatalf("lessons add: %v", err)
	}

	outDir := filepath.Join(dir, "auto")
	rep1Path := filepath.Join(dir, "rep1.json")
	if err := cmdAutotune([]string{
		"--data", dataPath, "--cv", "3", "--budget", "2", "--rounds", "8",
		"--out-dir", outDir, "--metrics", rep1Path,
	}); err != nil {
		t.Fatalf("autotune initial: %v", err)
	}
	var rep1 map[string]any
	mustJSON(t, rep1Path, &rep1)
	if intFrom(rep1["runs_executed"]) < 2 {
		t.Fatalf("expected >=2 runs executed, got %v", rep1["runs_executed"])
	}

	// Resume with higher budget and bounded max-duration.
	rep2Path := filepath.Join(dir, "rep2.json")
	if err := cmdAutotune([]string{
		"--data", dataPath, "--cv", "3", "--budget", "4", "--rounds", "8",
		"--resume", "--max-duration", "30s",
		"--out-dir", outDir, "--metrics", rep2Path,
	}); err != nil {
		t.Fatalf("autotune resume: %v", err)
	}
	var rep2 map[string]any
	mustJSON(t, rep2Path, &rep2)
	if rep2["resumed"] != true {
		t.Fatalf("expected resumed=true in report, got %v", rep2["resumed"])
	}
	if intFrom(rep2["runs_executed"]) < 3 {
		t.Fatalf("expected resumed budget expansion >=3 runs, got %v", rep2["runs_executed"])
	}
}

func TestExplainEmptyDataGuard(t *testing.T) {
	dir := t.TempDir()
	trPath := filepath.Join(dir, "tr.csv")
	writeCSV(t, trPath, "x0,x1,label", []string{
		"0.1,0.2,1.0", "0.3,0.4,2.0", "0.5,0.6,3.0", "0.7,0.8,4.0",
	})
	modelPath := filepath.Join(dir, "m.leaves.json")
	if err := cmdTrain([]string{
		"--data", trPath, "--objective", "reg:squarederror",
		"--rounds", "3", "--depth", "2", "--out-model", modelPath,
	}); err != nil {
		t.Fatalf("train: %v", err)
	}

	emptyPath := filepath.Join(dir, "empty.csv")
	if err := os.WriteFile(emptyPath, []byte("x0,x1,label\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := cmdExplain([]string{"--model", modelPath, "--type", "shap", "--data", emptyPath}); err == nil {
		t.Fatal("expected clean error on empty SHAP dataset")
	}
	if err := cmdExplain([]string{"--model", modelPath, "--type", "interaction", "--data", emptyPath}); err == nil {
		t.Fatal("expected clean error on empty interaction dataset")
	}
}

func TestVersionDocRespectsInjectedLdflags(t *testing.T) {
	origV, origC, origD := Version, Commit, BuildDate
	t.Cleanup(func() {
		Version, Commit, BuildDate = origV, origC, origD
	})
	Version = "v2.9.0-test"
	Commit = "deadbeef1234"
	BuildDate = "2026-12-16T00:00:00Z"

	doc := buildVersionDoc()
	if doc["version"] != Version || doc["commit"] != Commit || doc["build_date"] != BuildDate {
		t.Fatalf("buildVersionDoc mismatch: %+v", doc)
	}
	if lbl := cliVersionLabel(); lbl != "v2.9.0-test+deadbeef" {
		t.Fatalf("unexpected cliVersionLabel: %q", lbl)
	}
}

func TestCLIValidationHardening(t *testing.T) {
	dir := t.TempDir()
	dataPath := filepath.Join(dir, "bin.csv")
	writeCSV(t, dataPath, "x0,x1,label", []string{
		"0.1,0.2,0", "0.2,0.3,0", "0.8,0.9,1", "0.9,0.7,1",
		"0.15,0.25,0", "0.85,0.95,1",
	})

	// 1. Positional arg rejected across commands.
	if err := cmdTrain([]string{"--data", dataPath, "--objective", "binary:logistic", "extra_arg"}); err == nil {
		t.Fatal("expected error for unexpected positional argument")
	}

	// 2. --help returns sentinel errHelp cleanly.
	if err := cmdTrain([]string{"--help"}); !errors.Is(err, errHelp) {
		t.Fatalf("expected errHelp for --help, got %v", err)
	}

	// 3. Explicit --lambda 0 preserved in metrics JSON.
	modelPath := filepath.Join(dir, "m.leaves.json")
	metricsPath := filepath.Join(dir, "metrics.json")
	if err := cmdTrain([]string{
		"--data", dataPath, "--objective", "binary:logistic",
		"--rounds", "4", "--depth", "2", "--lambda", "0",
		"--out-model", modelPath, "--metrics", metricsPath,
	}); err != nil {
		t.Fatalf("cmdTrain --lambda 0: %v", err)
	}
	var mdoc metricsDoc
	mustJSON(t, metricsPath, &mdoc)
	if mdoc.Params == nil || mdoc.Params.Lambda != 0 {
		t.Fatalf("explicit --lambda 0 overwritten: %+v", mdoc.Params)
	}

	// 4. predict rejects invalid --format and emits predicted_label for binary CSV.
	if err := cmdPredict([]string{"--model", modelPath, "--data", dataPath, "--format", "parquet", "--out", filepath.Join(dir, "x.out")}); err == nil {
		t.Fatal("expected error on unknown --format")
	}
	outCSV := filepath.Join(dir, "bin_pred.csv")
	if err := cmdPredict([]string{"--model", modelPath, "--data", dataPath, "--format", "csv", "--threshold", "0.5", "--out", outCSV}); err != nil {
		t.Fatalf("cmdPredict binary csv: %v", err)
	}
	csvRaw, err := os.ReadFile(outCSV)
	if err != nil {
		t.Fatal(err)
	}
	firstCSV := strings.Split(strings.TrimSpace(string(csvRaw)), "\n")[0]
	if strings.TrimSpace(firstCSV) != "prediction,predicted_label" {
		t.Fatalf("expected binary CSV header prediction,predicted_label, got %q", firstCSV)
	}

	// 5. publish --print-repro fails fast without --metrics.
	if err := cmdPublish([]string{"--model", modelPath, "--out-dir", filepath.Join(dir, "pub"), "--print-repro"}); err == nil {
		t.Fatal("expected fail-fast error for publish --print-repro without --metrics")
	}

	// 6. explain rejects --max-rows <= 0.
	if err := cmdExplain([]string{"--model", modelPath, "--type", "shap", "--data", dataPath, "--max-rows", "0"}); err == nil {
		t.Fatal("expected error for --max-rows 0")
	}

	// 7. runs check-dup rejects invalid typed --params JSON instead of silently ignoring decode error.
	runsPath := filepath.Join(dir, "runs.jsonl")
	if err := os.WriteFile(runsPath, []byte(`{"tag":"b","metric":"logloss","value":0.3,"params":{"rounds":4}}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := cmdRuns([]string{"check-dup", "--runs", runsPath, "--params", `{"rounds":"not_an_int"}`}); err == nil {
		t.Fatal("expected error for malformed typed --params in runs check-dup")
	}
}
