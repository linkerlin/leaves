package evolve_test

import (
	"math"
	"testing"

	"github.com/linkerlin/leaves/v2/internal/evolve"
)

func TestBetterRunRejectsNonFinite(t *testing.T) {
	fin := &evolve.RunRecord{Tag: "fin", Value: 0.5, Maximize: true}
	nanRec := &evolve.RunRecord{Tag: "nan", Value: math.NaN(), Maximize: true}
	infRec := &evolve.RunRecord{Tag: "inf", Value: math.Inf(1), Maximize: true}

	if evolve.BetterRun(nanRec, fin) {
		t.Fatal("NaN run must not beat finite run")
	}
	if evolve.BetterRun(infRec, fin) {
		t.Fatal("Inf run must not beat finite run")
	}
	if !evolve.BetterRun(fin, nanRec) {
		t.Fatal("finite run must beat NaN run")
	}
	if evolve.BetterRun(nanRec, infRec) {
		t.Fatal("NaN run must not beat Inf run")
	}
}

func TestRound4PreservesNonFinite(t *testing.T) {
	if !math.IsNaN(evolve.Round4(math.NaN())) {
		t.Fatal("Round4 must preserve NaN instead of masking to 0")
	}
	if !math.IsInf(evolve.Round4(math.Inf(-1)), -1) {
		t.Fatal("Round4 must preserve -Inf")
	}
	if got := evolve.Round4(1.23456); got != 1.2346 {
		t.Fatalf("Round4(1.23456)=%v, want 1.2346", got)
	}
}

func TestSelectParentAndStatusWithNonFiniteRecords(t *testing.T) {
	records := []evolve.RunRecord{
		{Tag: "r0", Value: math.NaN(), Maximize: true, FoldMetrics: []float64{math.NaN(), 0.2}},
		{Tag: "r1", Value: 0.8, Maximize: true, NTrees: 10, FoldMetrics: []float64{0.75, 0.85}, Params: &evolve.ParamsRecord{Depth: 4, LR: 0.1, Lambda: 1, Subsample: 1}},
		{Tag: "r2", Value: 0.7, Maximize: true, NTrees: 8, FoldMetrics: []float64{0.7, 0.7}, Params: &evolve.ParamsRecord{Depth: 6, LR: 0.2, Lambda: 2, Subsample: 0.8}},
	}
	sel, err := evolve.SelectParent(records, "pareto", 42)
	if err != nil {
		t.Fatalf("SelectParent: %v", err)
	}
	if sel.SelectedTag == "r0" {
		t.Fatalf("SelectParent picked non-finite r0: %+v", sel)
	}
	st := evolve.Status(records, 0.01, 2)
	if st["best_tag"] != "r1" {
		t.Fatalf("Status best_tag=%v, want r1", st["best_tag"])
	}
}

func TestEnsureNonDuplicateParamsBoundedAndCapped(t *testing.T) {
	base := evolve.ParamsRecord{
		Rounds: 1990, Depth: 6, LR: 0.1, Lambda: 1.0, MinChildWeight: 1.0,
		MaxBin: 256, Subsample: 1.0, Colsample: 1.0, TreeMethod: "auto", Seed: 42,
	}
	// Populate collisions across initial lambda/depth perturbations too.
	var records []evolve.RunRecord
	for _, l := range []float64{1.0, 2.0, 3.0, 5.0, 10.0, 0.5, 1.5} {
		p := base
		p.Lambda = l
		records = append(records, evolve.RunRecord{Tag: "c", Value: 1, Params: &p})
	}
	for _, d := range []int{4, 5, 7, 8, 3} {
		p := base
		p.Depth = d
		records = append(records, evolve.RunRecord{Tag: "d", Value: 1, Params: &p})
	}

	cand := base
	evolve.EnsureNonDuplicateParams(&cand, records)
	if evolve.IsDuplicateInLedger(&cand, records) {
		t.Fatal("EnsureNonDuplicateParams failed to produce distinct candidate")
	}
	if cand.Rounds > 2000 {
		t.Fatalf("Rounds exceeded cap: %d", cand.Rounds)
	}
}
