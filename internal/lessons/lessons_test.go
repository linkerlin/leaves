package lessons_test

import (
	"path/filepath"
	"testing"

	"github.com/linkerlin/leaves/v2/internal/lessons"
)

func TestLessonsLifecycleAndParamPriors(t *testing.T) {
	store := filepath.Join(t.TempDir(), "lessons.jsonl")

	// Non-existent store reads empty without error.
	empty, err := lessons.Read(store)
	if err != nil || len(empty) != 0 {
		t.Fatalf("expected empty store, got len=%d err=%v", len(empty), err)
	}

	// Empty task/lesson rejected.
	if _, err := lessons.Add(store, lessons.Record{Task: "", Lesson: "depth=4"}); err == nil {
		t.Fatal("expected error when task is empty")
	}

	r1, err := lessons.Add(store, lessons.Record{
		Task:     "churn_binary_tabular",
		Lesson:   "Use depth=4, lr=0.05, lambda=3.0, subsample=0.8, colsample=0.8 for noisy churn features",
		Evidence: "rounds=80 booster=dart",
		Tags:     []string{"binary:logistic", "churn"},
	})
	if err != nil {
		t.Fatalf("Add r1: %v", err)
	}
	if r1.TS == "" {
		t.Fatal("expected auto-populated RFC3339 timestamp")
	}

	if _, err := lessons.Add(store, lessons.Record{
		Task:   "housing_regression",
		Lesson: "Use depth=6, lr=0.1",
		Tags:   []string{"reg:squarederror"},
	}); err != nil {
		t.Fatalf("Add r2: %v", err)
	}

	all, err := lessons.List(store, "")
	if err != nil || len(all) != 2 {
		t.Fatalf("List all: len=%d err=%v", len(all), err)
	}
	churnOnly, err := lessons.List(store, "CHURN")
	if err != nil || len(churnOnly) != 1 || churnOnly[0].Task != "churn_binary_tabular" {
		t.Fatalf("List filter mismatch: %+v err=%v", churnOnly, err)
	}

	hits, err := lessons.Search(store, "churn binary logistic", 5)
	if err != nil || len(hits) == 0 {
		t.Fatalf("Search failed: hits=%+v err=%v", hits, err)
	}
	if hits[0].Task != "churn_binary_tabular" || hits[0].Hits < 2 {
		t.Fatalf("expected churn entry ranked first with >=2 token hits, got %+v", hits[0])
	}

	priors := lessons.ExtractParamPriors(hits)
	if len(priors) == 0 {
		t.Fatal("expected extracted param priors from lesson text")
	}
	p := priors[0]
	if p.Depth == nil || *p.Depth != 4 {
		t.Fatalf("expected depth=4 prior, got %+v", p.Depth)
	}
	if p.LR == nil || *p.LR != 0.05 {
		t.Fatalf("expected lr=0.05 prior, got %+v", p.LR)
	}
	if p.Lambda == nil || *p.Lambda != 3.0 {
		t.Fatalf("expected lambda=3.0 prior, got %+v", p.Lambda)
	}
	if p.Rounds == nil || *p.Rounds != 80 {
		t.Fatalf("expected rounds=80 prior, got %+v", p.Rounds)
	}
	if p.Booster != "dart" {
		t.Fatalf("expected booster=dart prior, got %q", p.Booster)
	}
}
