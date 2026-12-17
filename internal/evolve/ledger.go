package evolve

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
)

// AppendRun atomically appends a training run record to the JSONL ledger.
func AppendRun(runsPath, tag, modelPath string, doc MetricsDoc) error {
	if runsPath == "" {
		return nil
	}
	bestR := doc.BestRound
	if bestR <= 0 && doc.CVBestRoundMean > 0 {
		bestR = int(math.Round(doc.CVBestRoundMean))
	}
	rec := RunRecord{
		Tag:         tag,
		TS:          time.Now().UTC().Format(time.RFC3339),
		Model:       modelPath,
		Objective:   doc.Objective,
		Metric:      doc.Metric,
		Value:       doc.Value,
		Maximize:    doc.Maximize,
		CVMean:      doc.CVMean,
		CVStd:       doc.CVStd,
		FoldMetrics: doc.FoldMetrics,
		BestRound:   bestR,
		ModelRound:  doc.ModelRound,
		NTrees:      doc.NTrees,
		ElapsedMS:   doc.ElapsedMS,
		Params:      doc.Params,
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return fmt.Errorf("evolve: marshal run record: %w", err)
	}
	if err := fsatomic.AppendLineLocked(runsPath, b, 0o644); err != nil {
		return fmt.Errorf("evolve: append run %s: %w", runsPath, err)
	}
	return nil
}

// ReadAll reads and validates all run records from runsPath.
func ReadAll(runsPath string) ([]RunRecord, error) {
	f, err := os.Open(runsPath)
	if err != nil {
		return nil, fmt.Errorf("open runs %s: %w", runsPath, err)
	}
	defer f.Close()
	var out []RunRecord
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lineNo := 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		lineNo++
		var rec RunRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return nil, fmt.Errorf("runs.jsonl line %d invalid JSON: %w", lineNo, err)
		}
		out = append(out, rec)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("scan runs %s: %w", runsPath, err)
	}
	return out, nil
}

// LoadRunFromLedger selects either the latest entry matching tag or the overall best run.
func LoadRunFromLedger(path, tag string) (*RunRecord, string, error) {
	records, err := ReadAll(path)
	if err != nil {
		return nil, "", err
	}
	if len(records) == 0 {
		return nil, "", fmt.Errorf("runs.jsonl is empty")
	}
	var byTag, best *RunRecord
	for i := range records {
		cp := records[i]
		if best == nil || BetterRun(&cp, best) {
			best = &cp
		}
		if tag != "" && records[i].Tag == tag {
			cp2 := records[i]
			byTag = &cp2
		}
	}
	if tag != "" {
		if byTag != nil {
			return byTag, "", nil
		}
		return best, fmt.Sprintf("runs.jsonl 中无 tag=%q，已回落最优行 tag=%q（若本意是复现某父代，请核对其 tag）", tag, best.Tag), nil
	}
	return best, "", nil
}

func isFiniteMetric(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// BetterRun reports whether run a is strictly better than run b.
func BetterRun(a, b *RunRecord) bool {
	if a == nil {
		return false
	}
	aFinite := isFiniteMetric(a.Value)
	if !aFinite {
		return false
	}
	if b == nil || !isFiniteMetric(b.Value) {
		return true
	}
	if a.Maximize {
		return a.Value > b.Value
	}
	return a.Value < b.Value
}

// Status computes convergence status and exploration diversity from ledger records.
func Status(records []RunRecord, tol float64, patience int) map[string]any {
	if len(records) == 0 {
		return map[string]any{
			"schema_version": MetricsSchemaVersion,
			"total_runs":     0,
			"converged":      false,
		}
	}
	best := records[0]
	hasBest := isFiniteMetric(best.Value)
	noImprove := 0
	var relChanges []float64
	bestSoFar := best.Value

	depths := map[int]int{}
	lrs := map[float64]int{}
	lambdas := map[float64]int{}
	subsamples := map[float64]int{}

	for i, r := range records {
		if r.Params != nil {
			depths[r.Params.Depth]++
			lrs[r.Params.LR]++
			lambdas[r.Params.Lambda]++
			subsamples[r.Params.Subsample]++
		}
		if !isFiniteMetric(r.Value) {
			if i > 0 {
				noImprove++
			}
			continue
		}
		if !hasBest {
			best = r
			bestSoFar = r.Value
			hasBest = true
			if i > 0 {
				noImprove = 0
			}
			continue
		}
		if i == 0 {
			continue
		}
		improved := false
		var rel float64
		denom := math.Abs(bestSoFar)
		if denom < 1e-12 {
			denom = 1.0
		}
		if r.Maximize {
			rel = (r.Value - bestSoFar) / denom
			if r.Value > bestSoFar {
				bestSoFar = r.Value
				best = r
				improved = rel >= tol
			}
		} else {
			rel = (bestSoFar - r.Value) / denom
			if r.Value < bestSoFar {
				bestSoFar = r.Value
				best = r
				improved = rel >= tol
			}
		}
		if isFiniteMetric(rel) {
			relChanges = append(relChanges, rel)
		}
		if improved {
			noImprove = 0
		} else {
			noImprove++
		}
	}

	converged := len(records) >= (patience+1) && noImprove >= patience
	reason := "in_progress"
	if converged {
		reason = fmt.Sprintf("consecutive_no_significant_improve>=%d (rel_tol=%g)", patience, tol)
	}
	var bestValOut any
	if isFiniteMetric(best.Value) {
		bestValOut = best.Value
	}
	return map[string]any{
		"schema_version":          MetricsSchemaVersion,
		"total_runs":              len(records),
		"best_tag":                best.Tag,
		"best_value":              bestValOut,
		"metric":                  best.Metric,
		"maximize":                best.Maximize,
		"best_run":                best,
		"consecutive_no_improve":  noImprove,
		"recent_rel_improvements": relChanges,
		"converged":               converged,
		"convergence_reason":      reason,
		"explored_axes": map[string]int{
			"distinct_depths":     len(depths),
			"distinct_lrs":        len(lrs),
			"distinct_lambdas":    len(lambdas),
			"distinct_subsamples": len(subsamples),
		},
	}
}

// ComputeFoldPareto finds non-dominated candidates across CV fold metrics.
func ComputeFoldPareto(records []RunRecord) []RunRecord {
	var withFolds []RunRecord
	for _, r := range records {
		if len(r.FoldMetrics) >= 2 {
			withFolds = append(withFolds, r)
		}
	}
	if len(withFolds) == 0 {
		return nil
	}
	var front []RunRecord
	for i, a := range withFolds {
		dominated := false
		for j, b := range withFolds {
			if i == j || len(a.FoldMetrics) != len(b.FoldMetrics) {
				continue
			}
			if dominatesAcrossFolds(b, a) {
				dominated = true
				break
			}
		}
		if !dominated {
			front = append(front, a)
		}
	}
	SortRunsByMetric(front)
	return front
}

func dominatesAcrossFolds(b, a RunRecord) bool {
	if !isFiniteMetric(b.Value) {
		return false
	}
	if !isFiniteMetric(a.Value) {
		return true
	}
	strictlyBetter := false
	for k := range b.FoldMetrics {
		va := a.FoldMetrics[k]
		vb := b.FoldMetrics[k]
		if !isFiniteMetric(vb) {
			return false
		}
		if !isFiniteMetric(va) {
			strictlyBetter = true
			continue
		}
		if b.Maximize {
			if vb < va-1e-12 {
				return false
			}
			if vb > va+1e-12 {
				strictlyBetter = true
			}
		} else {
			if vb > va+1e-12 {
				return false
			}
			if vb < va-1e-12 {
				strictlyBetter = true
			}
		}
	}
	return strictlyBetter
}

// ComputeCostPareto finds candidates non-dominated in (value, tree count, runtime).
func ComputeCostPareto(records []RunRecord) []RunRecord {
	var front []RunRecord
	for i, a := range records {
		dominated := false
		for j, b := range records {
			if i == j {
				continue
			}
			if dominatesOnValueAndCost(b, a) {
				dominated = true
				break
			}
		}
		if !dominated {
			front = append(front, a)
		}
	}
	SortRunsByMetric(front)
	return front
}

func dominatesOnValueAndCost(b, a RunRecord) bool {
	if !isFiniteMetric(b.Value) {
		return false
	}
	if !isFiniteMetric(a.Value) {
		return true
	}
	var betterVal, worseVal bool
	if b.Maximize {
		betterVal = b.Value > a.Value+1e-12
		worseVal = b.Value < a.Value-1e-12
	} else {
		betterVal = b.Value < a.Value-1e-12
		worseVal = b.Value > a.Value+1e-12
	}
	if worseVal {
		return false
	}
	costB, costA := b.NTrees, a.NTrees
	if costB <= 0 || costA <= 0 {
		return betterVal
	}
	if costB > costA {
		return false
	}
	return betterVal || costB < costA
}

// SortRunsByMetric sorts runs in-place from best to worst.
func SortRunsByMetric(rs []RunRecord) {
	sort.SliceStable(rs, func(i, j int) bool {
		return BetterRun(&rs[i], &rs[j])
	})
}

// BuildParentPool assembles candidate parents prioritizing Pareto fronts.
func BuildParentPool(records []RunRecord) []RunRecord {
	front := ComputeFoldPareto(records)
	seen := map[string]bool{}
	var pool []RunRecord
	for _, r := range front {
		seen[r.Tag] = true
		pool = append(pool, r)
	}
	if len(pool) < 2 {
		for _, r := range ComputeCostPareto(records) {
			if !seen[r.Tag] {
				seen[r.Tag] = true
				pool = append(pool, r)
			}
		}
	}
	if len(pool) < 2 {
		sorted := append([]RunRecord(nil), records...)
		SortRunsByMetric(sorted)
		for _, r := range sorted {
			if !seen[r.Tag] {
				seen[r.Tag] = true
				pool = append(pool, r)
			}
			if len(pool) >= 3 {
				break
			}
		}
	}
	if len(pool) == 0 && len(records) > 0 {
		pool = []RunRecord{records[0]}
	}
	return pool
}

// ParentSelectionResult summarizes a selected parent and selection weights.
type ParentSelectionResult struct {
	SchemaVersion int         `json:"schema_version"`
	Strategy      string      `json:"strategy"`
	PoolSize      int         `json:"pool_size"`
	Weights       []int       `json:"weights"`
	SelectedTag   string      `json:"selected_tag"`
	Selected      RunRecord   `json:"selected"`
	Candidates    []RunRecord `json:"candidates"`
}

// SelectParent performs deterministic weighted selection from the parent pool.
func SelectParent(records []RunRecord, strategy string, seed int64) (*ParentSelectionResult, error) {
	if len(records) == 0 {
		return nil, fmt.Errorf("runs.jsonl is empty")
	}
	var front []RunRecord
	normStrat := strings.ToLower(strings.TrimSpace(strategy))
	if normStrat == "top-k" {
		sorted := append([]RunRecord(nil), records...)
		SortRunsByMetric(sorted)
		k := 3
		if len(sorted) < k {
			k = len(sorted)
		}
		front = sorted[:k]
	} else {
		normStrat = "pareto"
		front = ComputeFoldPareto(records)
		if len(front) == 0 {
			front = ComputeCostPareto(records)
		}
	}
	if len(front) == 0 {
		sorted := append([]RunRecord(nil), records...)
		SortRunsByMetric(sorted)
		front = sorted[:1]
	}
	weights := make([]int, len(front))
	for i := range weights {
		weights[i] = 1
	}
	if len(front) > 1 && len(front[0].FoldMetrics) > 0 {
		k := len(front[0].FoldMetrics)
		for f := 0; f < k; f++ {
			bestIdx := -1
			for i := 0; i < len(front); i++ {
				if f >= len(front[i].FoldMetrics) || !isFiniteMetric(front[i].FoldMetrics[f]) {
					continue
				}
				if bestIdx < 0 {
					bestIdx = i
					continue
				}
				if front[0].Maximize {
					if front[i].FoldMetrics[f] > front[bestIdx].FoldMetrics[f] {
						bestIdx = i
					}
				} else if front[i].FoldMetrics[f] < front[bestIdx].FoldMetrics[f] {
					bestIdx = i
				}
			}
			if bestIdx >= 0 {
				weights[bestIdx] += 2
			}
		}
	}
	totalW := 0
	for _, w := range weights {
		totalW += w
	}
	if totalW <= 0 {
		return nil, fmt.Errorf("evolve: invalid selection weights")
	}
	rng := rand.New(rand.NewSource(seed + int64(len(records))))
	pick := rng.Intn(totalW)
	chosen := front[0]
	cum := 0
	for i, w := range weights {
		cum += w
		if pick < cum {
			chosen = front[i]
			break
		}
	}
	return &ParentSelectionResult{
		SchemaVersion: MetricsSchemaVersion,
		Strategy:      normStrat,
		PoolSize:      len(front),
		Weights:       weights,
		SelectedTag:   chosen.Tag,
		Selected:      chosen,
		Candidates:    front,
	}, nil
}
