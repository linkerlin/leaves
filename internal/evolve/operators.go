package evolve

import (
	"fmt"
	"math"
	"math/rand"
	"strconv"
	"strings"
)

// CloneParamsOrDefault normalizes a ParamsRecord with production-safe defaults.
func CloneParamsOrDefault(p *ParamsRecord) ParamsRecord {
	if p == nil {
		return ParamsRecord{
			Rounds:         50,
			Depth:          6,
			LR:             0.3,
			Lambda:         1.0,
			MinChildWeight: 1.0,
			MaxBin:         256,
			Subsample:      1.0,
			Colsample:      1.0,
			TreeMethod:     "auto",
			Seed:           42,
		}
	}
	out := *p
	if out.Rounds <= 0 {
		out.Rounds = 50
	}
	if out.Depth <= 0 {
		out.Depth = 6
	}
	if out.LR <= 0 {
		out.LR = 0.3
	}
	if out.MaxBin <= 0 {
		out.MaxBin = 256
	}
	if out.Subsample <= 0 {
		out.Subsample = 1.0
	}
	if out.Colsample <= 0 {
		out.Colsample = 1.0
	}
	if out.TreeMethod == "" {
		out.TreeMethod = "auto"
	}
	return out
}

func defaultBooster(b string) string {
	if b == "" {
		return "gbtree"
	}
	return b
}

func defaultTreeMethod(m string) string {
	if m == "" {
		return "auto"
	}
	return m
}

// ParamsEqual compares all model hyperparameters and data pipeline knobs for deduplication.
func ParamsEqual(a, b *ParamsRecord) bool {
	if a == nil || b == nil {
		return false
	}
	return a.Rounds == b.Rounds &&
		a.Depth == b.Depth &&
		a.MaxLeaves == b.MaxLeaves &&
		a.MaxBin == b.MaxBin &&
		a.NumClass == b.NumClass &&
		a.NumTarget == b.NumTarget &&
		a.NDCGK == b.NDCGK &&
		a.EarlyStop == b.EarlyStop &&
		a.CVFolds == b.CVFolds &&
		a.BatchRows == b.BatchRows &&
		a.AutoEncode == b.AutoEncode &&
		a.MultiOutputTree == b.MultiOutputTree &&
		a.NumParallelTree == b.NumParallelTree &&
		math.Abs(a.LR-b.LR) <= 1e-9 &&
		math.Abs(a.Lambda-b.Lambda) <= 1e-9 &&
		math.Abs(a.MinChildWeight-b.MinChildWeight) <= 1e-9 &&
		math.Abs(a.Gamma-b.Gamma) <= 1e-9 &&
		math.Abs(a.Subsample-b.Subsample) <= 1e-9 &&
		math.Abs(a.Colsample-b.Colsample) <= 1e-9 &&
		math.Abs(a.RateDrop-b.RateDrop) <= 1e-9 &&
		math.Abs(a.SkipDrop-b.SkipDrop) <= 1e-9 &&
		math.Abs(a.LRDecay-b.LRDecay) <= 1e-9 &&
		math.Abs(a.ScalePosWeight-b.ScalePosWeight) <= 1e-9 &&
		math.Abs(a.TweedieVariancePower-b.TweedieVariancePower) <= 1e-9 &&
		a.DropCols == b.DropCols &&
		a.LabelCol == b.LabelCol &&
		a.WeightCol == b.WeightCol &&
		a.Monotone == b.Monotone &&
		a.NAPolicy == b.NAPolicy &&
		strings.EqualFold(defaultTreeMethod(a.TreeMethod), defaultTreeMethod(b.TreeMethod)) &&
		strings.EqualFold(defaultBooster(a.Booster), defaultBooster(b.Booster))
}

// IsDuplicateInLedger checks if cand matches any recorded ledger entry.
func IsDuplicateInLedger(cand *ParamsRecord, records []RunRecord) bool {
	for i := range records {
		if ParamsEqual(cand, records[i].Params) {
			return true
		}
	}
	return false
}

const maxMutationRounds = 2000

// EnsureNonDuplicateParams perturbs cand deterministically until it no longer collides with ledger.
func EnsureNonDuplicateParams(cand *ParamsRecord, records []RunRecord) {
	if !IsDuplicateInLedger(cand, records) {
		return
	}
	for _, l := range []float64{2.0, 3.0, 5.0, 10.0, 0.5, 1.5} {
		trial := *cand
		trial.Lambda = l
		if !IsDuplicateInLedger(&trial, records) {
			*cand = trial
			return
		}
	}
	for _, d := range []int{4, 5, 7, 8, 3} {
		trial := *cand
		trial.Depth = d
		if !IsDuplicateInLedger(&trial, records) {
			*cand = trial
			return
		}
	}
	for attempt := 0; attempt < 256 && IsDuplicateInLedger(cand, records); attempt++ {
		if cand.Rounds+25 <= maxMutationRounds {
			cand.Rounds += 25
		} else {
			cand.Lambda += 0.25
			cand.LR = math.Max(0.005, cand.LR*0.95)
			cand.Seed++
		}
	}
}

type candidateMutation struct {
	summary string
	apply   func(p *ParamsRecord)
}

// ProposeNonDuplicateMutation produces a diagnosis-guided non-duplicate parameter variant.
func ProposeNonDuplicateMutation(base ParamsRecord, diagnosis string, records []RunRecord) (ParamsRecord, string) {
	var cands []candidateMutation
	switch diagnosis {
	case "overfitting":
		cands = append(cands,
			candidateMutation{"depth_down_lambda2", func(p *ParamsRecord) {
				if p.Depth > 3 {
					p.Depth--
				}
				p.Lambda = math.Max(2.0, p.Lambda*2.0)
			}},
			candidateMutation{"subsample08_colsample08", func(p *ParamsRecord) {
				p.Subsample = 0.8
				p.Colsample = 0.8
			}},
			candidateMutation{"mcw5_gamma1", func(p *ParamsRecord) {
				p.MinChildWeight = math.Max(5.0, p.MinChildWeight*2.5)
				p.Gamma = 1.0
			}},
		)
	case "underfitting":
		cands = append(cands,
			candidateMutation{"depth_up_rounds2x", func(p *ParamsRecord) {
				p.Depth += 2
				if p.Depth > 10 {
					p.Depth = 10
				}
				p.Rounds = minInt(maxMutationRounds, maxInt(50, p.Rounds*2))
			}},
			candidateMutation{"lr01_rounds3x", func(p *ParamsRecord) {
				p.LR = 0.1
				p.Rounds = minInt(maxMutationRounds, maxInt(50, p.Rounds*3))
			}},
		)
	case "oscillating":
		cands = append(cands,
			candidateMutation{"lr_half_rounds2x", func(p *ParamsRecord) {
				p.LR = math.Max(0.01, p.LR*0.5)
				p.Rounds = minInt(maxMutationRounds, maxInt(50, p.Rounds*2))
			}},
			candidateMutation{"mcw3_lambda3", func(p *ParamsRecord) {
				p.MinChildWeight = 3.0
				p.Lambda = 3.0
			}},
		)
	case "high_variance":
		cands = append(cands,
			candidateMutation{"shallow_mcw5", func(p *ParamsRecord) {
				if p.Depth > 4 {
					p.Depth = 4
				} else if p.Depth > 2 {
					p.Depth--
				}
				p.MinChildWeight = 5.0
				p.Lambda = 3.0
			}},
		)
	case "feature_noise":
		cands = append(cands,
			candidateMutation{"prune_cols_colsample08", func(p *ParamsRecord) {
				p.Colsample = 0.8
			}},
		)
	}

	cands = append(cands,
		candidateMutation{"depth4_lr01_r200", func(p *ParamsRecord) { p.Depth = 4; p.LR = 0.1; p.Rounds = 200 }},
		candidateMutation{"depth8_lr005_r300", func(p *ParamsRecord) { p.Depth = 8; p.LR = 0.05; p.Rounds = 300 }},
		candidateMutation{"lambda3_mcw5", func(p *ParamsRecord) { p.Lambda = 3.0; p.MinChildWeight = 5.0 }},
		candidateMutation{"sub08_col08", func(p *ParamsRecord) { p.Subsample = 0.8; p.Colsample = 0.8 }},
		candidateMutation{"gamma1_lambda5", func(p *ParamsRecord) { p.Gamma = 1.0; p.Lambda = 5.0 }},
		candidateMutation{"booster_dart", func(p *ParamsRecord) { p.Booster = "dart"; p.RateDrop = 0.1 }},
	)

	for _, c := range cands {
		trial := base
		c.apply(&trial)
		if !IsDuplicateInLedger(&trial, records) {
			return trial, c.summary
		}
	}
	fallback := base
	EnsureNonDuplicateParams(&fallback, records)
	return fallback, fmt.Sprintf("r%d_d%d_l%g", fallback.Rounds, fallback.Depth, fallback.Lambda)
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// MergeDropCols merges comma-separated column names/indices without duplicates.
func MergeDropCols(existing string, extra []string) string {
	seen := map[string]bool{}
	var out []string
	for _, s := range strings.Split(existing, ",") {
		s = strings.TrimSpace(s)
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	for _, s := range extra {
		s = strings.TrimSpace(s)
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return strings.Join(out, ",")
}

// Proposal represents a structured candidate training plan returned by Crossover or Propose.
type Proposal struct {
	ParentA   string
	ParentB   string
	ParentTag string
	ParentVal float64
	Diagnosis string
	Mutation  string
	Tag       string
	Objective string
	Params    ParamsRecord
	Duplicate bool
	CLIArgs   []string
}

// Crossover combines structural knobs from parent A and regularization knobs from parent B.
func Crossover(records []RunRecord, parentATag, parentBTag string, seed int64) (*Proposal, error) {
	if len(records) == 0 {
		return nil, fmt.Errorf("runs.jsonl is empty")
	}
	pool := BuildParentPool(records)
	var parentA, parentB RunRecord
	foundA, foundB := false, false
	if parentATag != "" {
		for _, r := range records {
			if r.Tag == parentATag {
				parentA = r
				foundA = true
			}
		}
		if !foundA {
			return nil, fmt.Errorf("--parent-a %q not found in ledger", parentATag)
		}
	}
	if parentBTag != "" {
		for _, r := range records {
			if r.Tag == parentBTag {
				parentB = r
				foundB = true
			}
		}
		if !foundB {
			return nil, fmt.Errorf("--parent-b %q not found in ledger", parentBTag)
		}
	}

	rng := rand.New(rand.NewSource(seed + int64(len(records))))
	if !foundA {
		parentA = pool[0]
		if len(pool) > 1 && rng.Float64() < 0.3 {
			parentA = pool[rng.Intn(len(pool))]
		}
	}
	if !foundB {
		for _, cand := range pool {
			if cand.Tag != parentA.Tag {
				parentB = cand
				foundB = true
				break
			}
		}
		if !foundB {
			for _, cand := range records {
				if cand.Tag != parentA.Tag {
					parentB = cand
					foundB = true
					break
				}
			}
		}
		if !foundB {
			parentB = parentA
		}
	}

	pa := CloneParamsOrDefault(parentA.Params)
	pb := CloneParamsOrDefault(parentB.Params)
	child := CloneParamsOrDefault(&pa)
	child.Lambda = pb.Lambda
	child.MinChildWeight = pb.MinChildWeight
	child.Gamma = pb.Gamma
	child.Subsample = pb.Subsample
	child.Colsample = pb.Colsample
	if pb.MaxBin > 0 {
		child.MaxBin = pb.MaxBin
	}
	EnsureNonDuplicateParams(&child, records)

	tagA, tagB := parentA.Tag, parentB.Tag
	if tagA == "" {
		tagA = "pA"
	}
	if tagB == "" {
		tagB = "pB"
	}
	suggTag := fmt.Sprintf("x:%s|%s", tagA, tagB)
	obj := parentA.Objective
	if obj == "" {
		obj = parentB.Objective
	}
	return &Proposal{
		ParentA:   tagA,
		ParentB:   tagB,
		Tag:       suggTag,
		Objective: obj,
		Params:    child,
		Duplicate: IsDuplicateInLedger(&child, records),
		CLIArgs:   ParamsToCLIArgs(obj, &child, suggTag),
	}, nil
}

// Propose creates a diagnosis-guided non-duplicate child configuration.
func Propose(records []RunRecord, parentTag, diagnosis string, dropCols []string, scalePosWeight float64, seed int64) (*Proposal, error) {
	if len(records) == 0 {
		return nil, fmt.Errorf("runs.jsonl is empty")
	}
	var parent RunRecord
	if parentTag != "" {
		found := false
		for _, r := range records {
			if r.Tag == parentTag {
				parent = r
				found = true
			}
		}
		if !found {
			return nil, fmt.Errorf("--parent %q not found in ledger", parentTag)
		}
	} else {
		pool := BuildParentPool(records)
		rng := rand.New(rand.NewSource(seed + int64(len(records))))
		parent = pool[rng.Intn(len(pool))]
	}

	base := CloneParamsOrDefault(parent.Params)
	if len(dropCols) > 0 {
		base.DropCols = MergeDropCols(base.DropCols, dropCols)
	}
	if scalePosWeight > 0 && base.ScalePosWeight <= 0 {
		base.ScalePosWeight = scalePosWeight
	}
	mutated, mutSummary := ProposeNonDuplicateMutation(base, diagnosis, records)
	pTag := parent.Tag
	if pTag == "" {
		pTag = "baseline"
	}
	suggTag := fmt.Sprintf("p:%s+%s", pTag, mutSummary)
	return &Proposal{
		ParentTag: pTag,
		ParentVal: parent.Value,
		Diagnosis: diagnosis,
		Mutation:  mutSummary,
		Tag:       suggTag,
		Objective: parent.Objective,
		Params:    mutated,
		Duplicate: IsDuplicateInLedger(&mutated, records),
		CLIArgs:   ParamsToCLIArgs(parent.Objective, &mutated, suggTag),
	}, nil
}

// ParamsToCLIArgs serializes all reproducible knobs in ParamsRecord to leaves train flags.
func ParamsToCLIArgs(obj string, p *ParamsRecord, tag string) []string {
	var args []string
	if obj != "" {
		args = append(args, "--objective", obj)
	}
	if p == nil {
		if tag != "" {
			args = append(args, "--tag", tag)
		}
		return args
	}
	args = append(args,
		"--rounds", strconv.Itoa(p.Rounds),
		"--depth", strconv.Itoa(p.Depth),
		"--lr", strconv.FormatFloat(p.LR, 'f', -1, 64),
		"--lambda", strconv.FormatFloat(p.Lambda, 'f', -1, 64),
		"--min-child-weight", strconv.FormatFloat(p.MinChildWeight, 'f', -1, 64),
	)
	if p.Gamma > 0 {
		args = append(args, "--gamma", strconv.FormatFloat(p.Gamma, 'f', -1, 64))
	}
	if p.MaxBin > 0 && p.MaxBin != 256 {
		args = append(args, "--max-bin", strconv.Itoa(p.MaxBin))
	}
	if p.Subsample > 0 && p.Subsample < 1.0 {
		args = append(args, "--subsample", strconv.FormatFloat(p.Subsample, 'f', -1, 64))
	}
	if p.Colsample > 0 && p.Colsample < 1.0 {
		args = append(args, "--colsample", strconv.FormatFloat(p.Colsample, 'f', -1, 64))
	}
	if p.TreeMethod != "" && p.TreeMethod != "auto" {
		args = append(args, "--tree-method", p.TreeMethod)
	}
	if p.MaxLeaves > 0 {
		args = append(args, "--max-leaves", strconv.Itoa(p.MaxLeaves))
	}
	if p.CVFolds >= 2 {
		args = append(args, "--cv", strconv.Itoa(p.CVFolds))
	} else if p.Val != "" {
		args = append(args, "--val", p.Val)
	}
	if p.EarlyStop > 0 {
		args = append(args, "--early-stop", strconv.Itoa(p.EarlyStop))
	}
	if p.Seed != 0 && p.Seed != 42 {
		args = append(args, "--seed", strconv.FormatInt(p.Seed, 10))
	}
	if p.Booster != "" && p.Booster != "gbtree" {
		args = append(args, "--booster", p.Booster)
	}
	if p.RateDrop > 0 && p.Booster == "dart" {
		args = append(args, "--rate-drop", strconv.FormatFloat(p.RateDrop, 'f', -1, 64))
	}
	if p.SkipDrop > 0 && p.Booster == "dart" {
		args = append(args, "--skip-drop", strconv.FormatFloat(p.SkipDrop, 'f', -1, 64))
	}
	if p.Monotone != "" {
		args = append(args, "--monotone", p.Monotone)
	}
	if p.LRDecay > 0 {
		args = append(args, "--lr-decay", strconv.FormatFloat(p.LRDecay, 'f', -1, 64))
	}
	if p.BatchRows > 0 {
		args = append(args, "--batch-rows", strconv.Itoa(p.BatchRows))
	}
	if p.LabelCol != "" {
		args = append(args, "--label-col", p.LabelCol)
	}
	if p.DropCols != "" {
		args = append(args, "--drop-cols", p.DropCols)
	}
	if p.NAPolicy != "" && p.NAPolicy != "error" {
		args = append(args, "--na-policy", p.NAPolicy)
	}
	if p.AutoEncode {
		args = append(args, "--auto-encode")
	}
	if p.NumClass >= 2 {
		args = append(args, "--num-class", strconv.Itoa(p.NumClass))
	}
	if p.NumTarget >= 2 {
		args = append(args, "--num-target", strconv.Itoa(p.NumTarget))
	}
	if p.NDCGK > 0 {
		args = append(args, "--ndcg-k", strconv.Itoa(p.NDCGK))
	}
	if p.EvalMetric != "" {
		args = append(args, "--eval-metric", p.EvalMetric)
	}
	if p.WeightCol != "" {
		args = append(args, "--weight-col", p.WeightCol)
	}
	if p.ScalePosWeight > 0 {
		args = append(args, "--scale-pos-weight", strconv.FormatFloat(p.ScalePosWeight, 'f', -1, 64))
	}
	if p.TweedieVariancePower > 0 {
		args = append(args, "--tweedie-variance-power", strconv.FormatFloat(p.TweedieVariancePower, 'f', -1, 64))
	}
	if p.MultiOutputTree {
		args = append(args, "--multi-output-tree")
	}
	if p.NumParallelTree > 0 {
		args = append(args, "--num-parallel-tree", strconv.Itoa(p.NumParallelTree))
	}
	if tag != "" {
		args = append(args, "--tag", tag)
	}
	return args
}

// SuggestNextMutationAxes summarizes unexplored hyperparameter axes for inspection.
func SuggestNextMutationAxes(records []RunRecord) []string {
	depths := map[int]bool{}
	lrs := map[float64]bool{}
	lambdas := map[float64]bool{}
	subsamples := map[float64]bool{}
	boosters := map[string]bool{}
	for _, r := range records {
		if r.Params == nil {
			continue
		}
		depths[r.Params.Depth] = true
		lrs[r.Params.LR] = true
		lambdas[r.Params.Lambda] = true
		subsamples[r.Params.Subsample] = true
		boosters[defaultBooster(r.Params.Booster)] = true
	}
	var axes []string
	if len(depths) < 2 {
		axes = append(axes, "explore depth (e.g. 4 vs 8)")
	}
	if len(lrs) < 2 {
		axes = append(axes, "explore lr+rounds schedule (e.g. lr=0.1 rounds=200 or lr=0.05 rounds=300)")
	}
	if len(lambdas) < 2 {
		axes = append(axes, "explore L2 regularization (--lambda 3 or 5) & --min-child-weight 5")
	}
	if len(subsamples) < 2 {
		axes = append(axes, "explore stochastic sampling (--subsample 0.8 --colsample 0.8)")
	}
	if !boosters["dart"] {
		axes = append(axes, "try --booster dart --rate-drop 0.1 if overfitting persists")
	}
	if len(axes) == 0 {
		axes = append(axes, "use leaves runs crossover on Pareto front or run finalization with --cv/--early-stop")
	}
	return axes
}
