// Package lessons manages persistent cross-task optimization lessons and
// extracts structured hyperparameter priors for downstream autotuning.
package lessons

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
)

// Record represents a single persisted optimization lesson entry.
type Record struct {
	TS       string   `json:"ts"`
	Task     string   `json:"task"`
	Lesson   string   `json:"lesson"`
	Evidence string   `json:"evidence,omitempty"`
	Tags     []string `json:"tags,omitempty"`
}

// Hit represents a matched lesson with its token match score.
type Hit struct {
	Record
	Hits int `json:"hits"`
}

// ParamPrior holds structured hyperparameter overrides extracted from recalled lessons.
type ParamPrior struct {
	SourceTask     string
	SourceLesson   string
	Depth          *int
	LR             *float64
	Rounds         *int
	Lambda         *float64
	MinChildWeight *float64
	MaxBin         *int
	Subsample      *float64
	Colsample      *float64
	Booster        string
}

// DefaultPath returns the active lessons JSONL store path, honoring LEAVES_LESSONS_PATH.
func DefaultPath() string {
	if p := os.Getenv("LEAVES_LESSONS_PATH"); p != "" {
		return p
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return "lessons.jsonl"
	}
	return filepath.Join(home, ".leaves", "lessons.jsonl")
}

// Add appends a lesson record atomically under a file lock.
func Add(path string, rec Record) (Record, error) {
	if strings.TrimSpace(rec.Task) == "" || strings.TrimSpace(rec.Lesson) == "" {
		return rec, fmt.Errorf("lessons: task and lesson must be non-empty")
	}
	if path == "" {
		path = DefaultPath()
	}
	if rec.TS == "" {
		rec.TS = time.Now().UTC().Format(time.RFC3339)
	}
	line, err := json.Marshal(rec)
	if err != nil {
		return rec, fmt.Errorf("lessons: marshal: %w", err)
	}
	if err := fsatomic.AppendLineLocked(path, line, 0o644); err != nil {
		return rec, fmt.Errorf("lessons: append %s: %w", path, err)
	}
	return rec, nil
}

// Read reads all records from the lesson store; returns nil, nil if the file does not exist.
func Read(path string) ([]Record, error) {
	if path == "" {
		path = DefaultPath()
	}
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("lessons: open %s: %w", path, err)
	}
	defer f.Close()
	var out []Record
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	line := 0
	for sc.Scan() {
		line++
		s := strings.TrimSpace(sc.Text())
		if s == "" || strings.HasPrefix(s, "#") {
			continue
		}
		var r Record
		if err := json.Unmarshal([]byte(s), &r); err != nil {
			return nil, fmt.Errorf("lessons: %s line %d invalid JSONL: %w", path, line, err)
		}
		if r.Task == "" || r.Lesson == "" {
			return nil, fmt.Errorf("lessons: %s line %d missing task or lesson", path, line)
		}
		out = append(out, r)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("lessons: scan %s: %w", path, err)
	}
	return out, nil
}

// Search performs case-insensitive multi-token matching sorted stably by hit count descending.
func Search(path, query string, limit int) ([]Hit, error) {
	recs, err := Read(path)
	if err != nil {
		return nil, err
	}
	tokens := strings.Fields(strings.ToLower(query))
	var hits []Hit
	for _, r := range recs {
		hay := strings.ToLower(r.Task + " " + r.Lesson + " " + r.Evidence + " " + strings.Join(r.Tags, " "))
		n := 0
		for _, tk := range tokens {
			if strings.Contains(hay, tk) {
				n++
			}
		}
		if n > 0 {
			hits = append(hits, Hit{Record: r, Hits: n})
		}
	}
	sort.SliceStable(hits, func(i, j int) bool {
		return hits[i].Hits > hits[j].Hits
	})
	if limit > 0 && len(hits) > limit {
		hits = hits[:limit]
	}
	return hits, nil
}

// List returns records optionally filtered by case-insensitive task substring.
func List(path, taskFilter string) ([]Record, error) {
	recs, err := Read(path)
	if err != nil {
		return nil, err
	}
	if taskFilter == "" {
		return recs, nil
	}
	needle := strings.ToLower(taskFilter)
	var out []Record
	for _, r := range recs {
		if strings.Contains(strings.ToLower(r.Task), needle) {
			out = append(out, r)
		}
	}
	return out, nil
}

var kvRegex = regexp.MustCompile(`(?i)\b(depth|lr|rounds|lambda|min_child_weight|max_bin|subsample|colsample|booster)\s*=\s*([a-z0-9_.+-]+)`)

// ExtractParamPriors parses structured hyperparameter hints from recalled lessons.
func ExtractParamPriors(hits []Hit) []ParamPrior {
	var priors []ParamPrior
	for _, h := range hits {
		matches := kvRegex.FindAllStringSubmatch(h.Lesson+" "+h.Evidence, -1)
		if len(matches) == 0 {
			continue
		}
		p := ParamPrior{
			SourceTask:   h.Task,
			SourceLesson: h.Lesson,
		}
		useful := false
		for _, m := range matches {
			key := strings.ToLower(m[1])
			val := strings.TrimSpace(m[2])
			switch key {
			case "depth":
				if v, err := strconv.Atoi(val); err == nil && v >= 1 && v <= 16 {
					p.Depth = &v
					useful = true
				}
			case "rounds":
				if v, err := strconv.Atoi(val); err == nil && v >= 1 && v <= 5000 {
					p.Rounds = &v
					useful = true
				}
			case "max_bin":
				if v, err := strconv.Atoi(val); err == nil && v >= 8 && v <= 1024 {
					p.MaxBin = &v
					useful = true
				}
			case "lr":
				if v, err := strconv.ParseFloat(val, 64); err == nil && v > 0 && v <= 2 {
					p.LR = &v
					useful = true
				}
			case "lambda":
				if v, err := strconv.ParseFloat(val, 64); err == nil && v >= 0 {
					p.Lambda = &v
					useful = true
				}
			case "min_child_weight":
				if v, err := strconv.ParseFloat(val, 64); err == nil && v >= 0 {
					p.MinChildWeight = &v
					useful = true
				}
			case "subsample":
				if v, err := strconv.ParseFloat(val, 64); err == nil && v > 0 && v <= 1 {
					p.Subsample = &v
					useful = true
				}
			case "colsample":
				if v, err := strconv.ParseFloat(val, 64); err == nil && v > 0 && v <= 1 {
					p.Colsample = &v
					useful = true
				}
			case "booster":
				low := strings.ToLower(val)
				if low == "gbtree" || low == "dart" || low == "gblinear" {
					p.Booster = low
					useful = true
				}
			}
		}
		if useful {
			priors = append(priors, p)
		}
	}
	return priors
}
