// Package monitor 从账本与发牌工件聚合窗口指标并产出阈值状态
// （演进方案 §17.6 / RC-07）。只读账本；阈值由业务配置。
package monitor

import (
	"fmt"
	"math"
	"time"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	"github.com/linkerlin/leaves/v2/recsys"
	"github.com/linkerlin/leaves/v2/recsys/contract"
	"github.com/linkerlin/leaves/v2/recsys/eval"
	"github.com/linkerlin/leaves/v2/recsys/ledger"
)

// Threshold 单指标阈值（与 eval.Threshold 同构，Level 决定越界级别）。
type Threshold = eval.Threshold

// Report monitor_report.json。
type Report struct {
	SchemaVersion int                `json:"schema_version"`
	WindowStart   time.Time          `json:"window_start"`
	WindowEnd     time.Time          `json:"window_end"`
	Metrics       map[string]float64 `json:"metrics"`
	States        []State            `json:"states"`
	Overall       string             `json:"overall"` // ok | warn | block | unevaluated
}

// State 单指标阈值结论（ok/warn/block + reason code）。
type State struct {
	Name   string  `json:"name"`
	Value  float64 `json:"value"`
	Status string  `json:"status"`
	Reason string  `json:"reason,omitempty"`
}

// Aggregate 聚合 [windowStart, windowEnd) 内账本指标与发牌质量。
// deals/catalogSize 传发牌终稿与目录规模（deck 层指标）。
func Aggregate(l *ledger.Ledger, windowStart, windowEnd time.Time, deals []recsys.DealRow, deckSize, maxSameTag, catalogSize int) map[string]float64 {
	m := map[string]float64{}
	exposures := l.Exposures()
	feedback := l.Feedback()

	shown, suppressed := 0, 0
	for _, x := range exposures {
		if x.OccurredAt.Before(windowStart) || !x.OccurredAt.Before(windowEnd) {
			continue
		}
		switch x.Status {
		case contract.ExposureShown:
			shown++
		case contract.ExposureSuppressed:
			suppressed++
		}
	}
	clicks := 0
	winFeedback := 0
	orphan := 0
	for _, f := range feedback {
		if f.OccurredAt.Before(windowStart) || !f.OccurredAt.Before(windowEnd) {
			continue
		}
		winFeedback++
		if f.EventType == contract.EventClick {
			clicks++
		}
		if f.ExposureID == "" {
			orphan++
		}
	}
	m["exposure_count"] = float64(shown + suppressed)
	m["shown_count"] = float64(shown)
	m["suppressed_count"] = float64(suppressed)
	if shown > 0 {
		m["ctr"] = float64(clicks) / float64(shown)
	}
	// 完整性：只按当前窗口内反馈计算孤立反馈比例，避免历史窗口污损。
	if winFeedback > 0 {
		m["orphan_feedback_rate"] = float64(orphan) / float64(winFeedback)
	} else {
		m["orphan_feedback_rate"] = 0
	}

	if len(deals) > 0 && deckSize > 0 {
		fill, dup, overflow, itemCov := eval.DeckQuality(deals, deckSize, maxSameTag, catalogSize)
		m["deck_fill_rate"] = fill
		m["deck_dup_rate"] = dup
		m["deck_tag_overflow_rate"] = overflow
		m["deck_item_coverage"] = itemCov
	}
	return m
}

// Evaluate 评估阈值：block > warn > ok；未知指标 → block（integrity）。
// 无阈值 → overall=unevaluated（观察期仍需业务给出护栏）。
func Evaluate(metrics map[string]float64, thresholds []Threshold) []State {
	var states []State
	for _, th := range thresholds {
		v, ok := metrics[th.Name]
		st := State{Name: th.Name, Value: v, Status: contract.StatusOK}
		switch {
		case !ok:
			st.Status = contract.StatusBlock
			st.Reason = "metric_not_computed"
		case math.IsNaN(v) || math.IsInf(v, 0):
			st.Status = contract.StatusBlock
			st.Reason = fmt.Sprintf("non_finite_metric:%v", v)
		case (th.Min != nil && v < *th.Min) || (th.Max != nil && v > *th.Max):
			lvl := th.Level
			if lvl != contract.StatusWarn && lvl != contract.StatusBlock {
				lvl = contract.StatusBlock
			}
			st.Status = lvl
			st.Reason = fmt.Sprintf("value %v outside configured bound", v)
		}
		states = append(states, st)
	}
	return states
}

// Overall 取最差状态。
func Overall(states []State) string {
	worst := "unevaluated"
	rank := map[string]int{contract.StatusOK: 0, contract.StatusWarn: 1, contract.StatusBlock: 2, "unevaluated": -1}
	for _, s := range states {
		if rank[s.Status] > rank[worst] {
			worst = s.Status
		}
	}
	return worst
}

// BuildReport 聚合 + 评估一步完成。
func BuildReport(l *ledger.Ledger, windowStart, windowEnd time.Time, deals []recsys.DealRow, deckSize, maxSameTag, catalogSize int, thresholds []Threshold) *Report {
	r := &Report{
		SchemaVersion: contract.SchemaVersion,
		WindowStart:   windowStart,
		WindowEnd:     windowEnd,
		Metrics:       Aggregate(l, windowStart, windowEnd, deals, deckSize, maxSameTag, catalogSize),
	}
	r.States = Evaluate(r.Metrics, thresholds)
	r.Overall = Overall(r.States)
	return r
}

// ValidateThresholds 校验监控/门禁阈值配置（名字非空、有限界、Min <= Max、级别合法）。
func ValidateThresholds(thresholds []Threshold) error {
	for i, th := range thresholds {
		if th.Name == "" {
			return fmt.Errorf("monitor: threshold[%d] name is empty", i)
		}
		if th.Min == nil && th.Max == nil {
			return fmt.Errorf("monitor: threshold %s must specify min or max", th.Name)
		}
		if th.Min != nil && (math.IsNaN(*th.Min) || math.IsInf(*th.Min, 0)) {
			return fmt.Errorf("monitor: threshold %s non-finite min", th.Name)
		}
		if th.Max != nil && (math.IsNaN(*th.Max) || math.IsInf(*th.Max, 0)) {
			return fmt.Errorf("monitor: threshold %s non-finite max", th.Name)
		}
		if th.Min != nil && th.Max != nil && *th.Min > *th.Max {
			return fmt.Errorf("monitor: threshold %s min (%v) > max (%v)", th.Name, *th.Min, *th.Max)
		}
		if th.Level != "" && th.Level != contract.StatusWarn && th.Level != contract.StatusBlock {
			return fmt.Errorf("monitor: threshold %s level must be warn|block, got %q", th.Name, th.Level)
		}
	}
	return nil
}

type jsonSafeState struct {
	Name   string `json:"name"`
	Value  any    `json:"value"`
	Status string `json:"status"`
	Reason string `json:"reason,omitempty"`
}

type jsonSafeReport struct {
	SchemaVersion int             `json:"schema_version"`
	WindowStart   time.Time       `json:"window_start"`
	WindowEnd     time.Time       `json:"window_end"`
	Metrics       map[string]any  `json:"metrics"`
	States        []jsonSafeState `json:"states"`
	Overall       string          `json:"overall"`
}

func sanitizeFloatJSON(v float64) any {
	switch {
	case math.IsNaN(v):
		return "NaN"
	case math.IsInf(v, 1):
		return "+Inf"
	case math.IsInf(v, -1):
		return "-Inf"
	default:
		return v
	}
}

// WriteReport 写 monitor_report.json（原子写；自动将 NaN/Inf 转为字符串以免打断故障告警持久化）。
func WriteReport(path string, r *Report) error {
	if r == nil {
		return fmt.Errorf("monitor: write %s: nil report", path)
	}
	safe := jsonSafeReport{
		SchemaVersion: r.SchemaVersion,
		WindowStart:   r.WindowStart,
		WindowEnd:     r.WindowEnd,
		Metrics:       make(map[string]any, len(r.Metrics)),
		States:        make([]jsonSafeState, 0, len(r.States)),
		Overall:       r.Overall,
	}
	for k, v := range r.Metrics {
		safe.Metrics[k] = sanitizeFloatJSON(v)
	}
	for _, s := range r.States {
		safe.States = append(safe.States, jsonSafeState{
			Name:   s.Name,
			Value:  sanitizeFloatJSON(s.Value),
			Status: s.Status,
			Reason: s.Reason,
		})
	}
	if err := fsatomic.WriteJSONAtomic(path, safe, 0o644); err != nil {
		return fmt.Errorf("monitor: write %s: %w", path, err)
	}
	return nil
}
