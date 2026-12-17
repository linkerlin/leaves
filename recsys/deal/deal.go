package deal

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	"github.com/linkerlin/leaves/v2/recsys"
)

// Config 发牌策略。
type Config struct {
	DeckSize   int
	MaxSameTag int
}

// DefaultConfig 默认发牌参数。
func DefaultConfig() Config {
	return Config{DeckSize: 10, MaxSameTag: 3}
}

// LogEntry 发牌日志行。
type LogEntry struct {
	User            string `json:"User"`
	InputCandidates int    `json:"input_candidates"`
	AfterDedup      int    `json:"after_dedup"`
	AfterTagFilter  int    `json:"after_tag_filter"`
	DroppedRecent   int    `json:"dropped_recent"`
	DroppedTag      int    `json:"dropped_tag"`
	Overflow        bool   `json:"overflow"`
}

// Run 对 scored manifest 按 User 发牌。
func Run(
	scored []recsys.ManifestRow,
	recentByUser map[string]map[string]struct{},
	cfg Config,
) ([]recsys.DealRow, []LogEntry, error) {
	if cfg.DeckSize <= 0 {
		cfg.DeckSize = 10
	}
	if cfg.MaxSameTag <= 0 {
		cfg.MaxSameTag = 3
	}
	byUser := groupScored(scored)
	users := sortedUsers(byUser)

	var all []recsys.DealRow
	var logs []LogEntry
	for _, user := range users {
		cands := byUser[user]
		sort.Slice(cands, func(i, j int) bool {
			iNaN := math.IsNaN(cands[i].Score)
			jNaN := math.IsNaN(cands[j].Score)
			if iNaN != jNaN {
				return !iNaN
			}
			if (iNaN && jNaN) || cands[i].Score == cands[j].Score {
				return cands[i].Item < cands[j].Item
			}
			return cands[i].Score > cands[j].Score
		})
		deduped := make([]recsys.ManifestRow, 0, len(cands))
		seenItem := make(map[string]struct{}, len(cands))
		for _, c := range cands {
			if _, dup := seenItem[c.Item]; dup {
				continue
			}
			seenItem[c.Item] = struct{}{}
			deduped = append(deduped, c)
		}
		recent := recentByUser[user]
		if recent == nil {
			recent = map[string]struct{}{}
		}

		var filtered []recsys.ManifestRow
		droppedRecent := 0
		for _, c := range deduped {
			if _, seen := recent[c.Item]; seen {
				droppedRecent++
				continue
			}
			filtered = append(filtered, c)
		}

		deck, afterTagFilter, droppedTag, overflow := pickWithTagLimit(filtered, cfg)
		for i := range deck {
			all = append(all, recsys.DealRow{
				User: user, Item: deck[i].Item, Tag: deck[i].Tag,
				Score: deck[i].Score, Rank: i + 1,
			})
		}
		logs = append(logs, LogEntry{
			User:            user,
			InputCandidates: len(cands),
			AfterDedup:      len(filtered),
			AfterTagFilter:  afterTagFilter,
			DroppedRecent:   droppedRecent,
			DroppedTag:      droppedTag,
			Overflow:        overflow,
		})
	}
	return all, logs, nil
}

func groupScored(rows []recsys.ManifestRow) map[string][]recsys.ManifestRow {
	m := map[string][]recsys.ManifestRow{}
	for _, r := range rows {
		m[r.User] = append(m[r.User], r)
	}
	return m
}

func sortedUsers(m map[string][]recsys.ManifestRow) []string {
	out := make([]string, 0, len(m))
	for u := range m {
		out = append(out, u)
	}
	sort.Strings(out)
	return out
}

func pickWithTagLimit(cands []recsys.ManifestRow, cfg Config) (deck []recsys.ManifestRow, afterTagFilter int, droppedTag int, overflow bool) {
	tagCnt := map[string]int{}
	for _, c := range cands {
		if tagCnt[c.Tag] >= cfg.MaxSameTag {
			droppedTag++
			continue
		}
		deck = append(deck, c)
		tagCnt[c.Tag]++
		if len(deck) >= cfg.DeckSize {
			return deck, len(deck), droppedTag, false
		}
	}
	afterTagFilter = len(deck)
	if len(deck) < cfg.DeckSize {
		overflow = fillOverflow(&deck, cands, cfg.DeckSize)
	}
	return deck, afterTagFilter, droppedTag, overflow
}

func fillOverflow(deck *[]recsys.ManifestRow, cands []recsys.ManifestRow, need int) bool {
	have := map[string]struct{}{}
	for _, d := range *deck {
		have[d.Item] = struct{}{}
	}
	added := false
	for _, c := range cands {
		if len(*deck) >= need {
			break
		}
		if _, ok := have[c.Item]; ok {
			continue
		}
		*deck = append(*deck, c)
		have[c.Item] = struct{}{}
		added = true
	}
	return added
}

// RecentItems 从 samples 构建用户已览 Item 集合。
func RecentItems(samples []recsys.Interaction) map[string]map[string]struct{} {
	out := map[string]map[string]struct{}{}
	for _, r := range samples {
		if out[r.User] == nil {
			out[r.User] = map[string]struct{}{}
		}
		out[r.User][r.Item] = struct{}{}
	}
	return out
}

// WriteLog 写发牌日志 JSONL（原子写）。
func WriteLog(path string, logs []LogEntry) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	for _, l := range logs {
		if err := enc.Encode(l); err != nil {
			return fmt.Errorf("deal: write log: %w", err)
		}
	}
	if err := fsatomic.WriteFileAtomic(path, buf.Bytes(), 0o644); err != nil {
		return fmt.Errorf("deal: write log: %w", err)
	}
	return nil
}

// ReadLog 读发牌日志 JSONL。
func ReadLog(path string) ([]LogEntry, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("deal: read log %s: %w", path, err)
	}
	var out []LogEntry
	for i, line := range splitLines(string(b)) {
		if line == "" {
			continue
		}
		var l LogEntry
		if err := json.Unmarshal([]byte(line), &l); err != nil {
			return nil, fmt.Errorf("deal: log line %d: %w", i+1, err)
		}
		out = append(out, l)
	}
	return out, nil
}

func splitLines(s string) []string {
	var out []string
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' {
			line := s[start:i]
			if len(line) > 0 && line[len(line)-1] == '\r' {
				line = line[:len(line)-1]
			}
			out = append(out, line)
			start = i + 1
		}
	}
	if start < len(s) {
		out = append(out, s[start:])
	}
	return out
}

// Validate 校验发牌结果：无 recent 重复、无 Item 重复、长度 ≤ deckSize。
// Tag 控重为软约束：候选 Tag 过少时 fillOverflow 可突破 MaxSameTag 以凑满 DeckSize。
func Validate(rows []recsys.DealRow, recent map[string]map[string]struct{}, maxSameTag, deckSize int) error {
	_ = maxSameTag
	byUser := map[string][]recsys.DealRow{}
	for _, r := range rows {
		byUser[r.User] = append(byUser[r.User], r)
	}
	for user, deck := range byUser {
		if len(deck) > deckSize {
			return fmt.Errorf("deal: user %s deck size %d > %d", user, len(deck), deckSize)
		}
		seenItem := map[string]struct{}{}
		seenRank := map[int]bool{}
		for _, d := range deck {
			if math.IsNaN(d.Score) || math.IsInf(d.Score, 0) {
				return fmt.Errorf("deal: non-finite score for %s/%s", user, d.Item)
			}
			if d.Rank < 1 || seenRank[d.Rank] {
				return fmt.Errorf("deal: invalid or duplicate rank %d for %s", d.Rank, user)
			}
			seenRank[d.Rank] = true
			if _, ok := seenItem[d.Item]; ok {
				return fmt.Errorf("deal: duplicate item %s for %s", d.Item, user)
			}
			seenItem[d.Item] = struct{}{}
			if rec, ok := recent[user]; ok {
				if _, hit := rec[d.Item]; hit {
					return fmt.Errorf("deal: recent item %s exposed for %s", d.Item, user)
				}
			}
		}
	}
	return nil
}
