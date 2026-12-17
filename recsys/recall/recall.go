package recall

import (
	"fmt"
	"math"
	"sort"

	"github.com/linkerlin/leaves/v2/recsys"
)

// Config 召回参数。
type Config struct {
	PerUser int // 默认 100
	// MaxKnown 召回中最多保留的「已交互」Item 数（供 LTR 正样本标签）。
	// 剩余槽位只填未交互 Item，便于发牌 recent 过滤后仍有候选。
	// 0 表示默认 min(40, PerUser/2)。
	MaxKnown int
	// HistorySamples 可选历史交互（非 train 切分用于构建用户偏好画像，避免使用未来测试标签）。
	HistorySamples []recsys.Interaction
}

// Run 为 split 内各 User 生成 PerUser 条召回。
// 策略：训练期可按历史交互构造 LTR 候选；非训练期（test/val）禁用未来标签偏好与真值分偏置。
func Run(
	split string,
	samples []recsys.Interaction,
	catalog []recsys.CatalogItem,
	featNames []string,
	userQIDs []recsys.UserQID,
	cfg Config,
) ([]recsys.RecallRow, error) {
	if cfg.PerUser <= 0 {
		cfg.PerUser = 100
	}
	if cfg.MaxKnown <= 0 {
		cfg.MaxKnown = cfg.PerUser / 2
		if cfg.MaxKnown > 40 {
			cfg.MaxKnown = 40
		}
		if cfg.MaxKnown < 1 {
			cfg.MaxKnown = 1
		}
	}
	userSet := usersForSplit(userQIDs, split)
	if len(userSet) == 0 {
		return nil, fmt.Errorf("recall: no users for split %q", split)
	}

	catByID := map[string]recsys.CatalogItem{}
	for _, it := range catalog {
		catByID[it.Item] = it
	}
	tagIndex := buildTagIndex(catalog)
	globalByPop := sortedByPop(catalog)
	isTrain := split == "train"
	var userPrefTags map[string]map[string]float64
	var knownByUser map[string][]knownItem
	if isTrain {
		userPrefTags = preferredTags(samples)
		knownByUser = knownItems(samples)
	} else {
		// 非训练集禁止读取评估期内真实交互样本或偏好，仅允许从历史交互提取。
		userPrefTags = preferredTags(cfg.HistorySamples)
	}

	users := make([]string, 0, len(userSet))
	for u := range userSet {
		users = append(users, u)
	}
	sort.Strings(users)

	var out []recsys.RecallRow
	for _, u := range users {
		rows, err := recallOneUser(u, isTrain, userPrefTags[u], knownByUser[u], catByID, tagIndex, globalByPop, cfg.PerUser, cfg.MaxKnown)
		if err != nil {
			return nil, err
		}
		out = append(out, rows...)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].User != out[j].User {
			return out[i].User < out[j].User
		}
		if out[i].RecallScore == out[j].RecallScore {
			return out[i].Item < out[j].Item
		}
		return out[i].RecallScore > out[j].RecallScore
	})
	_ = featNames
	return out, nil
}

func featAt(it recsys.CatalogItem, i int) float64 {
	if i >= 0 && i < len(it.Feats) {
		return it.Feats[i]
	}
	return 0
}

func usersForSplit(qids []recsys.UserQID, split string) map[string]int {
	m := map[string]int{}
	for _, r := range qids {
		if r.Split == split {
			m[r.User] = r.QID
		}
	}
	return m
}

func preferredTags(samples []recsys.Interaction) map[string]map[string]float64 {
	scores := map[string]map[string]float64{}
	for _, r := range samples {
		if scores[r.User] == nil {
			scores[r.User] = map[string]float64{}
		}
		scores[r.User][r.Tag] += r.Score
	}
	return scores
}

type knownItem struct {
	item  string
	score float64
	tag   string
}

func knownItems(samples []recsys.Interaction) map[string][]knownItem {
	// 同 (user,item) 取最高分
	best := map[string]map[string]knownItem{}
	for _, r := range samples {
		if best[r.User] == nil {
			best[r.User] = map[string]knownItem{}
		}
		prev, ok := best[r.User][r.Item]
		if !ok || r.Score > prev.score {
			best[r.User][r.Item] = knownItem{item: r.Item, score: r.Score, tag: r.Tag}
		}
	}
	out := map[string][]knownItem{}
	for u, m := range best {
		list := make([]knownItem, 0, len(m))
		for _, v := range m {
			list = append(list, v)
		}
		sort.Slice(list, func(i, j int) bool {
			if list[i].score == list[j].score {
				return list[i].item < list[j].item
			}
			return list[i].score > list[j].score
		})
		out[u] = list
	}
	return out
}

func buildTagIndex(catalog []recsys.CatalogItem) map[string][]recsys.CatalogItem {
	idx := map[string][]recsys.CatalogItem{}
	for _, it := range catalog {
		idx[it.Tag] = append(idx[it.Tag], it)
	}
	for tag := range idx {
		sort.Slice(idx[tag], func(i, j int) bool {
			fi, fj := featAt(idx[tag][i], 0), featAt(idx[tag][j], 0)
			if fi == fj {
				return idx[tag][i].Item < idx[tag][j].Item
			}
			return fi > fj
		})
	}
	return idx
}

func sortedByPop(catalog []recsys.CatalogItem) []recsys.CatalogItem {
	out := append([]recsys.CatalogItem(nil), catalog...)
	sort.Slice(out, func(i, j int) bool {
		fi, fj := featAt(out[i], 0), featAt(out[j], 0)
		if fi == fj {
			return out[i].Item < out[j].Item
		}
		return fi > fj
	})
	return out
}

func recallOneUser(
	user string,
	isTrain bool,
	tagScores map[string]float64,
	known []knownItem,
	catByID map[string]recsys.CatalogItem,
	tagIndex map[string][]recsys.CatalogItem,
	global []recsys.CatalogItem,
	need, maxKnown int,
) ([]recsys.RecallRow, error) {
	type tagRank struct {
		tag   string
		score float64
	}
	var tags []tagRank
	for t, s := range tagScores {
		tags = append(tags, tagRank{t, s})
	}
	sort.Slice(tags, func(i, j int) bool {
		if tags[i].score == tags[j].score {
			return tags[i].tag < tags[j].tag
		}
		return tags[i].score > tags[j].score
	})
	if len(tags) == 0 {
		for t := range tagIndex {
			tags = append(tags, tagRank{t, 0})
		}
		sort.Slice(tags, func(i, j int) bool { return tags[i].tag < tags[j].tag })
	}

	seen := map[string]struct{}{}
	var out []recsys.RecallRow
	pick := func(it recsys.CatalogItem, rs float64) {
		if _, ok := seen[it.Item]; ok {
			return
		}
		seen[it.Item] = struct{}{}
		out = append(out, recsys.RecallRow{
			User: user, Item: it.Item, Tag: it.Tag,
			RecallScore: rs,
			Feats:       append([]float64(nil), it.Feats...),
		})
	}

	// 1) 待评测/训练正样本候选池（LTR 标签）：非训练期严格禁用真值 score 抬高 RecallScore。
	nKnown := 0
	for _, k := range known {
		if nKnown >= maxKnown || len(out) >= need {
			break
		}
		it, ok := catByID[k.item]
		if !ok {
			// catalog 缺项时用交互 Tag + 零特征兜底
			it = recsys.CatalogItem{Item: k.item, Tag: k.tag, Feats: []float64{0, 0, 0, 0}}
		}
		var rs float64
		if isTrain {
			rs = 1.0 + 0.2*k.score
			if len(it.Feats) > 0 {
				rs += 0.1 * featAt(it, 0)
			}
		} else {
			rs = 0.3*featAt(it, 0) + 0.2*featAt(it, 1)
		}
		pick(it, rs)
		nKnown++
	}

	// 2) 未交互：按归一化历史偏好 Tag 权重与特征热度统一打分排序
	maxTagScore := 0.0
	for _, s := range tagScores {
		if s > maxTagScore {
			maxTagScore = s
		}
	}
	if len(out) < need {
		type scoredCand struct {
			it recsys.CatalogItem
			rs float64
		}
		var cands []scoredCand
		for _, it := range global {
			if _, ok := seen[it.Item]; ok {
				continue
			}
			tagNorm := 0.0
			if maxTagScore > 0 {
				tagNorm = tagScores[it.Tag] / maxTagScore
			}
			rs := 0.5*tagNorm + 0.3*featAt(it, 0) + 0.2*featAt(it, 1)
			cands = append(cands, scoredCand{it: it, rs: rs})
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].rs == cands[j].rs {
				return cands[i].it.Item < cands[j].it.Item
			}
			return cands[i].rs > cands[j].rs
		})
		for _, c := range cands {
			if len(out) >= need {
				break
			}
			pick(c.it, c.rs)
		}
	}
	_ = tags
	if len(out) != need {
		return nil, fmt.Errorf("recall: user %s got %d items, want %d", user, len(out), need)
	}
	return out, nil
}

// Validate 校验每 User 恰 need 条且无 Item 重复。
func Validate(rows []recsys.RecallRow, need int) error {
	count := map[string]int{}
	items := map[string]map[string]struct{}{}
	for _, r := range rows {
		count[r.User]++
		if items[r.User] == nil {
			items[r.User] = map[string]struct{}{}
		}
		if _, ok := items[r.User][r.Item]; ok {
			return fmt.Errorf("recall: duplicate item %s for user %s", r.Item, r.User)
		}
		items[r.User][r.Item] = struct{}{}
	}
	for u, c := range count {
		if c != need {
			return fmt.Errorf("recall: user %s has %d items, want %d", u, c, need)
		}
	}
	return nil
}

// MaxRecallScore 辅助测试。
func MaxRecallScore(rows []recsys.RecallRow) float64 {
	max := -math.MaxFloat64
	for _, r := range rows {
		if r.RecallScore > max {
			max = r.RecallScore
		}
	}
	return max
}
