package train

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/linkerlin/leaves/v2/booster"
	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	leavesio "github.com/linkerlin/leaves/v2/io"
)

// Checkpoint 训练检查点（原子持久化）。
type Checkpoint struct {
	Round                int                           `json:"round"`
	Objective            string                        `json:"objective"`
	Booster              string                        `json:"booster,omitempty"`
	NumClass             int                           `json:"num_class,omitempty"`
	NumTarget            int                           `json:"num_target,omitempty"`
	MultiOutputTree      bool                          `json:"multi_output_tree,omitempty"`
	BaseLearningRate     float64                       `json:"base_learning_rate,omitempty"`
	TweedieVariancePower float64                       `json:"tweedie_variance_power,omitempty"`
	ScalePosWeight       float64                       `json:"scale_pos_weight,omitempty"`
	MonotoneConstraints  []int                         `json:"monotone_constraints,omitempty"`
	DART                 *booster.DARTConfig           `json:"dart,omitempty"`
	EarlyBestScore       *float64                      `json:"early_best_score,omitempty"`
	EarlyBestRound       int                           `json:"early_best_round,omitempty"`
	EarlyNoImprove       int                           `json:"early_no_improve,omitempty"`
	EarlyMaximize        bool                          `json:"early_maximize,omitempty"`
	FeatureNames         []string                      `json:"feature_names,omitempty"`
	CategoryMaps         map[string]map[string]float64 `json:"category_maps,omitempty"`
	MetricHistory        []float64                     `json:"metric_history,omitempty"`
	Model                json.RawMessage               `json:"model"`
}

// SaveCheckpoint 原子保存当前训练检查点。
func (l *Learner) SaveCheckpoint(path string, round int) error {
	return SaveCheckpointFile(path, round, l)
}

// SaveCheckpointFile 使用内存缓冲 + 原子替换写入 round + model + 训练状态到 checkpoint JSON。
func SaveCheckpointFile(path string, round int, l *Learner) error {
	if l == nil || l.booster == nil {
		return fmt.Errorf("train: not fitted")
	}
	var modelBuf bytes.Buffer
	if err := leavesio.SaveLeavesJSON(&modelBuf, l.Model(), l.cfg.Objective); err != nil {
		return err
	}
	ckpt := Checkpoint{
		Round:                round,
		Objective:            l.cfg.Objective,
		Booster:              l.cfg.Booster,
		NumClass:             l.cfg.NumClass,
		NumTarget:            l.cfg.NumTarget,
		MultiOutputTree:      l.cfg.MultiOutputTree,
		BaseLearningRate:     l.baseLearningRate,
		TweedieVariancePower: l.cfg.TweedieVariancePower,
		ScalePosWeight:       l.cfg.ScalePosWeight,
		MonotoneConstraints:  append([]int(nil), l.cfg.MonotoneConstraints...),
		DART:                 l.cfg.DART,
		FeatureNames:         l.featureNames,
		CategoryMaps:         l.categoryMaps,
		MetricHistory:        l.metricHistory,
		Model:                json.RawMessage(bytes.TrimSpace(modelBuf.Bytes())),
	}
	if l.cfg.EarlyStop != nil && l.cfg.EarlyStop.bestRound > 0 {
		ckpt.EarlyBestRound = l.cfg.EarlyStop.bestRound
		ckpt.EarlyNoImprove = l.cfg.EarlyStop.noImprove
		ckpt.EarlyMaximize = l.cfg.EarlyStop.Maximize
		if s := l.cfg.EarlyStop.BestScore; !math.IsNaN(s) && !math.IsInf(s, 0) {
			v := s
			ckpt.EarlyBestScore = &v
		}
	}
	return fsatomic.WriteJSONAtomic(path, ckpt, 0o644)
}

// LoadCheckpointFile 加载检查点中的 round / objective / model JSON（以及兼容扩展状态）。
func LoadCheckpointFile(path string) (round int, objective string, modelJSON []byte, err error) {
	ckpt, err := loadFullCheckpoint(path)
	if err != nil {
		return 0, "", nil, err
	}
	return ckpt.Round, ckpt.Objective, ckpt.Model, nil
}

func loadFullCheckpoint(path string) (*Checkpoint, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var ckpt Checkpoint
	if err := json.Unmarshal(b, &ckpt); err != nil {
		return nil, err
	}
	return &ckpt, nil
}

// BestRound 返回早停最优轮次（未启用早停时返回 0）。
func (l *Learner) BestRound() int {
	if l.cfg.EarlyStop == nil {
		return 0
	}
	return l.cfg.EarlyStop.BestRound()
}
