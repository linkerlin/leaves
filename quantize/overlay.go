package quantize

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	"github.com/linkerlin/leaves/v2/tree"
)

// Overlay 是量化参数的可序列化侧车：引用 base 模型的 ForestIR，只存量化叠加层。
// 这样持久化不重复整棵树（base leaves.json 已含完整森林），重建时 base + overlay 即可。
type Overlay struct {
	Base        string    `json:"base,omitempty"` // 相对 base leaves.json（重建时解析）
	Levels      int       `json:"levels"`
	FeatureMin  []float64 `json:"feature_min"`
	FeatureSpan []float64 `json:"feature_span"`
	QThreshold  [][]int8  `json:"q_threshold"`
	Quantized   [][]bool  `json:"quantized"`
}

// Overlay 从已量化的森林导出可持久化侧车。
func (qf *QuantizedForest) Overlay(base string) Overlay {
	return Overlay{
		Base:        base,
		Levels:      qf.levels,
		FeatureMin:  qf.FeatureMin,
		FeatureSpan: qf.FeatureSpan,
		QThreshold:  qf.QThreshold,
		Quantized:   qf.Quantized,
	}
}

// FromOverlay 用 base ForestIR + 量化 overlay 重建 QuantizedForest（重建 inference 用）。
func FromOverlay(f *tree.ForestIR, ov Overlay) (*QuantizedForest, error) {
	if f == nil {
		return nil, fmt.Errorf("quantize: nil base forest")
	}
	levels := ov.Levels
	if levels == 0 {
		levels = Levels
	}
	if levels < 1 || levels > Levels {
		return nil, fmt.Errorf("quantize: overlay levels %d out of range [1, %d]", levels, Levels)
	}
	nFeat := f.NumFeatures
	if nFeat <= 0 {
		nFeat = 1
	}
	if len(ov.FeatureMin) < nFeat || len(ov.FeatureSpan) < nFeat {
		return nil, fmt.Errorf("quantize: overlay feature bounds len (%d, %d) < num_features %d",
			len(ov.FeatureMin), len(ov.FeatureSpan), nFeat)
	}
	for i := 0; i < nFeat; i++ {
		if math.IsNaN(ov.FeatureMin[i]) || math.IsInf(ov.FeatureMin[i], 0) {
			return nil, fmt.Errorf("quantize: non-finite overlay feature_min[%d]", i)
		}
		if math.IsNaN(ov.FeatureSpan[i]) || math.IsInf(ov.FeatureSpan[i], 0) || ov.FeatureSpan[i] < 0 {
			return nil, fmt.Errorf("quantize: invalid overlay feature_span[%d]=%v", i, ov.FeatureSpan[i])
		}
	}
	if len(ov.QThreshold) != len(f.Trees) {
		return nil, fmt.Errorf("quantize: overlay q_threshold trees %d != base trees %d", len(ov.QThreshold), len(f.Trees))
	}
	if len(ov.Quantized) != len(f.Trees) {
		return nil, fmt.Errorf("quantize: overlay quantized trees %d != base trees %d", len(ov.Quantized), len(f.Trees))
	}
	for ti := range f.Trees {
		if len(ov.QThreshold[ti]) != f.Trees[ti].NumNodes {
			return nil, fmt.Errorf("quantize: overlay tree %d q_threshold nodes %d != base %d",
				ti, len(ov.QThreshold[ti]), f.Trees[ti].NumNodes)
		}
		if len(ov.Quantized[ti]) != f.Trees[ti].NumNodes {
			return nil, fmt.Errorf("quantize: overlay tree %d quantized nodes %d != base %d",
				ti, len(ov.Quantized[ti]), f.Trees[ti].NumNodes)
		}
		for ni := 0; ni < f.Trees[ti].NumNodes; ni++ {
			if ov.Quantized[ti][ni] && (ov.QThreshold[ti][ni] < 0 || int(ov.QThreshold[ti][ni]) > levels) {
				return nil, fmt.Errorf("quantize: overlay tree %d node %d q_threshold=%d out of range [0,%d]",
					ti, ni, ov.QThreshold[ti][ni], levels)
			}
		}
	}
	return &QuantizedForest{
		Forest:      *f, // 推理只读；浅拷贝足够
		FeatureMin:  ov.FeatureMin,
		FeatureSpan: ov.FeatureSpan,
		QThreshold:  ov.QThreshold,
		Quantized:   ov.Quantized,
		levels:      levels,
	}, nil
}

// SaveOverlayFile 把量化侧车原子写入 JSON。
func SaveOverlayFile(path, base string, qf *QuantizedForest) error {
	if qf == nil {
		return fmt.Errorf("quantize: nil quantized forest")
	}
	return fsatomic.WriteJSONAtomic(path, qf.Overlay(base), 0o644)
}

// LoadOverlayFile 读取量化侧车 JSON。
func LoadOverlayFile(path string) (Overlay, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Overlay{}, err
	}
	var ov Overlay
	if err := json.Unmarshal(b, &ov); err != nil {
		return Overlay{}, err
	}
	return ov, nil
}
