package train

import (
	"bytes"
	"fmt"
	stdio "io"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	leavesio "github.com/linkerlin/leaves/v2/io"
	"github.com/linkerlin/leaves/v2/model"
)

func saveLeavesJSON(path string, ir *model.ModelIR, objective string) error {
	var buf bytes.Buffer
	if err := leavesio.SaveLeavesJSON(&buf, ir, objective); err != nil {
		return err
	}
	return fsatomic.WriteFileAtomic(path, buf.Bytes(), 0o644)
}

// Save 保存训练模型为 leaves.json（原子落盘）。
func (l *Learner) Save(path string) error {
	if l.booster == nil {
		return fmt.Errorf("train: not fitted")
	}
	return saveLeavesJSON(path, l.Model(), l.cfg.Objective)
}

// SaveTo 写入 leaves.json 到任意 Writer。
func (l *Learner) SaveTo(w stdio.Writer) error {
	if l.booster == nil {
		return fmt.Errorf("train: not fitted")
	}
	return leavesio.SaveLeavesJSON(w, l.Model(), l.cfg.Objective)
}
