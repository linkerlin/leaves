//go:build !windows && !js

package tree

import (
	"fmt"
)

func (e *BornEngine) bornMargins(vals []float64, rows, cols, nEst int) ([][]float64, error) {
	cpu := e.ensureCPU()
	return bornForestMarginsDense(cpu, e.forest, vals, rows, cols, nEst)
}

func (e *BornEngine) bornWalkTreeBatch(fvals []float64, rows, cols int, t *TreeIR) []int32 {
	cpu := e.ensureCPU()
	feats := bornDenseFeatures(cpu, fvals, rows, cols)
	return walkTreeBatch(cpu, feats, t).Data()
}

func bornForestMarginsDenseGPU(b any, f *ForestIR, vals []float64, rows, cols, nEst int) ([][]float64, error) {
	_ = b
	_ = f
	return nil, fmt.Errorf("born: gpu margins require windows")
}
