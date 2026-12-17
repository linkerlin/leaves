//go:build windows && !js

package tree

import (
	bornwebgpu "github.com/born-ml/born/backend/webgpu"
)

func (e *BornEngine) bornMargins(vals []float64, rows, cols, nEst int) ([][]float64, error) {
	if e.usingGPU {
		if g, ok := e.gpu.(*bornwebgpu.Backend); ok && g != nil {
			return bornForestMarginsDenseGPU(g, e.forest, vals, rows, cols, nEst)
		}
	}
	cpu := e.ensureCPU()
	return bornForestMarginsDense(cpu, e.forest, vals, rows, cols, nEst)
}

func (e *BornEngine) bornWalkTreeBatch(fvals []float64, rows, cols int, t *TreeIR) []int32 {
	if e.usingGPU {
		if g, ok := e.gpu.(*bornwebgpu.Backend); ok && g != nil {
			valsF32 := f64SliceToF32(fvals)
			feats := bornDenseFeaturesF32(g, valsF32, rows, cols)
			return walkTreeBatchF32(g, feats, t).Data()
		}
	}
	cpu := e.ensureCPU()
	feats := bornDenseFeatures(cpu, fvals, rows, cols)
	return walkTreeBatch(cpu, feats, t).Data()
}
