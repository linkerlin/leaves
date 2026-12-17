package treebuilder

import (
	"math"

	"github.com/linkerlin/leaves/v2/data"
)

func accumulateHistCPU(
	feat int,
	idx []int,
	grad, hess []float64,
	numBins int,
	dm data.Matrix,
	row []float64,
	cuts []float64,
	cfg Config,
) (histG, histH []float64) {
	histG, histH, _, _, _ = accumulateHistWithNaN(feat, idx, grad, hess, numBins, dm, row, cuts, cfg)
	return histG, histH
}

func accumulateHistWithNaN(
	feat int,
	idx []int,
	grad, hess []float64,
	numBins int,
	dm data.Matrix,
	row []float64,
	cuts []float64,
	cfg Config,
) (histG, histH, nanG, nanH []float64, hasNaN bool) {
	k := cfg.OutputDim
	if k < 1 {
		k = 1
	}
	if numBins < 1 {
		numBins = 1
	}
	histG = make([]float64, numBins*k)
	histH = make([]float64, numBins*k)
	nanG = make([]float64, k)
	nanH = make([]float64, k)

	if cfg.GlobalBins != nil {
		if rowBins := cfg.GlobalBins.RowBin(feat); rowBins != nil {
			for _, i := range idx {
				b := int(rowBins[i])
				base := i * k
				if b < 0 || b >= numBins {
					hasNaN = true
					for c := 0; c < k; c++ {
						nanG[c] += grad[base+c]
						nanH[c] += hess[base+c]
					}
					continue
				}
				bk := b * k
				for c := 0; c < k; c++ {
					histG[bk+c] += grad[base+c]
					histH[bk+c] += hess[base+c]
				}
			}
			recordHistBuildCPU()
			return histG, histH, nanG, nanH, hasNaN
		}
	}

	for _, i := range idx {
		_ = dm.Row(i, row)
		b := valueToBinCuts(row[feat], cuts)
		base := i * k
		if b < 0 || b >= numBins {
			hasNaN = true
			for c := 0; c < k; c++ {
				nanG[c] += grad[base+c]
				nanH[c] += hess[base+c]
			}
			continue
		}
		bk := b * k
		for c := 0; c < k; c++ {
			histG[bk+c] += grad[base+c]
			histH[bk+c] += hess[base+c]
		}
	}
	recordHistBuildCPU()
	return histG, histH, nanG, nanH, hasNaN
}

func accumulateHist(
	feat int,
	idx []int,
	grad, hess []float64,
	numBins int,
	dm data.Matrix,
	row []float64,
	cuts []float64,
	cfg Config,
) (histG, histH []float64) {
	return accumulateHistCPU(feat, idx, grad, hess, numBins, dm, row, cuts, cfg)
}

func gatherSubsetF64(src []float64, idx []int) []float64 {
	out := make([]float64, len(idx))
	for j, i := range idx {
		out[j] = src[i]
	}
	return out
}

func gatherSubsetBins(rowBins []int32, idx []int) []int32 {
	out := make([]int32, len(idx))
	for j, i := range idx {
		v := rowBins[i]
		if v < 0 {
			v = 0
		}
		out[j] = v
	}
	return out
}

func f64ToF32Slice(in []float64) []float32 {
	out := make([]float32, len(in))
	for i, v := range in {
		out[i] = float32(v)
	}
	return out
}

func f32ToF64Slice(in []float32) []float64 {
	out := make([]float64, len(in))
	for i, v := range in {
		out[i] = float64(v)
	}
	return out
}

func maxFiniteInIdx(dm data.Matrix, idx []int, feat int, row []float64) (float64, bool) {
	found := false
	maxV := math.Inf(-1)
	for _, i := range idx {
		_ = dm.Row(i, row)
		v := row[feat]
		if math.IsNaN(v) {
			continue
		}
		if !found || v > maxV {
			maxV = v
			found = true
		}
	}
	return maxV, found
}
