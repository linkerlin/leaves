package treebuilder

import (
	"github.com/linkerlin/leaves/v2/data"
)

// BuildGlobalHistBinsExternal 多批次外存数据上构建全局直方图分箱。
func BuildGlobalHistBinsExternal(em data.ExternalMemoryMatrix, maxBin int, feats []int) *GlobalHistBins {
	if maxBin <= 0 {
		maxBin = 256
	}
	dm := data.Matrix(em)
	ncols := dm.NumCol()
	if len(feats) == 0 {
		feats = make([]int, ncols)
		for i := range feats {
			feats[i] = i
		}
	}
	out := &GlobalHistBins{
		byFeat: make([]FeatureBins, ncols),
		rowBin: make([][]int32, ncols),
	}
	for _, f := range feats {
		if f < 0 || f >= ncols {
			continue
		}
		vals := extractFeatureColumn(dm, f)
		cuts, numBins, st := histCutPointsWithStats(vals, maxBin)
		out.byFeat[f] = FeatureBins{
			Cuts:     cuts,
			NumBins:  numBins,
			MaxVal:   st.maxVal,
			HasNaN:   st.hasNaN,
			HasValid: st.hasValid,
		}
		if numBins <= 1 && (!st.hasNaN || !st.hasValid) {
			continue
		}
		out.rowBin[f] = computeRowBins(vals, cuts)
	}
	return out
}
