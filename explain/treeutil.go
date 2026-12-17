package explain

import "github.com/linkerlin/leaves/v2/tree"

func treeDecision(t *tree.TreeIR, nodeIdx int, fvals []float64) bool {
	return tree.TreeDecision(t, nodeIdx, fvals)
}

func treeClassIndex(f *tree.ForestIR, treeIdx int) int {
	return tree.ForestTreeClassIndex(f, treeIdx)
}

func predictForestMargin(f *tree.ForestIR, fvals []float64, nEstimators int) float64 {
	return tree.ForestMargin(f, fvals, nEstimators)
}

func predictForestMargins(f *tree.ForestIR, fvals []float64, nEstimators int) []float64 {
	return tree.ForestMargins(f, fvals, nEstimators)
}
