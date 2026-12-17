//go:build js

package treebuilder

import (
	"github.com/linkerlin/leaves/v2/data"
	"github.com/linkerlin/leaves/v2/tree"
)

// BornHistAvailable js 无 Born hist 加速。
func BornHistAvailable() bool { return false }

// WebGPUHistAvailable js 无 WebGPU hist。
func WebGPUHistAvailable() bool { return false }

func scanHistGains(histG, histH []float64, sumG, sumH []float64, lambda float64, cfg Config) (int, float64) {
	recordGainScanPureCPU()
	return scanHistGainsCPUMinH(histG, histH, sumG, sumH, lambda, cfg.MinHessian)
}

// BuildHistGPU js 回退 CPU hist。
func BuildHistGPU(dm data.Matrix, indices []int, grad, hess []float64, cfg Config) *tree.TreeIR {
	cfg.UseGPUHist = false
	return BuildHist(dm, indices, grad, hess, cfg)
}
