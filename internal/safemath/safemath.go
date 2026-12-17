package safemath

import (
	"fmt"
	"math"
)

// CheckedMulInt 安全乘法：a < 0、b < 0 或整数溢出时返回 (0, false)。
func CheckedMulInt(a, b int) (int, bool) {
	if a < 0 || b < 0 {
		return 0, false
	}
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > math.MaxInt/b {
		return 0, false
	}
	return a * b, true
}

// CheckedAddInt 安全加法：a < 0、b < 0 或整数溢出时返回 (0, false)。
func CheckedAddInt(a, b int) (int, bool) {
	if a < 0 || b < 0 || a > math.MaxInt-b {
		return 0, false
	}
	return a + b, true
}

// ValidateCSR 校验 CSR 稀疏矩阵结构的完整性并返回行数。
func ValidateCSR(indptr, cols []int, vals []float64) (int, error) {
	if len(indptr) == 0 {
		return 0, fmt.Errorf("invalid csr indptr: empty")
	}
	if len(cols) != len(vals) {
		return 0, fmt.Errorf("csr cols (%d) != vals (%d)", len(cols), len(vals))
	}
	nRows := len(indptr) - 1
	prev := 0
	for i := 0; i <= nRows; i++ {
		p := indptr[i]
		if p < prev || p < 0 || p > len(cols) {
			return 0, fmt.Errorf("invalid csr indptr[%d]=%d (cols=%d)", i, p, len(cols))
		}
		prev = p
	}
	for j, c := range cols {
		if c < 0 {
			return 0, fmt.Errorf("negative csr column index cols[%d]=%d", j, c)
		}
	}
	return nRows, nil
}
