package treebuilder

import (
	"math"
	"sort"

	"github.com/linkerlin/leaves/v2/data"
)

func isValidCat32(v float64) (int, bool) {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	iv := int(v)
	if iv < 0 || iv >= 32 || float64(iv) != v {
		return 0, false
	}
	return iv, true
}

type catBucket struct {
	cat  int
	g, h []float64
	cnt  int
}

// bestCategoricalSplit 单遍 O(N) 汇总各类别梯度与 NaN 梯度，评估单类别 one-vs-rest 分裂与 NaN 默认方向。
func bestCategoricalSplit(
	dm data.Matrix,
	idx []int,
	feat int,
	grad, hess []float64,
	sumG, sumH []float64,
	k int,
	row []float64,
	cfg Config,
) (gain float64, thr float64, defaultLeft bool, left, right []int, ok bool) {
	if k < 1 {
		k = 1
	}
	var buckets [32]*catBucket
	var activeCats []int
	nanG := make([]float64, k)
	nanH := make([]float64, k)
	nanCnt := 0

	for _, i := range idx {
		_ = dm.Row(i, row)
		v := row[feat]
		base := i * k
		if math.IsNaN(v) {
			nanCnt++
			for c := 0; c < k; c++ {
				nanG[c] += grad[base+c]
				nanH[c] += hess[base+c]
			}
			continue
		}
		iv, valid := isValidCat32(v)
		if !valid {
			continue
		}
		b := buckets[iv]
		if b == nil {
			b = &catBucket{
				cat: iv,
				g:   make([]float64, k),
				h:   make([]float64, k),
			}
			buckets[iv] = b
			activeCats = append(activeCats, iv)
		}
		b.cnt++
		for c := 0; c < k; c++ {
			b.g[c] += grad[base+c]
			b.h[c] += hess[base+c]
		}
	}

	if len(activeCats) == 0 || (len(activeCats) == 1 && nanCnt == 0) {
		return 0, 0, true, nil, nil, false
	}
	sort.Ints(activeCats)

	bestGain := cfg.Gamma
	bestCat := 0
	bestDefLeft := true
	totalN := len(idx)

	gl := make([]float64, k)
	hl := make([]float64, k)
	gr := make([]float64, k)
	hr := make([]float64, k)

	tryDir := func(cat int, defLeft bool) {
		b := buckets[cat]
		leftCnt := b.cnt
		if defLeft {
			leftCnt += nanCnt
		}
		rightCnt := totalN - leftCnt
		if leftCnt == 0 || rightCnt == 0 {
			return
		}
		for c := 0; c < k; c++ {
			lvG := b.g[c]
			lvH := b.h[c]
			if defLeft {
				lvG += nanG[c]
				lvH += nanH[c]
			}
			gl[c] = lvG
			hl[c] = lvH
			gr[c] = sumG[c] - lvG
			hr[c] = sumH[c] - lvH
		}
		g := splitGainMinH(gl, hl, gr, hr, sumG, sumH, cfg.Lambda, cfg.MinHessian)
		if g > bestGain {
			bestGain = g
			bestCat = cat
			bestDefLeft = defLeft
			ok = true
		}
	}

	for _, cat := range activeCats {
		if nanCnt > 0 {
			tryDir(cat, true)
			tryDir(cat, false)
		} else {
			tryDir(cat, true)
		}
	}
	if !ok {
		return 0, 0, true, nil, nil, false
	}
	left, right = splitCatEqualsWithDefault(dm, idx, feat, bestCat, bestDefLeft, row)
	if len(left) == 0 || len(right) == 0 {
		return 0, 0, true, nil, nil, false
	}
	return bestGain, float64(bestCat), bestDefLeft, left, right, true
}

func splitCatEqualsWithDefault(
	dm data.Matrix,
	idx []int,
	feat int,
	val int,
	defaultLeft bool,
	row []float64,
) (left, right []int) {
	for _, i := range idx {
		_ = dm.Row(i, row)
		v := row[feat]
		if math.IsNaN(v) {
			if defaultLeft {
				left = append(left, i)
			} else {
				right = append(right, i)
			}
			continue
		}
		iv, valid := isValidCat32(v)
		if valid && iv == val {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	return left, right
}
