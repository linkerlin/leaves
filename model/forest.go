package model

import "github.com/linkerlin/leaves/v2/tree"

// forestSource 可返回底层 ForestIR 的引擎。
type forestSource interface {
	Forest() *tree.ForestIR
}

// Forest 返回树模型的 ForestIR；线性模型返回 nil。
func (e *Ensemble) Forest() *tree.ForestIR {
	s, err := e.acquire()
	if err != nil {
		return nil
	}
	defer e.unpin(s)
	if fs, ok := s.eng.(forestSource); ok {
		return fs.Forest()
	}
	return nil
}
