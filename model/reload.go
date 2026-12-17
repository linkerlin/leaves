package model

import (
	"fmt"
	"sync/atomic"
)

// ReloadLoader 从 path 加载新 Ensemble（由 io / leaves 注册，避免 model↔io 循环依赖）。
type ReloadLoader func(path string, opts any) (*Ensemble, error)

var registeredReloadLoader atomic.Pointer[ReloadLoader]

// RegisterReloadLoader 注册热加载函数（在 io.init / leaves.init 中调用）。
func RegisterReloadLoader(fn ReloadLoader) {
	if fn == nil {
		registeredReloadLoader.Store(nil)
		return
	}
	registeredReloadLoader.Store(&fn)
}

// Reload 从 path 热加载模型并替换当前引擎。
// 模型文件的读取与反序列化在 reloadMu 保护下于 pubMu 临界区外完成，不阻塞并发 Close/ReplaceEngine；
// 若等待加载期间 Ensemble 已关闭，立即释放新引擎并返回 ErrEnsembleClosed。
func (e *Ensemble) Reload(path string, opts any) error {
	if e == nil {
		return fmt.Errorf("model: nil ensemble")
	}
	e.reloadMu.Lock()
	defer e.reloadMu.Unlock()
	if e.closed.Load() {
		return ErrEnsembleClosed
	}
	loaderPtr := registeredReloadLoader.Load()
	if loaderPtr == nil || *loaderPtr == nil {
		return fmt.Errorf("model: reload loader not registered: import github.com/linkerlin/leaves/v2/io")
	}
	next, err := (*loaderPtr)(path, opts)
	if err != nil {
		return err
	}
	if next == nil {
		return fmt.Errorf("model: loader returned nil ensemble for %s", path)
	}
	eng := next.DetachEngine()
	if eng == nil {
		return fmt.Errorf("model: loader returned empty engine for %s", path)
	}

	e.pubMu.Lock()
	defer e.pubMu.Unlock()
	if e.closed.Load() {
		_ = eng.Close()
		return ErrEnsembleClosed
	}
	return e.publishLocked(eng)
}
