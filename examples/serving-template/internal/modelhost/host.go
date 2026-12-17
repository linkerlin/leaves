package modelhost

import (
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/linkerlin/leaves/v2"
	"github.com/linkerlin/leaves/v2/model"
)

// HostMeta captures an atomic point-in-time snapshot of the hosted model state.
type HostMeta struct {
	Path        string
	NFeatures   int
	NOutputs    int
	Ready       bool
	LoadedAt    time.Time
	ReloadCount uint64
}

type modelSlot struct {
	ens         *model.Ensemble
	path        string
	nFeat       int
	nOut        int
	loadedAt    time.Time
	reloadCount uint64

	refs        atomic.Int64
	retired     atomic.Bool
	closeOnce   sync.Once
	closeErr    error
	drainedOnce sync.Once
	drained     chan struct{}
	finish      func()
}

func newModelSlot(ens *model.Ensemble, path string, reloadCount uint64) *modelSlot {
	return &modelSlot{
		ens:         ens,
		path:        path,
		nFeat:       ens.NFeatures(),
		nOut:        ens.NOutputGroups(),
		loadedAt:    time.Now().UTC(),
		reloadCount: reloadCount,
		drained:     make(chan struct{}),
	}
}

func (s *modelSlot) closeEnsemble() error {
	s.closeOnce.Do(func() {
		defer func() {
			if s.finish != nil {
				s.finish()
			}
		}()
		if s.ens != nil {
			s.closeErr = s.ens.Close()
		}
	})
	if s.drained != nil {
		s.drainedOnce.Do(func() {
			close(s.drained)
		})
	}
	return s.closeErr
}

func (s *modelSlot) retire() {
	if s == nil {
		return
	}
	s.retired.Store(true)
	if s.refs.Load() == 0 {
		_ = s.closeEnsemble()
	}
}

// Lease pins a single active model slot across metadata inspection and prediction
// so concurrent reloads cannot cause metadata/inference dimension skew.
type Lease struct {
	host *Host
	slot *modelSlot
}

// NFeatures returns the feature dimension of the pinned model slot.
func (l *Lease) NFeatures() int { return l.slot.nFeat }

// NOutputs returns the output group count of the pinned model slot.
func (l *Lease) NOutputs() int { return l.slot.nOut }

// PredictDense predicts on the pinned model slot.
func (l *Lease) PredictDense(vals []float64, nrows, ncols int, out []float64) error {
	return l.slot.ens.PredictDense(vals, nrows, ncols, out, 0, 0)
}

// PredictSingle predicts a single row on output group 0 on the pinned model slot.
func (l *Lease) PredictSingle(x []float64) float64 {
	return l.slot.ens.PredictSingle(x, 0)
}

// Release releases the reference held on the pinned model slot.
func (l *Lease) Release() {
	if l != nil && l.host != nil && l.slot != nil {
		l.host.release(l.slot)
		l.slot = nil
		l.host = nil
	}
}

// Host is a concurrency-safe model container supporting lock-free predictions
// and zero-race atomic hot reloads.
type Host struct {
	slot     atomic.Pointer[modelSlot]
	reloadMu sync.Mutex
	closed   atomic.Bool
	slotsWG  sync.WaitGroup
}

// Load loads a model from path into a new Host.
func Load(path string) (*Host, error) {
	ens, err := leaves.LoadFromFile(path, leaves.DefaultLoadOptions())
	if err != nil {
		return nil, fmt.Errorf("load model %s: %w", path, err)
	}
	h := &Host{}
	s := newModelSlot(ens, path, 0)
	h.track(s)
	h.slot.Store(s)
	return h, nil
}

func (h *Host) track(s *modelSlot) {
	s.finish = h.slotsWG.Done
	h.slotsWG.Add(1)
}

func (h *Host) acquire() (*modelSlot, bool) {
	if h == nil || h.closed.Load() {
		return nil, false
	}
	for {
		s := h.slot.Load()
		if s == nil {
			return nil, false
		}
		s.refs.Add(1)
		// Re-check retired and active pointer after incrementing refs to
		// guarantee closeOnce never executes while a caller holds a reference.
		if !s.retired.Load() && h.slot.Load() == s && !h.closed.Load() {
			return s, true
		}
		s.refs.Add(-1)
		if s.retired.Load() && s.refs.Load() == 0 {
			_ = s.closeEnsemble()
		}
		if h.closed.Load() {
			return nil, false
		}
	}
}

func (h *Host) release(s *modelSlot) {
	if s == nil {
		return
	}
	if s.refs.Add(-1) == 0 && s.retired.Load() {
		_ = s.closeEnsemble()
	}
}

// Acquire pins the active model slot for atomic metadata inspection + inference.
func (h *Host) Acquire() (*Lease, error) {
	s, ok := h.acquire()
	if !ok {
		return nil, fmt.Errorf("model not loaded")
	}
	return &Lease{host: h, slot: s}, nil
}

// Snapshot returns a consistent atomic view of the current model metadata.
func (h *Host) Snapshot() HostMeta {
	if h == nil || h.closed.Load() {
		return HostMeta{}
	}
	s := h.slot.Load()
	if s == nil {
		return HostMeta{}
	}
	return HostMeta{
		Path:        s.path,
		NFeatures:   s.nFeat,
		NOutputs:    s.nOut,
		Ready:       s.ens != nil && !s.retired.Load(),
		LoadedAt:    s.loadedAt,
		ReloadCount: s.reloadCount,
	}
}

// Path returns the currently active model path.
func (h *Host) Path() string {
	return h.Snapshot().Path
}

// Meta returns the current model feature count and output group count.
func (h *Host) Meta() (nFeat, nOut int) {
	snap := h.Snapshot()
	return snap.NFeatures, snap.NOutputs
}

// Ready reports whether a live model is currently loaded.
func (h *Host) Ready() bool {
	return h.Snapshot().Ready
}

// Reload loads a new model from path and atomically swaps it in; the old model
// remains active if loading fails and is closed once all in-flight predictions drain.
func (h *Host) Reload(path string) error {
	return h.ReloadFile(path, path)
}

// ReloadFile loads the bytes at filePath and records logicalPath as the active path.
// filePath is a private copy when the caller has already checked the opened file.
func (h *Host) ReloadFile(logicalPath, filePath string) error {
	if strings.TrimSpace(logicalPath) == "" || strings.TrimSpace(filePath) == "" {
		return fmt.Errorf("empty model path")
	}
	if h.closed.Load() {
		return fmt.Errorf("host is closed")
	}
	// Load and deserialize outside reloadMu so slow disk/format parsing never stalls concurrent Close/health checks.
	ens, err := leaves.LoadFromFile(filePath, leaves.DefaultLoadOptions())
	if err != nil {
		return fmt.Errorf("reload %s: %w", logicalPath, err)
	}
	h.reloadMu.Lock()
	defer h.reloadMu.Unlock()
	if h.closed.Load() {
		_ = ens.Close()
		return fmt.Errorf("host is closed")
	}
	return h.publishLocked(logicalPath, ens)
}

func (h *Host) publishLocked(logicalPath string, ens *model.Ensemble) error {
	if ens == nil {
		return fmt.Errorf("nil ensemble")
	}
	if h.closed.Load() {
		_ = ens.Close()
		return fmt.Errorf("host is closed")
	}
	old := h.slot.Load()
	var nextCount uint64 = 1
	if old != nil {
		nextCount = old.reloadCount + 1
	}
	next := newModelSlot(ens, logicalPath, nextCount)
	h.track(next)
	h.slot.Store(next)
	if old != nil {
		old.retire()
	}
	return nil
}

// PredictDense performs batch prediction safely across concurrent reloads.
func (h *Host) PredictDense(vals []float64, nrows, ncols int, out []float64) error {
	s, ok := h.acquire()
	if !ok {
		return fmt.Errorf("model not loaded")
	}
	defer h.release(s)
	return s.ens.PredictDense(vals, nrows, ncols, out, 0, 0)
}

// PredictSingleErr performs single-row prediction on output group 0, returning an error if unloaded.
func (h *Host) PredictSingleErr(x []float64) (float64, error) {
	s, ok := h.acquire()
	if !ok {
		return 0, fmt.Errorf("model not loaded")
	}
	defer h.release(s)
	return s.ens.PredictSingle(x, 0), nil
}

// PredictSingle performs single-row prediction on output group 0 safely.
func (h *Host) PredictSingle(x []float64) float64 {
	v, err := h.PredictSingleErr(x)
	if err != nil {
		return 0
	}
	return v
}

// Close marks the host closed and waits for active predictions to drain before closing.
func (h *Host) Close() error {
	if h == nil {
		return nil
	}
	h.reloadMu.Lock()
	defer h.reloadMu.Unlock()
	if h.closed.Swap(true) {
		return nil
	}
	old := h.slot.Swap(nil)
	if old != nil {
		old.retired.Store(true)
		if old.refs.Load() == 0 {
			_ = old.closeEnsemble()
		}
	}
	// Retired generations keep their own refs. Wait until every one of them
	// has closed, not only the slot that was current at shutdown.
	// reloadMu is held across Wait, so a second Close blocks here until the
	// drain finishes instead of returning while a generation is still open.
	h.slotsWG.Wait()
	if old != nil {
		return old.closeErr
	}
	return nil
}
