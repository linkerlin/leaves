package handler

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/example/leaves-serving/internal/modelhost"
)

const defaultMaxBodyBytes int64 = 4 << 20
const defaultMaxModelBytes int64 = 512 << 20

// maxPredictFloats bounds one dense request matrix and its output buffer.
// 1,048,576 float64 values is 8 MiB. Row count alone does not bound NFeatures * NRows.
const maxPredictFloats = 1 << 20

// API holds HTTP handlers and runtime limits/auth policy.
type API struct {
	Host             *modelhost.Host
	MaxBatch         int
	MaxBodyBytes     int64
	MaxModelBytes    int64
	AdminToken       string
	ModelAllowDir    string
	MaxPredictFloats int
	PredRequests     atomic.Uint64
	PredRows         atomic.Uint64
	PredErrors       atomic.Uint64
	ReloadErrors     atomic.Uint64
	Draining         atomic.Bool
	StartedAt        time.Time
	reloadSemOnce    sync.Once
	reloadSem        chan struct{}
}

func (a *API) acquireReloadSlot(ctx context.Context) (func(), bool) {
	a.reloadSemOnce.Do(func() {
		a.reloadSem = make(chan struct{}, 1)
	})
	select {
	case a.reloadSem <- struct{}{}:
		return func() { <-a.reloadSem }, true
	case <-ctx.Done():
		return func() {}, false
	}
}

type errorBody struct {
	Error string `json:"error"`
	Hint  string `json:"hint,omitempty"`
}

type predictRequest struct {
	Features []float64   `json:"features"`
	Rows     [][]float64 `json:"rows"`
	Batch    [][]float64 `json:"batch"`
	NRows    int         `json:"nrows"`
	NCols    int         `json:"ncols"`
}

type predictResponse struct {
	Prediction  *float64    `json:"prediction,omitempty"`
	Predictions []float64   `json:"predictions,omitempty"`
	Matrix      [][]float64 `json:"matrix,omitempty"`
	NRows       int         `json:"nrows,omitempty"`
	NOut        int         `json:"n_outputs,omitempty"`
}

type metaResponse struct {
	ModelPath   string `json:"model_path"`
	NFeatures   int    `json:"n_features"`
	NOutputs    int    `json:"n_outputs"`
	Ready       bool   `json:"ready"`
	LoadedAt    string `json:"loaded_at,omitempty"`
	ReloadCount uint64 `json:"reload_count"`
}

type metricsResponse struct {
	UptimeSec    float64 `json:"uptime_sec"`
	PredRequests uint64  `json:"pred_requests"`
	PredRows     uint64  `json:"pred_rows"`
	PredErrors   uint64  `json:"pred_errors"`
	ReloadErrors uint64  `json:"reload_errors"`
}

type reloadRequest struct {
	Path string `json:"path"`
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		b = []byte(`{"error":"response encode failed"}`)
		code = http.StatusInternalServerError
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_, _ = w.Write(append(b, '\n'))
}

func writeErr(w http.ResponseWriter, code int, msg, hint string) {
	writeJSON(w, code, errorBody{Error: msg, Hint: hint})
}

func (a *API) maxBodyLimit() int64 {
	if a != nil && a.MaxBodyBytes > 0 {
		return a.MaxBodyBytes
	}
	return defaultMaxBodyBytes
}

func (a *API) maxModelLimit() int64 {
	if a != nil && a.MaxModelBytes > 0 {
		return a.MaxModelBytes
	}
	return defaultMaxModelBytes
}

func (a *API) predictCap() int {
	if a != nil && a.MaxPredictFloats > 0 {
		return a.MaxPredictFloats
	}
	return maxPredictFloats
}

func matrixWithinCap(rows, cols, cap int) error {
	if cap <= 0 {
		cap = maxPredictFloats
	}
	total, ok := checkedMulInt(rows, cols)
	if !ok || total > cap {
		return fmt.Errorf("prediction matrix exceeds %d values", cap)
	}
	return nil
}

func decodeStrictJSON(w http.ResponseWriter, r *http.Request, maxBytes int64, dst any) (int, error) {
	if r.Body == nil {
		return http.StatusBadRequest, fmt.Errorf("empty request body")
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			return http.StatusRequestEntityTooLarge, fmt.Errorf("request body exceeds %d bytes", mbe.Limit)
		}
		return http.StatusBadRequest, err
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		if err == nil {
			return http.StatusBadRequest, fmt.Errorf("unexpected trailing JSON token")
		}
		return http.StatusBadRequest, fmt.Errorf("trailing request data: %w", err)
	}
	return 0, nil
}

func checkedMulInt(a, b int) (int, bool) {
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

func requireGETOrHEAD(w http.ResponseWriter, r *http.Request) bool {
	if r.Method == http.MethodGet || r.Method == http.MethodHead {
		return true
	}
	w.Header().Set("Allow", "GET, HEAD")
	writeErr(w, http.StatusMethodNotAllowed, "GET or HEAD only", "")
	return false
}

// Health handles liveness checks.
func (a *API) Health(w http.ResponseWriter, r *http.Request) {
	if !requireGETOrHEAD(w, r) {
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok"))
}

// Ready handles readiness checks.
func (a *API) Ready(w http.ResponseWriter, r *http.Request) {
	if !requireGETOrHEAD(w, r) {
		return
	}
	if a.Draining.Load() {
		writeErr(w, http.StatusServiceUnavailable, "server draining", "instance is shutting down")
		return
	}
	if a.Host == nil || !a.Host.Ready() {
		writeErr(w, http.StatusServiceUnavailable, "model not ready", "set LEAVES_MODEL and restart, or POST /admin/reload")
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ready"))
}

// Meta serves a consistent point-in-time model metadata snapshot.
func (a *API) Meta(w http.ResponseWriter, r *http.Request) {
	if !requireGETOrHEAD(w, r) {
		return
	}
	if a.Host == nil {
		writeErr(w, http.StatusServiceUnavailable, "no host", "")
		return
	}
	snap := a.Host.Snapshot()
	resp := metaResponse{
		ModelPath:   filepath.Base(snap.Path),
		NFeatures:   snap.NFeatures,
		NOutputs:    snap.NOutputs,
		Ready:       snap.Ready,
		ReloadCount: snap.ReloadCount,
	}
	if !snap.LoadedAt.IsZero() {
		resp.LoadedAt = snap.LoadedAt.Format(time.RFC3339)
	}
	writeJSON(w, http.StatusOK, resp)
}

// Metrics serves request and row counters.
func (a *API) Metrics(w http.ResponseWriter, r *http.Request) {
	if !requireGETOrHEAD(w, r) {
		return
	}
	uptime := 0.0
	if !a.StartedAt.IsZero() {
		uptime = time.Since(a.StartedAt).Seconds()
	}
	writeJSON(w, http.StatusOK, metricsResponse{
		UptimeSec:    uptime,
		PredRequests: a.PredRequests.Load(),
		PredRows:     a.PredRows.Load(),
		PredErrors:   a.PredErrors.Load(),
		ReloadErrors: a.ReloadErrors.Load(),
	})
}

func verifyBearerToken(r *http.Request, expected string) bool {
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	const prefix = "Bearer "
	if len(auth) < len(prefix) || !strings.EqualFold(auth[:len(prefix)], prefix) {
		return false
	}
	provided := strings.TrimSpace(auth[len(prefix):])
	expected = strings.TrimSpace(expected)
	// Compare fixed-size digests so a length mismatch does not return early.
	got := sha256.Sum256([]byte(provided))
	want := sha256.Sum256([]byte(expected))
	return subtle.ConstantTimeCompare(got[:], want[:]) == 1
}

func resolveSymlinkOrParent(absPath string) (string, error) {
	resolved, err := filepath.EvalSymlinks(absPath)
	if err == nil {
		return resolved, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return "", fmt.Errorf("resolve model path symlinks")
	}
	parent := filepath.Dir(absPath)
	parentResolved, perr := filepath.EvalSymlinks(parent)
	if perr != nil {
		return "", fmt.Errorf("resolve model parent directory")
	}
	return filepath.Join(parentResolved, filepath.Base(absPath)), nil
}

func pathWithinDir(baseDir, targetPath string) (string, error) {
	absBase, err := filepath.Abs(baseDir)
	if err != nil {
		return "", fmt.Errorf("invalid allow directory configuration")
	}
	absBase, err = filepath.EvalSymlinks(absBase)
	if err != nil {
		return "", fmt.Errorf("invalid allow directory configuration")
	}

	candidate := targetPath
	if !filepath.IsAbs(candidate) {
		candidate = filepath.Join(absBase, candidate)
	}
	absTarget, err := filepath.Abs(candidate)
	if err != nil {
		return "", fmt.Errorf("invalid model path")
	}
	absTarget, err = resolveSymlinkOrParent(absTarget)
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(absBase, absTarget)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", fmt.Errorf("model path escapes allowed directory")
	}
	return absTarget, nil
}

// openedDirFinal returns the final path of an opened directory handle.
func openedDirFinal(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("allow directory is unavailable")
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return "", fmt.Errorf("allow directory is unavailable")
	}
	if !info.IsDir() {
		return "", fmt.Errorf("allow path is not a directory")
	}
	final, err := fileFinalPath(f)
	if err != nil {
		return "", fmt.Errorf("allow directory path resolution failed")
	}
	return final, nil
}

// lexicalWithin compares two paths that were already resolved from open
// handles. It does not walk the filesystem again.
//
// Containment is filepath.Rel, not a trimmed prefix. On Unix a directory
// name may end in '\', which is not a separator. Stripping that byte makes
// a sibling such as /var/models/secret.bin look nested under /var/models\.
// The error does not include the resolved path.
func lexicalWithin(baseFinal, targetFinal string) error {
	base := filepath.Clean(baseFinal)
	target := filepath.Clean(targetFinal)
	if runtime.GOOS == "windows" {
		base = strings.ToLower(base)
		target = strings.ToLower(target)
	}
	rel, err := filepath.Rel(base, target)
	sep := string(filepath.Separator)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+sep) || filepath.IsAbs(rel) {
		return fmt.Errorf("opened model is outside the allow directory")
	}
	return nil
}

// Reload authenticates admin callers, validates path containment, and hot-swaps the active model.
func (a *API) Reload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeErr(w, http.StatusMethodNotAllowed, "POST only", "")
		return
	}
	if r.Context().Err() != nil {
		return
	}
	if a.Host == nil {
		a.ReloadErrors.Add(1)
		writeErr(w, http.StatusServiceUnavailable, "no host", "")
		return
	}
	if strings.TrimSpace(a.AdminToken) == "" {
		a.ReloadErrors.Add(1)
		writeErr(w, http.StatusForbidden, "admin reload disabled", "configure LEAVES_ADMIN_TOKEN to enable /admin/reload")
		return
	}
	if !verifyBearerToken(r, a.AdminToken) {
		writeErr(w, http.StatusUnauthorized, "unauthorized", "provide Authorization: Bearer <LEAVES_ADMIN_TOKEN>")
		return
	}

	var req reloadRequest
	if status, err := decodeStrictJSON(w, r, a.maxBodyLimit(), &req); err != nil {
		a.ReloadErrors.Add(1)
		writeErr(w, status, err.Error(), `JSON {"path":"model.leaves.json"}`)
		return
	}
	if strings.TrimSpace(req.Path) == "" {
		a.ReloadErrors.Add(1)
		writeErr(w, http.StatusBadRequest, "path required", "")
		return
	}

	allow := strings.TrimSpace(a.ModelAllowDir)
	if allow == "" {
		a.ReloadErrors.Add(1)
		writeErr(w, http.StatusForbidden, "model allow dir is not configured", "set LEAVES_MODEL_ALLOW_DIR")
		return
	}
	releaseSlot, ok := a.acquireReloadSlot(r.Context())
	if !ok {
		return
	}
	defer releaseSlot()
	resolved, err := pathWithinDir(allow, req.Path)
	if err != nil {
		a.ReloadErrors.Add(1)
		writeErr(w, http.StatusForbidden, err.Error(), "place models inside LEAVES_MODEL_ALLOW_DIR")
		return
	}
	logical, filePath, cleanup, statusCode, err := materializeAllowedModel(allow, resolved, a.maxModelLimit())
	if err != nil {
		a.ReloadErrors.Add(1)
		writeErr(w, statusCode, err.Error(), "place a valid regular model file inside LEAVES_MODEL_ALLOW_DIR")
		return
	}
	defer cleanup()
	if r.Context().Err() != nil {
		return
	}

	if err := a.Host.ReloadFile(logical, filePath); err != nil {
		a.ReloadErrors.Add(1)
		writeErr(w, http.StatusBadRequest, "reload failed: invalid or unreadable model", "check path and model format")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "path": filepath.Base(logical)})
}

// materializeAllowedModel opens resolved, checks that it is a regular file within
// maxBytes whose opened handle resolves inside the allow directory, and copies those
// bytes into a private file. Error messages never expose host directory paths.
func materializeAllowedModel(allow, resolved string, maxBytes int64) (logical, tempPath string, cleanup func(), statusCode int, err error) {
	cleanup = func() {}
	if maxBytes <= 0 {
		maxBytes = defaultMaxModelBytes
	}
	allowFinal, err := openedDirFinal(allow)
	if err != nil {
		return "", "", cleanup, http.StatusForbidden, err
	}
	f, err := openReadNonBlock(resolved)
	if err != nil {
		return "", "", cleanup, http.StatusBadRequest, fmt.Errorf("model file is unavailable")
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return "", "", cleanup, http.StatusBadRequest, fmt.Errorf("model file stat failed")
	}
	if !info.Mode().IsRegular() {
		return "", "", cleanup, http.StatusBadRequest, fmt.Errorf("model path must be a regular file")
	}
	if info.Size() > maxBytes {
		return "", "", cleanup, http.StatusRequestEntityTooLarge, fmt.Errorf("model file exceeds %d bytes limit", maxBytes)
	}

	final, err := fileFinalPath(f)
	if err != nil {
		return "", "", cleanup, http.StatusForbidden, fmt.Errorf("opened model path verification failed")
	}
	if err := lexicalWithin(allowFinal, final); err != nil {
		return "", "", cleanup, http.StatusForbidden, err
	}
	logical = filepath.Clean(final)

	ext := filepath.Ext(logical)
	dir, err := os.MkdirTemp("", "leaves-model-*")
	if err != nil {
		return "", "", cleanup, http.StatusInternalServerError, fmt.Errorf("failed to prepare reload staging")
	}
	cleanup = func() { _ = os.RemoveAll(dir) }
	tempPath = filepath.Join(dir, "model"+ext)
	tmp, err := os.OpenFile(tempPath, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		cleanup()
		return "", "", func() {}, http.StatusInternalServerError, fmt.Errorf("failed to create reload copy")
	}
	written, err := io.Copy(tmp, io.LimitReader(f, maxBytes+1))
	if err != nil {
		_ = tmp.Close()
		cleanup()
		return "", "", func() {}, http.StatusInternalServerError, fmt.Errorf("failed to copy model bytes")
	}
	if written > maxBytes {
		_ = tmp.Close()
		cleanup()
		return "", "", func() {}, http.StatusRequestEntityTooLarge, fmt.Errorf("model file exceeds %d bytes limit", maxBytes)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		cleanup()
		return "", "", func() {}, http.StatusInternalServerError, fmt.Errorf("failed to sync model copy")
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return "", "", func() {}, http.StatusInternalServerError, fmt.Errorf("failed to close model copy")
	}
	return logical, tempPath, cleanup, http.StatusOK, nil
}

// Predict handles single-row, multi-row, and flat-matrix prediction requests atomically.
func (a *API) Predict(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeErr(w, http.StatusMethodNotAllowed, "POST only", "")
		return
	}
	if r.Context().Err() != nil {
		return
	}
	a.PredRequests.Add(1)

	if a.Host == nil {
		a.PredErrors.Add(1)
		writeErr(w, http.StatusServiceUnavailable, "model not ready", "set LEAVES_MODEL or POST /admin/reload")
		return
	}

	var req predictRequest
	if status, err := decodeStrictJSON(w, r, a.maxBodyLimit(), &req); err != nil {
		a.PredErrors.Add(1)
		writeErr(w, status, err.Error(), "valid JSON body required")
		return
	}

	lease, err := a.Host.Acquire()
	if err != nil {
		a.PredErrors.Add(1)
		writeErr(w, http.StatusServiceUnavailable, "model not ready", "set LEAVES_MODEL or POST /admin/reload")
		return
	}
	defer lease.Release()

	nf := lease.NFeatures()
	nOut := lease.NOutputs()
	if nOut < 1 {
		nOut = 1
	}
	capN := a.predictCap()
	maxBatch := a.MaxBatch
	if maxBatch <= 0 {
		maxBatch = 4096
	}

	if len(req.Rows) > 0 && len(req.Batch) > 0 {
		a.PredErrors.Add(1)
		writeErr(w, http.StatusBadRequest, "specify only one of rows or batch", "")
		return
	}
	rows := req.Rows
	if len(rows) == 0 {
		rows = req.Batch
	}
	if len(rows) > 0 && (len(req.Features) > 0 || req.NRows != 0 || req.NCols != 0) {
		a.PredErrors.Add(1)
		writeErr(w, http.StatusBadRequest, "ambiguous payload: specify rows/batch OR features, not both", "")
		return
	}

	var (
		vals  []float64
		nrows int
	)

	switch {
	case len(rows) > 0:
		nrows = len(rows)
		if nrows > maxBatch {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest,
				fmt.Sprintf("batch size %d exceeds max %d", nrows, maxBatch),
				"split batch or raise LEAVES_MAX_BATCH")
			return
		}
		vals, err = flattenRows(rows, nf, capN)
	case len(req.Features) > 0 && (req.NRows != 0 || req.NCols != 0):
		ncols := req.NCols
		if ncols == 0 {
			ncols = nf
		}
		if ncols < 0 || ncols != nf {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest, fmt.Sprintf("ncols %d != model n_features %d", ncols, nf), "")
			return
		}
		nrows = req.NRows
		if nrows < 0 {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest, fmt.Sprintf("invalid nrows %d", nrows), "")
			return
		}
		if nrows == 0 {
			if ncols > 0 && len(req.Features)%ncols == 0 {
				nrows = len(req.Features) / ncols
			} else {
				a.PredErrors.Add(1)
				writeErr(w, http.StatusBadRequest, "specify nrows/ncols for flat matrix", "")
				return
			}
		}
		if nrows > maxBatch {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest, "batch too large", "raise LEAVES_MAX_BATCH")
			return
		}
		if err := matrixWithinCap(nrows, ncols, capN); err != nil {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest, err.Error(), "split the batch or raise the prediction cap")
			return
		}
		need, ok := checkedMulInt(nrows, ncols)
		if !ok {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest, "matrix dimensions overflow", "")
			return
		}
		if len(req.Features) != need {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest, fmt.Sprintf("features len %d != %d", len(req.Features), need), "")
			return
		}
		vals = req.Features
	case len(req.Features) > 0:
		if len(req.Features) != nf {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest, fmt.Sprintf("need %d features, got %d", nf, len(req.Features)), "")
			return
		}
		if err := matrixWithinCap(1, nf, capN); err != nil {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusBadRequest, err.Error(), "")
			return
		}
		if nOut == 1 {
			p := lease.PredictSingle(req.Features)
			if math.IsNaN(p) || math.IsInf(p, 0) {
				a.PredErrors.Add(1)
				writeErr(w, http.StatusInternalServerError, "prediction produced non-finite value", "check input features")
				return
			}
			a.PredRows.Add(1)
			v := p
			writeJSON(w, http.StatusOK, predictResponse{Prediction: &v, NRows: 1, NOut: nOut})
			return
		}
		nrows = 1
		vals = req.Features
	default:
		a.PredErrors.Add(1)
		writeErr(w, http.StatusBadRequest, "empty features or rows",
			`{"features":[...]} or {"rows":[[...],[...]]}`)
		return
	}
	if err != nil {
		a.PredErrors.Add(1)
		writeErr(w, http.StatusBadRequest, err.Error(), "")
		return
	}

	if err := matrixWithinCap(nrows, nf, capN); err != nil {
		a.PredErrors.Add(1)
		writeErr(w, http.StatusBadRequest, err.Error(), "")
		return
	}
	outSize, ok := checkedMulInt(nrows, nOut)
	if !ok || outSize > capN {
		a.PredErrors.Add(1)
		writeErr(w, http.StatusBadRequest, "output dimensions exceed the prediction cap", "")
		return
	}
	out := make([]float64, outSize)
	if err := lease.PredictDense(vals, nrows, nf, out); err != nil {
		a.PredErrors.Add(1)
		writeErr(w, http.StatusInternalServerError, err.Error(), "check feature layout")
		return
	}
	for _, pv := range out {
		if math.IsNaN(pv) || math.IsInf(pv, 0) {
			a.PredErrors.Add(1)
			writeErr(w, http.StatusInternalServerError, "prediction produced non-finite value", "check input features")
			return
		}
	}
	a.PredRows.Add(uint64(nrows))

	resp := predictResponse{NRows: nrows, NOut: nOut}
	if nOut == 1 {
		preds := make([]float64, nrows)
		copy(preds, out)
		if nrows == 1 {
			v := preds[0]
			resp.Prediction = &v
		}
		resp.Predictions = preds
	} else {
		resp.Predictions = out
		mat := make([][]float64, nrows)
		for i := 0; i < nrows; i++ {
			row := make([]float64, nOut)
			copy(row, out[i*nOut:(i+1)*nOut])
			mat[i] = row
		}
		resp.Matrix = mat
	}
	writeJSON(w, http.StatusOK, resp)
}

func flattenRows(rows [][]float64, nf, cap int) ([]float64, error) {
	if nf <= 0 {
		return nil, fmt.Errorf("invalid feature count %d", nf)
	}
	if err := matrixWithinCap(len(rows), nf, cap); err != nil {
		return nil, err
	}
	for i, row := range rows {
		if len(row) != nf {
			return nil, fmt.Errorf("row %d: need %d features, got %d", i, nf, len(row))
		}
	}
	total, ok := checkedMulInt(len(rows), nf)
	if !ok {
		return nil, fmt.Errorf("prediction matrix exceeds %d values", cap)
	}
	vals := make([]float64, total)
	dst := 0
	for _, row := range rows {
		copy(vals[dst:], row)
		dst += len(row)
	}
	return vals, nil
}
