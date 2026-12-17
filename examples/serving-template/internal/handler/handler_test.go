package handler_test

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/example/leaves-serving/internal/handler"
	"github.com/example/leaves-serving/internal/modelhost"
)

func TestFlatMatrixRespectsPredictCap(t *testing.T) {
	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	host, err := modelhost.Load(modelPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer host.Close()
	nf, _ := host.Meta()
	api := &handler.API{Host: host, MaxBatch: 100, MaxPredictFloats: nf, StartedAt: time.Now()}

	feats := make([]float64, nf*2)
	body, _ := json.Marshal(map[string]any{"features": feats, "nrows": 2, "ncols": nf})
	rr := httptest.NewRecorder()
	api.Predict(rr, httptest.NewRequest(http.MethodPost, "/predict", bytes.NewReader(body)))
	if rr.Code != http.StatusBadRequest || !strings.Contains(rr.Body.String(), "exceeds") {
		t.Fatalf("flat matrix over the cap: %d %s", rr.Code, rr.Body.String())
	}

	one := make([]float64, nf)
	bodyOne, _ := json.Marshal(map[string]any{"features": one})
	rrOne := httptest.NewRecorder()
	api.Predict(rrOne, httptest.NewRequest(http.MethodPost, "/predict", bytes.NewReader(bodyOne)))
	if rrOne.Code != http.StatusOK {
		t.Fatalf("single row within the cap: %d %s", rrOne.Code, rrOne.Body.String())
	}
}

func TestPredictBatch(t *testing.T) {
	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	host, err := modelhost.Load(modelPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer host.Close()
	nf, _ := host.Meta()
	api := &handler.API{Host: host, MaxBatch: 100, StartedAt: time.Now()}

	row := make([]float64, nf)
	body, _ := json.Marshal(map[string]any{"rows": [][]float64{row, row}})
	req := httptest.NewRequest(http.MethodPost, "/predict", bytes.NewReader(body))
	rr := httptest.NewRecorder()
	api.Predict(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rr.Code, rr.Body.String())
	}
	var resp map[string]any
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	preds, ok := resp["predictions"].([]any)
	if !ok || len(preds) != 2 {
		t.Fatalf("predictions: %v", resp)
	}
}

func TestPredictSingleRowMultiOutput(t *testing.T) {
	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_multiclass_smoke.json")
	host, err := modelhost.Load(modelPath)
	if err != nil {
		t.Fatalf("Load multiclass fixture: %v", err)
	}
	defer host.Close()
	nf, nOut := host.Meta()
	if nOut < 2 {
		t.Fatalf("expected multiclass fixture with nOut >= 2, got %d", nOut)
	}

	api := &handler.API{Host: host, MaxBatch: 100, StartedAt: time.Now()}
	feats := make([]float64, nf)
	body, _ := json.Marshal(map[string]any{"features": feats})
	rr := httptest.NewRecorder()
	api.Predict(rr, httptest.NewRequest(http.MethodPost, "/predict", bytes.NewReader(body)))
	if rr.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rr.Code, rr.Body.String())
	}
	var resp map[string]any
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	preds, ok := resp["predictions"].([]any)
	if !ok || len(preds) != nOut {
		t.Fatalf("expected len(predictions)=%d for single-row multi-output, got %+v", nOut, resp)
	}
	if int(resp["n_outputs"].(float64)) != nOut {
		t.Fatalf("expected n_outputs=%d, got %v", nOut, resp["n_outputs"])
	}
}

func TestHealthReadyMetaAndNilHost(t *testing.T) {
	nilAPI := &handler.API{StartedAt: time.Now()}
	rrNil := httptest.NewRecorder()
	nilAPI.Predict(rrNil, httptest.NewRequest(http.MethodPost, "/predict", bytes.NewReader([]byte(`{"features":[0]}`))))
	if rrNil.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 on nil Host Predict, got %d", rrNil.Code)
	}

	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	host, err := modelhost.Load(modelPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer host.Close()
	api := &handler.API{Host: host, MaxBatch: 10, StartedAt: time.Now()}

	rr := httptest.NewRecorder()
	api.Health(rr, httptest.NewRequest(http.MethodGet, "/health", nil))
	if rr.Code != 200 || rr.Body.String() != "ok" {
		t.Fatalf("health: %d %s", rr.Code, rr.Body.String())
	}
	rr2 := httptest.NewRecorder()
	api.Ready(rr2, httptest.NewRequest(http.MethodGet, "/ready", nil))
	if rr2.Code != 200 {
		t.Fatalf("ready: %d", rr2.Code)
	}
	rr3 := httptest.NewRecorder()
	api.Meta(rr3, httptest.NewRequest(http.MethodGet, "/meta", nil))
	if rr3.Code != 200 || !strings.Contains(rr3.Body.String(), "loaded_at") {
		t.Fatalf("meta: %d %s", rr3.Code, rr3.Body.String())
	}
}

func TestMaxBatchMaxBodyAndTrailingJSON(t *testing.T) {
	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	host, err := modelhost.Load(modelPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer host.Close()
	nf, _ := host.Meta()
	api := &handler.API{Host: host, MaxBatch: 1, MaxBodyBytes: 64, StartedAt: time.Now()}

	// MaxBatch exceeded -> 400
	row := make([]float64, nf)
	body, _ := json.Marshal(map[string]any{"rows": [][]float64{row, row}})
	if len(body) > 64 {
		api.MaxBodyBytes = int64(len(body) + 16)
	}
	rr := httptest.NewRecorder()
	api.Predict(rr, httptest.NewRequest(http.MethodPost, "/predict", bytes.NewReader(body)))
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("want 400, got %d %s", rr.Code, rr.Body.String())
	}

	// Trailing JSON garbage -> 400
	trailReq := `{"features":[` + strings.Repeat("0,", nf-1) + `0]} {"extra":1}`
	api.MaxBodyBytes = 4096
	rrTrail := httptest.NewRecorder()
	api.Predict(rrTrail, httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(trailReq)))
	if rrTrail.Code != http.StatusBadRequest {
		t.Fatalf("want 400 on trailing JSON, got %d %s", rrTrail.Code, rrTrail.Body.String())
	}

	// Body limit exceeded -> 413
	api.MaxBodyBytes = 32
	oversize := strings.Repeat(" ", 64) + `{"features":[0]}`
	rrBig := httptest.NewRecorder()
	api.Predict(rrBig, httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(oversize)))
	if rrBig.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("want 413 on oversize body, got %d %s", rrBig.Code, rrBig.Body.String())
	}
}

func TestAdminReloadAuthAndPathContainment(t *testing.T) {
	allowDir := t.TempDir()
	allowedModel := filepath.Join(allowDir, "allowed.json")
	srcModel := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	raw, err := os.ReadFile(srcModel)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	if err := os.WriteFile(allowedModel, raw, 0o644); err != nil {
		t.Fatal(err)
	}

	outsideDir := t.TempDir()
	outsideModel := filepath.Join(outsideDir, "outside.json")
	if err := os.WriteFile(outsideModel, raw, 0o644); err != nil {
		t.Fatal(err)
	}

	host, err := modelhost.Load(allowedModel)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer host.Close()

	// 1. Fail closed (403) when AdminToken is unset.
	apiNoAuth := &handler.API{Host: host, MaxBatch: 100, StartedAt: time.Now()}
	rrDisabled := httptest.NewRecorder()
	apiNoAuth.Reload(rrDisabled, httptest.NewRequest(http.MethodPost, "/admin/reload", strings.NewReader(`{"path":"`+filepath.ToSlash(allowedModel)+`"}`)))
	if rrDisabled.Code != http.StatusForbidden {
		t.Fatalf("want 403 when AdminToken is empty, got %d", rrDisabled.Code)
	}

	apiOpen := &handler.API{
		Host:       host,
		MaxBatch:   100,
		AdminToken: "secret-ops-token",
		StartedAt:  time.Now(),
	}
	rrOpen := httptest.NewRecorder()
	reqOpen := httptest.NewRequest(http.MethodPost, "/admin/reload", strings.NewReader(`{"path":"C:\\outside\\secret.json"}`))
	reqOpen.Header.Set("Authorization", "Bearer secret-ops-token")
	apiOpen.Reload(rrOpen, reqOpen)
	if rrOpen.Code != http.StatusForbidden {
		t.Fatalf("want 403 when ModelAllowDir is empty, got %d %s", rrOpen.Code, rrOpen.Body.String())
	}

	api := &handler.API{
		Host:          host,
		MaxBatch:      100,
		AdminToken:    "secret-ops-token",
		ModelAllowDir: allowDir,
		StartedAt:     time.Now(),
	}

	// 2. Missing / invalid Bearer token -> 401.
	rrUnauth := httptest.NewRecorder()
	reqBadTok := httptest.NewRequest(http.MethodPost, "/admin/reload", strings.NewReader(`{"path":"m.json"}`))
	reqBadTok.Header.Set("Authorization", "Bearer wrong-token")
	api.Reload(rrUnauth, reqBadTok)
	if rrUnauth.Code != http.StatusUnauthorized {
		t.Fatalf("want 401 on wrong token, got %d", rrUnauth.Code)
	}

	// 3. Path traversal / outside ModelAllowDir -> 403.
	payloadOutside, _ := json.Marshal(map[string]string{"path": outsideModel})
	rrEscape := httptest.NewRecorder()
	reqEscape := httptest.NewRequest(http.MethodPost, "/admin/reload", bytes.NewReader(payloadOutside))
	reqEscape.Header.Set("Authorization", "Bearer secret-ops-token")
	api.Reload(rrEscape, reqEscape)
	if rrEscape.Code != http.StatusForbidden {
		t.Fatalf("want 403 on path outside ModelAllowDir, got %d %s", rrEscape.Code, rrEscape.Body.String())
	}

	// 4. Valid token & allowed path -> 200.
	payloadOK, _ := json.Marshal(map[string]string{"path": allowedModel})
	rrOK := httptest.NewRecorder()
	reqOK := httptest.NewRequest(http.MethodPost, "/admin/reload", bytes.NewReader(payloadOK))
	reqOK.Header.Set("Authorization", "Bearer secret-ops-token")
	api.Reload(rrOK, reqOK)
	if rrOK.Code != http.StatusOK {
		t.Fatalf("want 200 on authorized reload, got %d %s", rrOK.Code, rrOK.Body.String())
	}
	if snap := host.Snapshot(); snap.ReloadCount != 1 {
		t.Fatalf("expected ReloadCount=1, got %d", snap.ReloadCount)
	}

	// 5. Relative path inside ModelAllowDir resolves cleanly -> 200; "../" escape -> 403.
	rrRel := httptest.NewRecorder()
	reqRel := httptest.NewRequest(http.MethodPost, "/admin/reload", strings.NewReader(`{"path":"allowed.json"}`))
	reqRel.Header.Set("Authorization", "Bearer secret-ops-token")
	api.Reload(rrRel, reqRel)
	if rrRel.Code != http.StatusOK {
		t.Fatalf("want 200 for relative path inside ModelAllowDir, got %d %s", rrRel.Code, rrRel.Body.String())
	}

	rrDotDot := httptest.NewRecorder()
	reqDotDot := httptest.NewRequest(http.MethodPost, "/admin/reload", strings.NewReader(`{"path":"../outside.json"}`))
	reqDotDot.Header.Set("Authorization", "Bearer secret-ops-token")
	api.Reload(rrDotDot, reqDotDot)
	if rrDotDot.Code != http.StatusForbidden {
		t.Fatalf("want 403 for relative .. escape, got %d %s", rrDotDot.Code, rrDotDot.Body.String())
	}
}

func TestPredictOverflowAndUnknownJSONRejected(t *testing.T) {
	modelPath := filepath.Join("..", "..", "..", "..", "testdata", "xgboost_smoke.json")
	host, err := modelhost.Load(modelPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer host.Close()
	api := &handler.API{Host: host, MaxBatch: 100, StartedAt: time.Now()}

	// Large integer multiplication overflow attempt must cleanly return 400 (never panic).
	rrOv := httptest.NewRecorder()
	api.Predict(rrOv, httptest.NewRequest(http.MethodPost, "/predict",
		strings.NewReader(`{"features":[0,1],"nrows":2,"ncols":4611686018427387904}`)))
	if rrOv.Code != http.StatusBadRequest {
		t.Fatalf("want 400 on overflow dimensions, got %d %s", rrOv.Code, rrOv.Body.String())
	}

	// Unknown JSON fields rejected strictly -> 400.
	rrUnk := httptest.NewRecorder()
	api.Predict(rrUnk, httptest.NewRequest(http.MethodPost, "/predict",
		strings.NewReader(`{"features":[0],"unexpected":1}`)))
	if rrUnk.Code != http.StatusBadRequest {
		t.Fatalf("want 400 on unknown JSON field, got %d %s", rrUnk.Code, rrUnk.Body.String())
	}
}

func TestPredictZeroValuePreservedAndDrainingReady503AndReloadHardening(t *testing.T) {
	dir := t.TempDir()
	// Zero-prediction leaves JSON model (1 leaf with value 0.0)
	zeroModel := filepath.Join(dir, "zero.leaves.json")
	zeroJSON := `{
		"leaves_version":1,"objective":"regression",
		"model":{"kind":0,"num_features":1,"n_raw_output_groups":1,"n_output_groups":1,"name":"zero",
			"forest":{"num_features":1,"num_output_groups":1,"base_score":0,"average_output":false,"name":"zero",
				"trees":[{"num_leaves":1,"num_nodes":0,"max_depth":0,"output_dim":1,"split_feature":[],"split_threshold":[],"default_left":[],"missing_zero":[],"missing_nan":[],"left_child":[],"right_child":[],"leaf_value":[0]}]}}
	}`
	if err := os.WriteFile(zeroModel, []byte(zeroJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	host, err := modelhost.Load(zeroModel)
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()

	api := &handler.API{
		Host:          host,
		MaxBatch:      100,
		MaxModelBytes: 64, // small cap to test oversized rejection
		AdminToken:    "secret-ops-token-1234",
		ModelAllowDir: dir,
		StartedAt:     time.Now(),
	}

	// 1. Exact 0.0 prediction must still emit `"prediction":0` in JSON
	rrPred := httptest.NewRecorder()
	api.Predict(rrPred, httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(`{"features":[1.0]}`)))
	if rrPred.Code != http.StatusOK || !strings.Contains(rrPred.Body.String(), `"prediction":0`) {
		t.Fatalf("zero prediction lost in JSON: code=%d body=%s", rrPred.Code, rrPred.Body.String())
	}

	// 2. Draining flag turns /ready -> 503 immediately
	api.Draining.Store(true)
	rrReady := httptest.NewRecorder()
	api.Ready(rrReady, httptest.NewRequest(http.MethodGet, "/ready", nil))
	if rrReady.Code != http.StatusServiceUnavailable {
		t.Fatalf("want 503 while draining, got %d", rrReady.Code)
	}
	api.Draining.Store(false)

	// 3. Reload rejects directory (non-regular) and oversized file, redacts host dir path, and counts ReloadErrors
	subDir := filepath.Join(dir, "subdir")
	if err := os.MkdirAll(subDir, 0o755); err != nil {
		t.Fatal(err)
	}
	rrDir := httptest.NewRecorder()
	reqDir := httptest.NewRequest(http.MethodPost, "/admin/reload", strings.NewReader(`{"path":"subdir"}`))
	reqDir.Header.Set("Authorization", "Bearer secret-ops-token-1234")
	api.Reload(rrDir, reqDir)
	if rrDir.Code != http.StatusBadRequest || strings.Contains(rrDir.Body.String(), filepath.ToSlash(dir)) {
		t.Fatalf("non-regular dir reload: code=%d body=%s", rrDir.Code, rrDir.Body.String())
	}

	rrBig := httptest.NewRecorder()
	reqBig := httptest.NewRequest(http.MethodPost, "/admin/reload", strings.NewReader(`{"path":"zero.leaves.json"}`))
	reqBig.Header.Set("Authorization", "Bearer secret-ops-token-1234")
	api.Reload(rrBig, reqBig)
	if rrBig.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("want 413 on oversized model, got %d %s", rrBig.Code, rrBig.Body.String())
	}

	rrEsc := httptest.NewRecorder()
	reqEsc := httptest.NewRequest(http.MethodPost, "/admin/reload", strings.NewReader(`{"path":"../outside.json"}`))
	reqEsc.Header.Set("Authorization", "Bearer secret-ops-token-1234")
	api.Reload(rrEsc, reqEsc)
	if rrEsc.Code != http.StatusForbidden || strings.Contains(rrEsc.Body.String(), filepath.ToSlash(dir)) {
		t.Fatalf("escape error leaked host path or wrong status: code=%d body=%s", rrEsc.Code, rrEsc.Body.String())
	}

	rrMet := httptest.NewRecorder()
	api.Metrics(rrMet, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if !strings.Contains(rrMet.Body.String(), `"reload_errors":3`) {
		t.Fatalf("expected reload_errors:3 in metrics, got %s", rrMet.Body.String())
	}

	// 4. Method not allowed includes Allow: POST and ambiguous features+rows yields 400.
	rrMethod := httptest.NewRecorder()
	api.Predict(rrMethod, httptest.NewRequest(http.MethodGet, "/predict", nil))
	if rrMethod.Code != http.StatusMethodNotAllowed || rrMethod.Header().Get("Allow") != http.MethodPost {
		t.Fatalf("want 405 with Allow: POST, got code=%d Allow=%q", rrMethod.Code, rrMethod.Header().Get("Allow"))
	}
	rrAmb := httptest.NewRecorder()
	api.Predict(rrAmb, httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(`{"features":[1],"rows":[[1]]}`)))
	if rrAmb.Code != http.StatusBadRequest {
		t.Fatalf("want 400 on ambiguous rows+features payload, got %d %s", rrAmb.Code, rrAmb.Body.String())
	}
}
