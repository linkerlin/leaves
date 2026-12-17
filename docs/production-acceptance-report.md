# 生产级重构与最终实测验收报告（Production Acceptance Report）

**验收日期**：2026-12-17（基于冻结提交 `80f635e` 之上完成的完整重构、Stage 4 加固与 Round 1–3b 双盲收敛工作区）  
**构建与测试环境**：Windows/amd64 · Go `1.26.5` · `13th Gen Intel(R) Core(TM) i9-13900HX` · GCC `-race` · `golangci-lint` v2 · `LEAVES_BORN_GPU=0`

---

## 1. 总结结论

经过全仓架构重构、Stage 4A–4C（`serving-template`、`internal/*`、`cmd/leaves`、`recsys/cmd/control`、CI/Release 流水线）全面加固以及 Round 1 → Round 2 → Round 3/3b 多轮独立双盲对照评审，**leaves** 全仓库（核心 ML 库、CLI、推荐控制面、独立 HTTP 服务模板、构建脚本及 WASM 产物）已在代码冻结后完成全套验收验证。

**最终结论**：**0 个 P0 生产阻断项，全量门禁与线上链路冒烟实测通过，满足生产发布标准（Ready for Production Release）**。

---

## 2. 独立双盲同行评审收敛记录（Round 1 → Round 3/3b）

所有盲审均由相互独立的 `research` 只读子智能体执行：测试前通过脱敏与 Fisher-Yates 洗牌脚本隐去包名、作者、工单号与项目标识，经 `rg` 校验 **0 泄露** 后将「重构后代码（`leaves_refactored`）」、「基线原型（`80f635e`）」与「成熟的开源工业级 Go 实现（Google `protobuf/encoding/protowire`、Prometheus `client_golang` `histogram.go` / `promhttp/http.go`、`go.etcd.io/bbolt` `tx.go`）」混排对比。

| 领域分包（Round 3/3b 终版） | 对照样本与匿名排序 | 终版定级与缺陷统计 | 关键迭代与收口 |
|---|---|---|---|
| **Pack A** (`tree/decision.go`, `io/onnx_tree.go`) | `#1 protowire/wire.go` · **`#2 tree/decision.go`** · **`#3 io/onnx_tree.go`** · `#4 80f635e:io/onnx_tree.go` (Tier 3: 5 P0) | 均 **Tier 1 (Industrial Production-Grade)** · **0 P0 / 0 P1** | 新增 `TreeDecisionChecked`、64 位 bitset 界防护、`usedTargets` 校验、`n_targets<=0` 拒错、标量 `base_values` 广播与轮转 `IterationIndptr` 核验。 |
| **Pack B** (`objective/survival.go`, `metrics/aucpr.go`) | **`#1 objective/survival.go`** · **`#2 metrics/aucpr.go`** · `#3 prometheus/histogram.go` (Tier 2: 4 P1) · `#4 80f635e:objective/survival.go` (Tier 3: 5 P0) | 均 **Tier 1 (Industrial Production-Grade)** · **0 P0 / 0 P1** | Round 2 盲审精准捕获加权 `PartialNLL` 漏加 `math.Log(prep.maxW)` 偏差并即刻修复补测；`AUCPR` 实现 `slices.SortFunc` 与同分 tie 组加权不变性。 |
| **Pack C** (`internal/fsatomic/stage.go`, `recsys/ledger/ledger.go`) | **`#1 internal/fsatomic/stage.go`** · **`#2 recsys/ledger/ledger.go`** · `#3 bbolt/tx.go` (Tier 2: 4 P1) · `#4 80f635e:recsys/ledger/ledger.go` (Tier 3: 2 P0) | `stage.go` **Tier 1 (0 P0 / 0 P1)**；`ledger.go` **Tier 2 (0 P0 / 1 兼容签名 P1)**，均高于 `bbolt` | 统一流式 `replayStream`（关闭只读句柄后再截断、移除 `io.ReadAll`）、`.lock` symlink 检查、`cloneDecision` 深拷贝与日志父目录逃逸守卫。 |
| **Pack D** (`examples/serving-template/internal/handler/handler.go`, `internal/autotune/runner.go`) | **`#1 handler.go`** · **`#2 runner.go`** · `#3 prometheus/promhttp/http.go` (Tier 2: 5 P1) · `#4 80f635e:handler.go` (Tier 3: 4 P0) | `handler.go` **Tier 1 (0 P0 / 0 P1)**；`runner.go` **Tier 2 (0 P0 / 3 建议 P1)**，均高于 `promhttp` | `handler.go` 完善 `GET/HEAD`、`LEAVES_MODEL_ALLOW_DIR` 句柄级防逃逸与 `*float64` 零值保留；`runner.go` 收口 `ctx`、拒 `--emit-rounds -` 与 `--cv` 冲突提示。 |

> 全部 4 组 `80f635e` 基线原型在各轮双盲评审中均稳定落于各自对照包末位（`#4 Tier 3`），被独立识别为包含崩溃、数值抵消、竞态或安全漏洞的原型代码。

---

## 3. 冻结代码终版实测结果（Final Verification Suite）

以下数据均在最后一次代码改动冻结后实测采集（显式加 `-count=1` 禁用测试缓存）：

### 3.1 静态分析、全量单测、竞态检测与 WASM 门禁

| 检查项 | 执行命令 | 实测结果 |
|---|---|---|
| **主仓静态检查** | `golangci-lint run --timeout 5m` | `0 issues.` |
| **Serving 模板静态检查** | `cd examples/serving-template && golangci-lint run --timeout 5m` | `0 issues.` |
| **全量非 `-short` 测试** | `$env:LEAVES_BORN_GPU='0'; go test ./... -count=1` | **51 个含测试包全部 `ok`**（0 失败；核心训练包 `train` `39.591s`） |
| **全量 `-race -short` 竞态测试** | `$env:LEAVES_BORN_GPU='0'; go test -race -short ./... -count=1` | **51 个含测试包全部 `ok`**（0 data race；`train` `95.439s`） |
| **Serving `-race` 竞态测试** | `cd examples/serving-template && $env:LEAVES_BORN_GPU='0'; go test -race ./... -count=1` | **3 个包全部 `ok`**（`config` `1.149s`、`handler` `1.406s`、`modelhost` `1.727s`） |
| **文档与 Skill 镜像门禁** | `go test ./docs -count=1` | `ok`（`1.198s`；含后继文档更新复跑确认） |
| **WASM 体积门禁** | `$env:LEAVES_WASM_GATE='1'; go test -v -run TestWasmBinarySizeGate -count=1 -timeout 10m` | `PASS`（`4,973,246 bytes` = `4.74 MiB <= 16,777,216 bytes`，`1.847s`） |

### 3.2 有界模糊测试（Bounded Fuzzing，`24` 并发工作协程，`-fuzztime=10s`）

| 包 | Fuzz 目标 | 实测执行次数 | 结果与耗时 |
|---|---|---|---|
| `./data` | `FuzzSniffFileFormatBytes` | `3,735 execs`（`total interesting: 31`） | `PASS`（`11.284s`） |
| `./io` | `FuzzLoadFromFileBytes` | `3,784 execs`（`total interesting: 27`） | `PASS`（`11.646s`） |
| `./recsys/contract` | `FuzzValidateInteractionsJSON` | `3,698,810 execs`（`total interesting: 313`） | `PASS`（`10.448s`） |
| `./recsys/ledger` | `FuzzLedgerOpen` | `5,180 execs`（`total interesting: 24`） | `PASS`（`11.369s`） |

### 3.3 推理零分配微基准（`-run=NONE -bench=... -benchmem -benchtime=500ms`）

| 基准项 | 实测均值延迟 | 内存分配 |
|---|---|---|
| `BenchmarkNativePredictSingleZeroAlloc-24` | `33.51 ns/op` | `0 B/op`, `0 allocs/op` |
| `BenchmarkNativePredictDense1000-24` | `37,199 ns/op` | `0 B/op`, `0 allocs/op` |
| `BenchmarkLinearCSRSparseZeroAlloc-24` | `47.79 ns/op` | `0 B/op`, `0 allocs/op` |
| `BenchmarkTreeSHAPSingle-24` | `2,573 ns/op` | `1,032 B/op`, `8 allocs/op` |
| `BenchmarkTreeSHAPBatch32-24` | `76,767 ns/op` | `11,328 B/op`, `194 allocs/op` |

---

## 4. 可复现构建产物与实时运行时冒烟验收

### 4.1 确定性构建一致性（`SOURCE_DATE_EPOCH=1760000000`）

连续两次独立执行 `.\scripts\build.ps1 -OutDir dist_r1` 与 `.\scripts\build.ps1 -OutDir dist_r2`，两份 `SHA256SUMS.txt` 文件自身 SHA-256 摘要**逐字节一致**：
- `dist_r1\SHA256SUMS.txt`：`171C4B7EF215B278083B64280E56E08E4B0F477B57D217F3A59A83B110B3D10B`
- `dist_r2\SHA256SUMS.txt`：`171C4B7EF215B278083B64280E56E08E4B0F477B57D217F3A59A83B110B3D10B`

最终 `.\scripts\build.ps1` 输出至 `dist/`（`-trimpath -ldflags="-s -w -buildid="`）：

| 产物文件名 | 字节大小 | SHA-256 校验和（`dist/SHA256SUMS.txt`） |
|---|---|---|
| `leaves.exe` | `12,409,344` | `83d6c997d8a5b85db434ec1c0b4937cb653dea0e6ae3d1110407878d26da078f` |
| `recsys-control.exe` | `11,446,272` | `879f62825c82fdce8c538d183d223b81d84bf74b13f0a46aae7f974c33ff8472` |
| `leaves-serving.exe` | `13,974,016` | `0ac89f92759518c76f05dae3b6e8d53df0764416251ac312b44c14b4fe1d3b45` |
| `leaves.wasm` | `4,869,494` (`4.64 MiB <= 16 MiB`) | `43badaad42562ce5bc49899284dc4928e19324fdccca61a6544b936b7e5e43ae` |

### 4.2 实时二进制冒烟测试（针对 `dist/` 已构建二进制执行）

1. **`dist/leaves.exe`**：
   - `version` 输出 `{"build_date":"2025-10-09T08:53:20Z","commit":"80f635e","go":"go1.26.5","version":"dev-80f635e-dirty"}`。
   - 完整闭环 `sniff` → `train`（`binary:logistic`, 60 行样本）→ `eval` → `predict`（`0.9668259761648927` / `0.03446965239322419`）→ `publish --quantize` 全部零错误通过，输出 `manifest.json`、`model.leaves.json`、`model.quant.json`、`quantize_report.json`。
2. **`dist/recsys-control.exe`**：
   - `version` 输出同上构建元信息；`pipeline --synth --rounds 10` 完成端到端运行并退出码 `0`（`recall_train=1800 recall_test=600 test_ndcg=0.1524 deal=60`）。
3. **`dist/leaves-serving.exe`**：
   - 配置 `LEAVES_HTTP_ADDR`、`LEAVES_MODEL`、`LEAVES_ADMIN_TOKEN` 与 `LEAVES_MODEL_ALLOW_DIR` 后实时响应：
     - `GET /health` → `200 ok`；`GET /ready` → `200`；`GET /metrics` → `200`；
     - `GET /meta` → `200`（`{"model_path":"init.leaves.json","n_features":3,"n_outputs":1,"ready":true,...}`，仅暴露文件名基名，无宿主机目录泄露）；
     - `POST /predict` → `200`（`{"prediction":0.8978669649581266,"nrows":1,"n_outputs":1}`）；
     - `POST /admin/reload`：无令牌 → `401`；错误令牌 → `401`；越界目录路径 → `403`；合法 Bearer + 允许目录零值回归模型 → `200`；
     - 重载零值模型后 `POST /predict` → `200`（`{"prediction":0,"nrows":1,"n_outputs":1}`，确认精确 `0` 预测值未因 JSON 序列化丢失）。
   - 冒烟结束后已验证临时目录清空、无残留 `leaves-serving` 后台进程。

---

## 5. 交付索引

- 可复现构建脚本：[`scripts/build.ps1`](../scripts/build.ps1)、[`scripts/build.sh`](../scripts/build.sh)
- 自动化流水线：[`.github/workflows/ci.yml`](../.github/workflows/ci.yml)、[`.github/workflows/release.yml`](../.github/workflows/release.yml)、[`.github/workflows/fuzz.yml`](../.github/workflows/fuzz.yml)
- 运维与回退手册：[`docs/deployment-and-rollback.md`](deployment-and-rollback.md)
- 版本与待办记录：[`CHANGELOG.md`](../CHANGELOG.md)、[`TODO.md`](../TODO.md)、[`README.md`](../README.md)、[`README.en.md`](../README.en.md)
