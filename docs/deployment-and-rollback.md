# 生产部署与回退方案（Deployment & Rollback Guide）

本文档说明 **leaves** 核心 CLI（`leaves`）、推荐生产闭环控制面（`recsys-control`）、独立 HTTP 推理服务模板（`leaves-serving`）及浏览器 WASM 产物的可复现构建、上线校验、热更新与故障回退规程。

---

## 1. 可复现构建与制品校验

### 1.1 构建命令

在干净工作区（Go 1.26.x）执行构建脚本，生成剥离调试符号并消除路径/构建 ID 差异的产物至 `dist/`（已纳入 `.gitignore`）：

- **Windows (PowerShell)**:
  ```powershell
  .\scripts\build.ps1
  ```
- **Linux / macOS (Bash)**:
  ```bash
  ./scripts/build.sh
  ```

构建产出及校验清单：

| 产物 | 来源包 | 用途 | 门禁 |
|------|--------|------|------|
| `dist/leaves(.exe)` | `./cmd/leaves` | 模型训练、诊断、评估、解释、导出与发布 CLI | 注入 `-X main.Version/Commit/BuildDate` |
| `dist/recsys-control(.exe)` | `./recsys/cmd/control` | 推荐系统八段控制面 CLI（`0`/`1`/`2` 退出码契约） | 无网络副作用，结构化 JSON |
| `dist/leaves-serving(.exe)` | `examples/serving-template` | 独立模块 HTTP 推理模板服务 | 独立 `go.mod`，零锁热重载 |
| `dist/leaves.wasm` | `./examples/wasm` | `GOOS=js GOARCH=wasm` 静态页面推理产物 | 严格门禁 `<= 16 MiB` |
| `dist/SHA256SUMS.txt` | 构建脚本自动生成 | 全量制品 SHA-256 摘要清单 | 上线前强校验 |

### 1.2 制品完整性核验

```bash
# Linux / macOS
(cd dist && sha256sum -c SHA256SUMS.txt)
```

```powershell
# Windows
Get-Content dist\SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    $actual = (Get-FileHash -Algorithm SHA256 "dist\$file").Hash.ToLowerInvariant()
    if ($actual -ne $expected) { throw "Checksum mismatch for $file" }
}
```

---

## 2. 上线前质量门禁（Pre-Flight Gates）

生产发布前必须全量通过以下检查：

1. **核心单测与竞态检测**：
   - Windows 上如需关闭软件 WARP 设备以避免 DXGI 设备移出告警，显式设置 `LEAVES_BORN_GPU=0`。
   - 根模块：`go test ./... -count=1` 与 `go test -race -short ./... -count=1`。
   - Serving 模块：`cd examples/serving-template && go test -race ./... -count=1`。
2. **静态检查与文档一致性**：
   - 根目录与 `examples/serving-template` 均执行 `golangci-lint run --timeout 5m`，要求 `0 issues`。
   - 文档与技能镜像：`go test ./docs -count=1`（锁定 `skills/` 与 `.cursor/skills/` 逐字节一致）。
3. **WASM 体积与模型发布自检**：
   - `LEAVES_WASM_GATE=1 go test -run TestWasmBinarySizeGate -count=1`（确保 `<= 16 MiB`）。
   - 使用 `leaves publish --model <path> --out-dir <dir> [--quantize] [--export-xgb] [--export-onnx]` 打包模型并核对 `manifest.json` 中 `verification.verified == true`（含 `--quantize` / `--export-xgb` / `--export-onnx` 回读 parity 校验）。

---

## 3. `leaves-serving` 服务部署、热加载与回退

> 注意：`examples/serving-template` 是可独立拆仓的生产级参考脚手架，而非 leaves 库内置服务器。

### 3.1 关键安全与运行时配置

配置从环境变量读取（见 [`examples/serving-template/.env.example`](../examples/serving-template/.env.example)）：

| 环境变量 | 默认值 | 安全与生产建议 |
|----------|--------|----------------|
| `LEAVES_MODEL` | （必填） | 启动加载的模型文件路径，建议指向只读挂载卷中带版本号/SHA 的不可变路径 |
| `LEAVES_HTTP_ADDR` | `:8080` | 监听地址；仅以内网/网关透传暴露 |
| `LEAVES_ADMIN_TOKEN` | `""`（禁用重载） | 启用 `POST /admin/reload` 时必填；**强校验 trim 后长度 `>= 16` 字节**，恒定时间 Bearer 比对 |
| `LEAVES_MODEL_ALLOW_DIR` | `""`（与 token 同空则禁用重载） | **启用 `LEAVES_ADMIN_TOKEN` 时必填**。空目录不会放行任意路径。打开允许目录和模型文件后，用两个句柄的最终路径做 `filepath.Rel` 包含判断（目录名里的 `\` 不会被裁掉），再把已打开的内容复制到私有目录加载。越界时的错误不包含解析出来的外部路径。非 Windows 上句柄路径只来自 `/proc/self/fd` |
| `LEAVES_MAX_BATCH` | `4096` | 单次请求最大样本数（强上限 `1,000,000`，防大矩阵 OOM） |
| `LEAVES_MAX_BODY_BYTES` | `4194304` (4 MiB) | 请求体硬上限（超限返回 `413`） |
| `LEAVES_READ_HEADER_TIMEOUT` | `5s` | 防 Slowloris 慢头攻击 |
| `LEAVES_READ_TIMEOUT` / `WRITE` / `IDLE` | `10s` / `30s` / `60s` | HTTP 读写与 Keep-Alive 超时 |
| `LEAVES_SHUTDOWN_GRACE` | `10s` | 优雅停机排空等待时间 |

### 3.2 启动与健康检查

- **Liveness 探针**：`GET /health`（进程存活返回 `200`）。
- **Readiness 探针**：`GET /ready`（仅当 `Host.Ready()` 为真、即已持有有效未退休模型槽时返回 `200`；未就绪或已关闭返回 `503`）。
- **模型元信息**：`GET /meta` 返回 `n_features`、`n_outputs`、当前活跃模型文件名（仅 `filepath.Base`，不泄露宿主机完整目录路径）、`ready`、`loaded_at` 与 `reload_count`。
- **运行时指标**：`GET /metrics` 返回 `uptime_sec`、`pred_requests`、`pred_rows`、`pred_errors`、`reload_errors`。
- **推理请求**：`POST /predict` 自动校验维度精确匹配、`int` 乘法溢出、禁止未知 JSON 字段并限制批量规模，且 `*float64` 编码保证精确 `0` 预测值完整输出（不被 `omitempty` 丢弃）。

### 3.3 零停机热更新（Atomic Hot Reload）

`modelhost.Host.Reload` 在 `reloadMu` 互斥序列化下先完整加载并校验新模型，再通过 `atomic.Pointer[modelSlot]` + 引用计数 `Lease` 原位切换：

```bash
curl -fsS -X POST "http://127.0.0.1:8080/admin/reload" \
  -H "Authorization: Bearer ${LEAVES_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"path":"/models/v2.9.0/model.leaves.json"}'
```

- **失败保护**：若新模型文件损坏、格式异常或不在 `LEAVES_MODEL_ALLOW_DIR` 内，旧槽继续服务流量，请求返回 `4xx/5xx`，不中断在线预测。
- **无竞争排空**：在途推理请求通过 `Lease` 持有旧模型槽引用计数直至本次推理结束；旧模型在所有活跃请求排空完成后才自动 `Close()`。`Host.Close` 会等待已经退休、仍有请求持有的槽，而不是只等当前槽。

### 3.4 Serving 回退步骤

1. **模型级瞬时回退（首选，秒级，无进程重启）**：
   调用 `POST /admin/reload` 将 `path` 切回上一个已验证版本路径（如 `/models/v2.8.0/model.leaves.json`），核对 `GET /meta` 与 `GET /ready` 确认回退生效。
2. **二进制/镜像级回退**：
   将容器镜像 Tag 或 `dist/leaves-serving` 切回上一版本制品并校验 `SHA256SUMS.txt`；发送 `SIGTERM` 使旧实例进入 `LEAVES_SHUTDOWN_GRACE` 优雅排空并下线。

---

## 4. `recsys-control` 状态机与回退流程

`recsys-control`（退出码契约：`0`=成功，`1`=用法或 IO 错误，`2`=契约/门禁校验或内部错误）通过纯文件原子写入与文件锁（`*.lock`）持久化账本及状态文件：

```text
exploratory ─(candidate)─▶ candidate ─(approve)─▶ approved ─(confirm-promote)─▶ promoted ─(observe)─▶ observing
                                                                                                         │
                                                    last_known_good ◀───────────(rollback)───────────────┘
```

### 回退操作手册

1. **窗口监控触发告警/自动回退信号**：
   运行 `recsys-control monitor` 检查线上指标；当触发回退条件时状态机进入 `rollback_requested` 并指向上一个外部 `LastKnownGood` 发布 ID。
2. **手工执行状态机回退与 Adapter 下发**：
   ```bash
   recsys-control release \
     -state release_state.json \
     -action rollback \
     -reason "online_ndcg_drop_exceeded_threshold" \
     -at "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
   ```
   命令将 stdout 打印结构化 `rollback` desired-state 请求与目标 `LastKnownGood` 标识，由外部发布适配器（如 `leaves-serving` 热加载脚本）执行回切；`FromState` 严格禁止自指 `LastKnownGood`、非法跳态与未签批状态流转。
3. **账本异常尾恢复**：
   若写 `ledger.jsonl` 期间进程在换行落盘前退出，`Open` 默认把「最后一个换行之后的字节」视为未提交并截断。一段没有换行、但本身是合法 JSON 的尾巴同样未提交，不会在下次追加时和后一行粘在一起。换行已经写完但 JSON 非法，属于损坏，恢复选项也不会删它。`OpenWithOptions` 把 `RecoverTruncatedTail` 设为 false 时，未换行的尾巴会使打开失败。两个进程追加同一 ID 时，后写的一方会在文件锁内读到已提交行并拒绝重复 ID。

---

## 5. `leaves.wasm` 前端部署与回退

1. 静态站点同步发布 `dist/leaves.wasm` 与当前 Go 版本配套的 `$(go env GOROOT)/lib/wasm/wasm_exec.js`。
2. 对 `leaves.wasm` 配置 `Content-Type: application/wasm` 与不可变内容哈希 URL / 版本查询参数（避免浏览器旧 WASM 缓存与 `wasm_exec.js` ABI 错配）。
3. 回退时同时回切配对的 `leaves.wasm`、`wasm_exec.js` 与静态资源版本号。
