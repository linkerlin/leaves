# leaves serving 模板（LIB-30）

> **非官方 serving 框架**。本目录是可整包拆出的独立服务脚手架；  
> **独立产品仓已就绪：[linkerlin/leaves-serving](https://github.com/linkerlin/leaves-serving)**（独立 module + CI + Docker）。  
> leaves 主库只提供推理 API，官方边界见 [TODO 明确不做](../../TODO.md)。  
> 仓内最小 embed 演示仍见 [`../http`](../http)。

## 与 `examples/http` 的分工

| | `examples/http` | **本模板** |
|--|-----------------|------------|
| 目标 | 最小 embed 演示 | 可复制为独立服务 |
| 结构 | 单 `main.go` | `config` / `modelhost` / `handler` 分包 |
| 运维 | 无 | 优雅退出、max batch、/ready、热加载演示、Dockerfile |
| go.mod | 用根模块 | **独立 module** + `replace`（可拆仓） |

## 本地运行（monorepo）

```powershell
cd examples/serving-template
$env:LEAVES_MODEL = "../../testdata/xgboost_smoke.json"
go mod tidy
go run .
```

```powershell
curl http://localhost:8080/health
curl http://localhost:8080/ready
curl http://localhost:8080/meta
curl -s http://localhost:8080/predict -H "Content-Type: application/json" `
  -d "{\"rows\":[[0,1,0,1,0,1,0,1],[1,0,1,0,1,0,1,0]]}"
```

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 存活 |
| GET | `/ready` | 模型已加载且未处于 `draining` 停机摘流中 |
| GET | `/meta` | `n_features` / `n_outputs` / 模型路径 |
| GET | `/metrics` | 简易请求与重载失败计数（含 `reload_errors`） |
| POST | `/predict` | 单条 / 批 / 扁平矩阵（支持单条多输出，严格保留 `0.0` 输出且拒绝非有限预测） |
| POST | `/admin/reload` | `{"path":"..."}` 热替换模型（默认禁用 `403`；需同时配置 `LEAVES_ADMIN_TOKEN` >=16 字符鉴权与 `LEAVES_MODEL_ALLOW_DIR` 常规文件沙箱） |

多输出模型：`predictions` 为扁平 `nrows * n_outputs`，并附 `matrix`（每行一个向量）。

## 拆成独立仓库

```text
1. 复制 examples/serving-template/ 全部文件到新 git 仓库
2. 编辑 go.mod：
   - module 改成你的路径
   - 删除 replace 行
   - require github.com/linkerlin/leaves/v2 v2.7.2  （或当前最新 tag / @latest）
3. go mod tidy && go test ./...
4. 生产：加鉴权、TLS、限流、结构化日志、Prometheus
```

## Docker

```powershell
# monorepo 构建较特殊：Dockerfile 假定上下文为模板目录；
# 独立仓最简单：在独立仓根目录 docker build -t leaves-serving .
docker build -t leaves-serving .
docker run --rm -p 8080:8080 -v /path/to/models:/models `
  -e LEAVES_MODEL=/models/model.leaves.json leaves-serving
```

## 环境变量

见 [`.env.example`](.env.example)。

| 变量 | 默认 | 含义 |
|------|------|------|
| `LEAVES_MODEL` | **（必填）** | 模型路径（无隐式测试回落） |
| `LEAVES_HTTP_ADDR` | `:8080` | 监听 |
| `LEAVES_MAX_BATCH` | `4096` | 单次最大样本数 |
| `LEAVES_MAX_BODY_BYTES` | `4194304` (4 MiB) | 请求体最大字节数（超限返回 `413`） |
| `LEAVES_ADMIN_TOKEN` | （空=禁用） | `/admin/reload` Bearer 鉴权令牌（启用时长度需 >= 16） |
| `LEAVES_MODEL_ALLOW_DIR` | **（启用管理端时必填）** | `/admin/reload` 仅允许从该目录加载常规文件模型 |
| `LEAVES_READ_HEADER_TIMEOUT` | `5s` | HTTP 请求头读取超时 |
| `LEAVES_READ_TIMEOUT` | `10s` | |
| `LEAVES_WRITE_TIMEOUT` | `30s` | |
| `LEAVES_IDLE_TIMEOUT` | `60s` | HTTP Keep-Alive 空闲超时 |
| `LEAVES_SHUTDOWN_GRACE` | `10s` | 优雅退出 |

## 测试

```powershell
cd examples/serving-template
go test ./... -count=1
```

## 明确不做（留给你的平台）

- 鉴权 / mTLS / API Key  
- gRPC / 自动扩缩  
- 模型 registry 拉取（可用 `leaves publish` 本地包 + 你的 CI）  
- 把本服务并进 `cmd/leaves` 主 CLI  

## 与推荐生产闭环（RC）的对接

本模板**仅是推理演示**，不是推荐决策 API：它不做候选生成、发牌、曝光记账或推广控制。
生产接入 [`docs/recsys-loop.md`](../../docs/recsys-loop.md) 的控制面时，你的应用侧需要：

- 实现 `recsys/release.Adapter`（接收 Promote/Rollback 请求，对接你的 registry/CI）；
- 在决策出口写 `recsys/ledger` 决策/曝光/反馈账本（`/admin/reload` 为本地热更新端点，未启用时默认拒绝且须由调用方做好平台访问控制）；
- 补齐鉴权、SLA、限流与观测后再谈自动推广（初始版本人工批准默认开启）。
