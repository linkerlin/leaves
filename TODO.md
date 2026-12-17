# leaves 演进 TODO

> **对齐文档**：[`演进计划.md`](演进计划.md) v5.4（库线）· [`演进方案.md`](演进方案.md) v2.2（Agentic + §十六 演化搜索 + §十七 RC）  
> **更新**：2026-08-24（v2.8.0：全面 Agentic 收口 REV-01..09——io 自足加载 / WASM 决策收敛 Native / 文档-代码对齐；全量 `go test ./... -count=1` 绿）  
> **原则**：Native golden 不变；Born 直读 `ForestIR`；不做分布式/serving 框架 / 内置 HPO / 官方 registry。

**图例**：`[ ]` 待办 · `[~]` 进行中 · `[x]` 完成 · `[-]` 明确不做

---

## 现状快照（2026-08-24 · v2.8.0 维护期）

| 线 | 方案状态 | 代码/发布 | 结论 |
|----|----------|-----------|------|
| **Agentic** | Phase 0–5 + POST 加固 | tag **v2.1.0** … **v2.4.0** | **完成** |
| **演化搜索（EVO）** | 演进方案 §十六 | SKILL §4.5 协议 + 账本 `fold_metrics`/`n_trees`/`elapsed_ms` + 测试锁定 | **完成** |
| **推荐生产闭环（RC）** | 演进方案 §十七 v2.2 | 控制面七包 + 触发器 + 八段演练；tag **v2.6.1** | **完成** |
| **用户 Agent 入口（AGUX）** | TODO AGUX 节 | 安装修复 / CLAUDE.md / 三步上手 / walkthrough 实跑重写 | **完成** |
| **文档对齐（DOC）** | TODO DOC 节 | 全仓 `/v2` 模块路径 / NOTES §4+§6 / CHANGELOG / testscripts | **完成** |
| **库线 Phase A–E** | 第一轮 + 按需深化 | 扩展点 / BackendAuto 2.0 / interop / ONNX 子集 / multi-target / explain 缓存 / serving 模板 | **完成** |
| **Demo** | MovieLens ranker + 四段 | meta 旁车 / Agent·MCP / `agent four-stage` | **完成** |
| **历史** P0–T5 / v3.1 | 存档 | 均已交付 | 开发期 |

**对照结论**：可执行 backlog **已清空**；Unreleased 已落盘。默认 **维护 + 按需开新项**；新需求先写进本文件再实现。发版走 [`docs/release-checklist.md`](docs/release-checklist.md)。

**最新 tag**：https://github.com/linkerlin/leaves/releases/tag/v2.8.0

---

## 后续工作（现行 backlog）

> 新工作请在本节追加 `[ ]` 项。开发期默认无打开主线；案例 demo 可并列追加。

### PROD-COX — Breslow 同时间风险集与 cox-nloglik（2026-12-17）

- [x] 同时间事件按桶一次累计 hazard，梯度与加权偏似然有限差分一致，且与输入顺序无关（`PrepareCox` 按 `maxW` 缩放，`PartialNLL` 加回 `math.Log(prep.maxW)` 保持缩放不变性）
- [x] `cox-nloglik` 成为 `survival:cox` 默认评估指标，与同一偏似然一致
- [x] 独立盲评无未关闭的生产阻断项（Round 3 `objective/survival.go` 获 Pack B Rank #1 · Tier 1, 0 P0 / 0 P1），且本轮验收命令有实测记录

### PROD-ROUND2 — 热更新所有权、账本提交边界与服务路径监狱（2026-12-17）

- [x] `Ensemble.ReplaceEngine` 对已安装的同一引擎是空操作；`Close` 之后不能再装入新引擎；并发 `Reload` 按临界区顺序发布，慢加载不能盖掉后进入的加载
- [x] 账本只把以换行结束的行当作已提交；`Open` 默认截断未换行的尾巴；追加前在文件锁内流式追上其他进程已写入的行（`replayStream`），避免同一 ID 写两次
- [x] `StageDir` 用日志把「目标改名到备份、暂存目录改名为目标」两步之间的崩溃补完；追加失败时截断并 fsync 回原长度
- [x] `/admin/reload` 在 `LEAVES_MODEL_ALLOW_DIR` 为空时拒绝；打开文件后按句柄最终路径再校验，并拷贝已打开的内容再加载；`Host.Close` 等待已退休槽上的在途请求
- [x] 上述改动有失败用例，且对应包测试实际通过（`objective`、`model`、`fsatomic`、`ledger`、`docs`，以及 serving 的 config/handler/modelhost；`model`/`fsatomic`/`ledger`/`objective` 另有 `-race`）
- [x] 独立复审无未关闭的生产阻断项，且 `go test ./...` 与构建产物验收有本轮实测记录

### PROD-ROUND3 — 模块重构、全 CLI 校验加固、多轮双盲收敛与可复现验收（2026-12-17）

- [x] 完成 `examples/serving-template`（HTTP 方法守卫、`*float64` 零预测保留、Bearer `Reload`、`LEAVES_MODEL_ALLOW_DIR` 与 `/proc/self/fd` 防逃逸）、`internal/{artifact,evolve,diag,autotune,dataset,evalcmp}` 与 `cmd/leaves` / `recsys/cmd/control` 全命令 `parseFlags` 严格校验与 `version` 注入
- [x] 补齐 `scripts/{build.ps1,build.sh}` 与 `.github/workflows/{ci.yml,release.yml,fuzz.yml}`（`SOURCE_DATE_EPOCH` 可复现构建、三端矩阵、10 行 `SHA256SUMS.txt` 校验与 TAG 检查）
- [x] 完成 Round 1 → Round 2 → Round 3/3b 独立双盲对照复审（`0 P0 blockers`，8 份重构样本中 6 份获 Tier 1 / 0 P1、2 份获 Tier 2 且均高于同包开源基线，全部 `80f635e` 原型列末位 Tier 3）
- [x] 代码冻结后通过全量/竞态/WASM 门禁/Fuzz/零分配基准、两次可复现构建同哈希校验及在线 CLI + `leaves-serving` + `recsys-control` 冒烟（见 [`docs/production-acceptance-report.md`](docs/production-acceptance-report.md)）

### PROD-HARDEN — 工业级生产可靠性重构、独立盲审与可复现发布工程（2026-12-16）

- [x] 推理引擎 RCU 无锁排空、`checkedMulInt` 溢出防护、ONNX 三色图连通性/环检验与 XGBoost `<=` ULP 导出对齐
- [x] 加权 Cox 二阶导公式修正与全目标/指标 `NaN`/`Inf` 防护、TreeSHAP 树结构越界与权重守恒加固、`treebuilder` 死代码清理
- [x] `internal/fsatomic`、`recsys/*` fail-closed 契约、`cmd/leaves` 模块化拆薄及 `examples/serving-template` 并发与鉴权加固
- [x] 多轮独立双盲评审收敛（Pack A/B/C/D 全部 `Production-Ready`，`0 P0 blockers`）
- [x] 确定性构建脚本（`scripts/build.{ps1,sh}`）、CI/Release 工作流、[`docs/deployment-and-rollback.md`](docs/deployment-and-rollback.md) 与 [`docs/production-acceptance-report.md`](docs/production-acceptance-report.md)

### AG-ZENITH — 预测语义对齐与推理摘要、深度模型结构画像、脏数据切分容错与漂移审计、跨任务记忆联动（演进方案 §二十二 Phase 10，2026-11-05）

- [x] **WP-45** `leaves predict` 全目标 Link 逆变换对齐（`count:poisson`/`reg:gamma`/`reg:tweedie` 指数变换 + CSV 概率/标签列输出）与 `--metrics` 模型推理统计摘要（`pred_min`/`pred_max`/`pred_mean`/`positive_rate`；AZ1）
- [x] **WP-46** `leaves inspect` 深度森林结构画像（`max_depth_observed`/`mean_leaves_per_tree`/`total_nodes`/`unused_features`、线性模型权重）与 `.quant.json` 量化侧车解析（AZ2）
- [x] **WP-47** `leaves split` 脏数据容错（`--na-policy nan` 原样保留缺失特征行并统计 `missing_cells`）与各子集标签均值/最大漂移审计（`label_means`/`max_label_drift`/`leakage_ok`；AZ3）
- [x] **WP-48** `leaves lessons` 结构化 `--metrics` JSON 输出与 `leaves autotune` 跨任务记忆自动召回/沉淀闭环（`prior_lessons`/`distilled_lesson`；AZ4）
- [x] **WP-49** 全仓契约自省（`leaves schema`）、文档与 Skill 镜像同步及全量验收（AZ5）

### AG-APEX — 特征 Schema 自动对齐、样本权重/不平衡加权、排序全息诊断、有界反射自治与发布自检（演进方案 §二十一 Phase 9，2026-11-05）

- [x] **WP-40** 模型特征 Schema 自动投影重排与缺失特征显式阻断（`Dense.AlignToFeatures` + `error=feature_mismatch`，覆盖 `train --val`/`eval`/`predict`/`explain`/`compare`/`publish`；AA1）
- [x] **WP-41** 样本权重列 `--weight-col` 与二分类正样本加权 `--scale-pos-weight` 全链路贯通（含 `diagnose` 类别不平衡建议与账本复现；AA2）
- [x] **WP-42** 排序学习全息诊断（`ranking_diagnostics`: `n_queries`/`ndcg@1,3,5,10`/`map`/`mrr`/`zero_relevant_queries`）与高级训练旋钮（`--tweedie-variance-power`/`--multi-output-tree`/`--num-parallel-tree`；AA3）
- [x] **WP-43** `leaves autotune` 有界预算反射式演化自治子命令（串联 `sniff` 脏数据自适应、`baseline`、`diagnose`、`runs propose/crossover` 与定稿报告；AA4）
- [x] **WP-44** `leaves publish` 产物包回读推理自检与跨格式（XGB/ONNX）parity 审计（`manifest.verification`）及全仓契约/文档/Skill 镜像同步（AA5）

### AG-OMNI — 全链路演化算子、深度解释、全任务诊断与 ONNX 双向互操作（演进方案 §二十 Phase 8，2026-11-05）

- [x] **WP-35** `leaves diagnose` 全息 ASI 引擎升级（支持 `--model` 零增益特征检测、`--data` 质量联动、`--rounds` 别名、`suggested_drop_cols` 与可执行 `suggested_cli_args`；AO1）
- [x] **WP-36** `leaves runs <crossover|propose>` 演化搜索原生算子（Pareto 双父交叉重组与基于诊断报告的防重变异提议；AO2）
- [x] **WP-37** `leaves explain` 深度解释完备化（`--importance-type gain|weight|cover`、`--type shap --summary` 全局 `mean_abs_shap` 排序、`--type interaction` 二阶交互 SHAP、`--type dump` 树结构导出；AO3）
- [x] **WP-38** 回归与多分类全息诊断指标（`regression_diagnostics`: `r2`/`mae`/`medae`/`p90_abs_error`/`outlier_ratio`；`multiclass_diagnostics`: `accuracy`/`macro_f1`/`per_class_f1`/混淆矩阵；AO4）
- [x] **WP-39** ONNX 树模型导出（`io.ExportONNXFile` + `leaves publish --export-onnx`）与全仓契约/文档/Skill 镜像同步（AO5）

### AG-DEEP — 全链路 Agentic 纵深完善（演进方案 §十九 Phase 7，2026-11-05）

- [x] **WP-30** 模型 `FeatureNames` 全链路持久化（`Learner`→`ModelIR`→`leaves.json`）+ `publish --quantize` 自动继承 `metrics.params` 列控（AD1）
- [x] **WP-31** 树原生缺失值策略 `--na-policy nan` + 字符串类别列确定性自动编码 `--auto-encode`（字典随 `leaves.json` 持久化并在 `eval`/`predict` 自动复用；AD2）
- [x] **WP-32** 二分类阈值寻优与诊断指标（`binary_diagnostics`: `auc`/`best_threshold`/`best_f1`/混淆矩阵 + `predict --threshold`；AD3）
- [x] **WP-33** `leaves compare` 多模型同台竞技与配对 Bootstrap 显著性检验子命令（AD4）
- [x] **WP-34** 全仓文档同步（`AGENTS.md` / `README.md` / `README.en.md` / `docs/api-surface.md` / `CHANGELOG.md` / `skills/` 镜像；AD5）

### AG-NEXT — 全链路 Agentic 易用性与架构纵深演进（演进方案 §十八 Phase 6，2026-11-05）

- [x] **WP-22** 数据列控制（`--label-col` / `--drop-cols`）与「静默零标签」硬阻断门禁（`error=missing_label`；AN1）
- [x] **WP-23** `leaves split` 确定性数据切分子命令（`auto|random|stratified|group|time` + `split.json`；AN2）
- [x] **WP-24** `--from-run` 定稿轮数对齐 `best_round`（AN3）+ 诚实 CV（GroupKFold / StratifiedKFold / 折内 `--early-stop` 输出 `cv_best_round_mean`；AN4）
- [x] **WP-25** `leaves runs <status|pareto|select-parent|check-dup>` 演化账本算子 + `leaves diagnose` 一键 ASI 诊断包（AN5）
- [x] **WP-26** 全格式模型 CLI 平权（`inspect`/`explain`/`publish` 通用加载 XGB/LGB/SK/ONNX + 多分类 CLI SHAP；AN6）
- [x] **WP-27** `leaves predict` 增强（`--id-col` 主键透传 + `--output value|margin|leaf|contrib`）+ `leaves train` 高阶能力接线（`--booster`/`--monotone`/`--checkpoint`/`--resume`/`--batch-rows`/`--lr-decay`；AN7）
- [x] **WP-28** 推荐系统全链路 CLI 贯通（`recsys/cmd/control pipeline` 通用四段入口 + `--error-format json` 纯 JSON stdout 对齐；AN8）
- [x] **WP-29** CLI 自省契约（`leaves schema`）与 `leaves train --dry-run` 毫秒级预检

### DOC-ALIGN — 文档对齐代码（2026-08-22 审阅已落地文档层）

- [x] 修正 `github.com/linkerlin/leaves/v2/v2` 错误 import（README 中英、api-surface、recsys-rank leaves-api）；`PredictSingle` 示例对齐真实签名
- [x] ONNX Classifier + Graph 写进 interop-matrix / SupportOf / README；TODO「明确不做 Graph」改为已落地
- [x] 英文 README BackendAuto 2.1；BenchRecord 样例 `native_batch`；backend-auto / NOTES / versioning / release-checklist 去「2.0 默认选 Born / Graph 占位」
- [x] CLI 文档补 `lessons`/`version`；cli.md `leaves_cli`；控制面 snapshot 时间范围；SKILL 10 命令
- [x] 门禁：release-notes glob + 禁止 `v2/v2`；WASM `wasm_exec.js` 路径；serving-template 复制说明版本
- [x] AGENTS / 演进计划 / 演进方案 / GPU优化.md 审计快照盖章；js BornEngine 委托 Native 写实

### REV — 2026-08-22 全仓审阅待讨论（未开工）

> 优先级与实施切面见对话审阅报告。新工作需产品信号后再把 `[ ]` 提成独立 WP。

- [x] **REV-01** `io.LoadFromFile` 对 LGB/XGB/leaves.json/ONNX/**sklearn pickle** 不依赖根包 init
- [x] **REV-02** LGB text/JSON + sklearn pickle 解析迁到 `io/` → ForestIR（`LGEnsembleFromFile` / `SKEnsembleFromFile` 兼容入口保留）
- [x] **REV-03** `recsys/trainrank` 改用 `recsys/rankutil`；demo 包作 facade
- [x] **REV-04** WASM Auto 一律 `wasm_native`（js BornEngine=Native 委托；GPU-O3 主张作废）
- [x] **REV-05** `backend-gate` 默认 `windows-latest`+`LEAVES_BORN_GPU=0`；GPU self-hosted 仅 dispatch+变量
- [x] **REV-06** README / AGENTS CLI 入口表
- [x] **REV-07** deal/recall/rankconv 包级单测；io fuzz 增加 LGB text/JSON 种子
- [x] **REV-08** cat-small Born walk 回落标量；GPU Predict 8s 超时 + panic→error
- [x] **REV-09** 根包 `doc.go` 示例改为 `LoadFromFile`；LGB JSON `average_output`/`objective` 已在 io 解析；兼容层 JSON 读 `average_output`
- [x] **REV-10** wgpu 上游 issue：最小复现已落 `scripts/wgpu_repro`，草稿指向该脚本；**仍待人工核对后提交上游**
- [x] **REV-11** 删 `LgTreeToTreeIR` 死代码；synth/tsvio/movielens titles 单测；serving-template born 间接依赖对齐 v0.9.23

### GPU-O — Born/GPU 使用优化（2026-08-22 完成，v2.7.2；路线图 [`GPU优化.md`](GPU优化.md)）

- [x] **GPU-O1** profiling 挂死守卫：单后端 2s 预算 + ns/op 下限 + 总超时 8s（`profile_timeout`→Native）；实测原挂死场景 120s 完整跑完；5 守卫单测
- [x] **GPU-O2** BornGPU 推理 experimental 降级（godoc + backend-auto 部署表）
- [x] **GPU-O3** WASM 实测**反转**：batch=8 BornCPU 快 1.6–2.6×（js 解释器拖慢 Native）；决策表拆分 `wasm_born_cpu`（<64）/`wasm_native`（≥64）；`scripts/wasm_backend_bench` 复测工具
- [x] **GPU-O4** BornCPU walk 诚实路线：godoc 改口 parity/兼容路径（假向量化诊断入 GPU优化.md）
- [x] **GPU-O5** 月度 `backend-gate` CI job + wgpu 上游 issue 草稿（`docs/upstream-wgpu-issue-draft.md`，待人工最小化后提交）
- [x] **GPU-O6** README 战略改述「Born = 训练加速器 + ONNX 运行时；推理 golden 永远 Native（桌面端）」+ 训练节 `LEAVES_BORN_GPU=0` 提示

### BORN-UP / BA-2.1 — born 升级 + 决策表诚实化（2026-08-22 完成，v2.7.1）

> 起点：审计发现 born v0.9.1 落后上游 22 版。升级验证中复测「加速区」主张不可复现，连带修复决策表。

- [x] **BU-01** born v0.9.1 → v0.9.23：编译零断裂；全量测试 GPU on/off 双轮 + parity + wasm（3.47MB）+ lint 全绿；性能中性（两版本 BornCPU 同为 Native 的 0.03–0.16×）
- [x] **BU-02** 决策表 2.1：删除 `born_gpu`/`born_cpu_gpu_unavailable`/`born_cpu` 行 → batch≥64 统一 `native_batch`（Native）；WASM 规则保留；`TestBackendAutoDecisionTable` 新表锁定；io 大批量测试同步
- [x] **BU-03** 文档诚实化：`backend-auto.md` 2.1 表 + §2.1 变更说明；`benchmark-baseline.md` §再测量（两版本实测表，复测命令）；README 速查 / AGENTS.md
- [x] **BU-04** `scripts/born_upgrade_gate` 常驻复测工具（真实模型 Native vs BornCPU/GPU 计时；born 升级与决策表调整前必跑）
- 遗留观察：born 上游若发布带实测加速声明的版本 → 跑 gate 复测，数字支持再翻回 Born 行
- 发版验证（v2.7.1）：CI 绿 → tag（506d49b，SSH 通道）→ goproxy.cn 镜像 v2.7.1（info+zip 200）→ 安装版 `leaves version` 自报 v2.7.1；leaves-serving 已同步升 v2.7.1。网络注记：GitHub HTTPS 间歇重置，push 走 SSH；本地 `go install` 需 `GOPRIVATE=none GOPROXY=goproxy.cn` 绕开直连 VCS  
  → https://github.com/linkerlin/leaves/releases/tag/v2.7.1

### V270 — 五项按需开发（2026-08-22 立项，用户显式开工）

> 用户显式开工的五个原「按需可开」项：ONNX Classifier / BackendAuto profiling 接线 / 独立 serving 仓 / lessons 记忆库 / release 自动批准。

- [x] **ONX-01** `io/onnx_classifier.go`：TreeEnsembleClassifier 子集——SUM/AVERAGE × NONE/SOFTMAX（n 类 n 组概率）/ LOGISTIC（二类坍缩单组）；`parseONNXForest` 统一识别 Regressor/Classifier；hint 提及 `LoadOnnxGraph`；`WriteONNXTreeEnsembleClassifier` 导出构造器；测试（SOFTMAX 手算对照 / 二类 sigmoid / AVERAGE 折算 / LOGISTIC+3 类拒绝）。完整通用图仍走 `LoadOnnxGraph`（born 运行时，已有）
- [x] **BAP-01** BackendAuto 二轮接线：`LEAVES_BACKEND_PROFILE=1|on|true|yes` → `SelectBackendExplained` 在决策表前实测（合成确定性批量，rows·cols≤512k 封顶）；形状类缓存（每 (batch,features,forest 规模) 只测一次）；无 GPU 意图剔除 BornGPU；`profile_*` Rule + 实测 ns/op 进 Reason；默认路径决策表 2.0 不变（`TestBackendProfileEnv*` 锁定）
- [x] **SRV-01** 独立 serving 产品仓：**https://github.com/linkerlin/leaves-serving**（module `github.com/linkerlin/leaves-serving`，require leaves/v2 v2.6.2 无 replace；3-OS CI 绿；Docker distroless）；仓内模板 require 修为 `/v2`（原 v0.0.0 构建坏）+ README 指向独立仓
- [x] **LES2-01** lessons 可检索记忆库：`leaves lessons add|search|list`（`~/.leaves/lessons.jsonl`，`LEAVES_LESSONS_PATH` 可覆盖；单行 JSONL 输出；损坏行可行动错误）；SKILL §4.6 升级双层记忆（全局库主存储 + 项目 lessons.md 可选镜像）；速查卡 9→10 命令；cli.md 新节；镜像同步
- [x] **RAU-01** release 自动批准：`AutoApprovePolicy{Label, RequireAllGatesPass, MaxWarnGates}` + `Machine.AutoApprove`——candidate→approved 等价留痕（`ApprovedBy="auto:<Label>"`，reason 带门禁统计）；warn 门禁可配置拒绝；前提（应用侧签名/访问控制）文档化；人工 Approve 仍为默认。测试覆盖 happy/warn 拒绝/Label 必填/状态守卫

**发版验证（v2.7.0，2026-08-22）**：CI 7/7 绿后打 tag；代理 `Origin.Hash == git rev-parse v2.7.0`（bb0a460）；仓库外 `go install ...@v2.7.0` → `leaves version` 自报 v2.7.0；`leaves lessons add/search` 经安装版二进制冒烟通过。  
→ https://github.com/linkerlin/leaves/releases/tag/v2.7.0

### FUZZ-2 / MLTS — fuzz 深挖 + 真实数据时间切分（2026-08-22 完成）

- [x] **F2-01** `recsys/ledger/fuzz_test.go` `FuzzLedgerOpen`：账本 JSONL 回放（ReadJSONL + 三类事件 Unmarshal + 回链校验）不 panic——RC 控制面的第四个 fuzz 信任边界
- [x] **F2-02** `.github/workflows/fuzz.yml`：每周定时 fuzz 战役（io 90s / data 60s / contract 60s / ledger 60s；crash 即失败，语料人工收编进 testdata/fuzz）
- [x] **F2-03** 深挖战役全 PASS：io 120s（38.6k execs）/ ledger 60s / data 45s / contract 45s——上轮 ubjson panic 为唯一 bug，recover 防线稳固
- [x] **MLTS-01** `TestMovieLensTimeSplitFourStage`：真实 `u.data` 时间戳上的时间切分四段 e2e（时间戳非零断言 + SplitMode/行数对账/NDCG/发牌）
- 上游核对：`toitware/ubjson` @latest==@master==在用版本（2026-01-15），无修复可升，recover 防线保留

### RC — 推荐生产闭环（演进方案 §十七，2026-08-21）

> 库内可测控制面契约（纯 Go、无运行时依赖）；指南 [`docs/recsys-loop.md`](docs/recsys-loop.md)。

- [x] **RC-00** 现状基线：`docs/recsys-loop.md` §1 精确区分离线 `deal` 与线上 decision
- [x] **RC-01** `recsys/contract`：事件/快照/策略 schema + 校验（重复 ID / 未知类型 / 反向时间 / 非 UTC / PII 绊线均失败）
- [x] **RC-02** 文件/特征指纹进 snapshot（`HashFile`/`FeatureSchemaHash`/`VerifyFiles`：任一 hash 不匹配即失败）
- [x] **RC-03** `recsys/split`：时间切分 + as-of 泄漏门禁（`CheckLeakage`）+ cold-start 分层
- [x] **RC-04** `recsys/eval`：三层指标（data/candidate_rank/deal）+ 业务可配置阈值；无阈值只能 exploratory
- [x] **RC-05** `recsys/ledger`：决策/曝光/反馈 JSONL 账本（append 校验回链；`DecisionFromDeal` 原因码映射）
- [x] **RC-06** `recsys/replay`：归因窗 + 迟到/孤立/抑制排除 + 去重；确定性输出 + `replay_report.json`
- [x] **RC-07** `recsys/monitor`：窗口聚合（ctr/orphan/deck 质量）+ ok/warn/block + reason code；**触发器 `TriggerSet`**（连续越界 + 冷却期 + 恢复重置 → retrain/rollback_requested，§17.6 配置驱动）
- [x] **RC-08** `recsys/release`：状态机（exploratory→…→rollback_requested）+ evidence 校验（三层门禁齐全 + 模型 hash 一致）+ last_known_good 不可漂移
- [x] **RC-09** `release.Adapter` 接口 + `FakeAdapter`（只产出推广/回滚请求，无网络副作用）；真实 adapter 留给应用仓库
- [x] **RC-10** `skills/recsys-orchestrator` §十·八段剧本 + 三状态口径（离线提升/可推广候选/已上线观察）；镜像已同步
- [x] **RC-11** `recsys/loop/TestAgenticRecsysLoopDrill`：八步闭环演练（快照→门禁→promoted→账本→健康观察→退化注入→**触发器**回滚指向 last_known_good（含冷却抑制）→replay→retrain）
- [x] **RC-12** README（RC 控制面小节）/ AGENTS / serving-template 对接说明 / `docs/recsys-loop.md`
- [x] **RC-CLI**（遗留项之一，2026-08-21）`recsys/cmd/control`：八段剧本 shell 入口（snapshot/split/eval/from-deal/append-*/replay/monitor/release）；`release.MachineState` 导出/重构；退出码 0/1/2；`TestControlCLIEndToEnd` 八段端到端

**验收**：

```powershell
go test ./recsys/... -count=1        # 含 contract/split/eval/ledger/replay/monitor/release/loop
go test ./docs -run TestSkillsMirrorSync -count=1
```

**遗留（不立项，按需开）**：~~prep 主线改时间切分~~（**RC-TS 已收口 2026-08-22**：`prep.RunTimeSplit` + `SplitMode=time` opt-in，用户切分保留默认）；自动推广配置（需应用侧签名/访问控制前提）。

---

### FUZZ — 解析面模糊测试（2026-08-22 立项）

> 信任边界（io 模型加载 / data 嗅探 / recsys 契约校验）不得因任意字节 panic。Go 原生 fuzzing：CI 以种子语料跑单测形态，`-fuzz` 按需深挖。

- [x] **FUZZ-01** `io/fuzz_test.go`：`FuzzLoadFromFileBytes`（无扩展名临时文件 → `io.LoadFromFile`；种子含 testdata 小模型；外部测试包导入根包完成 loader 注册）
- [x] **FUZZ-02** `data/fuzz_test.go`：`FuzzSniffFileFormatBytes`（CSV/LIBSVM/RankingTSV/垃圾种子 → `SniffFileFormat` + `DetectFileFormat`）
- [x] **FUZZ-03** `recsys/contract/fuzz_test.go`：`FuzzValidateInteractionsJSON`（任意 JSON → Unmarshal + `ValidateInteractions` 不 panic；空 `event_id` 必被拒）

> **战果**：FUZZ-01 首轮 20s 即抓到真实 panic——`toitware/ubjson` 解 4 字节畸形输入 `{"i\xef` 时负长度切片（无上游版本可升）；已在 `parseXGBoostUBJSONBytes` 信任边界统一 recover 转错误，crash 语料留 `io/testdata/fuzz/` 作回归种子。 fuzz 冒烟：io 30s / data 15s / contract 15s 全 PASS。

**验收**：`go test ./io ./data ./recsys/contract -count=1`（种子形态）绿；无 panic。

### LESSONS — 跨任务记忆（演进方案 §16.2 远期观察转正，2026-08-22 立项）

- [x] **LES-01** SKILL §4.6 跨任务记忆协议：工作目录 `lessons.md`（Agent 读写；`runs.jsonl` 仍 CLI 独占）；镜像同步 `.cursor/skills`
- [x] **LES-02** §二/§4.5 交叉引用（启动读 lessons、反射假设证实时写 lessons）；cli.md 不动（非 CLI 契约）

**验收**：`go test ./docs -run TestSkillsMirrorSync -count=1` 绿。

### RC-TS — prep 主线时间切分（RC 遗留收口，2026-08-22 立项）

- [x] **RCTS-01** `recsys.Interaction` 增可选 `Time`（零值=未知；TSV 四元格式不变）；synth 产确定性交织时间戳；MovieLens 解析 `u.data` 第 4 列真实时间戳
- [x] **RCTS-02** `split.SuggestTimeConfig`：按 70/72/85 分位确定性推导边界
- [x] **RCTS-03** `prep.RunTimeSplit`：as-of 切分 + `CheckLeakage` 门禁 + 隔离带/val 丢弃计数；无时间戳诚实报错（不静默回退用户切分）；同用户可重叠 train/test（QID 按 user+split 唯一）
- [x] **RCTS-04** `SmokeConfig.SplitMode`（`""`/`"user"`=默认用户切分，`"time"`=时间切分）+ pipeline 接线 + prep/pipeline e2e 测试
- [x] **RCTS-05** `docs/recsys-loop.md` §1 缺口表更新 + 本文件「遗留」行删除

### REL — v2.6.2 发版收尾（2026-08-22 立项）

- [x] **REL-01** CHANGELOG Unreleased 落成 `2.6.2`（控制面 CLI 时间范围修复 + FUZZ + LESSONS + RC-TS）+ `docs/release-notes-v2.6.2.md`
- [x] **REL-02** TODO 陈旧行清理（「按需可开」中向量叶训练已于 2026-07-11 实现，行 486 已记；另删已完成的「模块路径迁 /v2」陈旧行）
- [x] **REL-03** README badge → v2.6.2；tag 前 CI 全绿（7/7 job）；tag 后验证通过：代理 `Origin.Hash == git rev-parse v2.6.2`（833d900）、仓库外 `go install ...@v2.6.2` → `leaves version` 自报 v2.6.2、sniff 用户路径冒烟 OK  
  → https://github.com/linkerlin/leaves/releases/tag/v2.6.2

---

### LINT-DEBT — 渐进式 lint 启用

> 门禁已全量落地（`.golangci.yml`：govet[关闭 composites] + ineffassign + **unused** + **staticcheck** + **errcheck** + **gofmt** formatter；CI `lint` job blocking）。
> 基线（2026-07-11）全部清零：~~errcheck 50~~ / ~~unused 21~~ / ~~staticcheck 20~~ / ~~gofmt 176~~。

- [x] **LINT-1** errcheck：~~存量 ~50 处~~。**已清零并启用 blocking**。用 v2 `std-error-handling` 预设排除惯例忽略项（Close/Flush/Fprint*/stdout.Write/Remove）；测试文件按 `path` 规则豁免（测试靠值断言）；生产路径 10 处真实忽略改 `_ =` 显式丢弃（transform.Transform、engine.Predict、predictLeafIndicesInner、transform、Seek、Iterate）。
- [x] **LINT-2** unused：~~存量 ~20 处~~。**已清零并启用 blocking**（删 21 处死代码：explain interventional SHAP 簇 + treeShapFast/computeNodeWeights、treebuilder 被 batchAccumulateHistWebGPU 取代的 GPU hist 旧路径 accumulateHistWebGPU×3/prebuildGPUHists/gpuHistBuildEnabled/gpuHistMinSamples、各处孤立 helper）。
- [x] **LINT-3** staticcheck：~~存量 ~20 处~~。**已清零并启用 blocking**。修 12 处真实项（SA4006 xgensemble 死赋值、SA9003×2 空分支、S1002 bool 比较、S1009 nil-len、S1021 递归闭包合并、QF1004 ReplaceAll、QF1008/QF1011）；关闭 QF1003（tagged-switch 风格，冻结兼容层不宜改写）+ ST1000/ST1003（包注释/命名风格）。
- [x] **LINT-4** 全仓 gofmt 归一：**已完成并锁定 gofmt formatter**。`gofmt -w .`（176 处 CRLF→LF + 对齐）+ `gofmt -s -w`（1 处 composite literal 类型名冗余）；CI `lint` job 经 `golangci/golangci-lint-action` 自动应用 formatter。

### Demo / 教程

- [x] **DEMO-ML** MovieLens 推荐 ranker 全流程 + Agent/MCP：[`demos/movielens/TUTORIAL.md`](demos/movielens/TUTORIAL.md)、`cmd/agent`、`cmd/mcp`、`agentops`
- [x] **DEMO-ML-meta** 推荐片名旁车 + walkthrough（v2.1.4）
- [x] **DEMO-ML-4stage** MovieLens → recsys 四段（prep/召回/LTR/发牌）：`recsys/movielens` + `agent four-stage`（**v2.1.5**）

### P0 — 契约与门禁残留（演进方案建议未落地）

对照 [`演进方案.md`](演进方案.md) §10.3 / WP-06 风险缓解 / WP-10 错误表。

| ID | 项 | 方案依据 | 现状（代码） | 建议 |
|----|----|----------|--------------|------|
| **POST-01** | skills 镜像 CI 哈希一致 | §10.3 / WP-06 | 镜像入库 + `TestSkillsMirrorSync` + CI step | **[x]** |
| **POST-02** | `cv_conflict` 可行动错误 | WP-10 | `--strict-flags` → `cv_conflict`；默认仍警告 | **[x]** |
| **POST-03** | 演进方案 WP / 附录 A 与 DoD 对齐 | §八 vs §十四 | 演进方案 v1.5 | **[x]** |

- [x] **POST-01** CI：`skills/` ↔ `.cursor/skills/` 内容哈希门禁（`TestSkillsMirrorSync` + 镜像入库；`.gitignore` 例外）  
- [x] **POST-02** `train`：`--strict-flags` → `error=cv_conflict`（默认仍仅警告）  
- [x] **POST-03** 演进方案正文 WP 验收勾选 / 附录 A 与 DoD 同步（v1.5）

**验收**：

```powershell
# POST-01 落地后
# CI 或本地：Compare-Object / Get-FileHash skills vs .cursor/skills
go test ./cmd/leaves -run 'Agentic|SaveBest|FromRun|NAPolicy|Publish' -count=1
```

---

### P1 — Agent 体验加固（方案可选/半完成）

| ID | 项 | 方案依据 | 现状 | 建议 |
|----|----|----------|------|------|
| **POST-10** | 高频错误码表 + 测试 | WP-10 | `TestErrorCodesHighFrequency` + cli.md 表 | **[x]** |
| **POST-11** | `--print-repro` | WP-11 | `publish --print-repro` + 测试 | **[x]** |
| **POST-12** | `--out-final` 侧车 | WP-03 方案 C | best=`--out-model`，final=截断前 | **[x]** |
| **POST-13** | metrics.`train_accel` | §12.3 | Fit 后写入；与推理无关 | **[x]** |
| **POST-14** | data_quality 扫描语义文档 | WP-12 | cli.md 写清 `sniffMaxScan=5000` | **[x]** |
| **POST-15** | save-best 截断语义写实 | §13.1 | cli.md + SKILL | **[x]** |

- [x] **POST-10** 错误 JSON 负面契约测试 + cli.md 错误码表（`TestErrorCodesHighFrequency`）  
- [x] **POST-11** `publish --print-repro` stdout 复现命令（`TestPublishPrintRepro`）  
- [x] **POST-12** `train --out-final`：早停截断前另存 final；metrics.`final_model`/`final_round`  
- [x] **POST-13** metrics.`train_accel`（Fit 后生效模式；与推理 Backend 无关）  
- [x] **POST-14** data_quality 扫描语义文档（`sniffMaxScan=5000`；可配置 flag 仍可选）  
- [x] **POST-15** save-best 实现语义写实（内存截断非重训；cli.md + SKILL）

---

### P2 — 库线按需深化（演进计划 §七 / 第一轮之后）

> Phase A–E **第一轮**已完成；以下默认 **不进主线**，有明确用户需求再开。

#### BackendAuto / Bench 第二轮

- [x] **LIB-01** 第二轮候选边界写入 [`docs/backend-auto.md`](docs/backend-auto.md)（**不**实现 profiling；有证据再开）  
- [x] **LIB-02** BenchRecord 样例工件 → [`docs/bench/`](docs/bench/) + `TestBenchSampleArtifact`  
- [x] **LIB-03** 训练 `LEAVES_TRAIN_ACCEL` 与推理 BackendAuto 交叉说明 → [`docs/backend-auto.md`](docs/backend-auto.md) §训练 vs 推理

#### 互操作 / 格式

- [x] **LIB-10** ONNX TreeEnsembleRegressor **实验子集**（BRANCH_LEQ/SUM/NONE；`SampleONNXStump` + 测试）
- [x] **LIB-11** scikit-learn：协议矩阵收窄（interop-matrix）+ `TestSklearn*` 失败/探测/golden  
- [x] **LIB-12** `TestTestdataMatrixArtifactsExist`：testdata-matrix 反引号工件对账

#### 扩展点 / 训练

- [x] **LIB-20** [`examples/extension/`](examples/extension/)：`custom:l1` + `max_abs_error`（Register 可跑 + 测试）  
- [x] **LIB-21** Multi-target 训练 **one_output_per_tree**（API + CLI `--num-target`；向量叶 multi_output_tree 仍不做）
- [x] **LIB-22** explain 性能：节点权重切片缓存 + 背景 margin 缓存 + path/phi 缓冲复用；`BenchmarkTreeSHAP*`

#### 部署 / 生态（库外）

- [x] **LIB-30** [`examples/serving-template/`](examples/serving-template/)：可拆独立仓脚手架（http 仍为最小 embed）
- [x] **LIB-31** registry 对接模板（S3 / gh release / curl / OCI）→ `skills/leaves-autotrain/cli.md`（**仅文档**）

---

### EVO — 演化搜索升级（演进方案 §十六，2026-08-15）

> GEPA（arXiv:2507.19457）对标：把 Agent 搜索从贪心坐标下降升级为「带反射的演化搜索」。策略在 SKILL，库只加信号。

- [x] **EVO-01** SKILL §4.5 演化搜索协议：Hall-of-Fame + 折级 Pareto 选父、反射式变异（ASI → 假设 → 定向变异）、交叉重组、筛选→晋级（`--cv 2`→`--cv 5`）、预算帽 ≤15、谱系 tag 约定（含 EVO-04）  
- [x] **EVO-02** 账本信号：runs 行补 `fold_metrics` / `n_trees` / `elapsed_ms`（`cmd/leaves/common.go` + `train.go`；cli.md schema 同步）  
- [x] **EVO-03** 优化环测试扩展：`TestAgenticOptimizeLoopSmoke` 锁定账本信号（n_trees/elapsed_ms/fold_metrics；CV 未存模型时 n_trees 合法省略）  
- [x] **EVO-04** 谱系：并入 EVO-01 tag 约定（`p:<父>+<变异>` / `x:<A>|<B>`），零代码  

**验收**：

```powershell
go test ./cmd/leaves -run "Agentic" -count=1
go test ./docs -count=1   # 镜像 + 文档版本引用门禁
```

**远期观察（不立项）**：跨任务 lessons 记忆（项目级 `lessons.md`，AlphaEvolve 式自改写决策表的雏形）。

---

### DOC — 文档对齐模块迁移 `/v2`（2026-08-16）

- [x] **DOC-01** 全仓文档 import/godoc/install 对齐 `github.com/linkerlin/leaves/v2`：README(.en)（godoc 徽章+链接、6 处 import 示例）、docs/api-surface、docs/extension-points、docs/versioning、examples/serving-template、skills/recsys-rank（SKILL + leaves-api；镜像已同步）  
- [x] **DOC-02** NOTES.md §4 重写（模块已迁 `/v2`，旧 `go get` 建议已失效）+ 新增 §6「信号字段只增不删」契约兼容说明（演进方案 §9.6 流程）  
- [x] **DOC-03** CHANGELOG Unreleased 补 EVO 账本信号 / SKILL §4.5 / 安装修复  
- [x] **DOC-04** `testscripts/compatibility_*.py`：require/replace 与 Go import 已按 `/v2` 修正（`py_compile` 过；`require /v2 + replace => 本地路径` 模式与 cases 实际 API 已用临时模块 `go build` 实证）。注意：harness 本身 POSIX-only（venv `bin/python`、`./executable`），Windows 仅能做语法/模式验证，全量跑需 Linux/macOS  

---

### CIFIX — CI 慢性红灯收口（v2.5.1，2026-08-16）

> 自 v2.2.0 起 CI 恒红（lint action 版本、wasm GOOS、CI Windows WARP GPU panic、CRLF 解析）。与 v2.5.0 同日修复发版。

- [x] **CIFIX-01** CI wasm job：构建步骤补 `GOOS=js GOARCH=wasm`（`examples/wasm` 带 `//go:build js`）  
- [x] **CIFIX-02** CI lint job：golangci-lint-action v6 → v7（v6 不支持 golangci-lint v2）；并以 `GOOS=windows` 分析——加速面 helper 仅被 `//go:build windows` 的 GPU 文件调用，linux 构建误判 unused（本地 Windows lint 0 issues 复核）  
- [x] **CIFIX-03** 新增 `LEAVES_BORN_GPU=0|off|false`（Windows）：`tree.BornWebGPUAvailable()` 强制 false，训练+推理 WebGPU 全回落 CPU；CI test job 设置该变量（WARP 探测通过但运行时 `DXGI_ERROR_DEVICE_REMOVED`）；`docs/backend-auto.md` 已文档化  
- [x] **CIFIX-04** `model/predict_contrib_p0_test.go`：TSV 解析前 TrimSpace（CI Windows autocrlf 下 `"-0.670\r"` 失败）  
- [x] **CIFIX-05** runs.jsonl `elapsed_ms` 去 omitempty：账本行必带（0=<1ms；CI 小数据 sub-ms 丢字段曾挂 TestAgenticOptimizeLoopSmoke）  
- [x] **AGUX-06** `--from-run --tag <新tag>` 回落最优行（v2.5.2）：原硬错阻断 §4.5 谱系流程；仓库外 `go install` 二进制用户路径实测全通；`--cv 0` 切换单跑路径已注明 SKILL/cli.md  
- [x] **AGUX-07** `leaves version` 子命令（v2.5.3）：`debug.ReadBuildInfo` 输出 `{version, go[, commit]}` JSON——`go install pkg@tag` 用户/Agent 可自查装的版本（证据：v2.5.2 验证时 `leaves version` 报「未知子命令」）；SKILL 速查卡 8→9 命令 + cli.md 新节  
- [x] **AGUX-08** manifest 复现契约修复（v2.5.4）：`buildReproduceCommand` 补 `--cv/--max-leaves/--num-target/--val/--early-stop`（原 CV run 复现退化为全量单训）；`params.val` 记录（仅单跑路径）；`leaves_cli` 真版本替代占位 `agentic-1`；复现语义分工写实（`--from-run` 定稿不回填 val / `manifest.reproduce` 忠实重放）——发现途径：v2.5.2 用户路径 manifest 复核  
- [x] **AGUX-09** module zip 瘦身（v2.5.5，21.8MB→~5MB）：fresh clone 审计发现 git 追踪文件=go get 分发内容——删孤儿 `bin/*.exe`（36MB 零引用）/可重建 `examples/wasm/leaves.wasm`（3.5MB）/.chong/（他工具记忆，经确认移除）；`.gitignore` 补三条；testdata（回归矩阵必需）保留  

**验收**：本地 `LEAVES_BORN_GPU=0 go test ./tree ./model` 绿；wasm 交叉编译过；CI 全 job 绿（v2.5.1 起）。

---

### AGUX — 用户侧 Agent 入口（2026-08-16）

> 目标：用户「装好 CLI → 把技能给 Agent → 说一句话」即开工。全部为文档/入口层，无策略代码。

- [x] **AGUX-01** README 安装命令修正：`go install github.com/linkerlin/leaves/v2/cmd/leaves@latest`（原漏 `/v2` 与 `cmd/leaves`）；模块路径文字同步  
- [x] **AGUX-02** [`CLAUDE.md`](CLAUDE.md) 适配器（`@AGENTS.md` 单行导入）——Claude Code 开箱读规约  
- [x] **AGUX-03** README Agent 段新增「三步让 Agent 帮你训练」用户快速上手（装 CLI → 给技能 → 一句话开工）  
- [x] **AGUX-04** SKILL walkthrough 以实跑数字重写（2026-08-16）：演示 §4.5 全协议——谱系 tag（`p:baseline+depth6_lr01+lambda2`）、反射轮（ASI：importance f1=0 + 曲线形态 → 假设 → 定向 lambda 变异 0.218→0.2129）、收敛判据（mcw 零改进）、`--from-run` 全量定稿 + `--emit-repro-script`；安装命令入 SKILL §三  
- [x] **AGUX-05** examples/autotrain README 对齐 §4.5（账本新字段 + 谱系 tag 提示）

**验收**：

```powershell
go test ./cmd/leaves ./docs -count=1   # 契约 + 镜像 + 文档门禁全绿
```

---

### 维护 — v2.1.x / 下一版本

- [x] **MNT-01** v2.1.1 / **v2.1.2** 已按 checklist 发版（tag + GitHub Release + CHANGELOG）  
- [x] **MNT-02** 模块路径无 `/v2` 时代理可能拒 `v2.1.x` tag → 已记 [NOTES.md](NOTES.md) §4
- [x] **MNT-03** 发版前关键包测试已跑；全量 `go test ./...` 仍建议 CI  
- [x] **MNT-04** skills 镜像 CI 门禁（`TestSkillsMirrorSync`）；改 SKILL 须同步 `.cursor/skills`  
- [x] **MNT-05** README badge / CHANGELOG 已对齐 **v2.1.3** … **v2.1.5**
- [x] **MNT-06** v2.1.5 发版：四段 MovieLens + TODO 快照 / Unreleased 收口

**快速回归**：

```powershell
go test ./... -count=1
go test ./cmd/leaves ./tree ./io ./objective ./metrics -count=1
go test ./recsys/pipeline/... -run TestSmokePipeline100PerUser -count=1
```

---

## 已完成存档（勿再拆为主线）

以下为历史 backlog，全部 `[x]`/`[-]`，仅供检索。

---

## P0 — v1.0 发布阻塞（推理语义闭环）✅

（略，均已完成 — 见 git history）

**验收**：`go test ./model/... ./explain/... -count=1`

---

## P1 — 产品化与 Born（Phase 1 / B4）✅

（略，均已完成）

**验收**：

```powershell
go test ./... -count=1
go test ./treebuilder/... -count=1
```

---

## P2 — 格式与训练进阶 ✅

### metrics 补齐 ✅

### 训练 T5 — 排序与约束 ✅

### IO 元数据补全 ✅

### P2 工程债

- [x] 全 testdata 回归矩阵文档化 → [`docs/testdata-matrix.md`](docs/testdata-matrix.md)
- [x] Benchmark 套件 CI 基线门禁 → [`docs/benchmark-baseline.md`](docs/benchmark-baseline.md) + `bench-gate` job + `TestBenchGateBornCPUSlowerBatch1`
- [-] 根包 IO 迁入 `io/`（`lgensemble_io.go` 等）— 破坏性大，根包保留兼容层
- [x] 根包全 API 委托 `model.Ensemble`（Predict* + IO 经 `LoadFromFile`/`legacy_ensemble`）
- [x] 文档：后端选择速查（README §计算底座）
- [x] `objective`/`metrics` Registry 插件化（`Register` + `builtins.go` init；多分类/排序仍 switch 构造）

---

## P3 — 部署与观测 ✅

### WASM

- [x] `GOOS=js GOARCH=wasm` 构建验证（Native CPU fallback）
- [x] `examples/wasm/`：HTML + 批预测 demo
- [x] 部署指南：模型体积、冷启动、batch 建议（`examples/wasm/README.md`）
- [x] 部署性能报告（文档化 + 手动 bench 指引，见 `docs/benchmark-baseline.md`）

### 量化 ✅

### 观测钩子 ✅

### ONNX（非主路径）

- [x] `io/onnx.go` 调研占位 + `ErrONNXNotImplemented`

### P3 可选深化

- [x] `predict.Request` 级耗时钩子 → `model.PredictWithProfile`
- [x] HTTP embed 中间件示例 → `examples/http/`

---

## T5 余下 — 训练完备 ✅

- [x] `ExternalMemoryMatrix` → `train.Learner` / `treebuilder` 接线（`BatchedMatrix` + global hist）
- [x] `survival:cox` / `survival:aft` 目标函数
- [x] `reg:tweedie` 训练目标
- [x] Checkpoint **续训**（`LoadCheckpoint` / `ResumeFit`）
- [x] `Learner.Eval(dm)` 公开 API
- [x] `data.FromCSV` / `FromCSVReader`
- [x] `max_leaves` / lossguide 生长策略
- [-] Multi-output tree **训练**（推理 `OutputDim` 已有；训练未排期）
- [-] `train.HyperparamSearch`（文档指向外部 Optuna，不做内置）

**验收**：

```powershell
cd testdata && python gen_rank_pairwise_grad.py && python gen_rank_ndcg_grad.py
go test ./objective/... ./train/... -short -count=1
go test ./train/... -run 'Rank|Monotone|Callback|Resume|Eval|MaxLeaves|Tweedie|Survival' -count=1
```

---

## 明确不做（[-]）

- [-] Spark / Dask / Ray / Federated / Rabit 分布式训练
- [-] CGO 绑 `libxgboost` / 复刻 `c_api.h`
- [-] 官方 HTTP/gRPC serving 框架（`examples/http` 为 embed demo）
- [-] 内置 Optuna/网格搜索
- [-] CUDA 直连推理（Born WebGPU 为 Windows GPU 路线）
- [-] inplace_predict / staged cache
- [-] 根包 IO 物理迁移（见 P2）
- [-] Multi-output tree 训练（见 T5）

---

## 迭代建议顺序（2026-06-15 更新）

```
1. ✅ P0 contrib + 文档同步
2. ✅ P1 Born B4 + parity 矩阵
3. ✅ P2 metrics + T5 rank/单调
4. ✅ P3 quantize + profile + Reload
5. ✅ P3 WASM demo + 部署指南
6. ✅ T5 外存 DMatrix 接线
7. ✅ T5 survival / tweedie + 续训 API
8. ✅ P2 工程债：testdata 矩阵文档 + benchmark CI
```

---

## 快速验收命令

```powershell
# 全量回归
go test ./... -count=1

# 训练 + WebGPU hist 加速（无需 born_train tag）
go test ./treebuilder/... -count=1
go test ./train/... -short -count=1

# parity / 量化 / bench
go test -run Parity -count=1
go test ./quantize/... -count=1
go test -run TestBenchGateBornCPUSlowerBatch1 -count=1
```

---

## v3.1 后续（可选深化）

> P0–T5 backlog 已清空；以下为产品化与互操作增强，按优先级排列。

- [x] `data.FromLIBSVM` / `data.FromFile` 统一训练数据入口
- [x] `survival:aft` 区间删失标签（`AFTIntervalMatrix` / `data.AFTDense`）
- [x] `examples/http` 批预测 + JSON 矩阵输入
- [x] WASM CI 体积报告（`leaves.wasm` 大小门禁 ≤16MiB，`TestWasmBinarySizeGate`）
- [x] 根包 `train` 类型别名（`train_api.go`：`Learner`/`NewLearner`/`ResumeFit`/`FitExternal`）
- [x] 训练数据内容嗅探（`data/sniff.go`：`FromFileAuto` / `LoadDataAuto`）
- [x] 模型加载 `AutoTransform` 默认 + 经典 XGB 二进制 header 探测（`io/transform_auto.go`）
- [x] `NewLearnerFromModelAndData` 端到端（`train/load_test.go`, `examples/train_from_model/`）
- [x] 演进计划 v4.3 嗅探/AutoTransform 同步

---

## Agentic 收口（见 [`演进方案.md`](演进方案.md) v1.0）

> 目标：契约诚实 → 定稿正确 → 技能可发现 → 优化环可回归。  
> 更新：2026-07-10

### Phase 0–1（最小宣称集核心）

- [x] **WP-01** sniff `n_features` = `Matrix.NumCol()`；`has_qid`；与 `feature_names` 一致
- [x] **WP-02** `paramsRecord` 完备（min_child_weight/gamma/subsample/colsample/max_bin/…）
- [x] **WP-00** 契约测试 `cmd/leaves/contract_test.go`
- [x] **WP-03** `--save-best`（默认 true）+ `ForestIR.TruncateToNEstimators` + metrics `model_round`/`stopped_round`
- [x] **WP-04** SKILL / cli.md 定稿语义同步
- [x] **WP-05** save-best 单测（`TestSaveBestDefault` / `TestSaveBestFalse`）
- [x] **WP-06** `.cursor/skills/leaves-autotrain` 镜像
- [x] **WP-07** 多轮优化环集成测试 `TestAgenticOptimizeLoopSmoke`
- [x] **WP-08** examples/autotrain walkthrough 数字刷新（2026-07-10 实跑；路径纪律 out-model≠metrics）
- [x] **WP-09** AGENTS / 演进计划交叉引用

### Phase 3–4（加固 / 宣称）

- [x] **WP-10** `--error-format json` / `LEAVES_ERROR_FORMAT` + `agentError` 分类
- [x] **WP-11** manifest：`reproduce` / `schema_version` / `leaves_cli` / `publish_note`
- [x] **WP-12** sniff `data_quality`（常数列 / nan / 不均衡 / small_n）
- [x] **WP-13** autotrain vs recsys 边界表（SKILL §八）
- [x] **WP-14–16** DoD 最小集已勾选；README Agentic 段已写实边界与演进方案链接

### Phase 5（可选深化）✅

- [x] **WP-17** `train --from-run runs.jsonl [--tag]` 一键复现（CLI 覆盖优先；`TestFromRunReproduce`）
- [x] **WP-18** `schema_version`（metrics / sniff / manifest）
- [x] **WP-19** publish `--emit-repro-script ps1|sh|both` → `reproduce.ps1` / `.sh`
- [x] **WP-20** `--na-policy error|skip-row`（默认 error；CSV 缺失丢行，不做插补）
- [x] **WP-21** 文档地图：README / 演进计划 / 演进方案 职责拆分，避免双叙事

---

## 库线 12 个月（见 [`演进计划.md`](演进计划.md) v5.4）

> Agentic 已收口；库线 Phase A–E 第一轮已落地。  
> 更新：2026-07-10

### Phase A — 文档与入口收口 ✅

- [x] 文档地图（README / 演进计划 / 演进方案 / TODO 职责）
- [x] Agentic 专项与库路线分离叙述
- [x] README / README.en 推荐入口与 BackendAuto 2.0 对齐
- [x] NOTES 历史叙述瘦身（兼容注记 + 指向 TODO/api-surface）

### Phase B — 扩展点收口

- [x] objective 全量 Register（multi:* / rank:*；`ByNameWithClass` 无 switch 回退）
- [x] metric 全量 Register（mlogloss/merror；`ndcg@K`/`map@K` 前缀解析）
- [x] 扩展开发文档 [`docs/extension-points.md`](docs/extension-points.md)
- [x] booster / tree method：**明确不做 registry**（文档边界说明）
- [x] 回归：`TestBuiltinRegistryComplete` / `TestResolveViaRegistryOnly`

### Phase C — BackendAuto 2.0 ✅（2026-07-10）

- [x] BackendAuto 2.0：CPU 阈值 64、GPU 256、SparseDensity、GPU 不可用回落 BornCPU
- [x] `SelectBackendExplained`（Rule + Reason）
- [x] 决策表文档 [`docs/backend-auto.md`](docs/backend-auto.md)
- [x] `tree.BenchRecord` 统一 JSONL 记录格式
- [x] 测试：`TestBackendAutoDecisionTable` 等；io 大 batch 路径同步

### Phase D — 互操作边界 ✅（2026-07-10）

- [x] 支持等级表 [`docs/interop-matrix.md`](docs/interop-matrix.md) + `io.SupportOf` / `SupportTable`
- [x] `*io.LoadError` 可操作 hint（detect/load）；`.onnx` 探测与占位失败
- [x] SK=实验、ONNX=占位策略写死；testdata-matrix / README 对齐
- [x] 测试：`TestSupportTableComplete` / `TestLoadONNXActionableError` 等

### Phase E — v2.1 发布准备 ✅（2026-07-10）

- [x] [`docs/release-checklist.md`](docs/release-checklist.md) 发版勾选
- [x] [`docs/versioning.md`](docs/versioning.md) v2.x 允许/禁止变更
- [x] [`docs/api-surface.md`](docs/api-surface.md) 推荐 / 兼容 / 实验 + 迁移
- [x] NOTES 瘦身；README 文档表更新
- [x] `docs.TestReleaseDocsPresent` 锁定关键文档存在
- [x] [`CHANGELOG.md`](CHANGELOG.md) Unreleased 汇总；README 中英互链修复
- [x] CHANGELOG 落成 `[2.1.0]` + [`docs/release-notes-v2.1.0.md`](docs/release-notes-v2.1.0.md)
- [x] **打 tag `v2.1.0` + push + GitHub Release**（2026-07-10；https://github.com/linkerlin/leaves/releases/tag/v2.1.0）

---

## 明确不做（现行，与方案一致）

> 完整历史列表见存档「明确不做」；下列为 **v2.1 后仍成立** 的边界。

- [-] 内置 HyperparamSearch / Optuna / 网格搜索 / AutoML 服务（搜索在 SKILL + Agent）
- [-] MCP server 作为闭环必需依赖
- [-] 官方 model registry / 云端实验板 / OCI 推送（publish = 本地工件包）
- [-] 分布式训练（Spark / Dask / Ray / Federated / Rabit）
- [-] 官方 HTTP/gRPC serving 框架（`examples/http` 仅为 embed demo）
- [x] 完整 ONNX Graph 导入（`io.LoadOnnxGraph`，born 运行时，非 wasm；v2.3.0）· TreeEnsemble Classifier 子集（v2.7.0）。子集内仍不做：CATEGORY 分裂 / 其余 BRANCH / 多标签
- [-] 根包 IO 物理迁移进 `io/`（兼容层保留）
- [x] Multi-output **向量叶** 训练（`multi_output_tree` / `OutputDim>1` 生长）：**已实现 2026-07-11**（原列「明确不做」，A+B 落地。treebuilder 统一 k 维数学 + leaf-major flatten；booster `MultiOutputTree` 跳过 demux 建向量叶树；accel 对 k>1 回退 CPU。详见 CHANGELOG [Unreleased]）
- [-] CUDA 直连推理（GPU 路线 = Born WebGPU / Windows）
- [-] 把 recsys 召回/发牌并进 `cmd/leaves` 主 CLI
- [-] 完整特征存储 / 实时特征平台
- [-] 任意脏数据零清洗即训（类别/文本须库外预处理；`--na-policy skip-row` 仅丢行）

---

## 建议执行顺序（v2.1 后 · 已全部完成）

```text
1. ✅ POST-01…15 全套加固
2. ✅ LIB-01…03 / 20 / 31
3. ✅ LIB-10/11/12/21 + v2.1.1
4. ✅ LIB-22 explain 性能 + LIB-30 serving-template + v2.1.2
5. ✅ 进入开发期（本文件无打开 backlog）
```

### 按需可开（默认不做，需产品信号）

- 完整 ONNX Graph **原生导入**（通用图推理已走 `LoadOnnxGraph`/born；缺的是把任意算子图转 Ensemble——与库身份不符，除非出现明确子集需求）
- ONNX CATEGORY 分支 / 其余 BRANCH 模式（TreeEnsemble 子集内）
- leaves-serving 产品化深化（鉴权/限流/Prometheus 等留给应用侧；模板边界不变）