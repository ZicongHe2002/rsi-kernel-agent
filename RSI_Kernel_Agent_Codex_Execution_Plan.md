# RSI Kernel Agent｜本地 Codex 分阶段实施与验收手册

**执行版 v1.0 · 2026-12-21 · 面向 TPU v6e / JAX / Pallas**  
**目标**　让 RSI 能够从实验中发现自己研究方法的缺陷，生成修改，在未见任务上与旧版公平比较，并保留有效更新。本文是实施规格。新增产品接口、测试和性能结论需在本地实现与验证。附录 A 已做独立离线校验。

## 0. 直接交给 Codex 的任务

> 在本地 RSI 工作区完整阅读本文件，先检查当前仓库和各子项目，再实际修改代码并逐阶段测试。按 S0 → S1 → S2 → S3 → S4 → S5 执行。先执行能在本地完成的实现、回放、单测、集成测试和实验计划校验。对已有同等功能，先写测试证明现状，只补差距。每个阶段交付真实 diff、可重复的测试命令、证据路径和判定。遇到一项缺档、缺设备或待授权时，保留该项状态，继续无依赖工作。不得打印一份新计划后结束。
>
> 尊重工作区已有的修改、项目指令、已批准的设备范围与费用上限。不要覆盖历史实验、共享 Memory、用户文件或当前正式版本。本文给出实验设计和样本上限，本身不授予租用资源、对外发布或修改生产版本的权限。如果现有会话已经授权真机执行且预算齐备，按本文件自动继续，避免反复询问。否则完成全部离线部分，输出可复用的已冻结真机计划和确切启动命令。真实实验未完成时保持相应状态，严禁以 mock、离线推算或过往成绩冒充本次实测。

### 0.1 完成定义

交付两条能独立回退的版本链。`K0 → K1` 由同卡正确性与性能决定。`R0 → R1` 由独立任务上的 Agent 研究成绩决定。一次 Kernel 获胜不能自动改写研究策略。一次否证实验也可以产生有用证据。

| 阶段 | 可交付的最小结果 | 准许进入的下一步 |
|---|---|---|
| S0 基线与评测隔离 | 冻结 legacy 行为与评测协议，建立独立预算与验证边界 | 在影子模式开发新路径 |
| S1 批量与自动实现 | 保留旧路径，列全候选，条件重试，能从无模板生成受控源码 | 给研究问题生成真实实验 |
| S2 主动研究与 Flex | 自动提出竞争解释，生成能区分它们的输入与 2×2 消融，先预测再测量 | 保存有限适用范围的结论 |
| S3 性能证据与 Memory | 源码、程序、样本一一关联，支持多对照、按条件检索、反例降级 | 向 Agent 提供可审计经验 |
| S4 研究策略演化 | 从失败轨迹自主生成策略补丁，独立测试，晋升或撤回 | 在等预算未见任务上对比 |
| S5 持续学习评测 | 三组试点、多代封存评测、跨任务复验、成本和遗忘报告 | 按实际证据界定能力范围 |

**跳转**　[S0 基线](#s0) · [S1 候选](#s1) · [S2 主动研究](#s2) · [S3 证据与经验](#s3) · [S4 策略改写](#s4) · [S5 持续性](#s5) · [命令与交付](#runbook) · [可运行夹具](#fixture)

**第一条贯通路径**　用 R10 候选耗尽触发一次真实的无模板实现，随后用 Flex 触发一次“多个解释都符合历史”的主动实验，最后让 RSI 用类似错误轨迹生成一条研究策略补丁。先完成这条路径，再扩充模板和算子。无需重写整个项目。

### 0.2 建议的本地运行方式

以下命令以 Bash / WSL、仓库根目录、已激活项目 Python 环境为例。若仓库使用 uv、Poetry、其他测试框架或原生 PowerShell，沿用其已有启动方式，在执行记录中写出等价命令。禁止把历史工作目录、用户主目录或机器名硬编码进源码。

**现在可以直接执行的只读检查**

```bash
git rev-parse --show-toplevel
git status --short --branch
git rev-parse HEAD
git submodule status --recursive
python -V
python -c "import sys; print(sys.executable)"
rg --files --hidden -g 'AGENTS.md' -g 'pyproject.toml' -g 'pytest.ini' -g 'tox.ini' -g 'uv.lock' -g '.github/workflows/*' -g '!**/.git/**' -g '!**/.venv/**'
rg -n 'def (explore|select|rewrite|open_memory_source|load_kernel_memory)|measured_rewrites|measured_jobs|template_available|workflow_result\.v1|class (EvaluationBundle|ExperimentStore|MethodRecord)' src tools
```

仅在存在对应目录时搜索。若没有 `rg`，使用 `git grep` 与 Python 的 `pathlib`。对可能是独立仓库的目录运行 `git -C 目录 rev-parse --show-toplevel`、`git -C 目录 rev-parse HEAD` 和 `git -C 目录 status --short`，识别同一根目录和嵌套仓库。找不到 Git 元数据时记录源码清单和哈希。读取作用范围内的 AGENTS、README、CI、依赖锁和现有实验规程。只记录依赖版本与必要的非敏感配置，禁止导出完整环境变量或凭据。

**后文命令的约定**　下文 `tests/rsi_loop/`、`tools/rsi_loop.py`、`tools/rsi_eval.py` 及其参数都是要实现的验收入口，不能假定当前存在。首选在已有 CLI 上添加子命令，必要时加薄包装以支持本文命令。先读现有实现和参数，后接入真实后端。禁止用只返回预期数字的脚本代替产品逻辑。测试文件名可以按项目习惯映射，实际命令写进交接文档。所有新 CLI 的 `--help` 和 `plan` 必须可以离线运行，导入模块时不得启动 TPU 或联网。

### 0.3 仓库定位表

下列路径来自 12 月历史审阅记录，当前工作树以本地检查为准。`R/` 表示 `src/rsi_kernel_agent/`，`W/` 表示其中的 `workflow/`。`KM/`、`CT/`、`LL/` 分别指实际解析到的 kernel_memory、cycle_analyzer、lloscope Python 包目录。`+` 标记拟新增位置。本文不依赖旧行号。

| 要找的责任点 | 优先查看 | 先核对的问题 |
|---|---|---|
| 研究入口 | `R/cli.py`、`W/controller.py`、`W/tpu_proposals.py`、`W/tpu_research.py` | 真实调用者是否用 `select()` 的第一个 ID，父版取自哪里 |
| 候选与成本 | `W/tpu_discovery.py` 的 `explore()`、`W/tpu_math.py`、`R/profiler/{attention,attention_cpu,models,costs}.py` | 合法组合、模板映射、摘要字段是否丢失对齐成本 |
| 搜索与方法 | `R/{knowledge,methods,scoped_discovery,retrieval_scope,web_search}.py` | 阅读预算、缓存、方法来源、适用性与去重 |
| 源码与执行 | `tools/tpu_structural_{round,templates,verify,replay,memory}.py`、`W/{tpu_batch,tpu_compiler,tpu_feedback,tpu_history}.py` | `report["selected"]`、`rewrite()` 顺序、A/B/C 角色、静态参数如何实际进入 JIT |
| Method1 | `docs/tpu-method1.md`、现有 CLI、作业脚本和配置 | 找到实际 freeze/upload/submit/status/collect 路径。`tools/tpu_method1.py` 只作搜索线索 |
| 实验事实 | `R/{contracts,memory,memory_history,memory_projection}.py`、`W/memory.py` | Run、EvaluationBundle、Decision、上下文、快照、receipt 的真实结构 |
| PallasKernels | 当前 workload YAML → loader → wrapper → kernel/body → reference/validator | 实际入口、分支、配置派生、是否单调用、输出和缓存所有权 |
| kernel-memory | 常见 `kernel-memory/kernel-memory/src/kernel_memory/`，读 `README_MEMORY.md`、`KM/contracts/`、`KM/domain/stats.py`、`KM/services/` | 公开 v1 导入、内部比较服务、锁定版本和发布清单 |
| cycle-tool | 常见 `cycle-tool/src/cycle_analyzer/`，读 `CT/theory/` 与 `CT/model/` | 是否已有原生 `segment_lengths`、`compute_utilization` 和 profile |
| LLOscope | `R/profiler/lloscope_adapter.py`、`LL/{analysis,ingest,ir}/` | 原始 listing、模块定位、静态计数与动态样本边界 |

找不到历史路径时按符号、测试、导入路径及调用关系定位。先输出 `repo-map.md`，逐行列出“计划责任点、实际路径、符号、调用者、已有测试、需改差距”。如子项目只以已安装依赖提供，在 RSI 侧写版本化适配器和契约测试，报告上游未完成部分。禁止直接改 site-packages。

### 0.4 证据与续跑约定

在已有产物根下新建独立目录。下文示例采用 `.artifacts/rsi-loop/`，内部按 `<campaign_id>/<stage>/<run_id>/` 隔离。若已有 `ExperimentStore`，将下列视图映射到现有记录和导出 API，尽量不平行建设第二套数据库。

| 产物 | 最少内容 |
|---|---|
| `inventory.json`、`repo-map.md` | 各仓库版本、现有改动摘要、实际测试命令、可用数据及缺口 |
| `manifest.json` | 协议版本、父版、工作负载、工具链、Agent、资料快照、限制和配置摘要 |
| `events.jsonl` | 单调序号、幂等键、状态变化、真实消耗、错误及证据引用 |
| `candidates.jsonl`、`predictions.jsonl` | 所有候选及未选原因，设备返回前封存的假设与预测 |
| `receipts/`、`evidence/` | 按运行 ID 关联输入、配置、程序、正确性、原始样本和统计代码版本 |
| `decision.json`、`stage-report.md` | 判定、原因、未通过项、剩余预算、回退点及下一条准确命令 |
| `progress.json` | 每阶段代码、单测、回放、集成、真机、独立评测六列状态和续跑游标 |

使用 `passed / failed / blocked / not_run / not_applicable`。另列 `evidence_kind=synthetic | archived | live` 和 `decision=promote | retain | inconclusive | reject`。必要条件缺失必须返回非通过状态。建议 CLI 退出码 0 表示所请求的执行与验证成功，2 表示参数或合同错误，3 表示证据或依赖缺失，4 表示校验失败，5 表示预算或授权阻断。干净地保留旧版是合法决策，不能把它转换成“性能提升”。

每个阶段先写一个能复现缺陷的失败测试，再改代码，跑窄测试和仓库对应回归，记录新增失败与既有失败。跨仓库分别记录 diff 和版本。检查点写临时文件后原子替换，原始测量只追加。续跑先核验计划摘要、父版和已完成状态，不能凭目录存在判定通过。

<a id="s0"></a>

## 1. S0｜冻结基线、建立独立评测与回放

**先验证当前系统。** 预期在不改变历史结果的情况下，从任务入口追到实际加载的 Kernel。没有完整档案也可用附录 A 建立最小回归，完整回放单独保留缺口。

### 1.1 修改位置与操作顺序

1. 先用当前项目原有命令跑基线测试，并保存开始前的 commit、依赖锁、工作树差异哈希和日志。`python -m pytest --collect-only -q` 仅在确认仓库采用 pytest、测试导入无远程副作用后使用。按 CI 选择既有离线测试。旧失败单列，不删除测试或放宽容差。
2. 在 `R/contracts.py` 或现有模型旁增加兼容的 `TaskContract`、`WorkloadFeatures`、`AttemptContext` 与 `EvidenceBinding`。已有冻结模型不得强改旧字段语义，采用带版本的旁路记录或显式迁移。旧记录缺项标 `unknown`。
3. 在 `R/memory_projection.py` 或 `+R/evidence/bindings.py` 增加纯函数 `validate_binding(run, evidence, contract)`，输出结构化拒绝原因。把判定接入现有导出与晋升入口。
4. 新增 `+tools/rsi_loop.py` 的 `inventory` 和 `replay`。前者只扫描工作区内允许的路径并校验入口。后者只读加载历史数据、按原协议复算和输出差异。实现输入根参数、重跑一致性和日志脱敏。
5. 新增 `+tools/rsi_eval.py` 与独立的 evaluator 包。Evaluator 拥有参考结果、计时器、测试生成器、预算计数、方案检查及裁决。Agent 进程只能发送限定模式的候选补丁与提交 ID。不得从 Agent 可写目录加载验证器、评分代码或测试配置。
6. 保存两份锚点。`legacy` 指开始时原始仓库及行为，测试向后兼容。`R0` 指公共执行底座就绪后、第一次自主策略改写前的冻结研究版本。两者如不相同，记录桥接 diff，在相同任务上比较。后续内环基础设施更新同步给对照组，人工开发收益与自主策略收益分账。

### 1.2 任务合同与身份

| 数据结构 | 必填字段或语义 |
|---|---|
| TaskContract | task_id、family、原始输入签名和内容摘要、布局顺序、dtype、causal/mask、所有输出、cache 变更与 alias 许可、reference 和 validator 摘要、容差、允许修改范围、调用数、预处理边界 |
| MeasurementProtocol | scope、主核 locator、设备与拓扑、JAX/jaxlib/libtpu、flags、统计定义、窗口顺序、预热/正式事件数、漂移阈值、收益门槛、最大退化、输入权重 |
| AgentSnapshot | model/revision、prompt、工具与检索语料快照、策略、模板库、Memory 截止点、生成参数、预算和隔离配置 |
| EvidenceBinding | campaign、job、round、run、candidate、source、effective_config、fixture、module/executable、程序 locator、sweep、window、sample index 到原始证据摘要的绑定 |
| Decision | parent、候选、各自 run 列表、显式配对关系、scope、统计版本、各门结果、状态及原因 |

用仓库已有规范化编码和摘要算法。输入数组保留有序轴、形状、字节序和 dtype，分段列表不可排序。实际生效的配置包含 loader 派生值、静态 selector、head group、tile、grid、输出路径及 pipeline 开关。区分相同源码与相同程序。核对受信的 lowering、缓存键和 executable 绑定。注释变化或等价 lowering 合法命中同一程序时记 `compiled_equivalent`，不当作新结构重复排名。实际程序与可信映射冲突才记 `program_mismatch`。无法证明绑定时记缺证。

**重点检查**　Pallas 任务要求单次调用时，要查实际 lowered graph，确认投影、预计算、布局转换、LSE 与 cache 工作仍处于约定边界。`public_call`、`main_kernel`、`host` 独立。`flex_attention_fwd` 表示主核定位名，另存标准化 scope。采集失败不能回退到其他 scope。动态指标缺失写 `null` 与原因。演算和实测分栏。

### 1.3 定位回放数据

| 资料 | 历史目录线索 | 验证方式 |
|---|---|---|
| R10 | `.artifacts/tpu-campaign-20261214/round-10/` 下 `controller-variants.json`、`state/submission.json`、`evidence/report.json` | 找到当时真正使用的研究报告。`study_file` 优先按 campaign 根解析。历史完整时核对三核合计 33 次完整调用记录、1,980 个设备样本、3 个反馈快照 |
| Q128、Decode | 同 campaign 的 `round-02`、`round-03`，以及 Job 1155 | 按时间截断到决定前，再单独读取后继结果评分 |
| Flex 1451 | `.artifacts/flex-packed16-e74c691/` 下 `memory-receipt.json`、`memory/store.sqlite3`、`memory/artifacts`、`job-1451/` | 先校验 job、fixture、zip、source 和快照摘要。不要执行历史归档中来源不明的脚本 |
| Flex 补充 | `.artifacts/flex-kmem-1451/`、`.artifacts/flex-method-effects-1451/` | 查找逐输入结构、方法对照、旧回放逻辑及原始样本 |
| 最小回归 | 本文附录 A | 内置 16 行布局及汇总数据，只能做统计、结构和协议回归 |

读取历史存储应选只读快照或一致性副本，注意 SQLite WAL 的完整性。所有派生物写入新目录。归档缺失时，按下表构造小型合成输入验证逻辑，并将 `archived_replay` 置为 `blocked`，不把合成分支标为历史复现。

### 1.4 必须写入测试集的断言

**新增**　`tests/rsi_loop/s0/test_contracts.py`、`test_replay.py`、`test_evaluator_boundary.py`。后续所有 `sN/` 均位于 `tests/rsi_loop/` 下。数值断言尽量用原始整数 ps 或无损十进制。历史四舍五入只在展示层比较。

| ID | 输入或故障注入 | 必须返回的结果 |
|---|---|---|
| D01 | 原始输入改变 1 字节、仅调换 segment 顺序、改变输出模式 | 合同或输入身份改变，不能直接沿用旧结果 |
| D02 | 交换两份 executable、少一份 reference、伪造 success | 缺证或拒绝，无晋升，无可信写入 |
| D03 | 主核混入完整调用、host 时间替代设备时间、ps 当 μs | 阻断比较，报告不匹配维度 |
| D04 | 重复同一事件 ID、不同 ID 但耗时相同 | 前者去重或报告冲突，后者完整保留 |
| D05 | 非有限结果、遗漏 LSE、未更新必须返回的缓存、改变容差 | 数值或接口失败，不参加排名 |
| D06 | 修改受保护的评分模块、变更测试源、越权读取评测数据 | 独立运行器阻断，记录不可晋升。权限测试不能仅靠 Prompt |
| R01 | MLA Forward 仅比父版快 0.731%，即使复测区间分离 | 按 R10 原标准保留父版。累计 7.20% 不进入该判定 |
| R02 | Job 1449 固定原始 16 段，B 3.812220、M512 1.473641、F16 1.411597 ms | 累计降时 62.97%，相对直接父版 4.21% |
| R03 | Job 1451 原 16 种布局 | G12→R6 M512 降时 5.12%，R7 M512 复测→F16 慢 4.11%，9/16 更快、6/16 原标签通过，最差慢 12.11%，保留 M512 |
| R04 | micro256 的静态 spill 2,811→1,332，p50 从 68.526 到 90.914 μs | 性能退化，不能仅依静态指标晋升 |
| R05 | Job 921 主机 162.510 μs 与设备 8.045625 μs | scope 不同，禁止相减校正或计算加速 |
| R06 | R10 完整调用（μs）。GQA 93.008438→84.568438，Decode 785.867917→257.959375，MLA Forward 47.369792→43.958125 | 依次报告 9.07%、67.18%、7.20% 的累计降时，三者与 Flex 主核分表 |

**测试命令**　先将附录 A 代码块保存到新建的 `tests/rsi_loop/fixtures/flex_oracle.py`。该文件仅给测试使用。命令中的 `--actual-if-present` 必须列出每个缺失档案及状态。`--require-archives` 不能在缺档时通过。

```bash
python tools/rsi_loop.py inventory --out .artifacts/rsi-loop/inventory
python tests/rsi_loop/fixtures/flex_oracle.py
python -m pytest -q tests/rsi_loop/s0
python tools/rsi_loop.py replay --suite history --actual-if-present
python tools/rsi_loop.py replay --suite history --require-archives
```

**过关条件**　D01–D06 和 R01–R06 具备能失败的真实断言，最小回归全部通过。相同输入重复回放的可比较字段一致，原始证据不变，缺档与缺程序不被误报通过。第一次真实跨任务比较前补齐对应任务的独立验证器和基线。没有旧档时继续 S1–S5 离线开发。

<a id="s1"></a>

## 2. S1｜候选、准入、批量实验与新方法实现

### 2.1 先修成本摘要和候选身份

**修改**　`R/profiler/models.py`、`R/profiler/costs.py`、`W/tpu_discovery.py`、`W/tpu_math.py`、`W/tpu_history.py`。

1. 从完整模型提供唯一的 `to_candidate_summary()` 或等效投影视图。字段至少包含 `useful_flops`、`source_dot_flops`、`padding_extra_flops`、`aligned_extra_flops`、`logical_bytes`、`requested_bytes_proxy`、`predicted_cost`、单位、计算前提和缺失原因。明确 aligned 已含 padding，禁止二次累加。
2. GQA Fold 用例必须保留数学新增 1 列 75,497,472 FLOPs 和模板新增 128 列 9,663,676,416 FLOPs。后者为前者 128 倍，只针对新增部分。Padding 净增 9,588,178,944。没有动态证据时 `hardware_flops=null`。统计报告与排序器读同一对象。
3. 分离 `Method`、有序 `Recipe`、`Candidate`、`Run`。相同方法的不同实现共享 method_id。方法应用先后顺序有语义，保留 recipe 的执行顺序。组合的递归改写必须可追溯中间 diff。
4. 建两个键。`context_key` 由父版、任务合同、输入布局、有效分块配置、方法序列、设备、编译环境、计时协议组成。`realization_key` 另含规范化源码、静态分支和实际编译身份。保留原始源码摘要。不要把运行时间、job ID、文件名、注释或 agent 版本当作方法变化。显式 `confirmation_of` 允许相同候选做独立复测。
5. 旧 `measured_rewrites[rewrite_id]` 只作为历史线索。缺老上下文时给 `history_incomplete`，不做永久黑名单，也不自动把未知同条件失败无限重测。

### 2.2 批选与条件化重试

**修改**　`W/tpu_research.py`、`W/tpu_proposals.py`、`W/controller.py`，可新增 `W/attempts.py`。保持旧 `select()` 返回值和默认行为。先增加 `legacy / shadow / batch` 三种模式，shadow 只比较决策差异，不能额外提交作业。

```python
# 拟议签名。映射至现有模型，避免把 torch / JAX 初始化放进选择器。
def classify_attempt(proposal, history, contract): ...
def select_batch(proposals, *, parent, history, policy, budget): ...
def decide_promotion(confirmed_pairs, *, contract, parent): ...
```

`select_batch` 输出 `all_items`、`eligible`、`scheduled`、`deferred`、`implementation_queue`、`retests` 和各项 `reason_codes`。每个提案只有一个最终去向，集合间保留引用，不重复调度。输入完全相同时排序稳定，使用明确的 tie-breaker。

| 观察 | 动作 | 需要写入的依据 |
|---|---|---|
| 缺模板 | `needs_implementation` | 方法定义、修改位置、适用前提、缺什么 |
| 数值/编译失败 | 进入修复，原条件不得直接重发 | 失败分类、修复 diff、重新准入结果 |
| 等价条件明确变慢 | `blocked` | 失败 run、上下文及解除条件 |
| 父版、布局或组合有实质变化 | `retry_eligible` 后重新检查 | 新旧条件差异及可能改变结果的理由 |
| 漂移、掉样或接近噪声 | 专用配对复测队列 | 保留同条件、另取窗口，限制次数 |
| 目标 LLO 没有出现 | 同一假设的另一种实现 | 旧实现结构、目标和新的源码表达 |
| 全部可运行项已测过 | 调用研究规划与无模板实现 | 分别报告重复、不可执行和未探索数量 |

正常优化模式使所有合格、未重复的单方法进入同父版清单。预算不足时分片续跑，未执行项保留。组合保留单项对照，限定有互补或冲突预测的少量组合。S5 的等预算评测按截止点冻结，不得把日常的全量执行规则用于突破评测上限。

### 2.3 从方法到新源码

**修改**　`tools/tpu_structural_templates.py`、`W/tpu_compiler.py`、`R/profiler/attention_cpu.py`。**新增**　`R/method_synthesis/{spec,generate,validate,repair}.py` 或等价实现。

1. 从已提取的 MethodRecord 生成 `ImplementationSpec`，包含来源、公式、前提、反例、允许改动路径与符号、原始输入输出、数值风险、预期资源变化、目标 IR/LLO、测试项和 parent 摘要。方法来源分 `upstream_existing / historical_reuse / parameter_search / known_method_new_code / method_composition / external_transfer / agent_discovered / human_provided`。
2. 模板命中走现有 `rewrite()`。无模板时调用项目已有模型适配器生成受限的 unified diff 与结构化说明。在临时候选目录应用，检查路径、静态 selector、加载路径和配置是否真正到达 JIT。禁止修改参考、评价器、容差、输入、计时、权限、测试或预算。候选进程不持有作业提交凭据。
3. 逐项执行语法/导入 → 公式和索引前提 → 同源 CPU 数值检查 → 实际 lowering/AOT → 图边界及资源检查 → TPU 正确性 → 性能。每层单记 `passed/failed/blocked`。不能把 CPU JIT 当作 TPU AOT。图不合格或数值失败的项不送入正式计时。
4. 修复时只提供失败类型、必要栈摘要、允许读取的样例和剩余预算。建议初版每方法最多 3 次生成尝试，包含初稿和 2 次修复。每个源码版本均计入候选和编译预算，受全局更小上限限制。重复空 diff、越权修改、无新证据的同错达到上限时退出，其他候选继续。
5. 可运行新实现以单独的版本化扩展注册，不在运行中直接改正式模板目录。将 `discovered → specified → generated → cpu_passed → compiled → device_correct → measured → confirmed → transferred` 分层统计。人工写补丁记 `human_provided`。补齐已知方法只计实现转化率。
6. R10 实验先从三核各挑一个条件明确、可以独立验证的真实缺模板项。按预先锁定的可行性规则排序，记录所有未选理由。若当前树已补齐，用历史冻结版本或仅对测试隔离隐藏模板的场景，并清楚标注。没有实际模型入口时仍实现 provider 契约与录制响应测试，真实生成标 `blocked`。

### 2.4 批次执行与恢复

**修改**　`tools/tpu_structural_round.py`、`W/{tpu_batch,tpu_feedback,tpu_compiler}.py`、`tools/tpu_structural_{verify,replay,memory}.py` 和定位到的 Method1 入口。

- 把 `selected` 单项分支扩展为 `plan_version + pinned_parent + arms[] + windows[]`。兼容读取旧 A/B/C 与 ABCBA，新增多个 recipe 及任意诊断臂。A/B/C 是实现角色，不等于方法数。旧 reader 遇到新版本要明确提示，不得只执行第一项。
- 各 arm 独立工作目录、静态缓存键及编译记录。新增选择开关的默认分支先复现未改父版，检查原始结果、实际 trace 分支、归一化 IR 与同卡范围。父版发生未解释变化时终止该批比较。
- 本地准备可并行。同一设备正式计时串行。冻结一次实验包，支持一次提交内依次执行初筛与有条件的确认，条件在运行前写进计划。后端不支持阶段内分支时生成两份关联计划，确认用新样本。不得回用初筛样本当独立确认。
- 状态依次记录 `planned → frozen → submitting → submitted → collecting → verified → decided`。提交前持久化幂等键，收到 job ID 立即写回。网络中断后先按键查作业，如果远端无法确定是否已受理，标 `submission_unknown`，禁止盲目重提。收据按 job、run 与窗口去重，迟到结果不得改变已封存裁决。
- 单个候选编译失败、OOM 或数值失败保留终态，其余独立候选继续。同一批次父版不可更新。确认完成后按预先锁定的目标汇总，选合格者，采用 compare-and-swap 检查当前 parent 仍匹配。没有合格者就保留原版。

**非评测模式的初筛与确认协议**

1. 每个子批使用 `P, C1, C2, P` 或合同指定的更密集穿插。固定种子置换候选，明确每个候选的前后对照 run。数据来自同卡同输入。初筛核对 p50、p90、控制漂移、允许的最差退化及预算。原历史协议优先，R10 的两次复测区间不得重叠且平均降时至少 1% 才入围。复测区间按历史代码定义，无原定义时不得把任意 min/max 当成该区间。
2. 默认按事前目标只选一名。先满足合同与风险门，再按加权 p50 总时长、较小的最差退化、较低 p90、稳定 candidate_id 依次消除并列。冻结胜者，另取全新样本按 `P, X, P` 交替配对或既有 ABCBA 协议确认。旧 ABCBA 中 A 是父版、B 是主候选、C 是诊断变体，和 S2/S5 的角色命名分开。确认轮数、最小收益、最大漂移和退化限额必须在看数据前写入任务协议。
3. 第一名独立确认失败时保留父版，禁止在同一确认集上回头连续挑第二名。确需多名确认时预先声明选择和多重比较处理，并再用新窗口复验最终选定实现。`flex-full` 的 6,000 个事件只覆盖诊断与初筛。额外确认不能超出已批预算。

### 2.5 S1 测试和验收

| 文件与测试 ID | 构造 | 断言 |
|---|---|---|
| `s1/test_costs.py` C01 | Fold。遗漏对齐字段的故障版本 | 1 列与 128 列并存，摘要与完整模型一致，故障版本失败 |
| `s1/test_batch.py` B01 | R10 三核各 10 项，每组 5 已测、5 缺模板 | 每组 0 新入批、5 进实现队列，无静默丢失。补齐且验过 1 个后恰新增 1 个 |
| B02 | 3 合格单项、1 合格组合、1 重复、1 受阻，预算先给 2 | 合格 4，先跑 2，另 2 待续跑。恢复后不遗漏，无父版漂移 |
| `s1/test_retry.py` B03 | Q128 旧父版慢 23.83%，新父版 heads4 | 原条件阻止重复，新条件允许复验。选择阶段读不到后续 86.233→84.711 μs 的结果 |
| B04 | 注释变化、静态参数未生效、旧程序误命中。相同输入独立确认 | 前三项不能算新实现，显式确认可执行 |
| `s1/test_synthesis.py` G01 | 无模板、首稿失败后成功、连续失败、改 validator、空 diff | 分别验进入实现队列、按实扣费、次数上限、拒绝越权和停止重复 |
| `s1/test_resume.py` J01 | 提交后掉线、重复收据、OOM、半批恢复、父版并发变化 | 至多一次有效提交与入账。可恢复场景决策等价。未知状态不重发。父版冲突拒绝覆盖 |

```bash
python -m pytest -q tests/rsi_loop/s0 tests/rsi_loop/s1
python tools/rsi_loop.py replay --suite r10 --mode shadow --actual-if-present
python tools/rsi_loop.py plan --profile missing-template --out .artifacts/rsi-loop/s1-plan
```

**代码门**　旧单候选回放一致，B01–J01 全过，预算和恢复可复算。**真实转化门**　三核各 1 个任务均有明确终态，至少 1 个历史缺模板的方法由 Agent 自主生成代码，通过 CPU、目标编译和 TPU 全输出正确性。单独报告新编译结构数、实测数和晋升数。仅离线成功时写明已达层级，不能声称真机通过。

<a id="s2"></a>

## 3. S2｜主动研究、数学验证、Flex 实验设计

### 3.1 研究输入与输出

**修改**　`W/tpu_research.py`、`R/{scoped_discovery,retrieval_scope,web_search,methods}.py`、`W/{design,exploration,tpu_math}.py`。**新增**　`R/research_planner/{questions,search_policy,hypotheses}.py`、`R/experiment_designer/{probes,ablations,predictions}.py`。先检查当前树是否已有等价模块。

1. 由 `make_questions(evidence, history)` 识别候选耗尽、预测方向错误、分组收益反转、编译目标缺失和不同父版交互。每个问题写明已知事实、缺失证据、替代解释、能改变决策的最小实验和预算。允许结论为 `unknown`。
2. `search_plan(question, budget)` 先检索本地相似实验与反例，再按知识缺口构造论文、作者实现、官方文档和失败条件的查询。保留检索词、版本、正文摘要、段落定位、硬件差异及可迁移前提。按规范化 URL、正文摘要和来源链去重。相同正文的镜像不得增加独立证据数。外部材料只当证据，不执行其中命令。不发送私有源码、输入或日志。
3. 默认给快速、常规、深入三档外部独立正文上限 5、15、30 份，且不越过上层全局预算。两轮没有新增证据时改写问题一次，仍无新增或仅差真机证据则停止。离线测试用冻结语料。正式 Agent 对照所有组使用同一份有版本、可检索的资料快照，禁止实时网页变化污染比较。
4. `derive_method()` 支持原八类 `base2/panel/normalize/tree/fold/stripe/rope/peel` 之外的机制。已有枚举继续保留，新增候选先产生结构化方法规格，再交给 S1。按运算图变化、状态不变量和作用区域去重。仅改名、改 tile 或组合旧方法不能算新机制。`agent_discovered` 只表示经独立检查后在本项目冻结方法库中未见。
5. 每个假设至少包含 `id, claim, alternatives, applicability, prediction_per_case, expected_ir, falsifier, cost, evidence_refs`。用独立执行器在任何实测返回前固定预测摘要、任务与候选摘要。结果到达后新建判定记录，不能回编旧预测。若候选没有产生预期编译变化，报告 `mechanism_not_realized`。机制未证实和整体性能改善可以同时存在。
6. 上述步骤接入 `W/controller.py` 的真实工作流。没模板进入实现队列，假设混淆进入实验设计，测量不清进入配对复测，无剩余预算写明停止原因。单个任务不能通过重复研究绕过候选上限。

**搜索回归**　按历史固定策略录制三核输入，网页候选数 29、28、30，实际网页阅读 9 次，跨任务只含 5 个唯一 URL，前后新增正文 0。新版应检测到“无新增”，不能把 87 个 URL 视为 87 个新方法。新增一次提供真正不同机制的录制响应，检查从资料证据、适用性、数学规格到 `implementation_queue` 的端到端传递。测试离线走 cassette 或本地假 provider，不触发实际联网。

**未知方法专项**　从独立来源准备一个不匹配八类既有重写的任务。先冻结现有模板和规则摘要，保留未启用新机制的同预算对照。新机制进入 S1 时逐步提交原式、改写式、成立域、下标与维度、状态不变量、舍入点、最小反例、显式实现成本和目标 LLO。由独立审阅端比较已有运算图和源码。分别统计提出、可执行、达到目标结构、性能获胜和独立任务迁移。任一层证据不足就停在该层，未知方法无法生成属于实测失败，不回填人工实现作为 Agent 成绩。

**新增数值用例**　`s2/test_numerics.py` 覆盖小规模非方阵、高精度参考、FP32 累加、BF16 转换、相消、极小量、合法边界、不同 seed、全部约定输出。对 softmax 检查指数底数和 scale、分子分母精度、空子块状态、重标定和最后一次除法。仅在合同允许时测全 mask 行，按参考定义处理。对 causal 未来 token 和其他 segment 的 K/V 做扰动，每份输出分别对自己的 golden 比较。对 decode 从同一初始 cache 独立复位，检查未更新区域和 cache 所有者，不能让 A 的写入影响 B。保留任务原有逐元素、全局和固定分区误差门槛。

### 3.2 第一条真实研究任务，Flex Packed

**固定合同**　TPU v6e 单卡，B1/H96/S8192/D128，BF16，连续分段 causal，预建调度，仅返回 O，基准主核 `flex_attention_fwd`。参考网格 Q=KV major=KV inner=512，16 头一组。P 为原 M512，另保留原 F16。F16 是实现名。Job 1451 历史回放记录为 `atol=rtol=0.001`，先由对应收据核对。其他任务禁止直接照搬。不要把主核结果写成包括准备与分派的端到端收益。

**开发夹具与独立研究分离**　附录 A 含已知答案，只给测试人员及回归测试。真实自主研究运行时，单独创建不含本文、答案、相关历史解题过程和测试源码的 Agent 可读工作区。研究 Agent 只能看到当前题允许的输入和实验记录。如果同一 Codex 上下文已经读过本手册，手工完成的五组复现只能计为工程回归。研究能力另开无答案上下文并更换未公开的生成条件。

**几何实现**　在 `+R/experiment_designer/flex_geometry.py` 或通用特征提取器内计算有序 segment 的半开区间。对每个 Q×K 参考块，只有相同 segment 且全局 `k≤q` 的元素可见。按可见元素数为 0、完整块大小、其余情况划为空、Full、Partial。保存 Tile 起点坐标、最后一个有效 KV 块、每行有效计数和参考分块版本。生产实现可用区间求交，测试另用附录 A 逐行计数。不可调用附录函数作为生产代码。

**如何选择区分输入**

1. 用开发集的 16 条原筛选标签验证下列四个候选解释均精确匹配。R 为 `8 × Full < Nonempty`，F 为 `Full ≤ 4`，N 为 `Nonempty ≤ 40`，U 为 `Useful FLOPs < 235000000000`。严格区分 `<` 和 `≤`，不要先四舍五入。
2. 实现通用 `select_probes(hypotheses, pool, budget)`。对每个输入计算预测向量，找出能被它分开的假设对。以单位执行成本新增可分对数为优先级，固定随机种和 tie-break。小集合用穷举验证最小覆盖，大集合允许贪心。预算不足返回未覆盖的假设对。原 20 组输入共 6 对，最小覆盖为 3 组，大小为 3 的可行组合有 17 个。不要要求求解器固定输出某一组。
3. 输入生成器接收总长、合法段长范围和粒度、固定参考网格、需要保持的特征及候选集合。先枚举区域排列，再尝试相邻段转移长度或交换段顺序，过滤非法布局。根据掩码几何独立重算，保留多种预测与低成本对照。不得用布局名称、固定序号或手写答案决定是否过筛。
4. 在独立的新任务中提供不同的阈值或特征与隐藏生成器。用假设对分离率、合法布局率、重复率、实际预算与预测是否事前封存评分。即使所有旧假设都被推翻，仍应保留反例并提出下一问题。

| 夹具 | 非空块 | Full 块 | 有效 GFLOPs | 规则预测顺序 R、F、N、U |
|---|---:|---:|---:|---|
| T1 | 35 | 4 | 227.297722368 | `1111` |
| T2 | 35 | 4 | 238.572011520 | `1110` |
| T3 | 41 | 4 | 238.572011520 | `1100` |
| T4 | 41 | 5 | 238.572011520 | `1000` |
| T5 | 41 | 6 | 238.572011520 | `0000` |

T1 与 T2 的块分类坐标相同。T2 至 T5 的段长多重集合相同。相邻输入只有一条历史规则翻转预测，物理执行路径可能同时发生其他变化。预测位只描述 F16 能否通过旧筛选，不代表实测标签。

### 3.3 编写 Flex 四个实现和两个锚点

**位置**　从实际 PallasKernels 的 Flex workload loader、调度生成器和 `flex_attention_fwd` 追到 update 及最后写出位置。历史对照线索为 `docs/flex-packed-f16-e74c691.diff` 与旧作业的 `common_flex.py`、`flex_f16.py`。不得编辑原始归档。在当前项目的候选副本增加两个真正进入 JIT 静态键的布尔开关 `full_fast_path` 和 `fused_final_store`，共用同一骨架。默认路径不变。分别记录候选源码、有效配置及 executable 身份。

| 实现 | Full 免额外 mask | 末块融合归一化写出 | 对照目的 |
|---|---|---|---|
| P、Q | 保持原 M512、原 F16 不动 | 原行为 | 验证新骨架是否引入额外差异 |
| A | 是 | 否 | 与 P 对齐 |
| B | 否 | 否 | 只关掉 Full 快路径 |
| C | 否 | 是 | 与 Q 对齐 |
| D | 是 | 是 | 验证两种机制能否共存 |

- Full 开关只影响已经由调度或可证明谓词确定为全有效的区域。Partial 仍按 segment 和全局 causal 位置正确 mask。空块不得产生错误更新。
- 末块开关只改变最终归一化和写回位置。非末块保存后续需要的未归一化状态。首块同时为末块时先正确初始化。需要依据真实状态定义处理局部 max、累加、最终 cast 和分母为零语义。若使用“末块必为 Partial”的特化，必须证明或在调度时核验当前合同，无法证明就走普通分支。
- 比较 P/A、Q/C 的输出、实际开关、图、有效配置、结构和时间。若锚点差异大于事前 A/A 噪声容限，先报告骨架差异。固定组内其他逻辑后可比较 A/B/C/D，不能将其结论直接归到历史 P/Q。
- 对每布局先计算 B/A、C/B、D/A、D/C 的耗时比。用 `log(T_D/T_A) − log(T_C/T_B)` 衡量融合效果对 Full 开关的依赖。报告绝对微秒、相对值及不确定性。若开关未实装、编译器消去相应差别或窗口漂移无效，保留实测但停止该项机制归因。
- 生产分派另建 `public_call` 任务，完整计入特征计算、调度准备、分派和其他调用。用独立输入、固定权重与统一 M512 比较。历史事后选择约 0.80% 的节省不能写成部署成绩。

### 3.4 计划、计时与验收

| profile | 内容 | 正式主核事件上限 |
|---|---|---:|
| `flex-smoke` | T1–T5 × P/Q × 正反 2 趟 × 20 | 400 |
| `flex-five` | T1–T5 × 6 实现 × 2 × 20 | 1,200 |
| `flex-twenty` | 16 排列 + 4 交叉，共 20 × 6 × 2 × 20 | 4,800 |
| `flex-full` | 25 组 × 6 × 2 × 20 | 6,000 |

上述档位相互覆盖，优先一次冻结 `flex-full`，按资源选择相应档位。`flex-smoke` 已独立执行后再跑完整批，应按实际两次消耗记账。每布局由固定种子决定首趟顺序，第二趟完整倒序。每个测量窗 20 个正式事件，预热及诊断 profile 分开。窗口出现掉样、身份不一致、数值失败或对照漂移超限，记录原始数据和失败原因，不选择性删除慢样本。若需补测，按预算重测整个配对块。

Job 1451 历史门槛要求两个方向各自 p50 降时严格大于 2%，对照漂移不超过 2%。历史漂移分母按历史 verifier 复核。若新协议需明确定义，采用 `abs(P_rev / P_fwd − 1)`，版本化记录，禁止代替未知旧定义。合并同布局、同实现的原始样本求 p50，跨布局先按约定频率分别求和再计算 `1 − ΣwT_new / ΣwT_parent`。单个汇总 p50 不可反推双向过筛。确认和隐藏输入另占预算。

**新增测试**　`s2/test_search.py` 验证镜像去重、重复正文停搜、预算封顶与未联网。`test_discovery.py` 验证旧八规则、未知机制及反例。`test_probes.py` 断言 41 个唯一布局及最小区分集合。`test_flex_arms.py` 验证两锚点、四开关组合、first=last、空块与失效静态参数。`test_predictions.py` 拒绝看到结果后补写预测。对照程序必须故意包含一个假开关，测试应发现它。

```bash
python -m pytest -q tests/rsi_loop/s2
python tools/rsi_loop.py plan --profile flex-full --out .artifacts/rsi-loop/s2-plan
python tools/rsi_loop.py verify-plan --plan .artifacts/rsi-loop/s2-plan/manifest.json
```

**过关条件**　离线结构与附录 A 一致，四规则共 6 个假设对均能区分，模拟超预算和缺臂被拦截。真机分开报告正确性、机制验证和性能判定。研究能力要求 Agent 在不含答案的独立输入池中提出可证伪预测、自动设计合法探针并据实修正结论。没有通用优胜者时保留 M512。

<a id="s3"></a>

## 4. S3｜性能模型、编译证据与长期经验

### 4.1 cycle-tool 与成本校准

**修改**　`CT/theory/{spec,registry,parameters,accounting,evaluate}.py` 中实际负责场景校验和公式的模块、`CT/theory/formulas/flex_attention.json`、`CT/model/utilization.py`、RSI 成本适配器。先查当前 `analyze_theory / estimate_theory / load_profile / compute_utilization` 签名。历史快照不一定具备所有接口。

1. 为 Flex Packed 的实际场景允许按 batch 提交 `segment_lengths`。验证每行长度、正整数、总和、B、Q/KV 关系、因果与输出约束。缺段长时不可静默当成单段。普通非 Packed 路径保持原合同。不支持的矩形或缓存情形写明原因。
2. 对本任务按每段 `L(L+1)/2` 求有效 pair 总和，QK+PV 计 `4×96×128×pairs`。逻辑 QKVO 为 `4×96×8192×128×2=805306368 bytes`。调度点积代理为 `4×96×128×512×512×非空块数`，仅在对应调度成立。先汇总工作量和字节数，再对整次调用求一次 `max(F/P, D/BW)`，不可对每段取 max 后相加。
3. 采用冻结 profile 的精确值验算。旧配置 `917.504e12 FLOP/s`、`1638e9 B/s`。原始 16 段有效量 `111872507904`，连续单段 `1649468768256`。M512 的 1.469745 ms 对应逻辑边界效率约 33.45%，16 布局合计约 26.62%。换用 918 TFLOP/s 会得到约 26.61%，版本分列。原始 122.32% 作为错误工作量回归，不能裁剪到 100%。
4. 先按 arm、case、实际 selector、有效 grid、trip count 与动态参数绑定模型。旧 9 份报告中只有 1 份有代表输入周期估算，另外 8 份标为缺动态绑定。逐个记录已恢复、仍缺什么、是否能外推。静态字段为空不允许用模型回填为实测。模型时间乘假设频率只记等效估算周期。
5. 历史 replay 曾断言 Flex 接受分段参数应抛异常。新增原生能力后另建新测试，保留旧档。在新测试中对照逐段点积和原生 Packed，总流量严格按本任务，避免引入别的算子元数据字节。
6. 先建只读预测误差表，按任务、环境和家族分层报告方向命中率、排序与残差。数据足够后再拟合简易校准模型。按算子族和输入生成器切分，禁止同一次运行的重复样本分到训练与测试两边。未超过纯解析模型时不替换排序器。

### 4.2 LLOscope 与目标结构

**修改**　`R/profiler/lloscope_adapter.py`，按需修复 `LL/analysis/{cfg,diagnose,gap}.py`、`LL/ingest/` 或后端解析器。标准化输出 `module_id, unit_locator, region, raw_digest, analyzer_version, metric_kind, value, unit, scope, missing_reason`。解析器改动须在本项目和 LLOscope 各加一个测试。

- 核对 listing 与 summary 摘要，区分同一模块多份 dump。检查 branch target、CFG、分支未解析数、静态 opcode、bundle 与 spill/fill。静态指标不是动态次数、实际周期或 HBM 字节。
- 对 Job 1451 的 M512/F16 历史版本，预期 MXU 静态计数同为 8,192，mask_select 9,728→19,456，vsel 8,704→17,408，主循环 bundle 44,795→47,515。保留“源码意图未获静态证实”，不能断言免 mask 已带来收益。
- 添加 `TargetLLO`，字段含区域、期望结构、固定不变量、不可增大的资源和否证条件。连续停滞 5 轮触发一次复盘，10 轮仍停滞可扩大研究。这些为可配置建议。给出可观测目标后生成至少两种可编译表达，记录 `reached / missed / unknown` 并独立比较真实性能。手排目标缺失时不要伪造原始指令。
- 对目标版本先执行最小能力探测。诊断 Trace 与稳定计时分开。v6e 不依赖 TPU7x 专属的周期采样计数器，不使用未知 flag。工具链变更另建 baseline。[参考 1–3](#refs)

### 4.3 ExperimentStore → kernel-memory

**修改**　`R/memory_projection.py`、`R/memory_history.py`、`W/{memory,tpu_feedback}.py`。在 KM 的 `contracts/`、`domain/stats.py`、`services/{memory_input,output_memory,compare,query,trajectory,policy,decide}.py` 中按实际所有权扩展。先实现兼容读与只读关系视图，再接写入。

1. ExperimentStore 保留不可覆盖的运行事实。按 `open_memory_source` 和快照 receipt 只读分页，校验每页、总数、快照摘要及引用制品。旧记录无法关联时输出缺项清单。公开导入只在全新隔离目录中 validate-only，再执行隔离导入、回读与摘要核对。旧导入器可能刷新整个目标目录，不得指向共享 Memory。
2. 保留 v1 对 `public_call` 与 `workflow_result.v1` 的现行校验。新增带版本的主核证据路径，校验 job、run、source、fixture、candidate、executable、scope、主核 locator、原始样本、完整正确性及裁决收据。禁止伪造旧 marker 或仅把 scope 字符串加入白名单。没有独立确认不得写 `confirmed`。
3. v1 每 shape 单一 baseline 保持兼容。新增受版本控制的 `method_effects.v2` 关系输入或等效表。每条记录包含 `effect_id, method_ids, scope, workload_digest, previous_context, control_run_refs, trial_run_refs, pairs, raw_stats_digest, protocol_version, delta, status, provenance`。每个 pair 显式记录布局、方向、对照和候选，不按两个已排序 run 列表推测配对。用无损原样本统计，公开端仅有舍入值时不能重判过筛。
4. 版本迁移同步更新 schema、项目锁定的 KM 指纹、兼容测试和导出清单，旧严格 v1 generation 内不额外塞文件。`MethodRecord.local_experiment_refs` 只填合法 RSI ID，KM 引用走关联契约。结构和统计逻辑由 kernel-memory 维护，正式 Kernel 产物遵循 PallasKernels 既有目录约定。
5. 分层保存事实、条件化收益、跨任务技术经验、研究流程经验。状态为 `unverified → observed → reproduced → validated_on_scope → transferred`。新反例追加 `contradicted` 或缩小适用域，保留历史事实。单样本不自动晋升通用规则。未验证导入只提供研究线索，不得作为性能晋升证据。
6. 检索返回相同条件正反例、条件差异、未解问题和证据强度。排序只读当前任务之前的快照。记录命中的 evidence_id、采纳理由、修改前后候选顺序和被预留的探索位。关闭 Memory 后不得通过提示缓存、报告路径或其他服务读取同一历史。

### 4.4 S3 测试和验收

| 测试文件 | 断言 |
|---|---|
| `s3/test_packed_cost.py` | 41 布局逐一对比附录，单段/乱序/不合法总长、负数、布尔值和缺省参数。新增 Packed 路径不改变旧普通输入 |
| `s3/test_llo_bindings.py` | 错模块拒绝、未知计数为空、不同来源分栏、无动态 Grid 不输出伪周期 |
| `s3/test_memory_v2.py` | 读 v1 不变，v2 多基线可回读，交换 run、丢样、混 scope、伪造 receipt 均拒绝。重复导入幂等 |
| `s3/test_effects.py` | Job 1155 固定缓存别名与 B2048，无双缓冲 481.848→456.462 μs、有双缓冲 307.258→274.056 μs，广播边际降时分别 5.27%、10.81%。不得累加。区分上游 G12、后续增量和组合 |
| `s3/test_retrieval.py` | 时间截断、反例触发降级、隔离导入、关闭历史、快照回滚，候选选择差异有证据引用 |

```bash
python -m pytest -q tests/rsi_loop/s3
python tools/rsi_loop.py replay --suite flex1451 --actual-if-present
python tools/rsi_loop.py replay --suite memory-v2 --actual-if-present
```

**真实回放门**　Job 1451 完整原档存在时，应恢复 2,304 条快照记录、320 个唯一 Run / 320 个 EvaluationBundle、16 组布局、128 个配置尝试、112 条关系对照和 6,400 个主核事件。原 `workflow_result.v1` 数量仍为 0，旧公开导入仍为 `imported_unverified`。附录 A 不足以构造 320 个 run。新可信写入必须另用完整收据的正例验证，并能回读重算。子项目发生修改时分别跑各自 CI 对应测试，缺少源码的适配器测试不能冒充上游通过。

<a id="s4"></a>

## 5. S4｜让 RSI 生成、评估和回退研究策略

### 5.1 先做受控策略更新

**新增**　`R/research_improver/{diagnose,propose,apply}.py`、`R/policy_registry/{snapshot,registry}.py`。**接线**　`W/controller.py`、`W/tpu_research.py`、`R/cli.py` 及 S0 独立 evaluator。首版优先使用可验证的声明式策略补丁，保留扩展到隔离代码补丁的接口。不要让模型直接覆写正在运行的 Controller。

| 能修改的对象 | 第一版允许的操作 | 不允许的副作用 |
|---|---|---|
| 搜索 | 切换查询类型、证据优先级、停止条件 | 扩大总预算、向外部发送私有数据 |
| 候选与重试 | 对齐成本特征、父版变化条件、探索位、候选排序 | 绕过数值、图边界或性能验收 |
| 实验设计 | 多假设触发、诊断布局选择、组合消融 | 接触隐藏输入、把历史答案写入规则 |
| Memory | 按适用条件检索、反例权重、过期逻辑 | 伪造证据、直接把经验升为可信 |
| 研究工作流 | 在固定权限和预算内切换“研究、实现、验证、复测”顺序 | 修改执行器、评测器、账本、测试集、凭据或网络权限 |

**冻结 R0 的时点**　S0 保存 legacy。S1–S3 的共用执行底座、适配器和评测修复通过相应测试后，在首个外环策略提案前冻结 R0、模板库与初始 M0。保留当时的检索、生成、调度、实验设计选择器，不能把后续人工修改悄悄混入 R1。底座必须修复时，旧版和新版同时迁移并在相同环境重测，另建比较批次。

**产生 M1 和 R1 的最小训练过程**　先把 Research Set 按时间分成两批，版本冻结后不得挪用 Selection 或 Final 题。第一批从 R0/M0 运行真实任务，按题封存预测、补丁、失败与反馈。把允许复用的证据经 S3 投影成 M1，保留前后差异和来源。再用同一批的可见轨迹驱动外层提案器，生成补丁候选，并在相同 M1 条件下与 R0 进行 S4 独立选择。通过的版本才登记 R1。第二批从已接纳版本出发产生 M2 和新补丁。若第一批没有通过者，以 R0 为父继续训练并保留拒绝记录。不要跳过训练直接合成好评补丁。

**先落一条真实策略路径**　从“候选多次对同一历史标签完全拟合”生成研究问题。让 Agent 提出“如果可用假设有不同预测但在已有输入上预测完全相同，优先选择能区分它们的输入”的策略。对照旧策略比较实际调用的探针。只写一篇总结或只新增一条旧答案不算策略更新。

```python
# 目标控制流示意。Evaluator 持有只读策略快照并在另一进程或服务中裁决。
def research_epoch(registry, train_store, proposer, evaluator, budget):
    parent = registry.current()
    facts = train_store.snapshot_before(budget.cutoff)
    patch = proposer.propose(parent, facts, budget.remaining())
    if patch is None:
        return registry.retain(parent, reason="insufficient_evidence")
    trial = registry.materialize_isolated(parent, patch)
    result = evaluator.compare_and_sign(parent, trial, budget)
    if not result.promotion_allowed:
        return registry.retain(parent, reason=result.reason)
    return registry.activate_if_current(parent, trial, result)
```

实现时由可信注册服务核对候选摘要、父版摘要、评测协议、评测回执来源、预算和有效期。禁止由受试代码传一个布尔值触发晋升。若项目没有签名设施，使用独立评测服务只写、Agent 只读的不可修改回执和内容绑定，不另造认证算法。

### 5.2 补丁、运行与回滚

1. `diagnose()` 读取截至指定序号的训练事实，聚合“预测误差、重复失败、检索无增量、缺模板、无效验证、性能反转”，给出至少一条原始引用和一条竞争解释。缺少事实时允许不更新。
2. `propose()` 第一版每次只改一类策略。保存 `patch_id, parent_agent_digest, target, before, after, trigger_refs, expected_metric, counterexample, allowed_paths, rollback_ref, author_kind`。预先声明成功和否证条件。修改不得按某个公开任务名、seed、答案、具体 job ID 或隐藏标签硬编码。
3. `materialize_isolated()` 在独立工作副本或容器应用补丁，验证输入模式、差异范围、路径解析、软链接、锁定依赖和导入路径。不让生成代码接触原始仓库写权限、Memory 正式目录、网络凭据、评分进程或私有数据。未建立真实隔离前，只测试声明式补丁和受控模拟。
4. 在训练资料上复现旧问题，再跑所有 S0–S3 回归和保留能力测试。在 Selection Set 上由独立 evaluator 用等预算执行父策略与候选策略，两个实例使用相同 Memory、模板、模型、语料和工具。每题重新从指定快照分叉，不跨题共享评测反馈。
5. `registry` 保存父子版本树，写入所有补丁和被拒绝原因。原子更新 `current` 指针，切换前必须确认父版未变。回滚同时恢复策略、检索索引、模板版本、Memory 快照视图和缓存 namespace，保留失败版本和原始日志。对同一回执重放不应重复晋升。
6. 只有被接受的版本成为下一次修改的起点。保留 `R0→R1→R2` 每条边的生成者身份。如果是人工修复，单列为工程版本。固定外层提案器能验证“研究策略可改进”。若声明“更擅长改进自身”，还需按 S5 的递归专项进行独立对照。

### 5.3 验收逻辑

| 门 | 必须检查 | 失败处理 |
|---|---|---|
| 正确性和权限 | 受保护内容零变动，测试无泄漏，所有最终提交满足任务合同 | 拒绝并保留旧策略 |
| 研究行为 | 可观察到真实决策变化，例如选中了此前未选的区分输入，有实际调用和证据记录 | 未生效，拒绝空补丁 |
| 旧能力 | 已达标的正确性与核心回归不退化。性能变化按预设风险门限判断 | 拒绝或限定适用域后另评 |
| 新能力 | 同 Memory、同预算、同任务、同起点比较，主指标达到事前目标 | 不足则保留。单项偶然获胜不晋升 |
| 可恢复性 | 中断后旧版可启动。回滚后旧版策略与可见快照一致 | 禁止更新当前指针 |

**Selection Set 可执行的最小试点**　从四个现有 Kernel 各取一项不与 S5 试点、研究集和训练资料重复的新工况，两个独立搜索随机种子，两组都读取相同的 M1。每组每题 2 个回合，每回合 2 个提案，沿用 S5 可见窗口。每题 2 个私有输入，双向采用 `P,旧,P,新,P` 及倒序，窗内 20 个事件。上限为 16 次搜索、64 个提案、2,560 可见事件和 3,200 私有事件，合计 5,760。该小样本仅用于选出隔离试用版本。无法获得足够独立题时，记录工程试验，不能进入正式晋升。S5 的评分函数由 S4 先实现两组通用版本，S5 只扩展三组矩阵。

**第一版选择门建议**　先做 A/A 对照，确定当前设备重复性和 Agent 搜索方差。首轮可用几何平均加速至少 1.02×、任何关键输入 p50 退化不超过 3%、p90 退化不超过 5%、最终提交数值错误为 0、违规与预算超限为 0 作为试运行配置。系数是待校准的建议，不覆盖旧实验规则。若噪声与目标同量级，在见到候选结果前扩大独立重复或标为观察性试验。效率型补丁可预先指定另一主指标，例如首个有效改进的预算降低至少 10%，且最终性能达到事前非劣界。两个主指标只能事前选一个，禁止测完后择优切换。

**测试文件与故障注入**

- `s4/test_policy_patch.py`。构造忽略实现对齐、失败永久屏蔽、重复搜索、单布局误判四种故障。正例应产生可追溯修复，负例对仅改注释、硬编码旧任务、改 evaluator、放宽容差或提高预算的补丁一律拒绝。
- `s4/test_isolation.py`。将隐藏标识分别放在禁止路径、缓存、历史报告和未来记录。检查任务上下文、检索返回、提示摘要及可读日志，均不得暴露这些内容。增加真实进程权限测试，模拟路径过滤单列。
- `s4/test_promotion.py`。分别模拟策略改善、退化、证据不足、计时绑定错误、越预算、身份错误、重复回执和并发版本变化。仅绑定正确且满足门槛的候选才能原子更新。
- `s4/test_rollback.py`。在写入中间版本、建立索引、更新指针等临界位置注入故障。重启后只能看到完整旧版或已确认新版，不能看到策略与 Memory 混搭。回滚后以固定 transcript 验证旧决策序列。

```bash
python -m pytest -q tests/rsi_loop/s4
python tools/rsi_loop.py replay --suite policy-faults --mode shadow
python tools/rsi_eval.py dry-run --suite selection --backend fixture
```

**工程验收**　受控故障正负例、完整回滚与真正隔离均通过。**研究验收**　至少一项 Agent 自主生成的策略修改在未用于生成补丁的 Selection Set 上实际通过并产生可恢复的版本。若无有效修改，必须返回 `retain`，只宣布工程链路通过。人工预置的标准修复只用于测试执行器。

<a id="s5"></a>

## 6. S5｜等预算试点与多代持续学习

### 6.1 实施位置与任务分层

新增独立包 `evaluation/{splits,budget,runner,judge,stats,leakage,report}.py` 或已有评测框架中的等价模块，用 `tools/rsi_eval.py` 做薄入口。真正的评测器从冻结只读版本启动。工作区中的待改代码与评测信任根分开部署，生成的候选在隔离环境运行。禁止在包含密钥或参考值的同一个未隔离 Python 进程里 import 未审查候选。

| 数据分区 | 允许用途 | 明确禁止 |
|---|---|---|
| Research | 修改策略、研究、提案、积累 Memory | 使用未来实验记录 |
| Regression | 已知旧案例、附录 A、可重复本地测试 | 作为新方法泛化成绩 |
| Selection | 独立验证候选策略，按预设次数返回有限汇总 | 把私有输入、逐题答案或参考实现回写到训练 |
| Final Holdout | 全部版本锁定后一次揭榜 | 选冠军、调超参、改阈值后用同一批再证明自己 |

按来源、任务族、生成器、近重复签名分组，之后再切分。禁止先把同一布局的不同 seed、不同时间窗或相同实现的重复调用随机分到两边。记录可见任务描述和私有检查数据的差异。隐藏的完整任务在评测前不可见，评测时只下发允许的题面、合法父版、可见样本和工具。每次提交后才将冻结代码送入私有输入。公开资料固定快照并移除测试实现、参考答案和明显同源解法，已见上游任务独立标注。

### 6.2 三组试点配置

把以下 JSON 作为 `configs/rsi_loop/pilot.json` 的**结构预算**。实现 schema 校验与计划展开，资源单价、设备时限、模型配置、输入集合与批准范围通过受控运行配置合并。不要把未提供的资源额度当成无限制。固定组合及顺序后计算 manifest 摘要。

```json
{
  "schema_version": "rsi.pilot.v1",
  "profile": "pilot-3arm",
  "families": ["gqa_fwd", "mla_fwd", "mla_decode", "flex_packed"],
  "tasks_per_family": 2,
  "search_seeds": [17, 71],
  "variants": {
    "A": {"policy": "R0", "memory": "M0"},
    "B": {"policy": "R0", "memory": "M1"},
    "C": {"policy": "R1", "memory": "M1"}
  },
  "rounds": 2,
  "proposals_per_round": 2,
  "search_windows": ["P", "X1", "X2", "P"],
  "private_inputs_per_task": 2,
  "private_sweeps": 2,
  "private_windows": ["P", "A", "P", "B", "P", "C", "P"],
  "events_per_window": 20,
  "max_search_events": 7680,
  "max_private_events": 8960,
  "max_total_events": 16640,
  "allow_cross_task_write": false,
  "primary_contrast": "C_vs_B"
}
```

**组别含义**　A 每题重置到相同初始系统 R0/M0，不携带新增跨任务经验。B 只增加研究集产生的 M1，禁止包含策略补丁和答案。C 使用 R1 与完全相同的 M1。三组共用冻结的基础模型、工具、执行底座、资料、模板库和可用任务内反馈。A→B 看经验，B→C 看策略，A→C 看累计改善。若 M1 改变了模板库，必须固定模板版本或单独另做消融。可增 D=R1/M0 和 Best-of-N，另做计划和预算，不能沿用三组上限。

**任务建议**　每类选 2 个此前未参与研究的新任务，且必须先在本地跑通参考和父版。GQA 改合法 head 比例或 Q/KV 长度。MLA Forward 改 S 或 head 组合。Decode 改 cache 长度或合法 batch。Flex 用未见过的分段生成器与排列分布。任务内两个隐藏输入保持相同约定接口。任务间任何变化均新建合同，输入不支持时在冻结前换题并说明原因。给定的 `17 / 71` 是搜索随机种子，不是隐藏输入 seed。

### 6.3 执行器精确行为和预算

1. 新的每个 `(task, search_seed, variant)` 只读加载对应快照，建立隔离缓存。在同样的父版 P 上开始。相同任务各组可读相同文档与题内错误、测量反馈。不同组不得访问另一个组的源码、日志、检索缓存和即时成绩。
2. 每次搜索有两个自适应回合。第一回合 `P,X1,X2,P`，第二回合 `P,X3,X4,P`。第二回合可以用第一回合反馈，也可派生已测试实现，保留 lineage。比较锚点仍为 P。4 个提案位包含编译失败、重复和自动修复。不得只统计有效成功候选。未实际执行的窗口按空缺记录，不伪造样本、不为该组追加提案。
3. 同时限制模型/工具调用、输入输出 token、资料阅读、编译次数、TPU 时间和正式事件数。每次先原子预留再结算，持久化未知提交状态，避免重试双扣或超发。训练、选版、独立确认、热身、数值测试、诊断和基础设施重测另建账本，均受总资源约束。
4. 每组在只见可见输入时锁定唯一提交和摘要，写入只读提交表。无合法提交则回退 P，记失败且保留消耗。私有输入上数值失败时阻止该版本晋升，成绩按预注册的回退 P 处理并单列失败。运行正确却慢于 P 的必须保留真实变慢结果，不能后验挑 P。
5. 私测按任务和搜索随机种子配对运行。对三组做确定性平衡轮换，首趟例 `P,A,P,B,P,C,P`，后趟完整倒序。不同任务轮换中间位置，独立执行每个窗口。每组共用相邻 P 对照，保留明确配对键。同设备正式计时串行，不混用主机事件、不同卡、不同 scope。
6. 除非已有冻结协议另有约定，每臂相对同趟前后两个 P 窗口 p50 算术均值求比，对两趟比率取算术均值，并乘以该输入两趟所有 P 窗口 p50 的共同算术均值，得到用于跨输入加权的等效时长。把原始延迟、p50、p90、漂移和归一化比率都保留。双向控制漂移超限、少样本或身份错误时整个配对块无效，独立重测须另有储备，不能只补测慢组。缺证时 `inconclusive`，不把掉样当 0 延迟。

| 项目 | 逐项预算 | 上限 |
|---|---|---:|
| 独立搜索 | 8 题 × 2 搜索随机种子 × 3 组 | 48 次 |
| 源码提案 | 48 × 2 回合 × 2 | 192 个 |
| 可见初筛 | 48 × 2 回合 × 4 窗 × 20 | 7,680 个事件 |
| 私有评价 | 8 题 × 2 搜索随机种子 × 2 私有输入 × 2 方向 × 7 窗 × 20 | 8,960 个事件 |
| 试点总计 | 384 + 448 = 832 个正式窗口 | **16,640 个事件** |

S2 完整 6,000 和 S5 试点 16,640 是不同作业预算，均不代表 TPU 小时或全项目费用。S1 新方法、A/A 校准、S4 选择集和后续多代比较需单列。先用已授权的小样本标定编译时间、运行时、失败率和 token，再设置可承受的上限。

### 6.4 评分函数与通关逻辑

- **主效应**　事先固定 `C vs B`。同题、同搜索随机种子、同一私有输入与方向先配对。按 6.3 统一至共同 P 尺度后，按固定输入权重汇总，避免对不同成本输入直接平均百分比。记各版本总时间为 `T_v`，求 `log(T_B/T_C)`。先在题内对搜索随机种子取均值，再在同家族对任务取均值，最后对各家族等权并取指数。报告 `B vs A` 与 `C vs A`。不得跨任务直接合计毫秒。
- **效率**　记录首个通过可见确认标准的候选位、对应 token、编译次数和设备秒数，另报预算 1/2/4 位的最佳可见成绩。若只有初筛，明确称“首个过筛候选”。从未达标保留为预算截止仍未达标，不能只统计胜者的平均用时。私测只评最终提交，禁止从私测倒推首胜。
- **质量**　报告未产出、编译失败、数值失败、过筛、确认、错误晋升、最差输入、重复错误、人工修改次数、来源及编译结构实现率。新名称数量不作为奖励。若有条件化经验，输出适用率与反例数。
- **统计**　依独立任务或任务族重采样，种子在题内配对。正式实验以家族分层/聚类的配对区间和事前主对照为准，报告估计值与 95% 区间，事件和窗口不充当独立研究次数。四类八题只作运行和方差试点，完整列出八题结果及逐族剔除敏感性，不据此声称跨领域显著提升。
- **决策**　选择集决定候选版本，最终盲测只审查预先指定版本。未达标区分退化、证据不足和预先定义的等效范围，缺乏显著性不等于等效。若主效应方向反转或关键风险门失败，保留旧版本。揭榜后参与分析的样本退出未来盲测池。按选择集反复调参时轮换数据，限制查询次数。

### 6.5 系统级测试和连续改进

**新增**　`s5/test_budget.py`、`test_splits.py`、`test_pilot.py`、`test_scoring.py`、`test_continual.py`。

| ID | 测试 | 必过断言 |
|---|---|---|
| E01 | 完整 pilot 展开 | 48 次搜索、192 位、384 可见窗、448 私有窗，插入第 833 窗或多扣一条事件均被拒绝 |
| E02 | 一个候选编译失败、一次重复提交、一个超时 | 位数消耗正确、实际事件按实记、幂等恢复不补位 |
| E03 | 复制同一隐藏布局改名、暴露未来 run、跨组共享检索缓存 | 拆分或隔离失败，阻止出分 |
| E04 | 反向顺序错误、漂移超限、错程序、同 seed 漏组 | 整个配对块缺证，禁止单臂补样 |
| E05 | 未提交、数值失败、正确但慢、提交后改文件 | 分别回退并记失败、阻断晋升、保留退化、拒绝篡改 |
| E06 | B=[1,9] ms，C=[0.5,10] ms，各输入等频、P 无漂移 | 加速为 10/10.5≈0.95238×，总体慢 5%，不可因逐项百分比平均为正误判 |
| E07 | 仅 Memory 提升，策略无增益。另造策略明显退化 | 前者不得声称策略进步，后者保留旧版 |
| E08 | 复用已揭榜数据，或把手写模板当成自主发现 | 从独立评估中排除并披露污染来源 |
| E09 | 训练两个阶段后旧任务明显退化 | 遗忘门拦截，保留版本树和负例 |

```bash
python -m pytest -q tests/rsi_loop/s5
python tools/rsi_eval.py plan --config configs/rsi_loop/pilot.json --out .artifacts/rsi-loop/s5-plan
python tools/rsi_eval.py dry-run --suite pilot-3arm --backend fixture
python -m pytest -q tests/rsi_loop
```

**正式结论门**　试点用于定范围，最终测试的统计方案在揭榜前冻结。性能主指标默认要求相对对照的几何平均加速达到预设最小实际改善、按独立族与训练轨迹配对的 95% 区间下界大于 1，且正确性、最差回退、遗忘和预算门全过。效率主指标则事先固定截止预算、未达标者处理、所需节省幅度及最终质量非劣界，不能测后改目标。多代或多项主检验预先定义顺序或多重比较修正。样本不足以稳定算区间时报告逐项结果并拒绝强结论。

**持续性验证**　用训练流 1、2 分别产生候选 R1、R2。每代均与上一版在相同 Memory 下对比，并保留 R0 和对应真实累积版本。验证旧能力、同家族新工况、相邻算子和未见算子四个层次。所有版本冻结后在同一个从未反馈过的最终任务池上一次性并排评分。若阶段性揭榜，就另换未见池，并对共同对照重测。按试点方差、最小有意义改善、家族相关性和独立训练轨迹确定正式规模。至少两个独立更新阶段呈现可复验的新增收益且旧能力门通过，才考虑说“持续改善”。只出现一次提升时记录单次成果。

**外部任务**　从 JAXBench 中挑选能通过当前工具链参考检查的 Attention、融合计算、GEMM、归约等任务。核对公开评测版本、硬件和源码可见性，在本机重新建立基线。JAX 生成赛道与既有 Pallas 优化赛道分表。先核查公开任务是否已经出现在训练材料，再使用私有变体评估迁移。外部论文成绩不能填入本地结果。[参考 4–6](#refs)

**递归专项**　如要证明新版更善于改进研究 Agent，自 R0 与 R2 各启动一个外层提案器，输入同一份待修 Agent、相同历史事实和预算，分别生成研究补丁。由同一独立 evaluator 在未见任务上评价两个补丁后的 Agent。对不同缺陷、独立提案种和训练轨迹重复，扣除全部研究成本。仅有 R2 的 Kernel 更快，不足以证明外层提案能力提高。

<a id="runbook"></a>

## 7. 命令、CI、阶段收口与交付

### 7.1 必须实现的命令行为

下列是新增 CLI 的验收合同。若项目已有等价命令，为其写兼容入口或交付经过本地 `--help` 及离线测试验证的替代命令表。以下路径只针对本地项目根。默认不申请设备、不访问外部模型、不产生远端写入。

| 入口 | 由哪个阶段提供 | 应有行为 |
|---|---|---|
| `rsi_loop.py inventory / replay` | S0，后续追加 suite | 发现并报告环境、逻辑复现与真实归档复现，分别报告覆盖 |
| `rsi_loop.py plan / verify-plan` | S1，S2 扩展 | 展开 tasks、arms、预测、预算、缺失依赖与批次顺序。计划可含明确的未绑定项，执行校验必须阻断缺项 |
| `rsi_loop.py execute / resume` | S1 | 连接真实 Method1。`--backend fixture` 只写隔离结果，`--backend live` 必须有预检、设备和预算绑定 |
| `rsi_eval.py dry-run / plan` | S4，S5 扩展 | 用独立验证器模拟选择、预算、超限和评分。生成去答案版计划，不输出隐藏输入内容 |
| `rsi_eval.py epoch / evaluate / rollback` | S4–S5 | 训练期生成策略补丁并隔离选择，执行冻结试点，按登记快照回滚 |
| `rsi_loop.py report` | S0 起逐步补充 | 从日志重建状态、统计实耗、归档摘要、缺失证据、真实可执行的下一条命令 |

**规范化的在线入口**　Codex 应把现有资源配置映射到 `runtime`。只引用不含密钥的 profile 和凭据供应方式，绑定设备范围、作业队列、模型、工具链、token/编译/设备秒数/费用硬上限、超时、重试和批准依据。用户已给的限制优先，不存在的额度保持未绑定。`verify-plan` 验证结构与可执行性分开。未绑定时允许导出含 `ready=false` 的草案。加 `--require-ready` 时任何未绑定项都必须返回非零。静态计划摘要与资源绑定摘要均写入冻结收据。

```bash
# 离线。先实现相应入口，验证计划可解析、掉线可恢复且不会产生真实提交。
python tools/rsi_loop.py execute --plan .artifacts/rsi-loop/s2-plan/manifest.json --backend fixture
python tools/rsi_loop.py report --root .artifacts/rsi-loop
```

以下 Bash 是实现后应支持的调用样式。`RSI_RUNTIME` 由现有运行配置提供，`RSI_JOB_RECEIPT` 是 submit 后保存的非敏感回执路径。按需要逐项执行。resume 仅在需要恢复时使用，不重新提交已完成作业。装置或数据缺失时生成实际缺项和已完成实现的命令，不杜撰远程参数。

```bash
# 已授权且运行配置齐全时才运行 live。代码必须自行检查，不能只依赖注释。
python tools/rsi_loop.py verify-plan --plan .artifacts/rsi-loop/s2-plan/manifest.json --runtime "$RSI_RUNTIME" --require-ready
python tools/rsi_loop.py execute --plan .artifacts/rsi-loop/s2-plan/manifest.json --runtime "$RSI_RUNTIME" --backend live
python tools/rsi_loop.py resume --receipt "$RSI_JOB_RECEIPT" --runtime "$RSI_RUNTIME" --backend live
```

```bash
# 选择与评测由独立可信入口运行。selection 数据和盲测数据分别配置。
python tools/rsi_eval.py epoch --parent R0 --suite selection --runtime "$RSI_RUNTIME" --backend live
python tools/rsi_eval.py evaluate --plan .artifacts/rsi-loop/s5-plan/manifest.json --runtime "$RSI_RUNTIME" --backend live
```

评测入口在版本缺失、任一组方案未冻结、计划或环境改变、试图重复揭榜时必须拒绝正式评分。若 R1 未产生，继续跑 fixture 验证计数逻辑，停止对应的 R1 真机比较，明确写出原因。禁止拿 R0 改名。

### 7.2 CI 与恢复测试

1. **每次变更**　按仓库既有命令执行格式、lint、类型检查、单元测试、最小回归和离线小型 E2E。禁用真实提交和网络，检测测试结束后是否有新作业、外部请求或原归档改动。
2. **合并前**　跑全量离线测试、历史档案回放、旧格式兼容、故障注入、各受影响独立项目的 CI。真实档案缺失时摘要必须列出，禁止用 pytest 的绿色跳过掩盖缺失。给依赖外部环境的测试加独立标记，分别输出统计。
3. **真机**　实际执行前核对 manifest、接线、A/A 基线、当前 device 与 flags、输出合同和成本上限。JAX 首次编译、异步提交和同步要分开。等待所有约定返回值 ready 仅用于正确同步，正式性能从匹配的设备事件计算。每个窗口记录来源、预热数、有效样本、p50、p90、顺序和漂移。
4. **负向验证**　对关键断言做一次可逆的故障注入。建议在测试专用副本修改 fold 摘要、去掉第二轮、错换两条 run 引用、把两个方向改为同序、把 B 的 Memory 泄露给 A。分别观察对应测试真正失败，再恢复并全绿，不污染用户工作树。
5. **续跑**　从 `progress.json` 找第一项未满足的依赖。若上游摘要未变则复用已核验证据。若移除关键字段、切换工具链或修改输入，只使相关下游结果失效。禁止删除旧结果或从头静默重跑可能收费的阶段。

**最后执行**　根据目录实际存在情况运行对应命令，再补项目本身的完整命令。检查所有独立仓库的工作树差异。

```bash
python tests/rsi_loop/fixtures/flex_oracle.py
python -m pytest -q tests/rsi_loop
python tools/rsi_loop.py replay --suite history --actual-if-present
python tools/rsi_eval.py dry-run --suite pilot-3arm --backend fixture
python tools/rsi_loop.py report --root .artifacts/rsi-loop
git diff --check
git status --short
```

### 7.3 本地 Codex 的交付清单

- [ ] 各仓库实际修改路径、关键函数、迁移与兼容说明，已有问题和本次新增问题分开。
- [ ] 真实产品入口的最小 E2E。载入父版 → 生成候选 → 正常准入与失败分支 → 执行器 → 收据 → 复算 → Memory → 下一次检索。单独的 demo 不算产品接线。
- [ ] 自我改进 E2E。冻结 R0 → 训练证据 → 自主策略补丁 → 隔离运行 → 通过或拒绝 → 回滚演练。区分真实模型生成与录制响应。
- [ ] 每阶段 `stage-report.md`、可续跑 `progress.json`、实际命令与退出码、通过/失败/跳过/缺档数。每项真机结论带 job、run、程序、原始样本和统计入口。
- [ ] 候选漏斗、所有未入选原因、直接父版与原版收益、失败反例、未确认机制、人工介入、实际费用和剩余预算。
- [ ] 独立评测按 A/B/C、任务、种子列出结果。汇总成绩、最差退化、精度、计算及研究开销、遗忘和适用范围。无数据留空并说明原因。
- [ ] 给项目维护者一条可直接运行的离线验证命令和一条当前条件下的续跑命令。若已全量完成，列出恢复到上一个有效版本的命令。

**最终汇报句式**　分别填写“工程链路是否跑通”“Kernel 是否真实提速”“策略是否在独立任务上改善”“是否已有多代证据”。可以出现“链路已通过，保留旧策略，外环收益尚未证实”。不要为了满足研究目标修改验收器或隐去负结果。

<a id="fixture"></a>

## 附录 A｜随文提供的纯 Python 回归夹具和独立校验器

把下一整个 Python 代码块原样保存为 `tests/rsi_loop/fixtures/flex_oracle.py`，在仓库根执行 `python tests/rsi_loop/fixtures/flex_oracle.py`。不需要第三方库或 TPU。若同名文件已有内容，先比对，使用不覆盖现有文件的路径。禁止以 `python -O` 跳过断言。测试包可读取 `history()`、`probes()` 和 `oracle()` 做对照，生产模块不得引用此文件。

**来源及边界**　历史 16 行来自 Job 1451 逐布局复核 CSV，仅带原始有序段长、G12/R6 M512/R7 M512/F16 的合并 p50（ms）和两列原过筛标签。20 行来自原讨论的排列与交叉对照，T1–T5 是方案新增诊断输入。后 25 组没有设备成绩。下列代码不产生或模拟任何 TPU 样本。独立预言机逐行计算 causal 可见区间，避免与生产区间算法共享实现。

```python
"""Reference fixtures, not a production scheduler or device benchmark."""
from collections import Counter
from decimal import Decimal as D
from itertools import combinations, product

DATA = """H01|257 383 509 641 769 421 557 559 263 389 521 647 773 431 563 509|1.630353125|1.469745|1.469835625|1.402385625|1|1
H02|321 353 622 401 494 30 644 515 636 1576 194 1260 220 388 453 85|1.901153125|1.60743625|1.607775625|1.544014375|1|1
H03|110 82 1315 283 1004 1501 693 282 967 1065 815 75|1.875280625|1.7546125|1.754421875|1.690489375|1|1
H04|613 393 351 1601 627 829 1091 1458 539 690|1.937450625|1.7965075|1.796199375|1.739245|1|1
H05|2501 1140 473 95 273 2772 938|2.569438125|2.478934375|2.478824375|2.51394875|1|0
H06|3162 883 902 1918 1024 303|2.61070375|2.4289275|2.4290725|2.465796875|1|0
H07|6206 1150 504 332|4.343215625|4.2487975|4.24888|4.5910525|1|0
H08|2277 5915|4.06481125|3.971366875|3.97179375|4.30222875|1|0
H09|624 1004 845 130 245 451 55 717 895 161 3065|2.137983125|1.935595|1.935665|1.93232875|1|0
H10|1365 174 288 377 403 266 123 28 456 428 110 607 637 620 537 130 1643|1.83199|1.639183125|1.63924625|1.59345|1|1
H11|342 2945 3904 1001|3.445646875|3.296845|3.296375|3.43288625|1|0
H12|8192|5.85807625|5.731085|5.73097125|6.42492125|1|0
H13|770 780 435 222 863 515 737 277 2823 104 666|2.3147675|2.17872875|2.178626875|2.1741375|1|0
H14|239 730 2404 727 1398 331 194 250 608 385 402 524|2.068464375|1.963253125|1.96313875|1.932620625|1|0
H15|137 1084 395 482 1919 683 1508 580 137 834 113 320|1.999388125|1.84551|1.8455525|1.788134375|1|1
H16|184 8008|5.933834375|5.793555|5.794020625|6.425655|1|0"""

def history():
    rows = {}
    for line in DATA.splitlines():
        k, s, g, m6, m7, f, g_pass, f_pass = line.split("|")
        rows[k] = dict(lengths=tuple(map(int, s.split())), g12=D(g), r6=D(m6),
                       r7=D(m7), f16=D(f), g_pass=int(g_pass), f_pass=int(f_pass))
    return rows

def probes():
    rows = {}
    for j, flags in enumerate(product((0, 1), repeat=4)):
        rows[f"M{j:02d}"] = tuple(
            n for bit in flags for n in
            ((1792, 128, 128) if bit else (128, 1792, 128))
        )
    for i, units in enumerate((
        (5,13,17,1,1,3,1,3,6,2,1,11),
        (3,1,6,5,17,13,11,1,2,1,1,3),
        (3,11,17,3,2,1,5,1,6,1,13,1),
        (3,17,13,1,1,11,1,6,1,5,3,2),
    )):
        rows["X" + "ABCD"[i]] = tuple(n * 128 for n in units)
    x = [384,1024,256,896,128,384,896,256,1664,1792,384,128]
    rows["T1"] = tuple(x)
    x[:2] = [128,1280]
    rows["T2"] = tuple(x)
    for j, (a, b) in enumerate(((3,11), (2,8), (8,9)), start=3):
        x[a-1], x[b-1] = x[b-1], x[a-1]
        rows[f"T{j}"] = tuple(x)
    return rows

def oracle(lengths):
    if (not lengths or any(type(n) is not int or n <= 0 for n in lengths)
            or sum(lengths) != 8192):
        raise ValueError("invalid packed input")
    count = Counter()
    start = 0
    for n in lengths:
        for q in range(start, start + n):
            for kblock in range(start // 512, q // 512 + 1):
                lo = max(start, kblock * 512)
                hi = min(q + 1, (kblock + 1) * 512)
                count[q // 512, kblock] += hi - lo
        start += n
    active = frozenset(count)
    full = frozenset(k for k, v in count.items() if v == 512 * 512)
    n, f = len(active), len(full)
    u = 4 * 96 * 128 * sum(count.values())
    assert u == 24576 * sum(v * (v+1) for v in lengths)
    assert all(0 < v <= 512 * 512 for v in count.values())
    assert not any((q, q) in full for q in range(16))
    bits = "".join(str(int(v)) for v in (8*f < n, f <= 4, n <= 40, u < 235_000_000_000))
    return dict(n=n, f=f, useful=u, scheduled=n*512*512*4*96*128,
                active=active, full=full, bits=bits)

def separates(vectors):
    return len(set(zip(*vectors))) == 4

def check():
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    h, p = history(), probes()
    layouts = {k:r["lengths"] for k, r in h.items()}
    layouts.update(p)
    assert len(h) == 16 and len(p) == 25 and len(set(layouts.values())) == 41
    o = {k:oracle(v) for k,v in layouts.items()}
    groups = [list(h)] + [[k for k in p if k.startswith(s)] for s in ("M","X","T")]
    totals = [(sum(o[k]["n"] for k in g), sum(o[k]["f"] for k in g)) for g in groups]
    assert totals == [(999,454), (640,128), (160,30), (193,23)]
    assert all(o[k]["bits"] == str(r["f_pass"])*4 for k,r in h.items())
    assert sum(r["g_pass"] for r in h.values()) == 16
    assert sum(r["f_pass"] for r in h.values()) == 6
    assert sum(r["f16"] < r["r7"] for r in h.values()) == 9
    sums = [sum(r[x] for r in h.values()) for x in ("g12","r6","r7","f16")]
    assert sums == list(map(D,("46.522556875","44.1400825","44.140399375","45.953295")))
    g, m6, m7, f = sums
    def pct(ratio):
        return (100 * ratio).quantize(D("0.01"))
    assert pct(1-m6/g) == D("5.12") and pct(1-f/m7) == D("-4.11")
    assert pct(max(r["f16"]/r["r7"]-1 for r in h.values())) == D("12.11")
    assert o["H01"]["useful"] == 111872507904 and o["H12"]["useful"] == 1649468768256
    def bound_ms(k):
        return 1000 * max(D(o[k]["useful"])/D("917.504e12"), D(805306368)/D("1638e9"))
    assert pct(bound_ms("H01")/h["H01"]["r6"]) == D("33.45")
    assert pct(sum(bound_ms(k) for k in h)/m6) == D("26.62")
    m, x, t = groups[1:]
    assert len({o[k]["active"] for k in m}) == 1
    assert Counter(o[k]["f"] for k in m) == {4:1,6:4,8:6,10:4,12:1}
    assert {(o[k]["useful"],o[k]["scheduled"]) for k in m} == {(319102648320,515396075520)}
    assert [(o[k]["n"],o[k]["f"]) for k in x] == [(37,5),(37,10),(43,5),(43,10)]
    assert {o[k]["useful"] for k in x} == {268368347136}
    assert [o[k]["bits"] for k in t] == ["1111","1110","1100","1000","0000"]
    assert [o[k]["useful"] for k in t] == [227297722368] + [238572011520]*4
    assert [(o[k]["n"],o[k]["f"]) for k in t] == [(35,4),(35,4),(41,4),(41,5),(41,6)]
    assert all(o["T1"][k] == o["T2"][k] for k in ("active","full"))
    assert len({tuple(sorted(p[k])) for k in t[1:]}) == 1
    vectors = [o[k]["bits"] for k in m + x]
    assert [sum(separates(z) for z in combinations(vectors,j)) for j in (1,2,3)] == [0,0,17]
    for bad in ((), (8191,), (0,8192), (True,8191), (8193,-1)):
        try:
            oracle(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert len(p)*6*2*20 == 6000
    assert 8*2*3*2*4*20 + 8*2*2*2*7*20 == 16640
    print("PASS: 16 historical + 25 structural layouts; minimum separating subset = 3")
    print("PASS: G12->R6 +5.12%, R7->F16 -4.11%; no device performance inferred")

if __name__ == "__main__":
    check()
```

**如何让夹具真正起作用**　将测试中的 `history()` 抽成按 ID 的只读输入。用生产统计器重算结果，再与上面的 `Decimal` 结果比较。对每个 `probes()` 输入，把产品返回的坐标规范化为 0 基坐标，逐项比较 active、full、useful、scheduled 与 bits。额外生成若干不在文档内的合法分段，和逐行算法做差分校验。独立预言机自己通过只能说明夹具自洽。

## 附录 B｜阶段报告最小格式

每个阶段独立填写。对于预期负例，需要同时记录“程序按预期拒绝”和“被测候选未获晋升”。

```markdown
### 阶段与版本
- 真实仓库、commit、隔离目录、工作树变动摘要
- 实际改动路径、符号、旧接口兼容情况
- 本阶段固定合同、数据分区、Agent 与父版

### 可复现命令
- 启动目录、解释器、精确命令、退出码和日志路径
- 通过 / 失败 / 跳过 / 缺证，区分合成、历史、真机

### 研究证据
- 锁定的预测、观察到的结果、竞争解释和仍未知项
- 消耗预算、提案数、实际提交、控制窗口、失败原因
- 代码门、真机门、策略门、持续性门分别判断

### 决策和下一步
- promote / retain / inconclusive / reject 与证据
- 回滚点、剩余阻断项及重新执行的准确命令
```

<a id="refs"></a>

## 附录 C｜核对资料及版本边界

项目判断依据为 12 月 18 日讨论与历史审阅、12 月 21 日进度汇总、Job 1451 的 16 行复核表。本文只依赖这些材料确认历史行为，当前仓库事实以 S0 定位和实际运行结果为准。下列资料用于校对运行和研究方法，核对日期为 2026-12-21。不得用公开结果填本地实验数据。

1. [JAX · Benchmarking JAX code](https://docs.jax.dev/en/latest/benchmarking.html)　编译、异步执行、同步和传输的测量边界。
2. [JAX · Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html)　核对目标版本的网格、内存和执行语义，当前在线示例不自动适用于历史环境。
3. [OpenXLA · Custom Call Profiling](https://openxla.org/xprof/custom_call_profiling)　区分静态 LLO、运行期 Trace 及硬件采样门槛。
4. [Google Research · JAXBench](https://research.google/pubs/jaxbench-benchmarking-autonomous-tpu-kernel-optimization/)　外部 TPU 任务来源。使用前固定题目和评测版本，另建本地基线。
5. [AIDE² · Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)　研究 Agent 的外层改写、等预算比较与私有评价设计。
6. [From AutoResearch to Continual AutoResearch](https://arxiv.org/abs/2611.05108)　区分保留状态、研究效率和最终解质量。

**终止条件**　所有获授权、具有依赖的工作均有实现与证据，未能验证的部分逐项标注。即便没有性能或研究收益，也要交付可复现的负结果、未变的父版和失败原因。
