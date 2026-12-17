# RSI Kernel Agent：系统与目录整体梳理

核查日期：2026-12-07（Asia/Shanghai）。
核查对象：当前仓库副本；起点提交 `f69c23bc9ffbe6e2d4c886fc8723c35d83c4afaf`。

本次工作是系统理解、目录盘点、关键调用链核对和代表性本地验证，不是逐行完整代码审计，也不是新一轮硬件验收。没有调整现有目录、修改生产代码、安装依赖、连接 Colab 或申请 TPU。

## 一、整体判断

**这个项目已经是一个“以证据约束的 Kernel 优化实验工作流原型”，不是只有提示词的 Agent；但还不是克隆后即可一键持续优化的完整产品。**

当前目录实际容纳三个相互关联、但应分清责任的部分：

1. **RSI 实验系统**：管理候选身份、研究输入、计划发布、执行准入、设备操作、固定评估和历史反馈。
2. **知识库应用「知序」**：独立的本地 Markdown 网站，具有编辑、搜索、权限、周清单、回收站与 MCP 接口。
3. **研究与交付档案**：阶段报告、执行脚本、候选源码、测试日志和紧凑验收证据。

项目的优势在于身份、可追溯性、正确性门禁和未知状态处理。主要工程欠账不在“再增加几个 Agent”，而在**统一启动与依赖、收敛宿主执行入口、分离脚本与产物、明确当前状态与历史记录**。

## 二、目录全景

### 2.1 当前组织

```text
rsi-kernel-agent/
├── AGENTS.md                         工作记录维护约定
├── README.md                         项目入口与历史/当前状态
├── src/rsi_kernel_agent/              核心 Python 实验系统
│   ├── contracts.py                  版本化实体、证据与状态契约
│   ├── artifacts.py                  内容寻址制品存储
│   ├── store.py                      SQLite 实验事实、索引和快照
│   ├── memory.py                     实验历史与状态卡投影
│   ├── associations.py               父候选、Plan、方法关联写入
│   ├── knowledge.py                  方法知识与来源 revision
│   ├── knowledge_mcp.py              知识库 MCP 适配器
│   ├── discovery.py                  来源发现、归档与方法审查
│   ├── profiler/                     分析输入、证据工具、Analyzer
│   └── workflow/                     设计、准入、调度、执行、评估
├── tests/                            根级核心回归与 fixture
├── knowledge-site/                   独立 Markdown 应用
│   ├── server.py / auth.py            HTTP、文件存储、账号和权限
│   ├── mcp_server.py                  stdio MCP 搜索/读写
│   ├── launch.py / stop.py / share.py  本机生命周期与可选分享
│   ├── task_rollover.py               周清单未完成事项结转
│   ├── navigation.json / navigation.py 文档导航
│   ├── web/                          原生 JS/CSS/HTML 与本地依赖
│   ├── manifests/                    阶段清单、报告、测试与来源记录
│   └── test_*.py                     网站自己的测试
├── docs/                             工程指南、架构与历史报告
│   ├── phase3/                       实验、恢复、验收和续作记录
│   └── superpowers/plans/            历史实施计划
├── .artifacts/                       已选入 Git 的脚本、候选与证据
│   ├── phase3-2026-11-12/             主要实验辅助脚本和辅助测试
│   ├── p35-final-acceptance-2026-11-16/ 紧凑最终审计证据
│   └── next-stage-completion-2026-11-16/ 已发布的后续准备脚本
└── rsi-codex-knowledge-site-bootstrap/ 初始化提示词和模板
```

`knowledge-site/content/`、认证状态、实验 SQLite、内容寻址原始制品和完整外部 Kernel 工程不是这份源码副本的一部分。不能因为本地目录缺少它们，就判定原工作区也没有这些数据。

### 2.2 实际规模

下表按本次新增报告之前的 `git ls-files` 统计；不把忽略的本地文件计入。

| 区域 | 已跟踪文件数 | 说明 |
|---|---:|---|
| 根目录文件 | 5 | README、AGENTS、许可证与 Git 配置 |
| `src/` | 44 | 全部为 Python，12,851 行（含注释与空行） |
| `tests/` | 66 | 61 个 `test_*.py`、4 个 Python fixture、1 个 JSON fixture |
| `docs/` | 54 | 架构、阶段接口、实验报告和计划 |
| `knowledge-site/` | 388 | 应用、测试、234 个 manifests 文件、119 个 web 文件 |
| `.artifacts/` | 307 | 194 个 Python 文件，53,810 行，包含辅助测试与候选代码 |
| bootstrap | 10 | 提示词和模板，不是生产执行模块 |
| **合计** | **874** | 当前源码发布的清单规模 |

核心中 `workflow/` 为 24 文件、7,386 行；`profiler/` 为 11 文件、3,060 行。主要复杂度集中在工作流和远端执行边界，而不是某个单独模型调用。

`.artifacts` 内 Python 的体量约为核心源码的 4.2 倍。这不表示全部应搬入核心，但说明该目录已经同时承担**可维护工具代码、一次性操作记录与实验产物**三种角色。

## 三、系统分层与职责

### 3.1 事实与身份底座

入口：[contracts.py](../src/rsi_kernel_agent/contracts.py)、[artifacts.py](../src/rsi_kernel_agent/artifacts.py)、[store.py](../src/rsi_kernel_agent/store.py)。

- `CandidateIdentity` 固定 source/config/build 三种摘要；文件名相同不代表实现相同。
- `EvaluationContext` 固定 workload、环境、协议和 `synthetic/saved/real` 来源。
- `Evidence` 区分实测、trace 派生、编译估算、模型预测、来源声明、历史声明。
- `ExperimentStore` 使用 SQLite；事实、关联、幂等请求和快照表禁止 UPDATE/DELETE，best/frontier 则是可更新投影。
- 写入带幂等 key 和请求指纹；同一 key 不能换参数重用。
- 工件按 SHA-256 保存和核验；元数据引用与字节内容分开管理。

**Store 保存可信执行者提交的事实与裁决，不会仅凭记录存在就独立证明测量真实。**

### 3.2 Memory 与 Knowledge

入口：[memory.py](../src/rsi_kernel_agent/memory.py)、[associations.py](../src/rsi_kernel_agent/associations.py)、[knowledge.py](../src/rsi_kernel_agent/knowledge.py)。

| 概念 | 数据来源 | 回答的问题 |
|---|---|---|
| Memory | 实验 Store 的不可变 Snapshot | 尝试过什么、在哪个 Context、结果怎样、目前父版本和 best 是谁 |
| Knowledge | Markdown 方法笔记与来源 revision | 有什么机制、适用条件、风险与出处 |
| Association | 追加式 Decision 关联 | 为什么选择这个父版本、哪个方法支持哪个 Plan |

Memory **不是向量数据库，也不是聊天历史摘要**。它维护完整记录、分页覆盖、状态卡和显式关联。最近一次尝试、最后正确候选、路线 best、任务 best、当前父候选分别保存。

Knowledge 搜索目前以本地笔记检索和固定版本读取为主。`discovery.search_sources()` 可接受宿主注入的外部搜索/读取函数，但不会自行获得开放网络能力；现有 CLI 的 `knowledge-search` 没有注入该外部适配器。

### 3.3 Profiler / Analyzer

入口：[profiler/inputs.py](../src/rsi_kernel_agent/profiler/inputs.py)、[analyzer.py](../src/rsi_kernel_agent/profiler/analyzer.py)、[session.py](../src/rsi_kernel_agent/profiler/session.py)、[tools.py](../src/rsi_kernel_agent/profiler/tools.py)。

主要链路：

1. 冻结 source/config、Memory、Knowledge、Benchmark/Profile 引用。
2. 构造每条路线独立的 manifest，并提供同轮共享进展。
3. 用 shared-json 和分页工具交付完整输入，或正式 Runtime 绑定差量。
4. 模型读取 packet，返回工具请求或结构化分析/Plan。
5. 固定校验器核对引用、父身份、证据类别和输出结构。
6. 通过校验的结果形成 publication；publication 不等于执行授权。

这里**没有内置独立模型服务或固定 API 客户端**。默认方式是宿主读取 `packet.json`，在当前会话中推理，再提交 response，由 `Analyzer.advance()` 推进；`run(callable)` 允许注入运输层或测试回放。

`profiler/models.py` 是 compute/memory、tile、live-memory、pipeline 四类分析模型，不是大语言模型适配器。它们的输出明确为预测/估算，不冒充 TPU 测量。

另外，两个同名模块不要混淆：

- `profiler/evaluation.py`：评估 Analyzer 结构化判断的 synthetic rubric。
- `workflow/evaluation.py`：验证执行回执、形成正式正确性/计时结果并写入 Store。

### 3.4 准备、设计和准入

入口：[offline_preparation.py](../src/rsi_kernel_agent/workflow/offline_preparation.py)、[design.py](../src/rsi_kernel_agent/workflow/design.py)、[offline_checks.py](../src/rsi_kernel_agent/workflow/offline_checks.py)、[intake.py](../src/rsi_kernel_agent/workflow/intake.py)。

- 离线阶段利用历史 Context 做研究、生成真实候选制品、保存 CPU 检查。
- 每条路线顺序打开/关闭独立输入；不会自动继承上一条路线的会话。
- `cpu_checks.py` 加载实际候选源码，在 CPU Pallas interpret 路径对照独立 Oracle。
- 检查 attention、完整 BF16 cache 和输入未改动，并绑定 runner/checker/候选身份。
- 离线草案保留 `executable=False`；CPU 通过不证明 TPU lowering、设备数值或性能通过。
- 正式绑定要求当前 Context 的精确父候选测量，并检查协议、Knowledge revision 等漂移。
- 全路线设计收束后才产生 `design_complete`；Intake 再将各 Plan 判为 accepted/waiting/rejected。

准备、publication、Intake 和预算预留是不同关口，不能用某一个成功替代全部通过。

### 3.5 确定性调度与恢复

入口：[controller.py](../src/rsi_kernel_agent/workflow/controller.py)、[journal.py](../src/rsi_kernel_agent/workflow/journal.py)、[scheduling.py](../src/rsi_kernel_agent/workflow/scheduling.py)、[budget.py](../src/rsi_kernel_agent/workflow/budget.py)。

- Controller 消费**已有作业队列**，不自主发明下一轮研究计划。
- Journal 将工作流状态写入原 Store 的追加 Decision，并通过 Task 级 OS 锁协调本机写入。
- 执行次数、声明 token/time 上界、并发、暂停、取消、repair/retry 都有显式控制。
- 调度默认本机 `max_concurrency=2`；历史单 v6e 实验配置采用 1。设备串行还由 Worker 的 Runtime 锁约束。
- 超时或无法判断的执行状态保留 `unknown/blocked`，不能自动等同“失败”或“从未执行”。
- 恢复优先查原 operation 和已有回执；重试必须保留身份与预算约束。

这是**单宿主的可恢复实验调度器**，不是分布式任务平台。

### 3.6 真实设备执行与固定评估

入口：[colab.py](../src/rsi_kernel_agent/workflow/colab.py)、[colab_remote.py](../src/rsi_kernel_agent/workflow/colab_remote.py)、[colab_bridge.py](../src/rsi_kernel_agent/workflow/colab_bridge.py)、[colab_worker.py](../src/rsi_kernel_agent/workflow/colab_worker.py)、[mla_runner.py](../src/rsi_kernel_agent/workflow/mla_runner.py)、[evaluation.py](../src/rsi_kernel_agent/workflow/evaluation.py)。

当前真实适配面是 MLA Decode contiguous BF16 / Colab TPU v6e，不应扩称通用 GPU/TPU Kernel 优化平台。

`candidate.v1` 将一个候选组织成同一个 Run、一个新执行进程内的连续阶段：

`generate → compile → correctness → benchmark → profile → 固定评估 → Store/Memory`

其中 generate 是物化已确定的候选，不是远端临时调用模型自由修改源码。每阶段有独立请求身份和回执，Run 内复用编译对象，benchmark 与 profile 的测量边界分开。

评估器重新核对阶段顺序、进程/源码/Context 身份和工件；正确性与有效计时等条件满足后才交给 `store.consider()` 更新同 Context 内的 best。**一次 best 晋升不等于统计上确认稳定收益。**

ColabBridge 使用指定的现有 CLI Python 和 pinned Runtime，不负责申请资源。完整 PallasKernels 工程、可信工具、Oracle 包和相关依赖需要另外提供；仓库中的候选文件不是完整外部工程。

## 四、一轮优化应怎样理解

| 步骤 | 主要动作 | 产物/门槛 |
|---|---|---|
| 1 | 固定 Task、Workload、父实现和共同进展 | 身份摘要、冻结 Memory Snapshot |
| 2 | 各路线独立阅读指标、方法和按需证据 | 路线 manifest、分析、Plan 或有理由的 no-plan |
| 3 | 生成实际源码草案并做同源 CPU 检查 | 源码/config 制品、绑定的检查报告；仍不可执行 |
| 4 | 测当前 Runtime 的精确父版本、复核差量 | 当前 Context 测量、retained/revised/deferred 判断 |
| 5 | 收齐全部路线设计并统一准入 | publication、design_complete、Intake、预算检查 |
| 6 | 逐候选执行，固定评估，写入本轮反馈 | 回执、Evaluation/Profile、best 决策、round feedback |

下一轮由宿主显式准备。A/B/D 是策略路线标识，不是三个永久运行的 Agent 进程；阶段历史中的 Phase 2A/2B/2C/2D/3 也不是这里的六个步骤。

## 五、知识库应用是独立子系统

它不是实验 Controller 的 Web 控制台。

- 后端：Python 标准库 HTTP 服务；Markdown 文件为正文，SQLite 管账号/权限。
- 前端：原生 JS/CSS/HTML；本地带 Marked、DOMPurify、Mermaid，不依赖 Node 构建。
- MCP：`search/fetch/create_note/update_note`，由 `mcp==1.30.0` 提供 SDK。
- 写入：HTTP revision 检查与锁，避免覆盖其他窗口的新内容。
- 访问：owner、本机工具和网页成员的权限边界不同，不能把 owner stdio MCP 当作成员身份。
- 周清单：Asia/Shanghai、周一开始、未完成事项结转、完成记录追加。
- 分享：可选 tunnel 工具；本次仅运行 mock/临时目录测试，没有发布站点。

当前 `web/app.js` 为 1,481 行，集中处理阅读、编辑、任务、缓存、导航和图表。若继续扩展网站，值得按这些责任拆分；本次没有做 UI 或浏览器交互验收。

## 六、当前完成状态：三种证据分别看

### 6.1 当前代码可以确认的能力

契约、Store、Memory、Knowledge 客户端、Analyzer packet/advance、离线候选检查、设计/准入、预算/队列、连续 CandidateRun 与回执评估等均有实际实现，不是仅在文档中列出的计划。

### 6.2 历史验收记载的结果

[P3.5 最终验收报告](phase3/phase3-final-acceptance-report.md)记录：

- 系统闭环：`PASS_WITH_LIMITATIONS`。
- 稳定端到端改善：`NOT_CONFIRMED`。
- 第一轮 4 Plan / 5 Candidate，第二轮 4 Plan / 4 Candidate。
- 正确性覆盖 small/boundary/default；正式性能范围仅 `decode-small`。
- ABBA 的 program 改善与 host 漂移分别解释，不能只挑较快数字作为稳定收益结论。

[11 月 23 日架构说明](rsi-kernel-agent-current-architecture-2026-11-23.md)及[续作记录](phase3/next-stage-completion-2026-11-16.md)记载后续集成缺口、新三轮未完成，以及历史 666 项根测试、383 项辅助测试和 CPU 9/9 的冻结版本结果。

**本次没有原实验库及完整原始制品，不能重新独立确认这些硬件结果，也不能判断原工作区此刻的队列/Runtime 状态。** 部分 11 月 20/23 日引用目录未包含于本副本，因此上述新近状态以“历史文档记载”解读。

### 6.3 本次实际验证

使用本机已有 Python 3.12.13，无新增依赖。

| 检查 | 本次结果 | 边界 |
|---|---|---|
| 已跟踪 Python 语法 | 331 文件，0 错误 | `compile()` 静态检查，不导入全部模块、不执行硬件 |
| 核心代表性测试 | 224 项：222 通过、2 跳过；0 failures/errors，exit 0 | 18 个模块，不是根级全量 discovery |
| 知识库非 MCP 测试 | 73 项：72 通过、1 跳过；0 failures/errors，exit 0 | 8 个模块，临时目录与本地测试服务 |
| Workflow CLI `--help` | exit 0 | 显式添加 `src` 路径后加载，不证明业务闭环可执行 |
| 既有网站健康接口 | HTTP 200，`app=zhixu` | 未验证数据目录、版本或用户会话 |
| 既有网站笔记接口 | HTTP 401 | 未获准读取/更新本周笔记 |

核心耗时 123.114 秒，网站耗时 35.273 秒。跳过原因是 Windows 符号链接权限，以及核心中一个 Debian 专属启动文件不存在。

未执行：根级全量回归、辅助历史完整回归、MCP 集成、真实 JAX/Pallas 同源候选数值检查、TPU、完整原始 NPZ/XPlane 审计或浏览器交互验收。测试中含 fake/synthetic 对象，不能把模块名中的 real/runner 当作硬件执行证据。

本次核查摘要和完整日志保存在本地 `.artifacts/repository-overview-2026-12-07/`。

## 七、主要结构问题与影响

### 7.1 新机器复现入口不完整——优先级最高

根目录没有 `pyproject.toml`、setup 配置、统一开发依赖文件或锁文件，也没有已跟踪的 `.github` CI 配置。当前多处用 `sys.path` 手动连接源码、测试与脚本。

PATH 中的 `python` 指向 WindowsApps 别名，本次直接运行未成功；通过现有 uv 安装清单找到了可用解释器。在本次检查的 Python 3.12 和 3.14.10 环境中，MCP、NumPy、JAX 等依赖均不可用；不能据此推断所有其他环境也没有它们。

影响：开发者无法从一个清楚的安装声明恢复“核心测试、网站、MCP、CPU 数值、真实 Colab”各自所需环境。

建议先明确这些依赖分组和最小 smoke 流程，再考虑扩大实验范围。

### 7.2 `.artifacts` 同时是代码和产物目录

[run_real_round.py](../.artifacts/phase3-2026-11-12/run_real_round.py) 等承担实际宿主编排；其附近又放有日志、候选和历史报告。新近文档引用的部分 six-step helper 不在本副本中。

根 `.gitignore` 默认忽略整个 `.artifacts/`，现有文件由于已经被跟踪而保留，但新 helper 默认会被忽略。于是“入口已写完”和“入口随仓库交付”容易成为两件不同的事。

建议区分可复用工具、一次性历史脚本、可公开紧凑证据、本地大型产物。不能直接批量移动旧文件，因为它们和测试中有路径、哈希与历史引用依赖。

### 7.3 当前状态入口混入大量时间线

根 README 同时包含 11 月 16/18/20 的测试数字；知识库 README 顶部说明 P3.5 已验收，后文仍保留“Phase 3 真实验证未开始”的旧描述。后者未在该段清楚标成历史，容易误读。

文档索引当前有两个本副本不可解析的引用：个人知识主文与 11 月 23 日 progress-report。知识库 README 的两个主入口也指向未随仓库发布的个人笔记。这些不一定是原工作区的坏链接，但对源码接手者不可用。

建议把“当前状态”“历史时间线”“发布包缺少的本地证据”明确分开，并让公共入口主要指向随仓库提供的文档。

### 7.4 逻辑分层已有，代码依赖边界尚未完全收敛

- `workflow/` 同时包含应用编排、执行协议、设备适配和 Kernel 专用 runner。
- `design`、`offline_preparation`、`intake` 及 `profiler.inputs/outputs` 之间存在较多私有函数跨模块导入和延迟导入。
- `memory.status_cards()` 反向依赖 `workflow.exploration`，说明事实投影与研究策略并非完全单向分层。
- 多种扩展事件放在 `Decision.details['type']` 里；保持数据库 schema 稳定，但协议结构验证分散。

这些是维护耦合，不是本次已证明的功能故障。适合在入口稳定后提炼明确的公共接口，而不是一次性重写。

### 7.5 测试分散，计数不能混为一谈

根测试、网站测试、`.artifacts` 辅助测试各有入口，部分测试还导入其他测试模块。静态 `test_` 定义数、discovery 执行条目数、独立 test ID 数和历史版本测试数不是同一个指标。

建议统一验证入口和报告格式，并始终记录解释器、范围、skip 原因、源版本和退出码。本次 224/73 是明确选择范围内的执行计数，不替代历史 666/383。

## 八、建议的收敛方向（未实施）

第一阶段优先做**可运行入口收敛**，而不是改实验算法：

- 补清楚包/依赖声明，分别标明核心、网站、MCP、CPU 检查与 Colab 执行环境。
- 建立不含私密数据的 synthetic 示例和统一验证入口。
- 给当前状态一个稳定入口，历史报告继续原样保留。
- 给实验工具与本地结果划定目录规则，列出当前发布包不包含的数据。

后续若整理目录，可以向下面的责任结构靠拢；只是方向，不是本次已应用的迁移：

```text
src/rsi_kernel_agent/       可复用核心和稳定应用接口
apps/knowledge_site/       独立网站（是否迁移先评估现有路径依赖）
tools/                     需要维护的宿主/实验操作入口
experiments/               可重放示例、候选定义和实验规格
tests/                     分 core/integration/site/runner 层的验证
docs/                      当前架构、操作指南、历史报告
evidence/                  可公开紧凑证据（名称可统一调整）
.artifacts/                忽略的本地运行输出、数据库和大型工件
archive/                   不再作为当前入口的一次性历史脚本
```

不建议直接按这个树搬文件。先确认入口、依赖和引用关系，再分批迁移并保持原证据可追溯。

## 九、推荐阅读顺序

1. 本文：获得系统、应用和档案的全局地图。
2. [11 月 23 日详细架构](rsi-kernel-agent-current-architecture-2026-11-23.md)：理解术语与完整六步流程。
3. [contracts.py](../src/rsi_kernel_agent/contracts.py) 与 [store.py](../src/rsi_kernel_agent/store.py)：掌握事实模型和不变量。
4. [CLI](../src/rsi_kernel_agent/workflow/__main__.py)、[design.py](../src/rsi_kernel_agent/workflow/design.py)、[controller.py](../src/rsi_kernel_agent/workflow/controller.py)：追踪设计到执行的入口。
5. [session.py](../src/rsi_kernel_agent/profiler/session.py)、[analyzer.py](../src/rsi_kernel_agent/profiler/analyzer.py)：理解模型怎样接入，而不是假设存在独立 Agent 服务。
6. [mla_runner.py](../src/rsi_kernel_agent/workflow/mla_runner.py)、[固定评估](../src/rsi_kernel_agent/workflow/evaluation.py)：理解正确性、计时与证据边界。
7. [历史最终验收](phase3/phase3-final-acceptance-report.md)：区分软件实现、硬件闭环和性能置信度。
8. 需要维护网页时，再读[知识库 README](../knowledge-site/README.md)、[server.py](../knowledge-site/server.py) 和 `web/`。

## 十、本次交付与周记录

本次新增这份梳理报告和忽略目录中的本地核查日志；原源码、原实验数据、目录布局和历史验收报告未修改，未提交或推送 Git。

应同步的周清单为 **2026-12-07 周一对应清单**，但本次未能同步：当前副本不存在 `knowledge-site/content/` 和本地认证状态；8765 既有服务的笔记 API 返回 401，公开健康响应没有给出可核验的数据目录。未读取其他目录的凭据、未创建替代知识库，也没有伪记已更新。

待实际知识库目录/授权连接确认后，可在保留原文并检查 revision 的前提下，把本次架构梳理和已验证的测试结果追加到「完成记录」，不勾选未完成的工程整理或硬件工作。
