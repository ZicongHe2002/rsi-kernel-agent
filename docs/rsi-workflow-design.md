# RSI Kernel Agent Workflow 设计

## 1. 文档目的

本文把 RSI Kernel Agent 设计成一个可观察、可恢复、可审计的研究工作流，并参考 TPU in the Loop 页面所体现的运行模型。

参考页面为 [TPU in the Loop 运行页面](https://til.infiscale-tech.com/p/tpu-infer-minimax-m31-flash-vllm-eval/runs/run-13594061-88c/v/1)。本设计借鉴其 Project、Run、Run Version、Workflow Node、Session、Experiment、Artifact、Metrics 和 Review 的组织方式，执行逻辑继续由 RSI Kernel Agent 的 Store、Controller、Method1 和评测模块负责。

本文只描述 workflow 的对象、状态、证据、页面和实现边界。它不改变当前 Kernel 算法、实验门槛或历史结果。

## 2. 总体目标

RSI Kernel Agent 需要同时支持两类工作。

- 在固定任务和父版下寻找更快、更稳定的 Kernel 实现
- 在独立任务和等预算条件下评估研究策略是否得到改进

这两类工作使用两条独立晋升链。

- K0 到 K1 用于 Kernel 实现晋升
- R0 到 R1 用于研究策略晋升

Kernel 变快只能形成 K1 的候选证据。它需要经过任务内确认后才能更换父版。Agent 策略是否变强需要使用独立任务和冻结评测集判断。

## 3. 页面参考模型

参考页面把工程任务组织成下面的层级。

```text
Project
  └── Run
        └── Run Version
              └── Workflow Graph
                    └── Workflow Node
                          ├── Agent Session
                          ├── External Experiment
                          ├── Artifact
                          ├── Metrics
                          ├── Review
                          └── Child Run
```

这些对象在 RSI 中的对应关系如下。

| 页面对象 | RSI 对象 | 作用 |
|---|---|---|
| Project | Kernel 优化项目 | 长期维护一组相关任务和实验 |
| Run | 一轮研究轮次 | 一次完整的 Kernel 研究和验证流程 |
| Run Version | 冻结的研究轮次版本 | 固定父版、输入、策略、环境和预算 |
| Workflow Graph | RSI 研究流程模板 | 定义节点、依赖和执行顺序 |
| Workflow Node | 研究阶段节点 | 负责研究、实现、准入、实验或决策 |
| Child Run | 候选方法或 Kernel 子任务 | 为并行候选保留独立状态和证据 |
| Agent Session | 研究或源码生成会话 | 保存方法推导、工具调用和输出 |
| External Experiment | TPU、CPU、编译或静态分析任务 | 关联实际运行和外部系统回执 |
| Artifact | 源码、配置、日志和报告 | 保存可复核的实验证据 |
| Metrics | 正确性、性能和预算指标 | 支持比较、监控和晋升判断 |
| Review | 自动门禁和人工确认 | 决定通过、返工、重试或晋升 |
| Timeline | Journal 和事件记录 | 保存节点状态变化和恢复依据 |

## 4. RSI 的两层 workflow

### 4.1 Kernel 研究轮次

Kernel 研究轮次回答下面的问题。

> 在固定任务、输入协议和父版下，哪些候选实现值得确认，是否可以晋升为新的父版。

```text
创建研究轮次
  ↓
冻结任务、父版、策略和预算
  ↓
测量父版基线
  ↓
读取 Knowledge、Memory 和 Profile
  ↓
提出优化方法
  ↓
把方法实现成候选源码
  ↓
CPU、数值、编译和静态证据准入
  ↓
同批 TPU 初筛
  ↓
分析候选结果
  ↓
配对确认和留出输入复测
  ↓
晋升 Kernel 或保留父版
  ↓
归档证据并更新 Memory
```

### 4.2 Agent 策略评测

策略评测回答下面的问题。

> 新的研究策略是否比父策略更擅长解决独立、未见、等预算的任务。

策略评测必须使用独立的 Selection Set 和盲测任务。任务之间不能共享后续反馈。策略评测不能直接复用 Kernel 研究轮次中刚刚产生的结果作为测试反馈。

## 5. 研究轮次冻结内容

每个 Run Version 都应生成一个不可变的 `ResearchRoundManifest`，至少包含下面的字段。

- `round_id`
- `task_id`
- `workload_id`
- `parent_candidate_id`
- `strategy_snapshot_id`
- `memory_snapshot_id`
- `knowledge_snapshot_id`
- 输入形状、布局和数据类型
- 数值验证协议和容差
- 编译器和 Runtime 版本
- 设备类型和拓扑
- 计时范围
- 预算
- 初筛门槛
- 确认门槛
- 允许的候选数量
- 允许的重试规则

冻结后，初筛节点不能更换父版、改变输入协议或混用其他 Runtime 的证据。

## 6. 推荐的 workflow graph

第一版固定使用下面十个顶层节点。

| 节点 | 主要职责 | 主要输出 |
|---|---|---|
| `freeze_context` | 固定任务、父版、输入、环境、策略和预算 | `ResearchRoundManifest` |
| `measure_baseline` | 测量父版并保存基线统计 | `BaselineEvidence` |
| `research_methods` | 查询 Knowledge、Memory 和 Profiler | 方法记录和研究会话 |
| `realize_candidates` | 把方法变成候选源码 | 源码制品和实现记录 |
| `admission` | 执行 CPU、数值、编译和静态准入 | 候选准入结果 |
| `screen_batch` | 固定父版并同批执行合格候选 | 初筛样本和回执 |
| `analyze_results` | 分析收益、漂移、失败和退化 | 候选比较报告 |
| `confirm_candidates` | 配对复测和留出输入验证 | 确认结果 |
| `promotion_gate` | 判断 K1 晋升或保留 K0 | `PromotionDecision` |
| `memory_update` | 归档实验并更新 Memory | Memory 投影和最终报告 |

`realize_candidates` 和 `screen_batch` 可以展开成候选子流程。

```text
realize_candidates
├── candidate_A
├── candidate_B
├── candidate_C
└── candidate_D

screen_batch
├── parent
├── candidate_A
├── candidate_C
└── candidate_D
```

## 7. 状态模型

需要分别维护 Run、Node 和 Attempt 三层状态，避免把一个 TPU Job 的状态误认为整个节点的状态。

### 7.1 Run 状态

```text
DRAFT
  → FROZEN
  → RUNNING
  → WAITING_REVIEW
  → SUCCEEDED
  → ARCHIVED
```

异常状态包括：

```text
BLOCKED
FAILED
CANCELLED
```

### 7.2 Node 状态

```text
PENDING
READY
CLAIMED
RUNNING
WAITING_EXTERNAL
WAITING_REVIEW
SUCCEEDED
FAILED
BLOCKED
STALE
```

### 7.3 Attempt 状态

```text
CREATED
SUBMITTED
RUNNING
SUCCEEDED
FAILED
UNKNOWN
SUPERSEDED
```

一个节点可以有多个 Attempt。新的 Attempt 必须保留旧 Attempt 的身份和结果，不能覆盖历史失败记录。

## 8. 节点契约

每个 Workflow Node 都需要有明确的输入、输出和门禁。

### 输入

- 上游节点输出制品
- 当前 Run Version
- 当前候选身份
- 预算信息
- 运行环境
- 必要的外部引用

### 输出

- 结构化状态
- 结构化结果
- Artifact 引用
- 指标摘要
- 失败原因
- 下一步建议

### 门禁

- 必需字段是否齐全
- Artifact 是否存在且摘要匹配
- 数值检查是否通过
- 编译结果是否可复现
- 样本数量是否足够
- 预算是否允许继续
- 是否满足当前阶段的性能门槛

节点输出应同时满足人类可读报告和机器可解析 JSON。页面展示使用结构化 JSON，报告可以从同一份 JSON 生成。

## 9. 候选身份和条件化重试

候选身份不能只由候选名称或序号组成。至少需要绑定：

- 父版身份
- 方法身份
- 方法组合
- 源码摘要
- 输入分布
- 输入布局
- 编译环境
- Runtime
- 设备类型
- 计时范围
- 生成会话

失败类型和默认处理方式如下。

| 失败类型 | 默认处理 |
|---|---|
| 源码生成失败 | 保留方法，允许改变实现方式后重试 |
| 编译失败 | 允许修复资源、布局或 API 后重试 |
| 数值错误 | 默认退出排名，改变实现或精度协议后才允许重试 |
| 同条件下变慢 | 保留失败记录，条件改变且存在明确假设时才允许重试 |
| 结果接近噪声 | 固定原条件做配对复测 |
| 设备不可用 | 标记等待，不计为性能失败 |
| 证据缺失 | 标记未验证，禁止晋升 |
| 局部布局变快但整体退化 | 保留为条件候选，不晋升为通用父版 |

## 10. 设备实验和证据模型

一个 TPU Job 只是节点的一个外部实验。节点只有在收到完整证据后才能结束。

```text
性能确认节点
  ├── TPU Job
  ├── 设备原始结果
  ├── 数值校验结果
  ├── LLOscope 报告
  ├── Cycle Tool 报告
  ├── 统计摘要
  └── Promotion Review
```

每个性能样本要保存：

- 指标名称
- 数值
- 单位
- 样本编号
- 输入配置
- 计时范围
- 设备和 Runtime
- 父版或候选身份
- 是否为预热样本
- 是否纳入统计

性能报告应分开显示：

- host latency
- TPU program latency
- custom-call latency
- 主核 latency
- p50
- p95
- 样本数量
- 对照漂移
- 相对父版降时率
- 最差输入退化

## 11. 晋升逻辑

### 11.1 Kernel 晋升

K1 晋升至少需要满足：

- CPU 数值通过
- 边界条件通过
- 编译通过
- 证据完整
- 同条件性能达到任务门槛
- 配对确认通过
- 留出输入没有不可接受退化
- 父版、Runtime 和计时范围保持一致

没有合格候选时，保留 K0 并归档失败原因。

### 11.2 策略晋升

R1 晋升需要：

- 使用冻结的 R0 和候选策略
- 等预算
- 独立任务
- Selection Set 和盲测集隔离
- 不共享评测反馈
- 评测过程可重建
- 结果达到预设收益和稳定性门槛

## 12. 页面结构

### 12.1 Run Overview

顶部显示：

- Run 名称
- Kernel 名称
- Run Version
- 当前父版
- 策略版本
- Runtime 和设备
- 当前状态
- 节点完成数
- 候选数量
- 预算消耗
- TPU Job 数量
- 性能目标完成率

### 12.2 Workflow Graph

中间显示节点图和候选子流程。

节点卡片显示：

- 当前状态
- 运行时长
- 负责人或 Agent
- 产物数量
- 会话数量
- 关键指标
- 子流程进度
- 阻塞原因

### 12.3 Node Inspector

点击节点后，右侧显示：

- 节点状态
- 输入和输出
- 预期契约
- Gate 结果
- Attempt 历史
- Agent Session
- 实时日志
- 外部实验
- Artifact
- 指标
- Review
- 下一步动作

### 12.4 Candidate Inspector

点击候选后，显示：

- 来源方法
- 父版
- 生成会话
- 源码摘要
- CPU 检查
- 编译检查
- LLOscope
- Cycle Tool
- TPU 样本
- 相对父版收益
- 退化输入
- 重试历史
- 最终决策

### 12.5 Metrics 页面

全局指标包括：

- 候选准入率
- CPU 正确率
- 编译通过率
- TPU 作业成功率
- 性能确认通过率
- 平均排队时间
- 平均净执行时间
- 失败重跑时间
- 证据完整率
- Kernel 晋升率
- Agent 策略晋升率

## 13. 与现有代码的接入

现有模块可以继续作为后端执行层。

| Workflow 能力 | 现有模块 |
|---|---|
| Run 和节点持久化 | `ExperimentStore` |
| Artifact 管理 | `ArtifactStore` |
| 候选选择 | `loop/candidates.py` |
| 源码实现 | `loop/synthesis.py` |
| 研究执行 | `workflow/tpu_research.py` |
| 状态控制 | `workflow/controller.py` |
| 设备实验 | `tools/tpu_method1.py` |
| 分析和静态证据 | `profiler/` |
| 策略评测 | `evaluation/pilot.py` |
| 恢复 | workflow Journal 和 recovery |
| 长期经验 | `memory.py` 和 `memory_projection.py` |

建议增加三个显式对象。

### `ResearchRound`

表示完整的一轮研究，包含任务、父版、策略快照、Memory、预算、候选和最终决策。

### `WorkflowNodeInstance`

表示这一轮中某个节点的实际执行，包含状态、依赖、输入、输出、Attempt、Review 和子流程。

### `Attempt`

表示节点或候选的一次具体尝试，绑定源码、环境、输入、设备、失败原因和执行回执。

## 14. 建议的 API

第一版可以先提供只读接口。

```text
GET /rounds/{round_id}
GET /rounds/{round_id}/nodes
GET /rounds/{round_id}/events
GET /rounds/{round_id}/sessions
GET /rounds/{round_id}/experiments
GET /rounds/{round_id}/artifacts
GET /rounds/{round_id}/metrics
GET /rounds/{round_id}/candidates
```

第二阶段再增加受 Controller 保护的操作接口。

```text
POST /nodes/{node_id}/resume
POST /nodes/{node_id}/retry
POST /nodes/{node_id}/approve
POST /nodes/{node_id}/rework
POST /rounds/{round_id}/start-screening
POST /rounds/{round_id}/start-confirmation
POST /rounds/{round_id}/promote
POST /rounds/{round_id}/retain-parent
POST /rounds/{round_id}/fork
```

网页不能直接修改 Store，也不能绕过 Controller 提交 TPU。网页只负责展示状态和发出受控操作。

## 15. 实施顺序

### 第一阶段

实现 `ResearchRound`、`WorkflowNodeInstance` 和 `Attempt` 的数据结构，并把它们持久化到现有 Store。

### 第二阶段

实现离线 fixture 的完整回放。

需要验证：

- 重复运行不会重复计费
- 进程中断后可以恢复
- 缺少证据会阻止晋升
- 失败候选不会污染父版
- 所有候选使用同一个父版
- Retry 会生成新的 Attempt

### 第三阶段

实现 Run 详情页，包括：

- 顶部 Run 信息
- 左侧流程图
- 右侧 Node Inspector
- 候选下钻
- Artifact 列表
- Session 列表
- 指标摘要
- Review 信息

### 第四阶段

接入真实 Method1 状态、TPU 回执和设备指标。

### 第五阶段

增加人工 Review、分支、冻结、确认、晋升和回滚操作。

### 第六阶段

接入 R0/R1 策略评测，支持独立任务、等预算和盲测集。

## 16. 设计原则

### 页面是观察与控制面

页面负责展示 Run、节点、证据和指标，并发出受控操作。实际执行继续由 Controller 负责。

### 状态和证据分离

节点可以显示成功，但证据仍可能处于不完整状态。性能结果、数值结果和归档结果必须分别记录。

### 版本先冻结再比较

研究轮次、父版、策略、输入和环境冻结后，候选才能进入同批比较。

### 失败保留上下文

失败结果不能被覆盖。新的尝试必须引用旧 Attempt，并清楚说明发生了什么条件变化。

### 自动门禁和人工判断分开

数值、编译、预算和样本数量适合由代码判断。局部收益、研究假设和父版晋升可以保留人工 Review。

### 所有阶段可恢复

每个节点都应保存输入快照、输出制品、事件和回执。恢复时从最后一个已提交事件继续，不重新猜测历史状态。

## 17. 第一版验收标准

第一版 workflow 完成后，应能用一个离线研究轮次展示完整链路。

```text
冻结上下文
  → 生成方法
  → 生成候选
  → CPU 准入
  → 编译准入
  → 初筛记录
  → 候选比较
  → Review
  → 保留父版或晋升候选
  → 更新 Memory
```

页面上每个节点都能回答：

- 当前状态是什么
- 使用了什么输入
- 由哪个 Agent 或执行器完成
- 生成了哪些产物
- 运行了哪些实验
- 证据是否完整
- 为什么通过或失败
- 下一步动作是什么
- 是否可以恢复或重试

这条链路跑通后，再接入真实 TPU Job 和 R0/R1 策略评测。

