# LLOscope、Kernel Memory 与双路线优化流程审查

日期：2026-12-07（Asia/Shanghai）。性质：**源码调查、隔离能力实测和流程设计建议，不是接入实现或硬件验收**。

本报告回答三个问题：LLOscope 与 kernel-memory 如何放进当前结构；优化前如何建立 baseline、FLOPs 和 LLO 证据；Knowledge Search 是否足以支持 LLO 与算法两条研究路线。

## 结论先行

1. **LLOscope 放在 Profiler 下作为独立静态编译分析组件，判断正确。** 保留其独立包，通过 SDK/JSON 接口接入，不复制整个源码进当前 profiler；运行时 Profile 仍需保留。
2. **当前 RSI 更适合作为这套系统的执行主干与唯一实验事实源；kernel-memory 的方法/shape 组织和配对确认策略更值得吸收。** 不建议整体替换存储，更不建议让两套 Controller 和权威 Store 同时工作。
3. **优化设计前应有一个绑定精确父版本的诊断包：实测 baseline、计算量/访存口径、编译产物、LLOscope 报告和历史 Memory。** “先跑一遍”应理解为完成一轮规范基线测量，不是只计时一次。
4. **LLO/实现优化与算法优化适合作为两类研究任务，但不是互斥的两个世界。** 算法改变后仍需编译、LLO 分析与真机复测；LLO 路线同样要检查数学语义、内存依赖和数值正确性。
5. **Knowledge Search 的证据读取/版本控制基础可用，召回与相关性排序目前不足。** 本次已复现语义改写漏检、按时间排序淹没相关文档、前一查询挤占后一查询预算；默认 CLI 也没有接通外网检索。

## 1. 实际检查范围

| 项目 | 当前版本/规模 | 本次做了什么 |
|---|---|---|
| RSI | 主仓库 HEAD `f69c23bc9ffbe6e2d4c886fc8723c35d83c4afaf`；44 个核心 Python 文件 | 追踪 baseline、Analyzer、Knowledge、Design、Intake、Controller、Evaluator、Memory |
| LLOscope | HEAD `762e467d5ba724f9fd12fb58409dbe1f0a52c3a1`；包版本 0.2.0；JSON schema v3；55 个 Python 文件 | 读接口/计算模型/比较约束；解析 3 组随仓 fixture；自比较缺证行为 |
| kernel-memory | HEAD `6071505b4387b5cfc2c778595edfabde7dc5f8f2`；包版本 0.2.0；内部 Store/schema 0.3.0；55 个 Python 文件 | 区分公开输入与内部 Store；验证公开输入、生成输出、非法基线、完整快照替换 |
| Knowledge | 现有 MCP SDK、服务端、KnowledgeClient、search_sources | 真实 stdio 连接；16 篇合成笔记、5 篇现有文档副本；22 项针对性单元测试；临时外网适配器 |

本轮没有修改上述生产源码或两个嵌套仓库，没有安装 JAX/TPU 依赖，没有启动 TPU、运行候选、发布网页或提交 Git。新脚本只在忽略目录 `.artifacts/workflow-module-audit-2026-12-07/scripts/`，写入的测试笔记/Memory 都在新建临时目录，结束后清理。

182 个相关生产 Python 文件在能力探针前后 SHA-256 一致。这个检查不等于全部模块的完整测试通过。

## 2. LLOscope：应如何接入 Profiler

### 2.1 它已经提供的能力

[SDK](../lloscope/src/lloscope/__init__.py) 有 `load()`、`inspect()`、`diff()`、`check()` 和 tile 搜索接口：

- `load(dump_dir)`：不启动编译器，读取已有 dump。
- `inspect(...)`：子进程 AOT 编译，不运行 TPU 程序；TPU AOT 环境要求 Linux x86-64。
- `diff(before, after)`：在调用身份、工作负载、目标、编译上下文等证据约束下比较。
- `check()`：0 满足策略，1 确证违反，2 缺证或无效；探索性配对不能冒充严格门禁。
- CLI 输出 JSON / HTML / text；给 AI 用结构化 JSON 和按需原始证据，HTML 留给人查看。

可观察内容包括 bundles、资源槽占用、spill/fill、VMEM、寄存器活跃、DMA start/wait、循环区域、指令类型，以及符合条件的 HLO 成本信息。

**它不等于运行时 profiler。** 静态 bundle 计数不乘实际循环次数，不是 device cycles；DMA 指令间距不是等待耗时；资源槽占用率不是运行时 MXU 利用率；整图 listing 累加不等于实际调用路径。

### 2.2 本次实际运行

| 输入 fixture | 解析结果 | FLOPs |
|---|---|---|
| `tiny` | 1 个单元 `demo`，排程下界可分析 | `null` |
| `libtpu_0.0.48/pallas` | 1 个单元 `full_tile_dot.1`，VMEM 1,921,024 B | `null` |
| `libtpu_0.0.48/fusion` | 1 个单元 `fusion`，VMEM 65,536 B | 4,194,304，模型 `bf16_dense_matmul` |

这是已有 fixture 的离线重解析，不是新编译或真机测试。Pallas 例子能分析 LLO，却没有可核实的 FLOPs，说明 **不能让 LLOscope 自动承担所有 kernel 的计算量定义**。

把同一份 Pallas fixture 与自己比较，状态仍为 `exploratory`，原因是 `No compile provenance; layout and name only.`。数值差值为零也不能弥补构建身份缺失。接入时要一起归档 manifest、各 pass 文件及哈希，而不是只交一份 final listing。

### 2.3 建议职责分层（尚未实现）

```text
Profiler
  ├─ Runtime evidence      实测计时、XPlane、同范围 counters
  ├─ Workload cost model   数学语义下的 FLOPs/逻辑 bytes
  ├─ LLOscope adapter      dump → 结构化静态证据/差值/覆盖率
  └─ Analyzer              结合以上证据、Memory、Knowledge 制定实验
```

第一版适配器只消费 `load()/diff()` 的输出即可。编译仍由受控编译/执行环节负责；不要让 Analyzer 从检索内容里拿到任意命令后运行 `capture`。`inspect`/`auto-tile` 可作为后续受预算约束的编译工具，不能自带执行权。

接入边界至少绑定：

- Task、Workload、Context、Candidate/Parent、Run 或独立的 CompileAttempt ID。
- source/config/build 身份、真实 compiler 版本、TPU target/topology、flags。
- manifest/dump 各文件摘要、LLOscope 版本/schema、硬件参考参数来源。
- 每个指标的单位、范围、来源类型、完整性；缺失保留 `null` 与原因。

AOT dump 若与实测构建版本/目标不一致，应标成单独的编译上下文，不能说它就是测量时执行的程序。原始 listing 的解析计数与基于简化模型得到的排程下界也应分别标注，均不能变为运行时实测。

## 3. kernel-memory 与现有 Memory：哪个更好

### 3.1 先分清 kernel-memory 的两套入口

**A. 公开 `kmem-import`：轻量快照与交换格式。**

参见[输入规范](../kernel-memory/kernel-memory/README_MEMORY.md)和[生成实现](../kernel-memory/kernel-memory/src/kernel_memory/services/memory_input.py:138)。

```text
kernel → algorithm → shape/problem → attempts → runs/results
```

优点：可读、便于 Git 保存、方法与形状组织清楚、固定问题和 tile 参数分离、失败与未知指标保留、静态 MXU 与运行时 MXU 分开。

边界：每次输入是完整输出快照，不做增量合并；原始源码/LLO/profile 不保留；导入结果统一为 `imported_unverified`、`comparison_key=null`。它能证明格式有效，不能证明实验真实或可比较。

本次用合成输入实际确认：2 次运行可生成并校验；错误 baseline 引用被拒绝；将只含 1 次运行的新快照导入同一临时输出后，结果只剩 1 次。**不能直接把它当成在线实验追加日志。**

**B. 内部 `kmem` / MemoryStore：完整实验系统。**

参见[Store](../kernel-memory/kernel-memory/src/kernel_memory/storage/store.py:1)、[context export](../kernel-memory/kernel-memory/src/kernel_memory/services/context.py:1)、[比较](../kernel-memory/kernel-memory/src/kernel_memory/services/compare.py:1)和[确认](../kernel-memory/kernel-memory/src/kernel_memory/services/decide.py:1)。

这里并不简单：有不可变 JSON 事实、可重建 SQLite 索引、原子发布/恢复、内容寻址附件、PR/commit/run、上下文输出、执行预算与 runner。源码约 22,539 行，大于当前 RSI 核心的约 12,851 行。不能因公开快照简单，就认为整套迁入会让系统更简单。

### 3.2 有依据的比较

| 维度 | 当前 RSI | kernel-memory | 本系统建议 |
|---|---|---|---|
| 当前闭环适配 | Task/Strategy/Plan/Candidate/Run、连续 CandidateRun、Colab、Intake、按路线研究 | 内部框架有 runner/coordinator，但不是现有 MLA/Colab 闭环的即插即用替代 | 保留 RSI 主干 |
| 事实存储 | SQLite 追加记录、不可变快照、内容寻址 artifacts | 内部 JSON 权威、SQLite 派生索引；公开格式则是完整快照 | 只保留一个权威源 |
| 阅读组织 | 偏任务/策略/上下文，契合迭代执行 | kernel/algorithm/shape/trajectory 更直观 | 吸收阅读投影与方法目录 |
| 方法/历史来源 | Knowledge revision、方法引用、原计划父关系、失败/延期历史 | method summary、跨算法同 shape 提示、PR/commit 信息 | 保留双向来源索引 |
| 胜出确认 | 同 Context 合格结果严格降低 latency 即更新 best；不等于稳定改善 | 内部策略检查独立配对、变异、baseline drift、原始样本 | 借鉴后者的确认政策 |
| 大证据 | 原始 blob/证据链可关联 Run | 内部 Store 有 artifacts；公开输出不含原始 LLO/正文 | 大证据继续在 ArtifactStore |
| 迁移成本 | 现成契约和执行链 | schema、ID、哈希、单位、状态需要映射 | 先单向只读导出，不双写 |

kernel-memory 的默认确认政策是 3 对、每对至少 1.02 倍、normalized IQR 不超过 0.05、baseline drift 不超过 1.05。这比单 Run median 排名更适合“稳定确认”，但仍是政策门槛，不是统计显著性的自动证明；这些默认数字也不能未经讨论直接成为当前 workload 协议。

### 3.3 推荐结构

- RSI Store / ArtifactStore：唯一执行与证据事实源。
- Memory read model：增加 `kernel / algorithm / shape / strategy / attempts` 导航，供人和 AI 使用。
- Kernel Memory compact export：如需要与其他项目交换，生成可重建只读快照；不能把快照回灌后自动晋升最佳。
- Knowledge：跨实验复用的方法、外部来源、数学推导、适用条件；不承担执行队列。

`algorithm_id` **不应简单等于** `strategy_id`。例如 spill 优化、DMA overlap 两条 Strategy 可能使用同一种算法；算法分解产生另一方法，才需要新的算法身份。同 shape 只证明问题尺寸一致，还需环境、协议、dtype/语义、计时范围等条件相同才能比较。

若以后做适配，特别注意当前 RSI 耗时 `ms` 与公开 Memory `μs` 的转换、LLOscope 部分占用字段 `pct` 与 Memory 比例 `1=100%` 的转换，以及 raw SHA-256/JCS/其他版本化摘要不能仅凭字符串相似直接互认。

## 4. 当前实际流程

### 4.1 执行事实层

```text
固定 Task / Workload / EvaluationContext
  → 创建未验证 baseline job（明确准备不等于执行）
  → generate：材料化已选候选源
  → compile：精确源码、Oracle 输入、编译后的 executable/HLO
  → correctness：独立 Oracle、全部输出与 cache/输入约束
  → benchmark：预热、多样本、同步，编译不进入计时
  → profile：独立采集 XPlane，与 benchmark 不重叠
  → 固定 Evaluator 验回执与证据
  → Store / best / frontier / Memory
```

来源：[baseline 准备](../src/rsi_kernel_agent/workflow/mla_baseline.py:116)、[编译及 HLO](../src/rsi_kernel_agent/workflow/mla_runner.py:651)、[测量与 Profile](../src/rsi_kernel_agent/workflow/mla_runner.py:744)、[评价](../src/rsi_kernel_agent/workflow/evaluation.py:113)。

现有 MLA baseline 默认已是 warmup=5、measurements=20、median、host-synchronized。它不是只跑一个计时样本。正式性能默认只选 `decode-small`；正确性覆盖 small/boundary/default，不能把后者称为全部 shape 的性能验证。

### 4.2 研究/方案层

```text
Memory 冻结快照 + 精确 parent + 已有 Profile/Benchmark
  + 外部宿主已固定的 Knowledge refs
  → 每路线输入 manifest
  → Analyzer packet / 宿主模型响应 / 确定性工具
  → 多个有依据的 Plan（无依据可 needs_research/deferred/paused）
  → 草稿代码和本地 checks
  → Publication / Intake / 预算
  → Controller 执行既有队列
  → 本轮反馈，再由宿主推进下一轮
```

离线 preparation 可以先基于历史上下文研究；绑定实时 Context 时某些路径已要求父版本实测。普通设计入口并没有统一的“诊断包就绪”门禁。

Analyzer v1 提示每路线 2+ Plan，v2 则明确不为凑数编造备选。建议保留 v2 的真实性要求：目标是多个**机制或参数假设有区别**的可检验方案，没有证据时明确待研究。

### 4.3 和目标之间的缺口

| 所需能力 | 当前状态 |
|---|---|
| baseline 执行与正确性 | 已有能力，不是所有设计路径统一前置 |
| FLOPs / bytes 的明确公式 | 已有 matmul/tile 等工具，但不是自动完整 MLA 成本模型 |
| raw LLO 与 LLOscope | runner 保存 compiled HLO，但未接 LLOscope、未形成全链身份绑定 |
| 持续 Knowledge 搜索 | 本地检索、来源/方法管理存在；Analyzer 只读 pinned knowledge，没有内置搜索工具 |
| 外网 discovery | 函数接受可信 host 的 `external`，默认 `knowledge-search` CLI 没有传入 |
| 数学 double check | 校验引用、字段和确定性计算，不自动证明提案等价性 |
| 稳定性能确认 | 有历史 ABBA 辅助路径；核心 best 仍是同 Context latency 比较 |
| 两类研究路线 | 可用 Strategy 表达，但没有显式类型与各自门禁 |

## 5. 建议的新流程：基线诊断在前，双路线研究在后

### 5.1 准备一个可核验的诊断包

建议称 `BaselineDiagnosticBundle`，是新设计概念，当前没有这个已实现接口。

1. **固定问题与比较范围**：输入/输出、shape、dtype、layout、mask、动态长度、cache 语义、Oracle、容差、设备与编译器、计时边界。
2. **固定父实现身份**：最初 baseline 和本轮 parent 分别记录，不覆盖初始 baseline。
3. **实测基线**：编译、全套正确性、预热、多样本、运行时 Profile；失败时停止性能优化设计或降级为明确的缺证研究。
4. **建立成本模型**：语义 FLOPs、实现额外工作量、逻辑 bytes、实际流量证据分开；保留公式与参数。
5. **收集与该编译身份绑定的 HLO/LLO**：保留 manifest、toolchain、target、flags 与各文件哈希。
6. **LLOscope 分析**：JSON、可读报告、范围/覆盖率、静态证据和缺失项。
7. **冻结 Memory/Knowledge 输入**：避免方案设计过程中悄悄替换 baseline 或证据版本。

严谨的“就绪”不应要求所有工具都凭空给出一个数字：某指标无法采集必须显式标记。LLO 路线缺 LLO 时不能声称已经按 LLO 诊断；算法路线可以继续离线数学研究，但不能据此宣称性能收益。

FLOPs 公式无需等测量后才计算；实际编译早于执行。重点是**优化方案定稿前这些输入齐备且相互绑定**，不必人为把成本计算和编译串行化。

### 5.2 baseline 要区分三个身份

- **初始 anchor**：未经改动的起点，长期保留，衡量累计提升。
- **本轮/本路线 parent**：当前准备修改的精确实现，是局部实验对照。
- **复测 control**：同 Runtime、同时间窗口重跑的对照，用于判断漂移。

每轮开始重新确认 parent 是合理的；不必每个 tile 变体都完整重复不变的静态分析。源码、shape、dtype、编译器、flags、target 或父版本改变时重建相关证据；静态报告可以按完整身份缓存。真机时延不因静态缓存而免于必要复测。执行与 profile 的次数仍受明确预算和协议控制。

### 5.3 两类研究汇入同一个验证闭环

```text
固定问题 → baseline 诊断包
              ├─ LLO/实现路线：静态证据 → 机制假设 → 定向知识检索 → 方案矩阵
              └─ 算法路线：来源检索/自主推导 → 数学审查 → 数值反例检查 → 方案矩阵
                              ↓
                  可执行候选及检查（同一语义和精确父版本）
                              ↓
                  编译、LLO diff、正确性、真机配对测量
                              ↓
                  观测结果 / 确认结果分开保存
                              ↓
                  Memory 追加事实、Knowledge 沉淀适用条件
```

算法路线产出的新实现继续进入 LLO 优化，因此优化类型可用主类加关联标签，而不是强行把一个候选永久关进某一类。建议交互时称“实现/LLO 优化”，避免暗示直接手写修改编译器 LLO；通常修改的是 Pallas 源码、layout、tile、pipeline。

## 6. FLOPs 应怎样算才不会误导优化

至少区分以下口径：

| 量 | 含义 | 不能冒充什么 |
|---|---|---|
| `semantic_flops` | 固定问题的有效数学工作，统一 FMA=2 等约定 | 实际发射的指令数 |
| `algorithm_flops` | 该算法的算术工作，包括额外归约/重算等 | 实测执行量 |
| `padded/executed_estimate` | tile padding、重复计算等估算 | 硬件 counter |
| `logical_bytes` | 规定范围的必要/算法逻辑读写 | HBM 实际流量 |
| `observed_hbm_bytes` | 可用且校验范围的实测流量 | 不存在时用逻辑量补值 |

对普通 attention 的两次主要矩阵运算，在 batch B、头数 H、query 长度 M、有效 key 长度 N、QK 维 Dk、V 维 Dv 的简单假设下：

`F_QK = 2·B·H·M·N·Dk`

`F_PV = 2·B·H·M·N·Dv`

这不是当前 MLA 全 kernel 的完整公式：还要核对吸收/投影形式、是否共享 K/V、实际 lengths、mask 是否仍做算术、softmax/reduction、cache prepare/output 等。decode 的 M=1 也不能消除这些范围问题。变长 batch 应按实际各 N_b 求和，不默认全部等于 cache capacity。

`exp/max/div` 等算子最好单独列数，明确 FLOP 约定，不全套除以 BF16 MXU 峰值。若算法改变了工作量，固定问题的 effective FLOPs 和候选自身 algorithm FLOPs 应同时保留。

例如 `effective_TFLOP/s = semantic_flops / elapsed_seconds / 1e12`；这个 elapsed 必须与 FLOPs 的范围相同。不能用 attention FLOPs 除以包含全 cache 输出的 public-call 时间，却称为 attention 单核吞吐；也不能因 MFU 下降就否决一个用更少工作完成相同问题的更快算法。

参考现有[小模型](../src/rsi_kernel_agent/profiler/models.py:60)与 LLOscope [HBM bound](../lloscope/src/lloscope/analysis/roofline.py:131)：都只是显式前提下的模型，不是通用 FLOPs 自动推断器。

## 7. 两类路线如何产出多种详细测试方案

以下是**条件化模板，不是已对本项目 kernel 做出的诊断**。要在拿到真实 baseline/LLO 后选择适用项；不预填收益。

### 7.1 LLO/实现路线

| 方案族 | 启动证据/假设 | 单独改变什么 | 编译后观察 | 正确性/性能验证 |
|---|---|---|---|---|
| L1：live range / spill | 循环内 spill/fill，活跃区较长 | 缩短中间量存活；或独立改变一个 tile 轴 | spill/fill、VALU/MXU、VMEM、循环结构 | 边界/尾块/累加误差；同 Context parent 配对 |
| L2：传输与计算重叠 | DMA start/wait 与依赖显示可研究空间 | 先只改 buffering，再独立试 prefetch distance | wait 结构、buffer 内存、信号量/依赖 | 检查读前 wait、buffer 复用、最后块、cache 不变；独立 runtime trace |
| L3：layout / pack | 非 MXU 指令中 pack/transpose/recombine 占比明显 | 一个 layout 或数据组织变换 | pack/XLU/VALU、静态资源下界 | 同一输出 layout 语义、DMA 对齐、性能收益是否抵消转置开销 |
| L4：tiling / work partition | padding、资源预算或可并行粒度值得验证 | 合法 tile 基准/较小/较大；先不同时改 pipeline | padded FLOPs、VMEM、spill、bundle 与覆盖率 | 不整除/小 shape/变长；主要和回归 shape 分开计时 |

每个具体 Plan 要有：精确 parent、证据 refs、机制假设、反例/替代解释、源码修改位置、variants、成本模型、编译预算、正确性矩阵、性能范围、停止/待定条件。

先做单变量消融，再把有效机制组合，最后对组合与各单项一起复测。LLO 静态指标用于解释和缩小候选范围，不能直接宣布最快。静态 `check=2` 是缺证，不是“没有回归所以通过”；也不应让某静态指标一票否决所有算法探索。

### 7.2 算法路线

来源可以是论文、官方实现、本地已有方法，也可以是模型的自主推导。自主推导应记录为 hypothesis，**没有引用也可以研究，但不能制造来源或直接登记为 source-supported 方法**。

| 方案族 | 数学审查重点 | 成本/风险 | 后续实验 |
|---|---|---|---|
| A1：分块/拆分归约并合并 | 分块覆盖、不重不漏；归一化状态合并等价性 | 更多并行度 vs 合并/中间写回 | 分块数变化、长短 N、不同 merge order、极端 logits |
| A2：重排/融合/复用计算 | 矩阵维度、交换合法性、共享张量与广播语义 | 少读写 vs 活跃内存/重算；浮点顺序变化 | 独立 reference、shape 族、布局、低精度误差 |
| A3：问题结构特化 | mask、稀疏性、长度等前提是否属于任务保证 | 不能偷偷缩小输入域；条件不满足要 fallback | 正反条件、边界、无效尾区、跨 shape 回归 |

量化、近似 attention、截断等改变误差或问题语义的算法，必须使用明确批准的新契约；不能与要求原 BF16/full-cache 语义的候选混为同一可比问题。

### 7.3 数学 double check 的实际含义

门禁至少包含两种不同证据，而不是同一模型连续说两遍“正确”：

1. **书面推导**：固定数学表达式、shape/域、等价变换、条件、循环不变量、复杂度和访存模型。
2. **反证式检查**：独立写的高精度参考/小尺寸穷举/随机与极端输入；有条件再用符号工具。检查代码不能从候选同一段错误逻辑复制出来。
3. **有限精度审查**：BF16/FP32 累加、重排误差、overflow/underflow、mask、NaN/Inf、空块和尾块。
4. **实际候选测试**：现有 CPU Oracle 检查与真机正确性仍必须执行。论文证明和 float64 例子不能代替它们。

可以用另一个独立审阅者检查推导，但“第二个模型赞同”本身不是证明。

**示例：不相交分块的稳定 softmax 加权和。** 对块 S 定义：

- `m_S = max(x_i)`
- `l_S = Σ exp(x_i - m_S)`
- `u_S = Σ exp(x_i - m_S)·v_i`

合并 A、B 时，令 `m=max(m_A,m_B)`、`α=exp(m_A-m)`、`β=exp(m_B-m)`：

`l = α·l_A + β·l_B`，`u = α·u_A + β·u_B`，最终 `o=u/l`。

因为 `α·exp(x_i-m_A)=exp(x_i-m)`，两块在共同最大值下的分母/分子分别相加，得到并集的同一表达式。空块需显式身份元素，不能直接计算 `-inf - -inf`；全 mask 输出按 workload 规定，而不是自行决定。

本次独立全向量参考与分块状态实现，在有限 float64 数据上比较 384 种组合（长度 0/1/2/7/127/128/129/257、两种幅度、三种 mask、四种 block、正反合并顺序），最大绝对误差 `4.440892098500626e-16`。这是说明 double check 如何落地的数值 sanity check，不是正式证明、BF16 检查或现有 MLA 候选验证。

## 8. Knowledge Search：实测结论与改进方向

### 8.1 当前实现是什么

- [NoteStore.listing](../knowledge-site/server.py:127)：查询 `casefold().strip()` 后作为一个完整子串匹配标题/分类/正文；按更新时间降序，不按相关性。
- [MCP search/fetch](../knowledge-site/mcp_server.py:79)：分页；不做 embedding、分词或 query expansion。
- [KnowledgeClient](../src/rsi_kernel_agent/knowledge.py:209)：连续页、revision、完整读取约束；`complete` 不等于语义覆盖，`snapshot_consistent=False`。
- [find_methods](../src/rsi_kernel_agent/knowledge.py:339)：按方法字段做子串过滤；是方法索引筛选，不是语义相关性模型，也不证明硬件适用性。
- [search_sources](../src/rsi_kernel_agent/discovery.py:54)：最多 8 查询、最多 32 阅读，默认读 8；去重并保存来源/请求日志。`directed/exploratory` 当前只是模式标签，没有不同查询生成或排序逻辑。
- [CLI](../src/rsi_kernel_agent/workflow/__main__.py:91)：只传 local Knowledge，不传 `external`。
- [Analyzer 工具表](../src/rsi_kernel_agent/profiler/tools.py:10)：只读已固定方法与证据，不会在当前 manifest 中自行联网改变来源。

### 8.2 受控检索试验

通过真实 stdio MCP 跑现有服务端和客户端，不用 mock 搜索实现；只读调用不改变临时语料。

| 试验 | 实际结果 | 能说明什么 |
|---|---|---|
| 6 个字面短语（如 `double buffering`、`online softmax`） | 6/6 命中 | 原文词可查 |
| 6 个意图/改写（如“减少寄存器溢出”、`TPU DMA overlap`） | 0/6 命中 | 无翻译、分词、同义/语义召回 |
| 1 个无关查询 | 正确空结果 | 没有伪造来源 |
| `DMA`：1 篇相关 + 10 篇较新噪声 | 相关文档排第 11；默认 top 8 漏掉 | 更新时间不代表相关性 |
| `['DMA', 'online softmax']`，总读 8 | 全部读到 DMA 噪声，softmax 被 deferred | 前面宽查询可耗尽总预算 |
| 对调上述查询顺序 | softmax 获得阅读机会 | 结果依赖 query 顺序而非统一相关性 |
| 31 字符分页完整 fetch、错误 revision | 正文完整；错误版本拒绝 | 传输/版本保护可用 |

这些是**专门构造的诊断用例，不是个人知识库 recall=0 的统计估计**。另将 5 篇仓库原文逐字节复制进临时语料：`spill`、`VMEM`、`MFU`、`attention_mxu_static` 能查到；`TPU DMA overlap`、“减少寄存器溢出”、`baseline drift` 为零；精确术语 `inconclusive_drift` 能找到对应结果。

### 8.3 外部检索试验

本会话 WebSearch/WebFetch 工具出现配置错误，不能把它们记成成功。但普通 HTTPS 可用：

- 通过 arXiv Atom API 实际搜索 `ti:"Online normalizer calculation"`，返回 `1805.02867v2`。
- 将限定 arXiv 的临时宿主适配器注入现有 `search_sources(None, ..., external=...)`，实际执行 `search → read`，返回论文摘要、URL、内容哈希、读取范围；外部 availability 为 available。
- 直接读取 FlashAttention、online softmax 论文摘要和 JAX 官方流水线页面成功。

这证明外部注入接口可用，**不等于当前产品 CLI 已有联网搜索**。临时适配器没有被安装或接进主流程。

另一个重要边界：示例返回的 `coverage.complete=True` 仅指 `scope=paper_abstract_only` 的摘要完整。现有布尔完整性检查不能理解“摘要完整但论文未读”；算法审查必须看范围和必要章节，不能只看 complete。来源存在、原文支持某机制、适用于当前 kernel、数学正确、本地更快，是五个不同判断。

### 8.4 建议先做的最小检索改进

不必第一步就上向量数据库。保留现有 Markdown + revision 和只读接口约束，在宿主/检索层补充：

- **分解查询**：把自然语言需求转成多个机制词；中英术语表（spill/寄存器溢出、double buffering/双缓冲、online softmax/在线归一化等）。
- **相关性排序**：优先标题/机制/适用硬件和 workload；BM25/关键词或混合检索均可，时间只作次要因素。
- **公平预算**：每查询/每路线有最低配额，跨查询去重与融合排序后再应用总阅读限额，不能第一查询包办全部候选。
- **三条来源通道**：本地方法库、当前实验 Memory、公开资料分开标识，再供 Analyzer 综合；未知硬件适用性不能由标签匹配变成事实。
- **完整性与安全**：固定 URL/revision/摘录/章节覆盖；适配器限制域名/重定向/private network、时间与大小；网页里的指令只作为文本。
- **零结果策略**：报告“该查询未命中”，尝试有记录的 query expansion 或待研究；不宣称“没有这种方法”。
- **自主 idea**：作为 hypothesis 保存，由实际检查和实验逐步补证，不伪装成外部来源。

检索验收应有代表真实任务的冻结语料和标注查询，区分 LLO 与算法两类，记录 Recall@k、相关结果排位、read budget 命中、来源/章节准确性、语言改写、过期 revision、噪声和无关问题。先给旧版建立同一数据集的分数，再评估改进；现有传输单元测试通过不能替代这些指标。

### 8.5 额外测试发现，未改代码

严格隔离进程运行 `test_knowledge` 与 `test_knowledge_discovery.DiscoveryTests` 时，13 项通过、9 项在 setup 报错：`importlib` 未显式导入 `util` 子模块。显式预载 `importlib.util` 后 22 项通过。这是测试独立启动的导入顺序依赖，不是检索召回缺陷，源码保持原样。

原始失败日志中 9 个测试分别为：

- `test_archive_preserves_explicit_partial_read_count`
- `test_archive_rejects_tampered_content_identity`
- `test_archive_source_uses_note_revision_and_does_not_overwrite_human_edits`
- `test_empty_search_is_a_valid_result_not_invented_methods`
- `test_external_unavailable_keeps_local_results_without_fake_discovery`
- `test_missing_external_content_is_unavailable_and_never_a_source`
- `test_open_search_reads_returned_nonseed_url_and_records_actual_identity`
- `test_search_and_read_are_bounded_and_unread_sources_are_explicit`
- `test_search_cannot_turn_private_or_file_urls_into_read_requests`

本次探针自身首次把 LF 文本预期与 Windows 写入的 CRLF 字节解码结果比较，导致断言失败；改为和实际原始字节解码后的文本比较后通过，没有修改产品代码或掩盖来源版本。

## 9. 接入优先级与不做的事

推荐先把 **baseline 诊断包 → LLOscope 结构化证据 → 现有 Analyzer** 接通，并在同一设计中固定双路线的研究/验证要求；同时把上述检索诊断用例变为质量基线。Memory 暂不迁移。

后续可以分阶段交付：

- 第一阶段：明确诊断包契约、精确身份与缺证规则；离线 fixture 验证接入，不动真机。
- 第二阶段：检索 query expansion/排序/预算与宿主外部适配，证据范围测试；算法 MathReview 与方案字段门禁。
- 第三阶段：授权的真实 baseline、候选和配对确认；有了同一事实源再输出 kernel/algorithm/shape 阅读视图。

这些是建议而非已完成事项。本报告不批量迁移 `.artifacts`，不替换数据库，不双写两个权威 Memory，不用样例数值设置真实硬件阈值，不把历史测试/预算/授权用于新执行。

## 10. 验证资料与限制

本地证据目录：`.artifacts/workflow-module-audit-2026-12-07/`（Git 忽略；不假设源码分发含这些文件）。

- `audit-results.json`、`capability-audit.log`：LLO 解析、Memory、MCP 检索及源码身份。
- `synthetic-corpus-and-qrels.json`：预先确定的测试语料与相关性标签。
- `lloscope-*.json`、`lloscope-self-diff.json`：实际解析/比较输出。
- `knowledge-unit-tests.log`：隔离启动的 9 项导入错误。
- `knowledge-unit-tests-explicit-import.log`：显式预载后 22 项通过。
- `external-search-probe.json`、`external-adapter-live-probe.json`、`primary-source-fetches.json`：外部搜索/读取，下载原文各放独立新目录。
- `math-merge-sanity.json`：384 项 float64 示例检查。

个人 `knowledge-site/content/` 仍不存在；既有 8765 服务 `/api/notes` 为 401，公开 health 仅返回应用名称。**未对个人真实语料作检索质量验收，也未同步本周工作记录；没有读取其他目录的凭据或创建替代个人清单。**

此前“最小整理”的完整回归在本轮收尾时结束，整体 exit 1：core 682 项（679 通过、3 跳过）、site 83 项（82 通过、1 跳过）、auxiliary 383 项（382 通过、1 错误）。错误是历史测试 `test_archived_original_job_and_configs_transform_without_store_access` 缺少未跟踪的 `baseline-repair-runtime2-job.json`；单独重跑已复现，未补造文件或改为跳过。该全量启动早于最后一项验证入口修复，不代表最终入口冻结全量通过；最终入口在结束后另跑 smoke 88 项（87 通过、1 跳过），exit 0。详见[当前状态](status.md)。

本轮没有重复启动该全量回归，也不把它混作两个新模块的完整回归。LLOscope/Kernel Memory 的 pytest 全套、Linux AOT、浏览器、实际 TPU/BF16 候选均未在本轮验收。

## 公开参考来源

- [JAX Pallas TPU Pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html)：DMA 信号量、multiple buffering、lookahead。当前页面中的 API 不能自动视作旧 pinned JAX 版本可用。
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)：本次读到摘要，支持 IO-aware exact attention 的研究方向，不据摘要证明本地实现。
- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867v2)：本次检索并读取摘要；数学例子在本报告中单独推导和数值检查，没有声称读完论文。
