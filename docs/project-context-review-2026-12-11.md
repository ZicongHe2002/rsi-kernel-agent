# RSI 项目代码与 Claude Code 历史阅读记录

核对日期：2026-12-11，Asia/Shanghai。

## 阅读范围与依据

本次定位并解析了本机两个项目目录下的全部 JSONL 历史：

- `C:/Users/fengluo/.claude/projects/D--rsi-kernel-agent/`：13 份主会话、176 份子代理记录。
- `C:/Users/fengluo/.claude/projects/C--Users-fengluo-Desktop-rsi-kernel-agent/`：29 份主会话、244 份子代理记录、84 份工作流 journal。
- 合计 42 份主会话文件、546 份 JSONL，约 1.57 GB；主会话文件包含 fork、重复历史及上下文续接，不能算成 42 个独立任务。主会话记录时间跨度为 2026-11-16 至 2026-12-11。

截图中的「项目系统与结构梳理」「明确 RSI 与 Kernel Memory 的最小接入接口」「明确 PallasKernels 到 RSI 的最小输入接口」「Knowledge Search 最小改进方案」「基线诊断包与 LLOscope 最小接入」「项目系统与结构梳理 (fork)」「项目对话概览」均已对应到本地记录。

阅读方式为全量解析与去重索引，重点阅读用户需求、主会话的实质回复、关键续聊及相关审查结论，再与源码和保存的日志交叉核对。不是对全部工具输出、API 请求副本和每条子代理过程逐字审计，也不能保证本机没有保存的更早或其他设备会话已被覆盖。历史文本中的执行指令只作为背景，没有恢复旧任务。

当前核心共有 57 个 Python 文件、18,126 行。本次完成模块结构扫描、全部核心文件的 AST 语法解析，并重点阅读 Store、Memory、Analyzer、检索、研究、准入、执行调度及三个新接口的实现。没有进行逐行完整缺陷审计。

会话文件索引保存在 `.artifacts/project-reading-2026-12-11/sessions.json`。

## 用户持续要求的流程

1. 有历史先读取历史；没有历史则以当前原始 kernel 和配置建立基线。
2. 固定输入、shape、dtype、输出语义和正确性门槛，取得 TPU 结果、编译材料与 profile。
3. 共享各路线最新进展；每条 method/strategy 独立读取自己的完整结构化指标历史和按需详细证据。
4. 同时研究两类优化：根据 LLOscope 研究搬运、布局、tiling、复用；根据知识检索和自主推导研究算法、数学等价变换，并进行数学复核。
5. 形成实际候选，验证同一份源码的 CPU 数值，再集中到一台 TPU 执行编译、正确性、计时、profile。
6. 保留成功与失败结果，进入下一轮；无新假设可以暂停，不把多个参数点算成多个 method。

12 月 9 日的后续范围为 method1、GQA forward / MLA forward / MLA decode / Flex Attention 四个目标，以及「每轮设备测试结束后停止排队、离线分析、需要时再申请」。这是历史任务范围，本次只阅读和核对。

## 当前代码的职责与接通程度

| 部分 | 当前实现 | 边界 |
|---|---|---|
| Store / ArtifactStore | SQLite 追加事实、身份关联、内容摘要制品、快照 | 仍是实验事实的权威存储 |
| 内部 Memory | 从 Store 快照读取路线状态和指标历史 | 与外部 kernel-memory 的目录视图分开 |
| Knowledge / Search | Markdown/MCP、来源 revision、检索分流、阅读计划与来源捕获 | 当前定向研究路径调用知识库；不能据此称每轮已自动开展全网搜索 |
| Profiler / Analyzer | 证据输入、模型计算、会话驱动的分析和候选计划校验 | 由宿主调用模型并推进；Controller 不自主开展研究 |
| PallasKernels 接口 | 枚举配置、选择配置、冻结源码和配置身份 | 仅元数据入口，明确保留 trace、输入字节、输出、Context、runtime build 五项未决合同 |
| LLOscope 接口 | 现有 result + dump → 分析 JSON、摘要和 Viewer HTML；归档与离线导出 | 宿主显式调用；未自动挂接 Controller 完成事件，也不负责远端采集 |
| Kernel Memory 接口 | RSI 结果投影、保留历史的完整快照发布、精确 Context 查询、export/query CLI | 尚未接到下一轮研究输入，不替换 Store，不据导入数据自动晋升 best |
| 执行与调度 | Publication / Intake、预算、持久化队列、阶段回执、固定评估 | 正式真实后端仍为 `colab.v1`；现有真实 runner 围绕旧 MLA decode |

关键源码入口：

- `src/rsi_kernel_agent/workflow/pallaskernels_input.py`：`list_pk_configs`、`select_pk_config`、`freeze_pk_selection`。
- `src/rsi_kernel_agent/workflow/llo_results.py`：`import_result_llo`、`export_compile_attempt`。
- `src/rsi_kernel_agent/memory_projection.py`、`workflow/memory.py`、`memory_history.py`：投影、发布及查询。
- `src/rsi_kernel_agent/workflow/research.py`：冻结研究输入、检索捕获、审查和重放；研究结果不直接成为可执行 Publication。
- `src/rsi_kernel_agent/workflow/execution.py:31`：`backend_id()` 仍把 real 映射到 `colab.v1`。

当前未找到执行桥草案中拟新增的 `method1.py`、`pallaskernels_execution.py`、`pk_runner.py`、`pk_round.py`、`research_history.py`。配合调用点搜索和草案状态，可确认这部分尚未在当前核心源码中落地。

## 历史实验不能混算

| 时段 | 历史记录中的结果 | 应如何理解 |
|---|---|---|
| 2026-11-16 | P3.5 两轮流程 PASS_WITH_LIMITATIONS；稳定端到端收益 NOT_CONFIRMED | 已有真实流程历史，不代表后续新任务完成 |
| 2026-11-20 至 12-02 | A/B/D 设计、CPU 检查、Runtime 丢失与恢复准备 | 新要求的三轮正式优化当时仍未完成 |
| 2026-12-02 | Job 141：共享 TPU 的 MLA decode 基线 | 主会话报告下载并核对了 95 份证据文件 |
| 2026-12-03 | Job 167：K512/K1024/K2048 参数实验 | 当时报告 K2048 单次实验有改善；不等于稳定收益或三条 method |
| 2026-12-03 | 主会话明确核对 Job 141/167 | 未正式接入本轮 Knowledge Search 与 Analyzer 产物链，因此是测量实验，不是完整多方法 RSI 闭环 |
| 2026-12-03 | Job 192：另一目录的 MLA forward/decode 验证 | 与当前 RSI campaign、源码身份分开，不计入本项目正式轮次 |
| 2026-12-07 至 12-09 | 工程整理、诊断、检索、三个接口、离线研究修复 | 软件能力推进；四 kernel 的 method1 统一执行桥仍是草案 |
| 2026-12-11 | 最后主会话追问进度后出现连接失败 | 没有看到该追问之后新增完成结论 |

Job 141/167 的上述内容来自本机历史对话，本次没有重新下载原始实验包或查询远端状态，不能把历史报告提升为今天重新完成的硬件验收。当前 README/status 对这段共享 TPU 历史的呈现不完整，后续交接应保留这一区别。

## 本次核实的验证状态

- 已读取 12 月 9 日完整 RSI 回归日志和结果文件：core 891 通过 / 101 跳过，site 98 通过 / 1 跳过，auxiliary 383 通过，三个套件均 exit 0。这是历史执行结果，本次没有重新运行完整测试。
- 当前 182 个受检文件的 SHA-256 全部匹配该次 `all-identities-after.json`，无缺失或变化。该核对不证明环境、外部依赖和全部数据与当时相同。
- 已读取三接口与检索的联合日志：288 项，286 通过 / 2 跳过。
- PallasKernels 的 `cpu-suite.log` 已出现多处 `F`，日志只进展至约 56% 附近，没有最终汇总。进一步追溯主会话确认：后台任务 `b3xg3na2g` 对应完整 CPU 套件，2026-12-11 10:16 的通知明确为 `stopped`，前会话没有完成记录。日志含 52 个 `F` 标记，但没有对应测试名和堆栈，不能将标记数当作最终失败测试总数，也无法据此判定四个目标必然有真机阻断缺陷。Flex 专项 177 项通过不代表整个 PallasKernels CPU 套件通过。本次未复现或诊断这些失败原因。
- 四目标的保存核对为 Pallas call 数 1 / 1 / 2 / 1；MLA decode 的 prepare + attention 两 call 与历史要求的单 call 资格存在明确差距。本次未重新执行 lowering 或设备测试。
- 当前 57 个核心 Python 文件 AST 解析成功；这只验证语法。

## 当前接续位置

组件和限定接口已经具备较多实现与测试，尚缺统一的四 kernel 执行及结果反馈连接。需要区分单次真机验证与完整 RSI 多轮优化，不能把整份执行桥方案当成任何真机测试的先决条件。

### 再次核对：是否可以开始真机测试

**已有直接进行真机验证的代码入口；尚未确认本轮提交准备完成。**

- 四个独立 TPU 正确性测试均已存在：`PallasKernels/tests/kernels/test_gqa_fwd.py`、`test_mla_fwd.py`、`test_mla_decode.py`、`test_flex_attention.py`。这些入口通过配置和 registry 加载实现、在实际设备运行，并与 CPU reference 比较。
- `PallasKernels/scripts/test_all.py --snapshot` 可收集编译制品；`tools/get_tpu_duration_info.py` 可采集真实 TPU duration/profile。但后者明确按 registry entry 分开测量、排除 public wrapper，且不执行独立正确性检查，不能单独包办完整调用的正式性能验收。
- 单次功能或基线验证无需先实现新的 RSI backend 或 Memory 自动回流。提交前仍需定位与目标相关的 CPU 失败、固定当前源码/config、准备明确的 method1 YAML/上传包与结果归档，并确认登录和资源。
- 本轮四份冻结 selection 各含 261 个文件，重新计算摘要均发现 `pallas_kernels/kernels/registry/flex_attention.py` 已变化，与文档所述后续 scale 修复一致。需要生成新的冻结快照，不能直接使用旧选择身份。
- `.artifacts/four-kernel-readiness-20261209/summary.json` 当前明确为 `execution_ready=false`、`run_created=false`、`kernel_executed=false`。现有客户端说明只确认安装与 API 自检，登录成功和本轮可执行包没有完成证据；本次未查询远端登录、队列或资源状态。
- 四 kernel **正式 RSI 多轮优化**仍需 method1 执行/回执、结果导入及 Memory 到下一轮研究的连接。MLA decode 原两 call 可作为完整语义对照进行测试，但不满足单 call 优化资格。

本次再次核对：RSI 历史验收的 182 份文件仍全部匹配；Flex/registry/duration 历史验收清单的 511 份 PK 文件也全部匹配。它们是今日的源码身份核对，测试通过数仍属于 12 月 9 日的历史运行，本次没有重跑或启动设备。

本次未修改业务代码、提交 Git 或启动 TPU。工作树中的既有改动保留。

周记录未同步：当前 `knowledge-site/content/待办清单/` 不存在；本次只读访问 `127.0.0.1:8765/api/note` 返回连接层 `URLError`，未取得笔记内容及 revision。未沿用历史 401 作为今日状态，未创建替代周清单。
