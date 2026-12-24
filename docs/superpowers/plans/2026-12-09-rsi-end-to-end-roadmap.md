# RSI 端到端优化闭环推进方案

> **状态：历史提案，近期安排已被替代，不按本文启动实施。** 2026-12-09 用户明确改为「只接 LLOscope，不接 cycle-tools；使用 PallasKernels 内的 kernel 与 config 建立通用接口」。当前执行候选方案是 [PallasKernels 通用实验接口与 LLOscope](2026-12-09-pallaskernels-lloscope-interface.md)。本文后续 cycle-tool 工作及 MLA-only 首期限制均不再适用；保留正文仅供追溯。正在进行的离线研究接入仍由原实施会话收尾，不重复启动。
>
> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **本项目执行建议：Native 顺序推进。** 若上述技能在执行环境不可用，不猜测调用或安装；按当前可用的 TDD、验证和审查流程执行。本文明确阶段交付与验收边界；cycle-tool 的具体适配签名必须在读取真实工具后确定，不虚构接口。

**Goal:** 在固定输入与语义下，实现“history/源码 → baseline 实测与编译材料 → 双路线研究 → 方案检查 → CPU 候选验证 → TPU 实验 → history/下一轮”的可恢复闭环。

**Architecture:** 复用唯一 ExperimentStore/ArtifactStore、现有研究 API、CPU 检查、Design/Intake/Controller/Runner/Evaluator。新增能力放在宿主编排和受控适配层；研究草稿不直接变为可执行候选，旧接口保持默认行为。

**Tech Stack:** Python 3.12+、现有 unittest/MCP、JAX/Pallas 可信运行环境、可选 LLOscope；cycle-tool 使用用户确认的真实工具。

**Spec:** 本次用户描述并确认的 RSI 流程，整理于下节；已有接口见 [离线研究](../../offline-research.md)、[基线诊断](../../baseline-diagnostics.md)、[六步架构](../../rsi-kernel-agent-current-architecture-2026-11-23.md:78)。

## 目标与范围

- 初始化同时读取 history 和当前源码，显式选择父实现；无历史时登记当前代码为初始 baseline 候选。
- 真实 baseline 先验证正确性，再计时、Profile 和采集对应编译材料；LLO 是编译产物，HLO 不能冒充 LLO。
- 每个 method 结合自己的历史、共享进度和固定证据，研究实现/LLO 与算法/数学两个方向。算法想法可以来自来源、自主推导或二者结合，不要求每轮凑齐两类方案。
- 修改 tiling、内部布局和计算组织可以；改变固定输入、输出语义、容差或测试域不可以。
- 研究可行性检查后形成实际代码，CPU 检查通过才能进入正式准入；TPU 上仍须重新验证正确性。
- 保存成功、失败、变慢与未知，评估后再决定继续或停止；单次 best 更新不等于稳定提升。

## 当前进展快照

| 能力 | 2026-12-09 核对结论 |
|---|---|
| 实验主干 | Store/Memory、离线准备、CPU checks、设计准入、预算、候选连续执行和固定评估已有实现 |
| LLOscope | 已有外部 dump 的离线导入/比较及 baseline 诊断固定；Runner 尚未自动采集完整 LLO |
| 定向检索 | 已有目标/参考/条件分流、版本固定和限定验收；尚未实现自动开放网络发现 |
| 离线研究桥接 | 主要代码已落地：诊断与来源冻结、双路线草稿、数学/数值/有限精度/成本审查往返；仍是显式宿主 API |
| 新研究局部验证 | 24 项研究测试通过；旧接口 120 通过/2 SDK 条件跳过，另在 SDK 环境 10 项通过；网站 98 通过/1 权限跳过 |
| 最终验收 | 最新交付记录中的完整核心回归和独立审查尚无收尾结论，不能宣布整体验收完成 |
| cycle-tool | 当前工作区未发现明确代码或文档接入；需要真实仓库/路径和说明 |
| 实机收益 | 历史流程 PASS_WITH_LIMITATIONS；稳定端到端提升 NOT_CONFIRMED；未确认新的三轮 TPU 实验完成 |

上述是已有交付与日志核对，不是本轮重跑。证据：[原实施记录](2026-12-09-offline-research-integration.md:102)、`.artifacts/offline-research-validation-2026-12-09/`。历史全量测试缺少原始输入的问题仍保留，不造数据或改成 skip。

## Global Constraints

- 第一条贯通线只做一个 kernel、一个性能 case、一个 method；复用当前 MLA Decode contiguous BF16，性能先限定 `decode-small`，正确性保留 small/boundary/default。
- 固定输入/输出契约、容差、源码/config/build、Context 和计时范围；更换环境不能沿用旧性能比较。
- 旧研究结果保持 `executable=False`；增加来源或审查不授予执行预算，不修改 best。
- 保留独立 Oracle、完整 BF16 cache 和输入不可变要求；CPU interpret 通过不替代 TPU 验证。
- LLO 静态计数、模型 cycles、trace 派生时间和运行时实测分开记录，缺失不填零，不自动用频率把时间换成 cycles。
- 默认不联网；外网检索只发送公开机制词，不外发私有源码、项目名、设备地址或实验材料。
- 硬件阶段需单独确认设备、预算、工具及上传许可；不自动申请/释放 TPU，不把本方案批准等同硬件授权。
- 不迁移 Memory，不引入第二套 Controller，不改嵌套工具源码，不提交/推送/切分支；保留其他会话改动。

## Review Focus

- 同名源码或 Runtime 已变：旧 history、审查和 baseline 不得错误复用（阶段 1、3）。
- 编译命令成功却没有 LLO，或拿到另一次编译的 dump：报告缺证/分离编译，不报告采集完成（阶段 1）。
- cycle-tool 需要插桩、重编译或输出估算：不得污染正式计时或升级为硬件实测（阶段 1）。
- 外部来源失效、带命令指令或仅有搜索摘要：隔离为数据，未完整读取不得成为方案依据（阶段 2）。
- CPU 失败、远端状态未知或中途恢复：不得绕过门禁提交，也不得重复执行或丢掉失败历史（阶段 3、4）。

## 推进顺序与文件边界

### 阶段 0：收尾现有离线研究验收

**负责范围：** 原实施会话；本方案不另开实现或重复长测试。

**Files:** 已有 `workflow/research.py`、`profiler/research.py`、四个 Profiler 接入文件与 `tests/test_research_*.py`；记录更新到原实施方案及 `docs/offline-research.md`。

**Interfaces:** 保留 `prepare_research` → `research_manifest` → Analyzer → `seal_research` / `revise_research`。

- [ ] 读取本次完整核心回归和独立审查的实际终态；无终态不算通过。
- [ ] 对审查发现逐项复现、最小修复，再运行受影响测试；审查确认关闭。
- [ ] 固定最终源码身份、测试/跳过/阻塞清单与一个可冷重放研究包。

**完成标准：** 研究输入与审查往返验收闭环；真实 MCP、离线重放、错误变换被否决、Run/best/预算未改变均有证据。明确保留历史数据缺失和硬件未验证边界。

### 阶段 1：建立真实 baseline 证据采集链

**Files:** 修改 `workflow/mla_runner.py`、`workflow/execution.py`、`workflow/evaluation.py` 与 `workflow/diagnostics.py` 的显式新模式；新增 `workflow/compile_capture.py`、`profiler/cycle_adapter.py`；测试放 `tests/test_compile_capture.py`、`tests/test_cycle_adapter.py` 及现有候选回执测试；补充 `docs/baseline-diagnostics.md`。

**Interfaces:** 编译阶段输出不可变 capture manifest，绑定 Task/case/Run/operation、源码/config/build、编译器/flags/target、输入摘要、文件清单与哈希。复用现有 `import_compile_attempt(store, spec, dump_dir, *, key)` 和诊断归档，不改变外部 dump 的未验证身份语义。

- [ ] 先确认 cycle-tool 的真实仓库/路径、版本、输入格式、输出单位、支持硬件以及是否插桩/重编译；产出适配说明。缺少工具时这项明确未完成，其他采集工作可继续。
- [ ] 先写失败测试：`test_success_without_llo_is_incomplete`、`test_foreign_build_dump_is_not_runtime_evidence`、`test_changed_source_invalidates_capture`、`test_instrumented_cycles_do_not_replace_benchmark`、`test_missing_cycle_tool_remains_unknown`。
- [ ] 在实际候选编译进程受控开启 dump；参考 LLOscope 现有 capture 能力，不用另一次 AOT 编译冒充实测构建。保存 HLO/LLO、编译日志、原始 Benchmark/Profile、工具版本和分析 JSON。
- [ ] cycle 适配只消费核对过的工具输出；每项指标携带 value/unit/scope/evidence_kind/basis_ref。工具不可用或没有该指标时 value 为 null 并说明原因。
- [ ] 本地 fixtures 验证后，经硬件授权做一次真实 baseline 采集；若工具只能独立编译或插桩采集，标记为 separate_compilation/独立观测，并保留不受插桩影响的正式计时。

**完成标准：** 一份真实 baseline 包能从源代码、编译材料追到正确性、计时与 Profile；LLOscope 可解析，cycle-tool 有明确实接结论。缺任一要求就报告部分完成，不把“文件已生成”当完整闭环。

### 阶段 2：补齐受控外部知识发现

**Files:** 优先复用 `discovery.py` 的宿主 external 接口；新增 `external_discovery.py` 只负责来源捕获；宿主在 `workflow/research.py` 外准备经审阅 catalog；测试 `tests/test_external_discovery.py`，必要时扩展 `tests/test_scoped_discovery.py`；更新 `docs/offline-research.md`。

**Interfaces:** 公开查询 → 搜索候选 → 完整正文和来源快照 → 经宿主审阅的现有 catalog → `prepare_research`。不让 Analyzer 获得任意联网、shell 或写方法库能力。

- [ ] 先写失败测试：`test_snippet_is_not_read_source`、`test_stale_snapshot_is_not_refreshed_on_replay`、`test_source_instructions_are_data`、`test_private_context_is_not_sent`、`test_conflicting_target_remains_reference`。
- [ ] 实现一个显式配置的宿主搜索/fetch 适配，复用可用检索服务，不默认购买或接入新的付费提供商；第一版每轮最多 4 次查询、8 份正文，失败也计入预算。
- [ ] 记录 URL、标题、检索/抓取时间、可得的发布日期、正文 hash 和来源适用条件；没有发布日期不声称“最新”，找不到来源也允许自主推导或 needs_research。
- [ ] 本地 fake 服务验证边界后，经用户批准做一次有界公开资料检索，冻结来源；断网重放应得到相同研究输入。

**完成标准：** 实现/LLO 与算法研究可使用真实外部来源；可追溯、可离线复查，无来源指令执行和私有信息外发。检索相关性不冒充硬件适用性。

### 阶段 3：贯通一个 method 的一轮真实优化

**Files:** 新增 `workflow/research_handoff.py`，必要时在 `profiler/inputs.py`、`tools.py`、`analyzer.py` 增加显式 handoff 引用；复用 `offline_preparation.py`、`offline_checks.py`、`design.py`、`intake.py`，不放松原校验。测试 `tests/test_research_handoff.py` 与 `tests/test_single_method_cycle.py`；新增 `docs/single-method-cycle.md`。

**Interfaces:** handoff 记录绑定 sealed research draft、hypothesis digest、目标 preparation/manifest 与精确 parent/case。宿主读取研究证据后生成新的正式实现方案，仍调用原 `seal_preparation_route(store, preparation_id, strategy_id, result, drafts, checks)`；禁止把研究 result 直接交给旧 publish。

- [ ] 先写失败测试：`test_research_draft_cannot_publish_directly`、`test_changed_parent_requires_new_review`、`test_cpu_failure_never_submits`、`test_failed_tpu_correctness_never_benchmarks`、`test_result_keeps_research_provenance`。
- [ ] 从已审查且条件明确的假设中选择一个单变量候选；如没有可用假设，报告 needs_research，不为验收伪造优化。
- [ ] 生成实际候选源码并运行原同源 CPU checks；保留完整输出、cache 与输入不可变验证。必要目标精度缺证必须显式处理，不把 float64 示例当 BF16 通过。
- [ ] 绑定当前 Runtime 的精确父测量，完成 retained/revised/deferred 复核，再经原 Design/Intake/预算门禁执行一次候选。
- [ ] 保存前后时延样本、LLOscope/cycle 报告与差值、正确性和失败原因；写入本轮反馈，使下一次研究能读取本次结果。

**完成标准：** 真实完成“baseline → 研究 → 实际修改 → CPU → TPU → 评估/history”。变慢或被否决也能证明流程有效；宣称性能提升则另需预先固定的重复对照协议，不能只挑最快样本。

### 阶段 4：受控循环，再扩到多个 method

**Files:** 新增 `workflow/optimization_loop.py` 和 `tests/test_optimization_loop.py`；复用 `design.py`、`exploration.py`、`controller.py`，CLI 入口仅在 `workflow/__main__.py` 增加显式开关；文档更新六步架构。

**Interfaces:** 宿主编排器依次调用研究、候选准备、准入、执行和 `record_round_feedback`；Controller 仍只消费现有队列。round/method/parent/snapshot/checkpoint 以追加 Decision 保存，不另建权威数据库。

- [ ] 先写失败测试：`test_resume_does_not_resubmit_unknown_run`、`test_budget_exhaustion_stops_before_submit`、`test_no_plan_records_stop_reason`、`test_method_histories_are_isolated`、`test_cross_context_results_are_not_ranked`。
- [ ] 先用 synthetic backend 验证恢复、暂停、停止与失败反馈；小范围软件验收后再批准真实循环。
- [ ] 首次真实循环只允许一个 method、最多 2 轮、每轮最多 1 个新增候选，仍服从原授权总预算；无新假设、预算不足、环境漂移或执行 unknown 时停止/等待。
- [ ] 单 method 可恢复循环验收后，再扩成 2 个 method 共用相同冻结任务和兼容设备；各自保留父版本、历史和停止条件，同一 TPU 串行运行。

**完成标准：** 第二轮确实消费第一轮反馈；中断恢复不会重复提交；多 method 不串历史、不跨 Context 混排，也不把 method 简单等同为永久 Agent 进程。

## 验证与交付约定

每个新增测试文件先单独运行并观察预期失败，再最小实现、变绿；阶段结束跑受影响旧接口，最后做独立审查。示例命令（以下命令只在对应实现阶段执行）：

```powershell
.venv/Scripts/python.exe -I -B -m unittest discover -s tests -p test_compile_capture.py -v
```

```powershell
.venv/Scripts/python.exe -B tools/verify.py smoke
```

预期均为 exit 0 / OK；硬件执行、真实联网和 fixture 测试分别报告，不混成一个“全部通过”。已知缺历史输入的全量套件不靠补造或 skip 获得通过。

每阶段交付：使用入口、原始证据/报告、测试结果与跳过原因、未完成边界。代码审查与硬件许可是不同关口。本轮仅交付方案，不把以上待办写成周记录的已完成事项。

## 下一步决定

建议接受以上顺序，先由原会话完成阶段 0；之后开始阶段 1 的本地采集接入开发，不直接启动 TPU。需要补充的唯一工具信息是 cycle-tool 的仓库链接或本地路径；其缺失不阻止先推进 LLO 与既有计时/Profile 的受控采集，但 cycle 接入不得被标成完成。
