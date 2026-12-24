# PallasKernels 通用实验接口与 LLOscope Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **状态：2026-12-09 方案修订，通用接口待批准实施。** 本期由 RSI 统一接入 LLOscope，不另建 cycle-tool 或 LLO Viewer 适配器；优化对象是本地 `PallasKernels/` 的 kernel，配置也以该仓库为准。用户随后要求更新已集成两者的新版 LLOscope，本地源码已快进到 `d9f4c33a7f8ebcd81aa9e1c22c7adb67ed39f3aa`（包版本 `0.3.1`）；新版内置 Viewer，cycle 估算为显式可选能力，默认不开启。本方案替代此前围绕 MLA、独立接 cycle-tool 的近期安排。建议 Native 顺序实施；上述技能若不可用，不猜测调用，使用当前可用的 TDD/验证流程。本文不授权硬件运行、上传、提交或推送。

**Goal:** 让 RSI 通过同一个 config 驱动的接口发现、检查、编译分析和运行 PallasKernels 的全部注册 kernel，而不为每个 kernel 新写一套 RSI runner 或复制 YAML。

**Architecture:** PallasKernels 提供 kernel/config/registry/input/reference/trace，RSI 的显式 `pallaskernels.v1` provider 负责冻结身份、实验流程和结果归档，LLOscope 负责编译材料分析。旧 MLA 路径保持兼容；通用路径不冒用 MLA 的固定输入、cache 输出、容差或单设备假设。

**Tech Stack:** RSI Python 3.12+ 与现有 Store/ArtifactStore/unittest；PallasKernels 的 KernelSpec、JAX 0.8.1 与参考实现；LLOscope 现有 config inspect/capture/load/diff。JAX/libtpu 放在显式选择的执行环境，不导入 RSI 无依赖宿主。

**Spec:** 用户本轮需求，具体范围见下节；依据 [PK 接入契约](../../../PallasKernels/context/kernel-contracts.md)、[正确性与 IR](../../../PallasKernels/context/correctness.md)、[LLOscope 配置入口](../../../lloscope/docs/pallaskernels-registry.md)及 [RSI 诊断接口](../../baseline-diagnostics.md)。

## 1. 本期范围与源码事实

### 覆盖范围

- 全部 production `kernels` 和 `presilicon_ops`，全部自带 YAML；新增配置自动进入枚举，不维护手写 kernel 白名单。
- 同一 kernel 可有多个 config；一个 config 可以有多个 trace，一个 trace 可以含多个 TPU custom call。三者不能合并成一个名字。
- 统一入口支持 `describe`、`cpu_check`、`inspect`、`run` 和 `diff`；是否能成功取决于配置、工具链和设备，不能承诺任何环境都能执行所有配置。
- `run` 默认以注册表命名 trace 为实验边界；public wrapper 是显式另一种 scope，需要真实输入及参考契约。不得把 trace 时延之和写成整个 public call 时延。
- 全量覆盖是最终验收目标；代表性配置只用于分阶段排错，不代替全部配置矩阵。
- 本期不另接 cycle-tools，不另建 Viewer；统一复用新版 LLOscope。内置 Viewer 随离线报告交付；cycle 估算默认不启用，仅在显式指定 profile、执行环境已安装受控版本 `cycle-analyzer` 时透传，并作为模型证据保存。外网搜索扩展、无人值守多轮调优或具体 kernel 优化不在本期。

### 2026-12-09 静态核对结果

| 内容 | 结果/现有入口 |
|---|---|
| production | 50 个注册实现，120 份配置 |
| presilicon | 21 个不同注册实现，32 份配置 |
| 全部 YAML | 152 份；均能对应注册实现，每个注册实现都有配置 |
| 配置 | `KernelSpec`、`load_kernel_config(name, overrides=None, *, config_dir=None)` |
| 构造 runner | production `get_kernel(name, cfg)`；presilicon `get_presilicon_op(name, cfg)` |
| 输入与参考 | `make_inputs(rng)`、`reference_functions()`；部分实现有 `make_public_inputs(rng)` |
| 编译接口 | `pallas_trace_args()` 返回 `(name, fn, avals, static_kwargs)` |
| TPU 通用工具 | `tools/tpu_duration_runtime.py:prepare_entry`、`tools/get_tpu_duration_info.py:run_config`，后者明确只测 registry entries |
| LLOscope | 当前 checkout `d9f4c33`，包版本 `0.3.1`；`inspect --config` 按 registry trace 编译，支持可选 `--cycle-tool <profile>`；离线 HTML 内置固定版本 LLO Viewer |
| cycle 估算 | `cycle-analyzer` 是独立可选依赖，当前 RSI 环境未安装；逐编译入口分析 JAXPR，归档到 `manifest.modules[trace].cycle_tool`，离线读取到 `report.provenance.cycle_tool`，不是单个 LLO call 的实测周期 |
| Viewer | 包内 `upstream-llo-viewer.html` 固定到上游 `c654a49251a76661df4f45697679dab35af2aa22`；生成/阅读报告无需另起 Viewer 服务或下载子模块 |
| RSI 限制 | MLA 专用执行路径仍存在；离线 LLO 适配已另行扩展为接受 0.2.0/0.3.1、schema 3，支持 result 关联与 Viewer HTML 归档。通用 PK runner 与实际编译采集尚未实施，不能以离线适配代替它们 |

数量来自 AST 与配置键静态盘点，不是运行、正确性或编译通过数。历史 LLOscope 矩阵属于旧 PK 提交，不能套用到本次 checkout。

## Global Constraints

- 保留 config-bound registry 路径；不绕过 runner 直接猜测 kernel 函数签名。
- YAML 是唯一配置源。归档原文和解析后配置；RSI 补充执行协议，不重新维护 shape/tiling 表。哈希使用完整内容摘要，不只用 `KernelSpec.config_hash()` 的 16 字符前缀。
- 初始任务可以选择任意合法配置；同一任务比较中固定 shape/dtype/seed、输入字节、语义 params、输出规则、容差和设备条件。tiling 可调整；算法/实现 params 必须经显式审查后列入可变项，不默认允许修改全部 params。
- baseline 的输入生成器、参考实现和比较策略独立冻结。候选源码不得通过修改参考函数、输入生成器或 tolerance 给自己放行；单靠相同 seed 不证明输入相同。
- 参考结果在 CPU 上生成与候选在 CPU 上执行是两回事。没有 interpret 能力的 kernel 报 `unsupported`，不得以 reference 结果冒充候选通过，也不静默绕过原 CPU 准入门槛。
- 不改变输入/输出语义；通用比较支持 PyTree、整型精确比较及浮点容差。cache/状态输出沿用明确契约，没有契约时先补适配，不猜输出规则。
- Linux x86-64/WSL2 才执行 TPU AOT 编译；Windows 宿主先做编排、静态检查和离线读取。PK 执行器与 RSI 宿主可使用不同的明确解释器，不擅自升级依赖。
- 设备数量、mesh 和物理 topology 不互相猜测；不把多设备配置缩成单设备。设备不足报告 blocked。
- 每个配置独立进程、同一 TPU 串行；CPU-only 子进程明确 `JAX_PLATFORMS=cpu`。批量运行要明确选择和预算，不因为 list-all 就执行全部。
- LLOscope `inspect` 的 AOT 编译证据与真实运行分开；只有实际运行的编译进程及回执能建立 runtime capture 关联。静态 counts 不是运行 cycles。`cycle_tool` 的数值标为 `model_predicted`、scope 为整个编译入口，保留 profile/版本/model/hardware/source/bound_controls/JAXPR 摘要；分类可重叠，不求和冒充总数，不换算为实测延迟。
- cycle wheel 缺失、模型不支持或控制值不完整时保留 warnings/reason；不能把缺数补零，也不能将独立诊断 trace 当作修改过的正式编译入口。Viewer 是静态证据可视化，地址轴、DMA 间距与 VMEM reference span 不冒充运行时间或实际内存峰值。HTML 含完整 LLO，默认只在本地归档，不自动外发。
- 旧 MLA、manifest、Oracle 和预算门禁不放松；新契约显式版本化。失败/未知/部分 LLO 保存原始原因，不补造通过。
- PallasKernels 的 `tools/`、`benchmarks/` 不在 wheel 包内：复用时固定 checkout 工具及依赖摘要，不依赖偶然的 `sys.path` 或声称只装 wheel 就有这些工具。

## Review Focus

- config 名不同于 `cfg.kernel`，或同名同时出现在两个 registry：解析正确实现；歧义拒绝，不试错式吞异常（Task 1）。
- trace、参考及输入组不一一对应，或 wrapper 额外加工输入：显式配对，不 zip 截断、不把 wrapper 当 trace（Task 2）。
- 候选修改 config/输入/参考，或驻留 JAX 进程混入另一版本模块：隔离并拒绝复用旧证据（Task 2、4）。
- 多设备、预硅方言、没有 CPU interpret 或缺独立 LLO：明确 capability/status 和原因，不计成功，不改原始配置求通过（Task 2、3）。
- 部分批次失败或运行中断：保留每项证据，unknown 不重复提交，恢复不重跑已确认项目（Task 4）。

## 2. 接口与实验单位

拟新增 CLI（尚未实现，不是现在可以运行的命令）：

| 命令 | 作用 |
|---|---|
| `rsi-workflow pk-list --repo <PK>` | 全量发现 config、实现及 registry 分类，不运行 kernel |
| `rsi-workflow pk-describe --repo <PK> --config <name-or-yaml>` | 在受控环境查询 trace、输入/输出、设备需求及执行能力 |
| `rsi-workflow pk-inspect --spec <json> --out <new-dir>` | 调用 LLOscope 编译分析，保存全部 trace 的材料 |
| `rsi-workflow pk-run --spec <json> --runtime-config <json>` | 经过授权及准入后执行配置，生成逐 trace 正确性、计时与 Profile |
| `rsi-workflow pk-diff --before <capture-id> --after <capture-id>` | 核对同任务/输入/scope/环境后比较，不跨 scope 计算加速比 |

统一输入 `KernelSelection` 为 JSON：`schema_version=1, repo, package=auto|kernels|presilicon_ops, config, overrides, scope=registry_trace|public_call, traces=all|[name], topology`。运行前由宿主冻结为 artifact；baseline 与 candidate 另外携带 source/config/build、输入和参考摘要。

最小实验单位是 **固定问题 + 配置 + scope + trace**。一个 trace 内多个 custom call 仍是一次被测调用，LLOscope 按 call 分析但不拆分成虚假的独立实测。history/best 按此单位及 Context 分开；config 级报告汇总覆盖，不强行汇总不同 trace 的时延。

宿主 API（纯 JSON 出入；JAX 对象只在执行器内）：

- `list_configs(repo: Path) -> list[dict]`
- `describe_selection(selection: dict, *, worker_python: Path) -> dict`
- `prepare_pk_baseline(store, selection: dict, execution: dict, *, key: str) -> dict`
- `inspect_pk_config(store, selection_id: str, *, worker_python: Path, key: str, cycle_tool: str | None = None) -> Decision`

结果明确区分 catalog coverage、CPU reference、CPU candidate、TPU correctness、benchmark、profile、LLO coverage、cycle model 和 Viewer report；每项采用 `not_run/passed/failed/unsupported/blocked/partial/unknown` 中适用状态及原因，不只返回一个 success。cycle model 的 `passed` 只表示成功生成并校验模型记录，不代表 TPU 正确性或性能通过。

## 3. 文件分工

| 文件 | 职责 |
|---|---|
| 新 `src/rsi_kernel_agent/providers/__init__.py` | 可信 provider 分派，不接受任意动态模块名 |
| 新 `providers/pallaskernels.py` | config 发现、执行器探测、selection 冻结 |
| 新 `providers/pallaskernels_contracts.py` | 工作负载/配置漂移、scope、输入/输出及能力契约校验 |
| 新 `workflow/pallaskernels_runner.py` | 通用候选阶段执行器；使用 PK registry 与固定参考 |
| 新 `workflow/pallaskernels_baseline.py` | 将 selection、参考与输入包转为既有 Store 实体 |
| 新 `workflow/pallaskernels_llo.py` | 调用 LLOscope 既有入口、归档内置 Viewer 报告、按显式选项透传 cycle profile、关联诊断 |
| 修改 `profiler/lloscope_adapter.py`、`tests/test_diagnostic_lloscope.py` | 新旧 SDK 版本兼容验收、逐入口 cycle 模型证据与文件摘要校验；旧归档可重放，不自动升级可信度 |
| 修改 `workflow/__main__.py`、`offline_checks.py`、`real_protocol.py`、`execution.py`、`evaluation.py` | 版本化 provider/回执分派；旧 MLA 分支原样兼容 |
| 修改 `workflow/diagnostics.py`、`profiler/diagnostic_contracts.py` | 新 trace scope 与受控编译采集关联；旧 dump 不升级身份 |
| 按矩阵证据最小补充 PK `registry/base.py` 和具体 runner | 只补执行 case 映射/interpret 能力，不重写算法或复制配置 |
| 新 `tests/test_pk_catalog.py`、`test_pk_runner.py`、`test_pk_lloscope.py`、`test_pk_workflow.py` | 分别覆盖发现、执行、编译分析与集成 |
| 新 `docs/pallaskernels-interface.md` | 环境、接口、配置覆盖矩阵和真实验收边界 |

## 4. 实施任务

### Task 1：全量 catalog 与 config 驱动选择

**Interfaces:** 实现 `list_configs`、`describe_selection`；输出下一步消费的固定 selection、registry/trace 元数据和 capability。

- [ ] 写失败测试：`test_config_alias_uses_kernel_field`、`test_both_registries_are_discovered`、`test_ambiguous_or_unknown_kernel_is_rejected`、`test_new_yaml_is_discovered_without_rsi_edits`、`test_shape_seed_and_tolerance_changes_are_not_tiling_overrides`。断言 catalog 不触发 JAX/TPU，原 YAML 字节不变。
- [ ] 运行 `test_pk_catalog.py`，确认因缺少新接口而失败；不以网络/依赖失败当作预期红灯。
- [ ] 实现上述两个 API，config 路径固定到批准目录；执行器调用 PK loader/registry，捕获实际导入路径、版本、配置字段和全部 trace，避免加载另一份已安装 PK。
- [ ] 运行测试变绿，输出当前全部 152 份配置的发现矩阵。统计来自实际枚举，不在实现中硬编码 152/71。

### Task 2：通用执行 case 与 CPU/TPU 检查

**Interfaces:** 新 runner 提供现有 Worker 所需的 `CandidateRun` 构造/`run_stage` 接口，但内部使用 `pallaskernels.v1` workload。`prepare_pk_baseline` 输出既有 baseline job 与 artifact refs，不提交设备任务。

- [ ] 写失败测试：多 trace 全覆盖、PyTree/整型输出、trace/reference/input 配对、public/trace scope 混用拒绝、多设备不降级、候选不能替换输入/Oracle、没有 interpret 不能伪装通过、fresh device copy 能发现输入修改。
- [ ] 运行 `test_pk_runner.py` 红灯；实现最小默认配对，只接受明确一一对应的 registry case。存在接口差异时在 PK owning runner 补配对，不在 RSI 填 kernel-name 分支。
- [ ] 如需补 PK 契约，新增 `KernelRunner.execution_cases(rng)`，返回 `KernelExecutionCase(name, scope, trace, inputs, reference_fn, reference_kwargs, comparison, interpret_overrides)`。默认从已有方法组合并校验；特殊 case 显式 override。`interpret_overrides=None` 表示不支持候选 CPU 执行；只支持 reference 不等于 candidate 支持。描述/枚举阶段不生成大数组。
- [ ] 冻结 baseline/reference 的独立源码包与输入制品；候选进程只加载被选候选。复用 `tpu_duration_runtime.prepare_entry` 的真实 sharding 绑定；同步 benchmark 与 Profile 分开，真实进程内编译对象用于后续阶段，不重复编译冒充同一 executable。
- [ ] 用 fake backend 测全阶段顺序/失败停止；在可用 CPU 环境验证参考和实际 interpret 能力。遍历全部配置记录缺口，接口配对缺陷必须补齐；工具链/硬件不支持则保留明确阻塞，不删除条目。

**范围约束：** 当前 `matmul` wrapper 没有 interpret 参数，不能假定所有 `runner(..., interpret_mode=True)` 都可用。要完成该类候选 CPU 门禁，按 PK 自有契约补透传及测试；在此之前不启用优化候选执行。合法基线与候选准入分开，不以放宽通用门禁解决。

### Task 3：复用 LLOscope 的 YAML 接入与采集

**Interfaces:** `inspect_pk_config(...) -> Decision` 保存 config/源码/工具版本、trace/call 清单、HLO/LLO 和报告；已有 `import_compile_attempt` / `compare_compile_attempts` 继续负责归档与静态比较。接口私有 API 通过固定工具版本隔离，优先调用现有 CLI。

- [ ] 写失败测试：多 trace 多 call 保留、空/部分 LLO 不报完整、AOT 不伪装 runtime、跨 shape/输入/scope 拒绝 diff、错源码/错配置不能引用旧报告、同一输出目录不覆盖、编译失败保留日志；另覆盖新版 SDK 版本门禁、cycle 缺依赖不伪成功、入口级估算不下放到 call、模型/JAXPR 变化不复用旧比较、Viewer 离线资源及源码摘要。
- [ ] 运行 `test_pk_lloscope.py` 红灯；实现对 `lloscope inspect --config` 的受控子进程调用，显式传解析后配置快照与 topology，不重写其 Pallas registry compiler。复用已实现的 0.2.0/0.3.1 离线适配与版本化重放；保留旧报告和原验收环境，不把相同 schema 号当成充分兼容证明。
- [ ] 归档新版 `report.html`、`evidence.json`、dump 与编译日志，保留内置 Viewer 的版本及内容摘要。给 `inspect_pk_config` 增加显式可选 `cycle_tool: str | None = None` 参数，映射 LLOscope 的同名 CLI 选项；作为分析配置单独冻结，不改问题输入。启用时校验 `cycle-tool.jaxpr.txt` 路径/摘要并保存全部入口的估算或原因，离线 load/diff 不重新调用 cycle SDK。
- [ ] 真实运行模式用 LLOscope capture 的 passthrough 能力或等价受控环境配置包围 **Task 2 的实际编译进程**。按 trace 划分新增文件、保存过程回执；不能拿另一次 inspect 结果宣称是实际运行的 executable 证据。
- [ ] 先用已有 fixtures 验证导入/diff，再在批准的 Linux/WSL 编译环境按全配置矩阵顺序采集；不改原 YAML 求通过。记录 compiler rejection、timeout、partial、完整等实际结果。

**完成标准：** 任意 config 都能通过同一接口请求编译分析，全部 trace/call 有可追溯结果或明确失败，离线报告带内置 Viewer；显式启用的 cycle 估算有入口级模型证据或明确缺失原因。“支持接口”不等于“所有原样配置在该编译器上都成功”。RSI 不独立接 cycle-tools，也不把上游功能存在等同本地已实际运行。

### Task 4：接回 RSI 并完成全覆盖验收

**Interfaces:** 既有 Store → baseline/诊断 → Analyzer 研究保持唯一事实源；正式候选仍经过 preparation、CPU checks、design_complete、Intake 和预算。新 provider 显式分派，不直接将 research draft 发布。

- [ ] 写 `test_pk_workflow.py`：非 MLA config 可准备任务；provider 不匹配拒绝；CPU 失败不提交；编译/TPU 正确性失败不进入计时；unknown 恢复不重发；旧 MLA 和旧 manifest 行为不变。
- [ ] 实现 CLI 与 provider 分派，必要处使用新契约 revision，拒绝随意追加旧严格 schema；移除新路径对 MLA 入口、两输出及固定 tolerance 的依赖，不修改旧分支语义。
- [ ] 用代表性单 trace、多个调用/trace、presilicon、多设备配置先验证路径；随后遍历全 catalog，逐配置报告运行/编译/CPU 能力矩阵。覆盖清单不得只剩代表案例。
- [ ] 经单独设备与预算授权，按配置资源需求分组串行做真实正确性/计时/Profile/LLO 验证；当前设备无法覆盖的行保持 blocked。最终报告分别列“全量可发现”“接口可适配”“已实测通过”，不合并百分比。
- [ ] 做旧 RSI 回归、受影响 PK CPU-only 测试与独立审查；交付命令文档和从 config 到 baseline/diagnostic/history 的实例。无硬件时交付软件结果并明确留下硬件验收，不能宣布端到端全完成。

## 5. 验证命令与交付边界

新增 unittest 按任务先红后绿。例如（实施时才运行）：

```powershell
.venv/Scripts/python.exe -I -B -m unittest discover -s tests -p test_pk_catalog.py -v
```

```powershell
.venv/Scripts/python.exe -B tools/verify.py smoke
```

预期 exit 0 / OK。PK 若改 registry/config/interpret，按其 `AGENTS.md` 运行相应 CPU-only pytest 和 config validator；这些不代表 TPU 通过。既有历史缺输入问题不靠伪造或 skip 解决。

交付物：通用接口、版本化 protocol/输入输出说明、全量配置覆盖矩阵、LLOscope 原始文件及含 Viewer 的离线报告、可选 cycle 模型证据及缺失原因、测试与审查记录。规划时未修改 PallasKernels 或 RSI 生产逻辑；随后仅按用户追加要求更新上游 LLOscope、实施已有 result/dump 的离线适配。通用接口仍按本方案单独实施；若需要上游契约补充，只改明确归属文件，不做仓库重构。

## 2026-12-09 LLOscope 更新验证（非接口实施）

- 本地 LLOscope 从 `762e467` 快进 5 个提交到 `d9f4c33a7f8ebcd81aa9e1c22c7adb67ed39f3aa`，与本次 fetch 的 `origin/main` 一致，工作树干净。
- 在独立 `.artifacts/lloscope-update-2026-12-09/venv` 安装本地构建的 `lloscope==0.3.1`；未覆盖原 `0.2.0` 验收环境。
- 新版 cycle、Viewer、scan 和输入元数据相关测试：21 通过、2 因缺 JAX 跳过。cycle 测试使用替身 SDK，不代表真实 `cycle-analyzer` 已运行。
- 使用随仓 `libtpu_0.0.48/pallas` fixture 生成 HTML/JSON，确认内置 Viewer 与 timeline 存在。未做浏览器交互、AOT 编译或 TPU 验证。
- 更新上游时，原 RSI 适配器探测报 `Unsupported LLOscope version`；这条历史结果见[更新验证记录](../../../.artifacts/lloscope-update-2026-12-09/verification.json)。随后按用户要求实施了 [Result → LLOscope 离线适配](2026-12-09-result-lloscope-adapter.md)：支持新旧 SDK、直接 load 已有 dump、归档 Viewer 报告与原 cycle 记录。该工作不执行本方案的通用 PK runner、inspect 编译或 TPU 验收。
- 周记录未同步：本地周清单目录缺失，知识库 API 返回 HTTP 401；未绕过认证或创建替代清单。

## 下一步

推荐 Native 顺序实施：**全量 catalog/config 入口 → 通用执行与检查 → 新版 LLOscope 兼容接入 → RSI 集成及全矩阵验收**。现有离线研究接入先由原会话收尾，本方案不重复它的工作。不再另找独立 cycle-tool 适配路径，也不把开发范围限定为 MLA。
