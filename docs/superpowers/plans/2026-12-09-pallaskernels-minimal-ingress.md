# PallasKernels → RSI 最小输入接口 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **状态：2026-12-09，最小输入 API 已实现，38项入口测试与定向审查已完成；完整项目回归已运行但未通过。** 用户已批准契约、Native实施及仅安装PyYAML，项目 `.venv`新增PyYAML 6.0.4（未升级其他依赖）。真实目录152份配置的元数据解析、单case冻结及重放通过；不代表kernel编译/正确性/性能通过。全仓失败详情见§6，不改判为通过；未实现runner、执行JAX/TPU、提交或切换分支。

**Goal:** 用一个薄的输入适配，枚举和选择 PallasKernels 配置，冻结可证实的源码/config/问题约束，为既有 RSI 实验身份提供输入，不提前生成实验结果。

**Architecture:** 对外只有三个接口：**PallasKernels = kernel/config/输入参考及执行能力；LLOscope = 分析；Kernel Memory = 历史读取与实验记录**。RSI 内部负责研究、检查和编排，复用现有 ExperimentStore/ArtifactStore 及 `workflow_result.v1`，不建设 provider 平台，不创建第二套权威 result/store。本文只收敛第一个接口的入口，不重复另两个接口的实现。

**Tech Stack:** RSI 的 Python 3.12+、标准库、既有内容寻址制品；显式指定的元数据解释器及 PK 自有 loader/PyYAML。这个切片不需要 JAX；不改变 RSI 当前 `dependencies = []`。

**Spec:** [原通用方案](2026-12-09-pallaskernels-lloscope-interface.md)的配置选择与身份部分、[PK 接入契约](../../../PallasKernels/context/kernel-contracts.md)，以及用户明确的“三个接口，剩下是组件检查”边界。原方案的通用 runner、硬件矩阵和 CLI 全套不随本文获批。

## Global Constraints

- 最终覆盖 production `kernels` 与 `presilicon_ops` 的配置，不限制为 MLA；分阶段接入不是缩减最终范围。
- PallasKernels 是唯一配置、registry、输入生成和参考语义来源；不复制一份 YAML/shape 表，不在 RSI 重写 kernel-name 分派逻辑。
- 目录及 AST 盘点、元数据解析、候选正确性、编译成功、实测性能分别记账；发现数不得称为通过数。
- 初始选择可以是任意合法配置；进入同一比较任务后，问题、输入、参考、输出规则、容差、scope 与设备条件固定。调优权限由冻结策略决定，不能由候选自行扩张。
- CPU reference、候选 CPU interpret、TPU 编译和实测是不同能力；没有证据就未知，不用 reference 成功替代候选成功。
- 文档阶段只写本文；用户随后明确启动 Native 实施，允许新增 `workflow/pallaskernels_input.py`、`tests/test_pk_ingress.py`并更新本文记录；本地验证证据仅写入忽略目录 `.artifacts/pk-ingress-validation-2026-12-09/`。不修改原大方案、Memory 方案、LLOscope、研究代码或周记录；不把计划写成已完成事项。

## Review Focus

- 配置别名、重复 registry 项及未来动态注册：静态可确认的才解析，冲突拒绝，不偷偷导入 runner（T1）。
- ambient 配置目录、同名安装包、路径链接或读取期间内容变化：绑定指定 checkout 与实际字节，不接受路径名充当身份（T1、T2）。
- loader 默认值、嵌套可变字典及旧 tolerance 顺序：保留原文和解析依据，冻结实际生效值（T1、T2）。
- shape/seed/params/参考漂移被伪装成 tiling 调优：冻结策略与问题约束独立，不能变更后沿用比较身份（T2）。
- 多 trace、多 custom call、缺环境、缺输入字节：不制造配对、Context、CandidateIdentity 或 result（T2、T3）。

---

## 1. 设计阶段静态核对（实施前事实）

核对 PK checkout：`910cefcde4c5329e0b7f60d340069639eb04bc1a`。本轮用只读 AST 统计得到 production **50 个不同注册名**；presilicon **22 个字典字面项、21 个不同注册名**，其中 `residual_rmsnorm` 相同映射重复一次；目录有 **152 份 YAML**。这些不是 loader/编译/正确性通过数，也不是全配置语义验证。本轮没有运行 PK loader、导入 JAX 或调用 registry。

| 源码事实 | 最小入口必须遵守的含义 |
|---|---|
| [`config_loader.py`](../../../PallasKernels/pallas_kernels/kernels/config_loader.py)只重导出；实现位于 [`utils/config.py:38`](../../../PallasKernels/pallas_kernels/kernels/utils/config.py:38) | `KernelSpec` 的九项是 `name, kernel, shape, dtype, seed, tiling, devices, tolerance, params`；`frozen=True` 不会深冻结嵌套 dict |
| [`load_kernel_config`:117](../../../PallasKernels/pallas_kernels/kernels/utils/config.py:117)接受文件 stem、`overrides`、显式 `config_dir` | 不是任意 YAML 路径入口；省略目录时会受 `PALLAS_KERNELS_CONFIG_DIR` 影响。loader 有默认值、会忽略未知顶层字段，不等于严格 schema validator |
| [`deep_merge`:8](../../../PallasKernels/pallas_kernels/kernels/utils/merge_config.py:8) | dict 递归合并，list 整体替换；scalar 覆盖。不能把 sweep 当列表追加 |
| `config_hash()` 返回 SHA-256 的 **16 字符前缀**；`get_tolerance()` 支持 flat、指定 dtype、首个 dtype fallback 和默认值 | RSI 不用短哈希作身份；有效 tolerance 要在保留 YAML 顺序的原 loader 结果上解析，不能排序后再选“首个” |
| [`production lookup`:158](../../../PallasKernels/pallas_kernels/kernels/registry/lookup.py:158)、[`presilicon lookup`:68](../../../PallasKernels/pallas_kernels/presilicon_ops/registry/lookup.py:68) | `get_kernel(config_name, cfg)` / `get_presilicon_op(config_name, cfg)`实际按 `cfg.kernel` 选实现。lookup 模块会导入 runner/base/JAX，元数据枚举不得导入它 |
| [`KernelRunner`:136](../../../PallasKernels/pallas_kernels/kernels/registry/base.py:136) | `make_inputs(rng)`、`reference_functions()`、`pallas_trace_args()`是实际契约；`make_public_inputs()`默认抛 `NotImplementedError`，不能凭方法存在宣称 public scope 已支持 |
| `pallas_trace_args()`返回 `(dump_name, inner_jit_fn, positional_avals, static_kwargs)`元组序列 | 不是 JSON、不是完整执行 case、没有统一输出契约。`avals`可有 sharding，kwargs 可有 BlockSizes、Mesh、memory-space 对象，不能 `repr()`后冒充可重建身份 |
| [`gqa_bwd`:165](../../../PallasKernels/pallas_kernels/kernels/registry/gqa_bwd.py:165)当前一个命名 trace 选择 split/fused 图；[`csa_bwd`:183](../../../PallasKernels/pallas_kernels/kernels/registry/csa_bwd.py:183)可返回两个 trace | 不把旧注释里“两个 kernel”硬编码成两个 trace；trace 名称、数量与 static options 都是配置/源码相关的 |
| [`all_gather`:61](../../../PallasKernels/pallas_kernels/kernels/registry/all_gather.py:61)的 mesh 构建会查询 CPU devices；PF 迁移规则允许参考与 target 数量不同 | “只调用描述方法”也不一定无 JAX/设备行为；不能通用地 `zip(inputs, references, traces)`，更不能截断 |
| [`matmul` runner:32](../../../PallasKernels/pallas_kernels/kernels/registry/matmul.py:32)没有 interpret 参数；[路由单测](../../../PallasKernels/tests/unit/test_config_algorithm_routes.py:50)通过 monkeypatch 做 CPU 测试 | 这不是生产公共 interpret 能力；不在接口层偷偷 monkeypatch 来宣称支持 |
| RSI [`contracts.py`](../../../src/rsi_kernel_agent/contracts.py)、[`evaluation.py:113`](../../../src/rsi_kernel_agent/workflow/evaluation.py:113)、[`diagnostics.py:132`](../../../src/rsi_kernel_agent/workflow/diagnostics.py:132)已存在 | 复用记录模型、结果完成标记与精确绑定；不能因有通用 dict 字段就认定 PK 执行已接通 |

**状态分开：** 上述是已存在源码；本轮检索 RSI 未发现 `pallaskernels.v1`、`pk-list/pk-describe/pk-run`实现。下节是拟新增入口。没有受控 JAX/执行环境描述结果时，实际 trace 参数、输出 PyTree、输入字节、编译接受性、CPU interpret 与 TPU 能力均不能由本轮确认；`blocked/unknown`不等于永久不支持。全目录的配置→实现对应关系也不借用旧方案统计来声称本轮已验证。

## 2. 只加三个 Python 入口及一个 JSON 选择对象

实现仅新增 `src/rsi_kernel_agent/workflow/pallaskernels_input.py` 与 `tests/test_pk_ingress.py`，不新建 `providers/`注册平台、不修改内核仓库、不扩展执行 CLI。下面三个函数是同一个 PallasKernels 输入接口的操作，不是额外三个外部系统：

```python
list_pk_configs(repo: Path, *, metadata_python: Path) -> dict
select_pk_config(repo: Path, request: dict, *, metadata_python: Path) -> dict
freeze_pk_selection(artifacts: ArtifactStore, repo: Path, selection: dict,
                    *, metadata_python: Path) -> dict
```

| 操作 | 最小返回与副作用 |
|---|---|
| `list_pk_configs` | `{schema_version: 1, kind: "pallaskernels.catalog.v1", status, entries, issues}`。逐 YAML 一行：`config_id, config_path, raw_yaml_digest, spec_name, kernel, package, registry_entry, status, reason`；无法解析的字段为 null，错误条目不消失。只读，无 Store/制品写入 |
| `select_pk_config` | 严格检查 request，调用同一解析路径，返回下述 `Selection`；不是创建 Task、提交任务或生成输入数组 |
| `freeze_pk_selection` | 复核选择时的源码/config 字节，写入调用方提供的**原 ArtifactStore**；返回 `{schema_version: 1, kind: "pallaskernels.frozen_input.v1", selection_ref, raw_yaml_ref, loaded_spec_ref, config_ref, source_snapshot_ref, unresolved}`。不创建新的 store、Decision、Run 或 result |

`list`的整体 `status`仅为 `complete/partial/blocked`；条目 `status`仅为 `resolved/invalid/unsupported`，只描述元数据。缺 PyYAML/解释器属于 `blocked`；未来 registry AST 无法识别属于 `unsupported`；坏配置/歧义为 `invalid`，原因必填。`select/freeze`失败统一抛现有 `ValidationError`，消息前缀为 `blocked:`、`unsupported:`或 `invalid:`并附原因，不返回半成品 Selection/冻结结果；不新增执行状态枚举。

### 2.1 无 JAX 的发现与解析边界

- 枚举显式 `repo/pallas_kernels/configs/*.yaml`，按相对路径排序。`config_id`就是文件 stem；不拿 `cfg.name`或 `cfg.kernel`反查配置，允许多配置对应同一实现。第一版不接受目录外 config 或任意动态模块名；不是禁止将来扩展外部目录。
- 在显式 `metadata_python`的新子进程中使用**该 checkout 的** `load_kernel_config(config_id, overrides, config_dir=...)`；固定元数据 shim 由 RSI 提供，不加载候选 runner。校验 loader/包实际导入路径、源码摘要与解析环境版本；屏蔽 ambient config dir，拒绝错误已安装包。RSI 主进程仍是无依赖宿主。
- shim 预先阻止 `jax/jaxlib/libtpu`导入，禁止调用 registry、`make_inputs/reference_functions/pallas_trace_args`、trace/lower/compile/执行。这个守卫是依赖隔离和回归检测，**不是不可信 Python 的安全沙箱**；只解析获准的可信 PK checkout。未来源码引入 JAX 依赖就报告 blocked，不回退到全包导入。
- 用 PyYAML 的安全解析做结构预检，再调用原 loader，不能自写简化 YAML parser。要求 PK 规定的八个必填字段、可选 `params`；未知顶层键、重复 YAML 键、非有限 JSON、bool 冒充 seed/device count、路径越界或链接均拒绝。`name/kernel/dtype`为非空字符串，shape/tiling为非空映射，params/devices/tolerance为映射；seed为非负整数，num_devices为正整数；mesh如声明则轴数、正整数维度与设备乘积一致；有效atol/rtol为非负有限数。`dtype`保留字符串，不以无 JAX 的解析成功声称 dtype 已获执行支持。
- registry 只静态读取两处 `lookup.py`的 `_RUNNERS`字典、导入映射及对应类的字面 `name`；不执行 AST。相同 key→同一类重复项按 Python 字典有效映射去重并报告 issue；同 key→不同类拒绝。`package=auto`跨 registry 命中多个时拒绝，显式 package 只查该命名空间。不能解析的新注册写法保留 unsupported，不靠执行代码猜答案。
- 元数据解释器缺依赖时不安装、不换解释器试错；返回明确阻塞。当前 PK `pyproject.toml`的 PyYAML 在 tests/dev 依赖内，不能承诺仅装基础 wheel 就满足 loader 依赖。

### 2.2 选择 JSON（纯元数据请求示例）

```json
{
  "schema_version": 1,
  "kind": "pallaskernels.selection_request.v1",
  "config_id": "matmul",
  "package": "auto",
  "overrides": {},
  "scope": {"kind": "registry_trace", "traces": ["matmul"]},
  "tuning": {"allowed_paths": ["/tiling/block_m", "/tiling/block_n", "/tiling/block_k"]}
}
```

严格字段集如上。`package = auto|kernels|presilicon_ops`；`scope.kind = registry_trace|public_call`；registry scope 的 `traces`为 `"all"`或非空、无重复字符串列表，public scope 的 `traces`必须为 null。路径只接受当前配置中已存在的 tiling 叶子，禁止父节点、通配符与未知路径；省略权限不默认为全部（`allowed_paths=[]`）。只要 scope 未解析，即便手填正确 trace 名也只是**请求声明**。

`Selection`的固定顶层字段为：

- `schema_version=1, kind="pallaskernels.selection.v1", request`：归一化请求；不包含机器绝对路径。
- `registry={package, implementation, runner_path, runner_symbol}`：来自 AST 的有效映射，不是构造 runner 的回执。
- `loaded_spec`：loader 返回的九字段深拷贝；`effective_config`：九字段的同值拷贝，但 `tolerance`替换为 loader 在原顺序下的 `get_tolerance(loaded_spec.dtype)`结果。完整原 YAML另存，不丢弃旧 tolerance 表。
- `comparison={fixed_fields, allowed_paths}`：`fixed_fields`固定 `kernel/shape/dtype/seed/devices/params/effective tolerance`及请求 scope；调优策略本身也冻结。`name`只作标签，不能替代这些字段。
- `snapshot={files}`：排序的 `{path,digest,size}`清单，包括 `pallas_kernels/**/*.py`、`jax_ops/**/*.py`、`pyproject.toml`及所选 YAML；不收 `.git`、缓存、生成物或用户秘密。这是保守本地源码快照，不宣称外部依赖闭包已完备。
- `identity={raw_yaml_digest, config_digest, source_snapshot_digest, selection_digest}`：全部完整 SHA-256；计算规则见下一节。
- `provenance={repo_commit, metadata_python, loader_path, metadata_versions}`：定位/解析依据，绝对路径仅在这里，不当作代码身份。
- `unresolved=["trace_contract","input_bytes","output_contract","execution_context","runtime_build"]`：此切片固定保留这五项；不返回执行 readiness=true。

`overrides`只能修改冻结允许的 tiling 叶子，使用原 loader 的 deep-merge 语义；类型必须与基值一致，不允许 bool/number 混用。不提供“修改任意 params”的捷径。调优值能否满足 kernel 的分块约束，仍需之后的 PK 检查；metadata resolved 不等于合法编译。重复调用不同策略可生成另一个选择，但不得拿它替换已开始任务的冻结策略。

## 3. 问题、scope 与四类身份

### 3.1 哪些固定，哪些可变

| 类别 | 本切片约束 |
|---|---|
| 固定问题 | 实现命名空间、shape、dtype、seed、语义/static `params`、设备需求、有效容差、scope 请求；后续还必须锁定输入字节、输出规则、参考及输入生成来源 |
| 可调项 | 仅调用方明确列出的已有 tiling 叶子；没有批准路径时只可选原样配置。源码候选变更属于后续正式候选流程，不由本入口授权 |
| 暂不开放 | `params.algorithm/causal/scale/interpret_mode/debug/memory_space`等全部固定；将某个 params 认定为语义等价实现选项，需单独契约修订、检查与验收，不能按字段名猜测 |
| 改变问题 | shape/dtype/seed/输入/容差/参考/设备需求改变，必须成为新的问题或 Context；不能沿用当前比较身份或提升 best |

静态元数据只能冻结**问题声明**。运行前才能补齐真正输入及输出契约；不能用同 seed 证明同输入，也不能允许候选改输入生成器、参考或 tolerance。调 tiling 若改变 padding、operand schema 或 trace 边界，必须重新解析；若实际输入/scope 不再相同，应拒绝同任务比较，而不是删去差异字段。

### 3.2 三层 scope 不互相替代

1. **public_call**：runner `__call__`的公共语义，包括 wrapper 变换/状态更新。只有输入、参考、输出/alias 契约齐备才可启用；默认不声称已支持。
2. **registry_trace**：`pallas_trace_args()`中一个指定命名入口。一次 config 选择可请求多个 trace，但未来执行按每个独立边界建立 case；`all`必须在受控描述后展开并冻结，不能永远是随仓库变化的通配符。
3. **custom call / LLO unit**：编译后的分析单元。以既有 LLOscope `compilation_id/trace/call_site/unit`定位，属于 LLO 证据，不是新的实验输入入口。未编译时 call 清单为未知，不能从 Python 源码猜完整数量。

一个 trace 可含多个 custom call，一个 public call 可含多个 trace 及额外 JAX 工作。trace 时延不能求和冒充 public 时延；CSA 的独立 reduction trace 输入也不能自动视为上一 trace 的运行输出。未来描述需保存顺序、函数来源、规范化 aval/sharding/static 值及配对依据；未知对象或参考/输入计数不匹配时停止，不 `repr`、不 pickle、不盲目 zip。该描述/序列化扩展**不在本轮最小元数据实现内**。

### 3.3 冻结与现有记录的映射

`H(x) = SHA256(canonical_json(x).encode("utf-8"))`，原文件使用原字节 SHA-256。必须用 RSI [`canonical_json`](../../../src/rsi_kernel_agent/contracts.py:201)，不重新选择另一种 JSON 编码。

| 身份 | 此切片冻结什么 | 将来接入现有契约时如何使用 |
|---|---|---|
| 源码 | `snapshot.files`逐文件字节/hash；`source_snapshot_digest=H(snapshot)`。git SHA只是来源注记，dirty/untracked 纳入快照的源码不能漏掉 | 未来执行源包采用现有 `{schema_version,entry,files}`契约；`CandidateIdentity.source_digest`必须等于入口 `source_ref.digest`，**不是**本快照摘要。源包闭包通过 `build`绑定；输入/参考从冻结 baseline 独立提取，不能受候选替换 |
| config | 原 YAML→`raw_yaml_ref`；loader九字段→`loaded_spec_ref`；有效配置→`config_ref`，`config_digest=H(effective_config)` | `CandidateIdentity.config_digest=config_ref.digest`，诊断读取 JSON。不能把 YAML 字节直接塞进 config_ref，也不能用 `config_hash()`短值。只改注释会改变原文/选择身份，但有效 config 摘要可保持相同 |
| 输入/输出 | 目前仅 seed、问题声明和输入/参考源码快照；实际字节、输出 PyTree、alias/缓存规则仍 unresolved | 之后冻结正确性输入 manifest、数组字节 SHA、逻辑 dtype/storage_dtype、shape/layout/顺序与原 NPZ artifact；seed只是来源之一。参考及比较策略独立固定；浮点 allclose、整数 exact、状态输出不可猜测 |
| Context/build | 只保存 `devices`声明，不构造假的 EvaluationContext 或 build | 实际工具链、runtime_session、设备数/拓扑/mesh、flags、benchmark/profile 协议、scope、Oracle 固定后才建 Context；`build_digest=build_ref.digest`是真实归档的构建配方，不是 executable 指纹，不准补零占位 |

`selection_digest=H({schema_version,kind,request,registry,loaded_spec,effective_config,comparison,snapshot,identity:{raw_yaml_digest,config_digest,source_snapshot_digest},unresolved})`；排除 provenance 和 selection_digest 自身，不因 checkout 搬家产生内容身份变化。`selection_ref`则是完整 Selection JSON 的内容寻址制品，包括 provenance；二者作用不同。

`freeze`重读并比较所选 YAML、源文件清单及字节，基于校验过的快照重做元数据解析；发现修改/增删/越界就拒绝本次冻结，不静默更新旧选择。快照内每个文件原字节均以原ArtifactStore的 `{digest,size}`存储，`source_snapshot_ref`指向同一清单JSON，其digest等于source_snapshot_digest；不能只存无法重放的哈希清单。后续消费者读取归档字节，不重读活动 checkout；仍需执行端另证实际加载文件，不能以这次快照保证未来进程。内容相同的重复冻结复用 artifact；输入 dict 后续被调用方修改不改变已存字节。

**现有结构的具体边界：**

- [`Task/Workload/EvaluationContext`](../../../src/rsi_kernel_agent/contracts.py:38)不是本入口返回的新类型；这个切片**不创建这些记录**。未来 Task固定优化问题，Workload固定某个 scope/trace 的 cases，Context包含该 workload及实际环境/测量协议。`case_id`稳定覆盖该 scope/trace 的输入输出语义，不包含候选源码/tiling 摘要。
- [`Store.best`](../../../src/rsi_kernel_agent/store.py:343)以 task/context/strategy scope 分组，不以 case_id 自动隔离。不同被测 trace或 public scope 必须有不同 Workload/Context，不能塞进同一个 Context并写一个总 latency；修改环境也必须新 Context。
- [`real_protocol.py:127`](../../../src/rsi_kernel_agent/workflow/real_protocol.py:127)的 build 严格只有 `schema_version,source_bundle_digest,oracle_bundle_digest,runner_digest,oracle_digest`。不要把 ingress字段追加到旧 build/binding；未来执行能力不足时另议版本化适配，不放宽旧校验。现有 real 路径仍要求 `colab.v1`与完整 Oracle/benchmark/profile，这不是任意 PK runner已经可执行的证明。
- PK没有给所有配置统一的输入/输出执行 case schema；最小元数据入口允许全量发现，但在缺环境/配对/输出证据时，**不能描述成已就绪的 baseline**。

## 4. 下游复用：一条实验结果事实链

未来接通执行后仍由现有 `integrate_result`验证有序 durable receipts，生成 Evidence、EvaluationBundle、ProfileBundle，最终追加 `workflow_result.v1` Decision。它是完成标记，不是只要 ingress freeze 成功就能写的“输入已完成”状态。失败、部分执行和未知测量保留原裁定；本方案不更改 Controller、预算、晋升或 result schema。

### LLOscope 精确绑定

[`validate_binding_payload`](../../../src/rsi_kernel_agent/profiler/diagnostic_contracts.py:66)要求精确的 `task_id/workload_id/context_id/parent_id/candidate_id/candidate_identity/source_ref/config_ref/build_ref/source_bundle_ref/case_id/specialization_ref/input_manifest_ref/run_id/provenance`，没有可随意追加的 `trace`字段。scope/trace 要在 Workload case 与 Context中固定，不能塞进旧 binding 或混用成本模型的 scope enum。

- 绑定候选结果时，`ParentCandidate.candidate_id`必须是**该 result 的 candidate**，identity必须相同；不是原 job里“被它优化的父候选”。Run必须测量该候选和该 Context。不得取 latest/best 猜关联。
- 三个身份 digest分别等于 source/config/build artifact digest；real provenance还检查全源包、冻结 runner/Oracle 与 trusted files。`specialization_ref.case_id`必须一致，shape/dtype/seed/params/tiling等已声明字段不能冲突。
- 现有输入 manifest是 `schema_version=1, cases=[{case_id,arrays,npz_digest}]`；每个 case严格这三个字段。数组描述可保留 name/shape/dtype/layout/sha256/storage_dtype。现有 correctness receipt如存在，manifest、NPZ与specialization还必须出现在对应原始 artifact refs中。
- [`workflow/llo_results.py`](../../../src/rsi_kernel_agent/workflow/llo_results.py)已存在 `import_result_llo/read_result_llo`源码：关联确切 result ID、result内容摘要、binding与compile attempt。本文只静态确认，不替该并行工作宣称验收。
- 外部dump仍为 `source_link=declared_unverified`，runtime为 `unverified/separate_compilation`；元数据冻结、同版本工具或同 trace 名都不能升级为同一实测 executable。当前静态 diff还比较完整 input scope/params；未来放开算法 params时不能宣称旧比较器自动支持等价比较。

### Kernel Memory 历史与记录

Memory消费同一 `workflow_result.v1`的标识/内容摘要及原 Store 的 Task/Workload/Context/Candidate、Evaluation/Profile、receipt/artifact refs；可附已有 result→LLO link。历史建议回到 RSI后仍须组件检查，不是执行授权。Memory是索引/投影与历史记录接口，不把 recommendation、编译分析或登记成功覆写成实验通过；ingress不新建 Memory协议、不重新保存一套可独立改判的 result。

## 5. 最小软件验收与单 case接入顺序

本节保留批准的验收要求，实际运行结果见§6；勾选只表示对应实施动作完成，不表示runner或硬件验收。

### 5.1 文件分工与验收项

仅两个拟新增文件：`workflow/pallaskernels_input.py`负责以上三个 API、严格解析/冻结及私有元数据 shim；`tests/test_pk_ingress.py`负责以下离线 fixture tests。原 loader语义通过独立可信最小 PK-style fixture测试；再用实际 checkout作**元数据兼容检查**，不是执行验收。测试不依赖 JAX，不导入实际 registry。

| 编号/测试名 | 必须断言 |
|---|---|
| T1 `test_catalog_alias_and_both_registries` | `matmul_m256_k512_n512`解析成 kernels/matmul，`rope_h4096`解析成 presilicon_ops/rope；新增 YAML无需改 RSI白名单 |
| T1 `test_registry_duplicates_and_unknown_syntax` | 同映射重复仅 issue且去重；冲突与auto歧义拒绝；不可静态解析条目留 unsupported；绝不导入 lookup/base/JAX |
| T1 `test_config_origin_and_strict_yaml` | ambient目录/同名安装包不改变选定来源；重复键、路径穿越/链接、未知字段、非有限值及 bool seed拒绝；依赖缺失 blocked且不安装 |
| T1 `test_loader_defaults_merge_and_tolerance` | optional params默认 `{}`；dict递归/list替换语义与原 loader一致；flat和旧 dtype fallback结果保留，canonical排序不改变有效 tolerance |
| T2 `test_tuning_policy_is_frozen` | 仅明确允许的tiling叶子可变；shape/dtype/seed/params/devices/tolerance及未授权tiling变化拒绝；修改策略不能沿用旧selection |
| T2 `test_freeze_bytes_and_full_hashes` | 完整64位digest与artifact字节相符；注释变化改变raw而可不改config；目录搬移不改selection_digest；嵌套dict变更不改既存artifact |
| T2 `test_drift_and_replay` | select后源码/配置增删修改拒绝freeze；成功freeze后移走原checkout仍能验证归档JSON/refs；二次同内容freeze复用同一artifact |
| T2 `test_unresolved_is_not_execution` | scope `all`/public/multi-trace请求均保留unresolved；无输入数组、真实Context或build时不生成CandidateIdentity/Run/result，不制造零值/通过状态 |
| T3 `test_ingress_does_not_mutate_experiment_state` | 临时原Store冻结前后 records/RunEvents/best不变；只增加原ArtifactStore内容；不创建其他DB/权威result，API结果不含latency/confirmed |
| T3 `test_existing_diagnostic_binding_is_exact` | 用已有绑定fixture验证错case/Context/candidate/source/config/build被拒绝；区分测量候选parent与原父候选，不给旧binding追加trace；不触发LLO编译 |

### 5.2 三个紧凑实施单元

**Task 1 — catalog与选择（T1）**
- [x] 在 `tests/test_pk_ingress.py`写T1失败测试；确认失败原因是新入口缺失，不是环境缺依赖。
- [x] 在 `workflow/pallaskernels_input.py`实现 `list_pk_configs/select_pk_config`和纯元数据shim，按§2固定返回/错误；实际checkout检查只输出发现/解析矩阵与原因。
- [x] 运行T1并记录真实通过/阻塞数；断言运行过程无JAX导入和上游文件修改。

**Task 2 — 策略与身份冻结（T2，依赖Task 1）**
- [x] 写T2失败测试，覆盖变更拒绝与内容身份算法。
- [x] 实现 `freeze_pk_selection`，只写调用方原ArtifactStore，冻结原文、有效JSON、源快照与不可执行的Selection。
- [x] 运行T1+T2；验收“可重放元数据”而不是“可运行实验”。

**Task 3 — 原Store边界与兼容性（T3，依赖Task 2）**
- [x] 写T3测试，使用临时Store及已有诊断fixture验证零实验状态变更和严格绑定；不新增生产Store适配。
- [x] 运行完整 `test_pk_ingress.py`及受影响的既有契约/诊断测试，报告实际结果与未覆盖环境；完整项目回归仍另行记录，不能与定向测试混同。

在仓库根运行已实现的元数据测试（元数据解释器需有PyYAML，不需要JAX）：

```powershell
.venv/Scripts/python.exe -I -B -m unittest discover -s tests -p test_pk_ingress.py -v
```

期望 `OK`且exit 0；缺依赖用显式失败/阻塞记录，不靠skip把真实兼容性计为通过。无提交步骤；提交需要另行明确授权。

### 5.3 单 case先后顺序，不是另一份路线图

- **先走元数据闭环：**选原样 `matmul.yaml`（不是强改 shape的小样本），请求 `registry_trace/matmul`，`overrides={}`；只完成 catalog→select→freeze。配置为 `k_block_accumulation`，源码声明一个trace和一组输入/参考；本轮未调用它们。
- **再单独审批运行接入：**在明确环境取得这一个case的真实trace/static/输入/参考/输出契约，冻结字节及Context，并补齐实际runner准入；不因该matmul没有公共interpret参数就绕过CPU门禁。阻塞则保留原因，不将reference结果当候选结果。
- **最后复用原结果：**正式receipt经现有流程形成result后，LLOscope/Memory分别消费其精确身份。没有result时只能保存元数据/分析，不能称端到端闭环完成。

后续按同一接口逐步覆盖别名配置、presilicon、CSA多trace、GQA多custom-call及多设备需求；这些是结构边界，不是只允许几个kernel的白名单。软件目录覆盖、环境描述覆盖和硬件实测覆盖分别列出，最终范围仍是全部注册kernel/config。

## 6. 交付与审批记录

文档阶段已静态核对真实loader、两套registry、代表性trace/输入契约及RSI绑定。原方案与并行会话文件不改动；周记录不在当前写入范围内。

**2026-12-09 契约已批准。** 用户原话：“批准契约”。批准范围为“一个薄输入模块、三个Python操作、冻结元数据但不伪造执行身份、只开放显式tiling叶子、复用原result/Store”的最小切片。随后用户明确：“开始 Native 实施”。按T1→T2→T3顺序推进，不并行拆分。通用runner、实际环境描述/输入物化与设备执行仍需单独界定，不随批准自动启动。

### Native 实施结果（定向通过；完整回归未通过）

- 仅新增 `workflow/pallaskernels_input.py`和 `tests/test_pk_ingress.py`，以及本文的实际记录；三个API均已存在，不新增CLI/平台/Store schema。临时元数据子进程使用原PK loader、显式目录与只读来源快照，宿主不加载PK或PyYAML。
- TDD历史：T1首轮9项因缺入口失败；T2首轮8项因缺冻结入口失败。补充边界测试揭示catalog新增YAML漂移、不可选择文件名和函数内动态registry变更，先复现再修正。Windows测试清理阶段曾有activate.bat临时占用与未关闭SQLite句柄，改为无激活脚本的最小无依赖venv、显式close查询连接后重跑。
- 初次项目解释器缺PyYAML时保留阻塞且没有自动安装；用户后来明确“允许安装 PyYAML”。实际命令 `uv pip install --python .venv/Scripts/python.exe --no-deps PyYAML`仅安装 `PyYAML==6.0.4`，没有安装JAX或变更项目依赖声明。
- 当前新测试 **38通过、0跳过，exit 0**，22.671秒；包括真实无PyYAML环境负例、junction/链接拒绝、丢弃原checkout后的字节重放、Store全部记录表/best/Run状态不变与精确诊断绑定。证据：[ingress-final.log](../../../.artifacts/pk-ingress-validation-2026-12-09/ingress-final.log)。
- 现有诊断回归 **81项：70通过、11跳过，exit 0**，27.823秒；其中10项缺可选LLOscope SDK、1项Windows符号链接权限。这不是81项全部执行通过，也不是本次重验LLOscope SDK。证据：[diagnostic-regression.log](../../../.artifacts/pk-ingress-validation-2026-12-09/diagnostic-regression.log)。
- 独立审查发现6类问题：间接registry修改、目录枚举错误吞掉、YAML merge错误拒绝、列表嵌套类型、lazy blocked分类、公共操作异常。已用9个审查回归测试覆盖并修复；首轮复核确认5类关闭，最后一类另发现链式赋值别名，已单项红灯复现并限制唯一 `_RUNNERS`赋值目标。原审查者最终确认 **六项均关闭**，另独立验证普通/annotated映射正控；这不是零缺陷或硬件证明。见 [review-closure.md](../../../.artifacts/pk-ingress-validation-2026-12-09/review-closure.md)。
- 实际PK目录用原loader解析 **152/152元数据条目**（production120、presilicon32），重复 `residual_rmsnorm`映射保留issue；这是元数据覆盖，不是kernel运行/编译/正确性通过数。另对 `matmul_m256_k512_n512/rope_h4096/csa_bwd/gqa_bwd_fused/all_gather_2x4`逐个选择，别名、命名空间、原设备数/mesh保留，改seed请求均拒绝；`all`仍未解析为trace清单，见 [representative-metadata.json](../../../.artifacts/pk-ingress-validation-2026-12-09/representative-metadata.json)。
- 原样 `matmul.yaml`完成catalog→select→freeze，归档261份源码/配置文件；重复freeze结果相等，逐文件SHA及原字节一致，原PK源码/YAML未改动。另用原loader将显式获准的 `tiling.block_m`从128改到256，config_digest改变而固定comparison和源快照不变；`params.algorithm`覆盖被拒绝（不代表新tiling可编译）。selection仍保留五项unresolved；未创建Task/Run/result。
- 额外以 `-I -S`的无第三方依赖宿主调用显式项目元数据解释器，成功选择真实matmul，宿主未导入yaml/PK/JAX。再在独立的 `-I -S`进程只读归档manifest和261份制品，全部hash/size验证通过，不读取PK checkout、不调用loader。元数据子进程有JAX/registry阻断守卫；不是不可信代码安全沙箱。
- 本轮证据保存在 [software-acceptance.json](../../../.artifacts/pk-ingress-validation-2026-12-09/software-acceptance.json)、[catalog.json](../../../.artifacts/pk-ingress-validation-2026-12-09/catalog.json)、[matmul-selection.json](../../../.artifacts/pk-ingress-validation-2026-12-09/matmul-selection.json)和 [matmul-freeze.json](../../../.artifacts/pk-ingress-validation-2026-12-09/matmul-freeze.json)。独立只读审查已关闭原发现。
- 当前核心smoke：**88项，87通过、1跳过，exit0**（5.165s，Windows符号链接权限），见 [smoke-final.log](../../../.artifacts/pk-ingress-validation-2026-12-09/smoke-final.log)。
- 完整项目回归已结束，**exit1**：[full-regression.log](../../../.artifacts/pk-ingress-validation-2026-12-09/full-regression.log)。core921项：1失败/19错误/23跳过；site99项：98通过/1跳过；auxiliary383项：382通过/1错误。core错误包含subtest，不能据减法推算独立通过数。完整任务在最后审查修复前启动且共享目录同期有其他工作，不宣称是当前源码一致快照。
- 完整回归未通过原因：`test_repeated_rounds_do_not_revalidate_ancestors_exponentially`断言17>12；Memory18条缺 `kernel_memory`错误及 `test_readonly_open_never_creates_missing_paths`的SQLite URI `%3F`错误；辅助 `test_archived_original_job_and_configs_transform_without_store_access`缺历史 `baseline-repair-runtime2-job.json`。均保留原证据，不改其他会话代码、不擅装Memory、不伪造历史输入。失败测试全名及分组见 [acceptance.md](../../../.artifacts/pk-ingress-validation-2026-12-09/acceptance.md)。
- 长回归中旧junction测试曾输出解码线程异常；当前已改mklink为bytes捕获，UTF-8模式重新验证1/1通过且无异常，见 [junction-utf8-recheck.log](../../../.artifacts/pk-ingress-validation-2026-12-09/junction-utf8-recheck.log)。因此结论是**最小输入切片完成定向软件验收，完整项目回归未通过**，不是全仓或硬件验收。

### Python 调用示例（只读选择；冻结显式选择现有制品根）

```python
from pathlib import Path
from rsi_kernel_agent.artifacts import ArtifactStore
from rsi_kernel_agent.workflow.pallaskernels_input import (
    list_pk_configs, select_pk_config, freeze_pk_selection,
)

root = Path.cwd()  # 仓库根目录
repo = root / "PallasKernels"
metadata_python = root / ".venv/Scripts/python.exe"  # 明确且已装PyYAML
catalog = list_pk_configs(repo, metadata_python=metadata_python)
selection = select_pk_config(repo, {
    "schema_version": 1,
    "kind": "pallaskernels.selection_request.v1",
    "config_id": "matmul",
    "package": "auto",
    "overrides": {},
    "scope": {"kind": "registry_trace", "traces": ["matmul"]},
    "tuning": {"allowed_paths": []},
}, metadata_python=metadata_python)
# application_artifacts是调用方已有ExperimentStore.artifacts，不新建数据库：
# frozen = freeze_pk_selection(application_artifacts, repo, selection,
#                             metadata_python=metadata_python)
```

测试可通过环境变量 `RSI_PK_METADATA_PYTHON`显式选择别的Python路径；产品API不自动读取此变量，每次由调用方传 `metadata_python`。元数据解释器需Python 3.12+与PyYAML；宿主保持标准库依赖。将来以不同解析器版本重新冻结时需重新select，旧归档不改写。
