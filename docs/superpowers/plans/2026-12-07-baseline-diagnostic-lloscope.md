# Baseline Diagnostic Bundle + LLOscope Implementation Plan

## Context

现有 RSI 已有精确 ParentCandidate、EvaluationContext、baseline 测量与 Profile，但设计输入没有统一的诊断包；runner 保存的 HLO 也不等于拥有完整 LLO dump。目标是在优化研究前，把已有实测、成本口径和离线静态证据按精确身份固定并供 Analyzer 读取，不引入第二套事实库，不把静态分析当作性能验证。

**状态：2026-12-07 审批后已完成下述离线实现与限定验收。** 审批只授权下述离线接入及临时fixture验证，不授权TPU、原候选执行、自动搜索、协议迁移或Git提交。实际结果与跳过项见§9及[操作文档验收记录](../../baseline-diagnostics.md#2026-12-07-离线验收记录)。

> **For agentic workers:** writing-plans 模板推荐通过 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development` 逐项执行；这两个技能不在当前可用列表，不调用不存在的技能。本计划推荐在当前会话原生、按 TDD 顺序实施，不默认派生代理或其他会话。所有任务步骤使用 checkbox；本任务禁止提交、推送和切换分支。

**Goal:** 以既有 Store/ArtifactStore 保存可重放的 baseline 诊断包，通过 LLOscope `load`/`diff` 接入静态证据，并让现有逐路线 Analyzer 显式使用这些证据。

**Architecture:** 新增版本化 JSON payload 和 `Decision(kind='note')` 完成标记，不扩展核心数据库表或 `Evidence` 枚举。离线 SDK 适配器只处理已归档 dump；现有输入捕获通过显式 opt-in 生成 manifest format revision 7，旧请求和 revision 1–6 不变。就绪情况是诊断信息，不自动授予执行权，也不在本阶段新增全局设计/Intake 门禁。

**Tech Stack:** Python 3.12+、标准库、既有 SQLite Store/ArtifactStore、可选 LLOscope 0.2.0 / InspectionReport schema 3。无 JAX/NumPy/TPU 运行依赖，无新网络依赖。

**Spec:** [流程审查 §2、§5、§6、§9](../../optimization-workflow-review-2026-12-07.md)、[当前验证边界](../../status.md)，以及本计划的字段和不变量定义。审查报告中的其他建议不自动纳入本次实施。

## Global Constraints

- 主 checkout 是 `main`，已有未提交的工程整理和调查报告；不提交、不推送、不切分支、不 stash/reset，不修改其他任务文件。
- 不修改 `lloscope/`、`kernel-memory/` 两个嵌套仓库源码；不复制 SDK 源码进 RSI。
- 不改 Task/Workload/EvaluationContext 的既有语义、BF16 容差、warmup=5、measurements=20、median/ms、host-synchronized scope 或 profile-required 规则。
- 不调用 `inspect`、`auto_tile`、`check`、编译工具、候选入口、Colab/TPU；Analyzer 工具仍无 shell/网络/执行能力。
- Store/ArtifactStore 是唯一权威事实源；不新增数据库、Controller、Kernel Memory 双写或 best/promotion 逻辑。
- 本轮仅离线数据验证；synthetic fixture 永不标记成真实硬件证据，不伪造历史工件。
- 不复跑已知缺失 `baseline-repair-runtime2-job.json` 的全量回归；针对性回归和 smoke 不能称为全量通过。
- 不改个人笔记认证。真实周记录只在实际目录/revision 可访问后追加已验证结果，不创建替代清单。

## Review Focus

以下五类必须落实到任务测试，不只写在说明中：

1. 同 source/config 但不同 build、Context、case 或实际 lengths 的数据不能被当成同一父实现的证据。
2. 原始 dump 缺 manifest、缺某 pass、同名 unit 重复或 SDK 返回 exploratory 时，零差值不能变成严格匹配/性能通过。
3. dump 中的路径穿越、链接、Windows 大小写碰撞及导入期间变化不能进入可用证据；文件内容不能变成可执行命令。
4. replay 不得读取最新诊断、重新调用 SDK 或把后来修复的缺失文件升级成旧快照中的可用证据。
5. 只有 attention 子范围 FLOPs/逻辑 bytes 时，不得除以 full-cache public-call 时延得到标作实测的 MFU/吞吐；整数键、NaN 和未知 schema 不得悄悄强制转换。

---

## 1. 已核实的接入点与复用

| 当前接口 | 复用方式 / 必须保留的边界 |
|---|---|
| `workflow/mla_baseline.py:create_baseline`（116–175） | 原样保留。初始 `ParentCandidate(candidate_id=None)` 是导入 anchor，不是成功测量；后续实测父实现需引用已有、绑定具体 Candidate 的 ParentCandidate。 |
| `workflow/mla_runner.py:CandidateRun._compile/_measure`（651–779） | 原样保留。HLO/specialization 和同进程 CandidateRun 可提供已有证据，但当前没有带原始 LLO 哈希的 compile attestation。 |
| `CandidateIdentity` 与 `workflow/real_protocol.py:validate_bundle_identity/load_bundle` | source/config/build 三个摘要及源码包校验复用。`build_digest` 是构建 recipe 摘要，不是 executable 摘要。 |
| `workflow/evaluation.py:_parent_latency`（13–57） | 重用其精确 parent/Context、成功 Run、正确性/计时及递归证据校验；传入明确 evaluation ID，不找最新/最快。 |
| `workflow/execution.py:make_request/verify_receipt`、`workflow_evaluation_intent.v1` / `workflow_result.v1` | 从已保存 Decision/receipt 恢复已有事实并只读复核，不再次执行 `integrate_result`，不推进 Run 或 promotion。 |
| `profiler/inputs.py:_Capture.record/read/reference`、`capture_inputs/load_manifest` | 固定快照、record digest、verified artifacts 和不可回溯升级语义；只在 revision 7 增加诊断捕获。 |
| `profiler/models.py:calculate` | 直接复用 `compute_memory` 和 `tile` 的公式/单位/缺证输出，不另建公式解释器。 |
| `workflow/design.py:_begin_inputs` | 新增可选显式诊断映射，加入 batch fingerprint；没有参数时完全走旧行为。 |
| `lloscope.load` / `lloscope.diff` / `InspectionReport.to_dict` | 仅离线读取；保留 schema 3、每个 unit 的比较状态和缺失项，不用 unit 名称猜测可比身份。 |
| `ArtifactStore.put/read`、`canonical_json`、`stable_id` | 原始字节内容寻址、规范化 RSI JSON、稳定完成标记和幂等。哈希命名明确算法/编码，不称为 JCS。 |

当前 `.venv` 是 Python 3.12.13，未安装 LLOscope 分发包。嵌套 SDK HEAD 为 `762e467d5ba724f9fd12fb58409dbe1f0a52c3a1`，声明版本 0.2.0，工作树干净。安装/执行前应重新核对，不依赖这一时点信息。

## 2. 数据模型：小 payload，不扩展核心 Record schema

新增 payload 都是严格有限 JSON，`schema_version: 1`。新增 `parse_diagnostic_json(data: bytes) -> dict` 在JSON decoding时拒绝重复key和NaN/Inf（现有 `read_object` 会丢掉重复key，因此新CLI入口不直接用它）；构造器再拒绝bool冒充integer、未知字段/版本并规范化。`ArtifactRef` 继续只有 `{digest,size}`，表示原始bytes的SHA-256；结构摘要明确为 `sha256(rsi-canonical-json-utf8-v1)`，不与LLOscope manifest的raw SHA混用。

新增三类 `Decision.details.type`：

- `llo_compile_attempt.v1`：一次**离线编译产物导入/分析记录**，不表示本进程做过编译。
- `llo_comparison.v1`：两个已固定导入记录的静态比较。
- `baseline_diagnostic.v1`：精确 parent 的诊断包完成标记。
- 不新增 Execution Run、Evidence、ProfileBundle 或 EvaluationBundle 来容纳 runless 静态材料。

cost report 是诊断包内的独立 artifact，不新增第四种 Decision。

每个 marker 的通用字段固定为 `type, schema_version, request_digest, payload_ref`；`Decision.task_id` 为 Task，`target_id` 为精确 ParentCandidate（比较为 before 的 parent）。ID 为 `stable_id(prefix, task_id, key)`。先完成校验、归档并生成 payload，再最后 append 一个 marker；中断最多留下无引用 blob，不留下半完成 marker。重试相同 key/相同 request_digest 返回原记录；相同 key/不同内容报 conflict。读取者不只相信 `Decision.details`，须重新验证 payload、关联记录和摘要闭包。

### 2.1 IdentityBindingV1

| 字段 | 约束 |
|---|---|
| `task_id, workload_id, context_id, parent_id` | 都是现有精确记录 ID；Task/Workload/Context 必须同属，不能用 shape 相等替代 Context 相等。 |
| `candidate_id` | 必须等于 `ParentCandidate.candidate_id`，允许 imported parent 为 null；不能给它挑一个同 source 的 Candidate。 |
| `candidate_identity` | 从 parent 读取 source/config/build 三元组；调用方声明必须逐字段匹配。 |
| `source_ref, config_ref, build_ref, source_bundle_ref` | 前三者与三元组摘要一致并验证字节；bundle 可为 null+原因。若 build 声明 source_bundle_digest，必须有同摘要 bundle，入口 ref 必须匹配 source_ref，所有文件都校验。real MLA 使用现有 bundle validator。 |
| `case_id, specialization_ref, input_manifest_ref` | case 必须存在于 Workload；后两者可缺，但不得猜测 resolved config、dtype、layout 或 lengths。提供时必须同 case 并与已保存 source/config/Workload 约束一致。 |
| `run_id` | 可 null；非 null 必须测量这个 candidate 和 Context。这里只建立记录关联，不代表该 dump 属于这个 executable。 |
| `provenance` | 从 Context 继承 `real/synthetic/saved`；不得由导入请求任意覆盖。`real` 表示上下文类型，不证明外部 dump 真实来源。 |

**三个 baseline 角色分开：**

- `anchor_parent_id`：显式初始 anchor；沿 Candidate→Parent 链证明它是本轮 parent 的祖先，允许 anchor 就是 parent，循环/断链拒绝；它可能没有实测。
- `parent_id`：本次诊断对象；不自动读取/更新当前 best。
- `control_run_ids`：可空，只接受同 parent Candidate、同 Context 的既有 Run；每条独立保存校验状态。不因存在 control 列表就宣称 ABBA、配对稳定改善或无漂移。

### 2.2 CompileAttemptV1 payload

字段固定为：`binding, dump_inventory, compile_context, producer, analysis, source_link, runtime_link, issues`，外加 `schema_version`。

- `dump_inventory`：`manifest_ref` 可 null；`files` 为按相对路径排序的 `{path, role, artifact_ref}`；`inventory_digest` 对整个清单规范化计算。保存所有输入原始文件，不只有 final listing，包括 manifest、HLO/MLIR、entry inventory、各 pass、target marker。未识别文件 role=`other`，只归档，不执行。
- `compile_context`：`mode` 为 `offline_aot|runtime_dump|unknown`；`compiler` 包含 `jax,jaxlib,libtpu,xla_build`（各值允许 null）；`target` 包含 `backend,topology,mesh,device_kind`；`flags` 包含原始 `XLA_FLAGS/LIBTPU_INIT_ARGS`、结构化 codegen flags、`JAX_ENABLE_X64/JAX_DEFAULT_MATMUL_PRECISION`。每个观察值同时有 `basis`（artifact ref + JSON path/文本定位）或明确 missing reason。
- Context 里只有 jaxlib 版本时不能自造 XLA commit；未记录 flags 不等于空 flags。dump-destination flags 不参与 codegen 比较的规则明确版本化，原始值仍保留；无法可靠区分时按不同编译上下文处理。
- `producer`：`kind='external_offline_dump'`、`sdk_version='0.2.0'`、`sdk_schema=3`、`adapter_revision='1'`、实际 SDK `.py` 文件 path+raw SHA 清单及摘要、Python 版本；硬件 profile 的数值与 `basis_ref` 单独记录。没有硬件依据时显式传入全 null 的 `HardwareProfile('unspecified')`，不按 topology 自动填 918 TFLOP/s 等默认峰值。
- `analysis`：`status=parsed|failed|unavailable|unsupported`；`raw_report_ref,summary_ref,cache_key`，未生成时null；每unit保存原本的 `compilation_id/name/trace/call_site` 及原始文件引用，unit ID是该记录内的定位ID，不是跨编译逻辑调用身份。读取时用dependency-free `normalize_sdk_report` 从raw report重建summary再作严格JSON相等比较；不得仅验证summary自身哈希而相信其中的可用性/身份。
- `source_link`：v1 固定 `status='declared_unverified'`，记录 `reason,basis_refs`。绑定的 source/config/build bytes 是 RSI 的精确对象，但外部 dump 的导入声明本身不能证明编译器实际加载过这些 bytes。SDK manifest 与文件互相吻合也不自动成为受控 producer attestation；摘要不得称为“此源码的已证实编译结果”。
- `runtime_link`：`status=unverified|separate_compilation`、`reason`、`compared_fields`、`mismatches`。v1 **绝不生成 `same_executable` 或 measured-build-verified**：当前生产 runner 没有绑定 LLO inventory 的 producer attestation。外部 manifest/host 声明只能证明材料内部一致性。已知 compiler/target/flags 不同则 separate；缺证则 unverified。不能把 target Context 的值复制到 observed compile_context 填空。
- `issues`：稳定 `code, reference, reason` 列表；缺 manifest/部分 pass 是缺证，不是“零开销”；malformed JSON、摘要不符、错绑定是 invalid input，不生成成功 marker。

失败处理：identity/路径/哈希错误立即拒绝、无完成 marker；已验证安全材料但 SDK 缺失、版本不支持或解析失败，可保存显式 unavailable/unsupported/failed 的导入记录（metrics/report=null）。不捕获后直接返回空的“成功报告”；错误文本有长度上限，不包含凭据。

### 2.3 LloComparisonV1 payload

固定字段：`schema_version, task_id, before_attempt_id, after_attempt_id, before_payload_ref, after_payload_ref, options, raw_comparison_ref, rows, coverage, issues`。

- `options={allow_cross_backend:false,axes:null,review_pair:null,unit:null}`；两个attempt必须同Task/Workload/case/声明范围，Context不同或compiler/target/flags已知不同时保留incompatible解释，不生成可信delta。无需两个parent ID相同，因为允许对明确候选做静态对照。
- `rows` 为 `{sdk_row_index,status,reason,context_conflict,strict_static_eligible,before_ids,after_ids,metrics}`。`metrics`为指标名→`{before,after,trusted_delta,unit,scope,evidence_kind}`，保留原SDK行位置；不能用name合并不同unit。
- `strict_static_eligible`只说明两份dump的静态比较证据充足，绝不证明它们实际来自声明source或测量executable。外部source_link仍为declared_unverified。
- 读取时用固定规范化函数从raw_comparison_ref重建rows/coverage：核对固定两侧raw report的unit locator、scalar projection、delta算术与manifest provenance；两侧listing/schedule/resources/allocations必须齐全、对齐才有strict资格。RSI有效signature/lengths也从绑定原件重新解析，未知layout或lengths/输入digest保持非strict。无SDK不重新算diff；不接受用户直接提交一个comparison JSON替代SDK实际调用结果。

### 2.4 BaselineDiagnosticBundleV1 payload

固定字段：`schema_version, binding, anchor_parent_id, control_runs, snapshot, record_digests, runtime, costs, llo, coverage, issues`。

- `snapshot={id,digest,high_watermark}` 是创建诊断包时显式提供的已有 Store snapshot；所有 Run、Evaluation、Profile、compile/comparison marker、source association 必须在该 snapshot 内。包 marker 之后才 append，包**不包含自身**；后续 design snapshot 应包含这个包 marker。避免自引用哈希，也不要求包和 design snapshot ID 相等。
- `record_digests` 包括实际用到的记录及祖先/递归 Evidence 闭包；全部用 `record_to_dict + canonical_json`。执行环境和协议以 Context 记录为准。
- `runtime` 固定 `run_id, evaluation_id, profile_ids, result_marker_id, receipt_refs, correctness, benchmark, profiles, availability, reasons`。各 ID由调用方显式提供，不选 latest。可缺值但要 reason；已提供而指向别的 parent/Context 的值直接拒绝。
- `benchmark` 保存原 timing scope/case、unit、warmup/sample count、原始 samples_ref、statistic、latency 和 timing Evidence refs；不重新计算成另一种协议，不把只有 aggregate 的旧数据补成 20 个样本。baseline 状态只能为 `verified_existing_measurement|incomplete|unavailable|failed`；`confirmed` 沿用旧系统含义，不改称稳定改善。
- real 测量复核明确调用 `_parent_latency` 并读已有 workflow_result/intent 和 stage receipts；源码、身份和样本由原 verifier 核实。通过 `stable_id('execution-request', stable_id('operation', run_id, stage))` 找已冻结的 `colab_execution_request.v1`（synthetic对应 `execution_request.v1`），验证其中 job 后调用 `make_request/verify_receipt`；不从当前 WorkflowJournal找最新job。
- 所有 helper 都接收仅允许该 snapshot 内 `get/history/run_state` 的只读 Store view，artifacts通过capture登记；`run_state`由 snapshot 内最后一个 RunEvent计算。防止冻结时未完成的Run被后来追加的成功事件/receipt升级。缺完整回执时为 incomplete，不凭 bundle.confirmed自动升级。synthetic数据保留synthetic分类。
- `costs` 是下述 `WorkloadCostV1` 的 artifact ref 与摘要；无成本报告时提供固定未知指标槽位和原因。
- `llo` 固定 `compile_attempt_ids, comparison_ids` 及各报告引用；必须与 binding 精确匹配。比较中 after 可为同 Task 的明确候选 parent，但只能作为历史/静态对照，不能冒充当前 parent 测量。
- `coverage` 按 `baseline, cost_scope, static_dump, runtime_link` 分项，分别给状态、缺失原因，不产生含混 `ready=true`。这些字段不驱动 Controller/预算或修改 existing best。
- Memory/Knowledge 的冻结仍由 design 的现有 manifest 完成；诊断包不调用 Knowledge 服务、不复制/同步第二份方法库。

### 2.5 ScopeV1 与 WorkloadCostV1

WorkloadCostV1固定字段：`schema_version,binding,scopes,terms,totals,issues`；terms的每项为原请求字段加 `calculation=calculate(...)`、`metrics`。totals按scope_id索引，固定指标槽位为 `semantic_flops,algorithm_flops,padded_executed_estimate,logical_bytes,observed_hbm_bytes`，每项使用下述metric结构。

所有数值必须带 `unit, evidence_kind, scope_id, availability, reason, basis_refs`；静态/模型额外带 `method, assumptions, omitted_costs`。`value=null` 必须有非空 reason；合法、已证明的零值保持 0。

Scope 固定字段：`case_id, boundary, component, input_signature, effective_lengths, length_basis_refs, invocations, included_ops, excluded_ops, coverage`。

- `boundary=public_call|attention_core|kernel_unit|component`；`invocations` 是正整数，第一版只接受 1；`input_signature` 显式列 shape/dtype/layout（未知 layout 用 null）；`effective_lengths` 是验证过的整数列表或 null，不默认等于 cache capacity。
- `coverage=complete|partial|unknown` 指的是所声明 scope，不是整个 workload。`scope_id` 是该对象规范化 SHA；吞吐等未来派生必须同 scope，不能只匹配 case ID。
- 成本请求由 `terms` 和 `scopes` 组成；term 固定 `id, role, model, inputs, input_bindings, scope_id, evidence_refs, assumptions`。`input_bindings` 必须覆盖每个inputs字段，每项为 `{ref,path}` 或 `{assumption}`：前者对已固定 JSON 的字段作类型严格相等校验，后者须出现在assumptions。只有假设而无实际维度/lengths证据时，coverage最多partial，不能声明whole-workload complete。
- `model` 第一版只允许已有 `compute_memory|tile`；`role=semantic|algorithm|padding`。semantic/algorithm 用 compute_memory 输出 `work_flops`，padding 用 tile 输出 `padded_flops`；逻辑 bytes 分别对应 total_bytes/tiled_total_bytes。校验 role/model 对应关系，不允许任意 JSON path 把 model bound 改成 FLOPs。
- 每个 term 调用 `calculate` 后完整保存输入、公式、单位、假设、遗漏项；所有 evidence_refs 必须解析到本 bundle 的 source/spec/specialization artifacts，不接受无目标的引用文本。
- 成本scope signature必须与所选case固定证据的input_signature/input_arrays/arrays一致；缺证不能产生完整scope总量。length_basis_refs解析引用对象或其中所选case的lengths字段，保留原artifact依据。
- 不自动聚合重叠 terms。v1完整scope总量限于单个证据绑定dense matmul组件：component/kernel_unit、唯一included op为matmul、两operand为[m,k]/[k,n]、dtype_bytes相符。public_call/attention_core或多个/partial/假设 terms只保留组件，total=null+reason。`observed_hbm_bytes` 固定 unavailable，除非将来实现专门的同范围 counter 验证器。
- scalar `exp/max/div/reduction` 不按 BF16 MXU FLOPs 伪装；本阶段没有完整 MLA cost model，没有自动 attention→public-call 补全，没有 effective TFLOP/s 或 MFU 新计算。
- 此边界不会让整体 MLA 完成成本验收：现有源码副本缺完整权威 kernel 时，应清楚输出 “whole-kernel cost unknown”，同时允许有依据的组件成本。

## 3. 离线 LLOscope 适配算法

1. 接收 host 指定的本地 dump 根目录与绑定 JSON；目录不进入身份 key，所有身份由 bytes/声明字段决定。只读取，不在源目录写文件或运行程序。
2. 逐项 lstat 校验根和子路径：拒绝 symlink/junction、非普通文件、absolute/drive/UNC/`..`/反斜杠路径、Windows 保留名/末尾点空格及 casefold 碰撞。复用 `real_protocol.relative_path` 的基础规则，新增 dump 专属检查，不改变它的旧行为。
3. 硬限制：4096 文件、每文件 64 MiB、总计 512 MiB、路径深度 32；超限明确失败，不静默截断。读取每文件的同一份 bytes 用于 hash/归档/分析；扫描结束再次检查文件清单及 stat/sha，变化拒绝。这里只防普通导入竞争，不声称防御恶意并发修改受信目录。
4. manifest 存在时严格解析并检查其已知路径字段（模块 HLO/MLIR、traces、diagnostics passes、listing/hash maps）都落在清单内；源码 source_file 等仅为文本，不跟随打开。缺 manifest 允许保守解析；矛盾 manifest 哈希/路径不允许。
5. 先把原始 bytes 放入现有 ArtifactStore，再从已验证 blob 在新的私有 temporary directory 重建镜像；不切 cwd、不改 sys.path 到 dump、无解压/不跟随链接。每次清理自己的临时镜像，不清理用户原目录或 ArtifactStore。
6. lazy import 可选 SDK，校验版本和 schema；只允许 google_tpu backend、jobs=1。LLOscope scanner 即使显式 backend 也会加载其他 backend entry points：导入/调用前检查并拒绝非 google_tpu 的额外 backend plugins；profile 使用显式对象，避免自动 profile plugin。无依赖时普通 RSI CLI/旧分析仍可用。
7. 调用 `lloscope.load(mirror, profile=explicit_profile, backend='google_tpu', jobs=1)`。把 SDK `to_dict()` 先转换到严格 JSON：整数 map key 明确转十进制 string，转换碰撞、bool key 和非有限值拒绝；RSI `canonical_json` 不做通用宽松修改。
8. 归档 SDK JSON（raw SDK JSON 字节，不修改原 dump）及 RSI 摘要。摘要把临时 `dump_directory` 换为 `artifact-tree:<inventory_digest>`，其余证据路径保留相对路径；不全局替换用户内容。原 raw report 的临时路径只作非语义采集信息，不参与缓存 key。
9. 标准化按 unit/pass 输出字面计数、模型下界、compiler estimates、coverage 与 warnings。`listed_bundles`/spill 是静态计数；schedule floor 是模型下界；槽占用 `%` 保留百分比，不能转成运行时利用率。SDK 的 flops/hbm_bytes 保留 cost_source/cost_model，绝不并入 semantic_flops/observed_hbm_bytes。
10. `diff` 重新物化两个已归档 inventory，使用同一 SDK 指纹/同一 profile；版本不同必须分别重分析为新记录，不能混用。v1 固定 `allow_cross_backend=False, axes=None, review_pair=None, unit=None`，不替用户声明参数变化是 implementation-only。保留 SDK 的 matched/exploratory/ambiguous/incompatible/added/removed、reason 和 coverage；只有 matched 且没有 context_conflict、RSI 同范围/编译上下文也匹配的行才允许 `strict_static_eligible=true`。其他行保留 SDK 原结果于 raw artifact，规范化的“可信 delta”设 null。不调用 `check`，没有性能 pass/fail。

幂等/重放：request_digest 包含binding、inventory摘要、提交的编译上下文、固定SDK版本/schema/adapter policy、profile refs及固定diff options；不含本次机器的临时路径/SDK可用性。相同key先比较此输入摘要并返回已归档结果，不因后来装SDK或修复环境重分析；重分析必须新key。`analysis.cache_key` 另包含实际SDK源码指纹、观测编译上下文和raw inventory摘要，避免版本混用；v1不实现跨记录自动缓存查找，只复用ArtifactStore相同blob。不同parent/Context需要新marker，绝不缓存或免除真实复测。普通读取/Analyzer replay只读归档JSON与blobs，不依赖SDK、源dump路径、网络或新报告。

## 4. 现有设计输入与 Analyzer 接口

### 4.1 显式 opt-in 与旧格式不变

`begin_design_round(..., diagnostics: dict[str,str] | None = None)`：mapping 为 strategy_id→diagnostic Decision ID。

- 未传或空 mapping：原 request fingerprint、AnalysisRequest v1/v2、manifest format revision、Analyzer packet/tool table 和 replay 行为完全不变；不补空字段。
- 传入：只允许本轮已知路线；加入 batch request fingerprint。每条被固定的诊断必须在本轮 snapshot 内，并属于选定 parent/Context；包用的旧 snapshot 是该 snapshot 的前序同 Task 快照。
- 有诊断的路线用包内显式 Run/evaluation/profile IDs，不再在这条新路径挑 `runs[-1]`；未指定诊断的路线保持旧行为。包是 incomplete 仍可研究，不偷偷换另一 Run。
- 对此路线的 request 使用原 `schema_version=2`、`tool_versions.route_progress='1'`，新增 `tool_versions.baseline_diagnostic='1'` 和 `environment.baseline_diagnostic={schema_version:1,bundle_id:...}`；其 manifest 才用 `format_revision=7`。缺 marker、未知 feature version 或 feature/format 不匹配拒绝。
- `inputs.py` 新增 record/artifact 闭包和诊断引用；复用 `_Capture` 登记，每个 verified artifact 恰好一次。revision 1–6 replay 分支不回灌新字段；后来 SDK/Blob 可用不会升级旧 capture。

### 4.2 输出最小化、分类防越界

新增冻结引用：`diagnostic:<sid>`（summary）、`llo:<sid>:<attempt_id>`、`llo-diff:<sid>:<comparison_id>`、`cost:<sid>:<term_id>`；引用均拥有该路线 strategy_id 和 binding，不从任意全库 ID检索。全部原文件可按 artifact ref定位，模型 packet 只携带摘要/引用，不全量铺开 listing。

`AnalysisTools` 只在启用 diagnostic feature 的 manifest 暴露一个新工具：

`diagnostic({strategy_id, section, record_id?})`，section 为 `summary|cost|llo|comparison`；summary 不需 record_id，其余必须是该 summary 内固定的 term/attempt/comparison ID。读已归档标准化内容，不在工具调用时运行 SDK/diff。非冻结、跨路线 ID拒绝。

`outputs._predicate`：

- DiagnosticBundle 的整体字段不能直接被升级成性能事实；聚合引用返回不能证明的结果。
- LLO 静态 literal count/下界及 diff 均只产生 `compiler_estimate` 类观察，并显示 static scope；原摘要仍区分 `code_fact/compiler_estimated/model_predicted`。
- Cost term 只产生 `mathematical_prediction`；available 的 unknown/unverified source linkage 仍不能证明当前 executable。
- runtime 观察继续通过原 Evidence/Profile/Benchmark 引用验证，不借诊断摘要走捷径。

`analyzer.py` 对新 feature 附加说明：先读诊断 coverage，missing≠0，static≠measured，包内不同 compile_context 不可冒充运行时瓶颈。旧 packet 字节语义和工具表不变。`context.py` 的 runtime-delta 投影要把新诊断 summary/ref列入显式 current inputs；没有 feature 时不变。

**不新增就绪强制门禁：** 本阶段的 coverage 帮助研究者判断缺证；Publication/Intake/Controller 仍按原门禁工作。把 baseline、LLO或 MathReview 设为强制前置是下一次协议审批，不属于本次最小接入。

### 4.3 两类研究 / MathReview 的后续边界（本次不实现）

未来 `ResearchRequest` 可固定 `diagnostic_bundle_id, primary_kind=implementation_llo|algorithm, tags, exact_parent, knowledge_pins`，但不把 algorithm_id 等同 strategy_id。第一类消费静态 unit/pass 证据，第二类消费成本/语义/来源；两者都只产假设/方案，不能授予执行权。

未来 `MathReview` 必须绑定问题语义/数值契约摘要、精确 parent、提案及候选源码摘要、书面推导 refs、独立反例检查 refs、有限精度/边界评估与结论。状态应区分未执行/缺证/反驳/有限范围通过；换源码/契约即失效。不能用 SDK diff、source citation、第二个模型赞同或本次成本算式替代它。本次不创建空壳类、虚假 passed 字段，也不实现搜索或自动研究循环。

## 5. 文件责任与禁止触碰范围

| 操作 | 文件 | 单一职责 |
|---|---|---|
| Create | `src/rsi_kernel_agent/profiler/diagnostic_contracts.py` | JSON payload/Scope/metric 校验与稳定摘要；无 IO/SDK。 |
| Create | `src/rsi_kernel_agent/profiler/costs.py` | 调用既有 calculate、限制 cost role/output/scope；不推断完整 MLA。 |
| Create | `src/rsi_kernel_agent/profiler/lloscope_adapter.py` | 安全 dump inventory、镜像、可选 SDK load/diff、严格 JSON/静态摘要。 |
| Create | `src/rsi_kernel_agent/workflow/diagnostics.py` | Store binding、existing baseline验证、marker写入/读取和 replay；不调度。 |
| Modify | `src/rsi_kernel_agent/profiler/inputs.py` | revision 7 的 opt-in捕获/重放与引用闭包。 |
| Modify | `src/rsi_kernel_agent/profiler/tools.py`, `analyzer.py`, `outputs.py`, `context.py` | 新冻结工具、分类、提示及delta投影，旧路径隔离。 |
| Modify | `src/rsi_kernel_agent/workflow/design.py`, `workflow/__main__.py` | 显式诊断映射和三个离线CLI入口。 |
| Create | `tests/diagnostic_fixtures.py`, `tests/test_diagnostic_*.py` | synthetic Store/自建 dump、错绑定/失败/缺证/重放和端到端。 |
| Create | `docs/baseline-diagnostics.md` | 新CLI、schema样例、缺证说明、可选SDK安装与离线验收。 |

原样保留：`mla_baseline.py`、`mla_runner.py`、`profiler/models.py`、核心 `contracts.py/store.py/artifacts.py/memory.py`、`real_protocol.py/evaluation.py/execution.py/controller.py`；本轮不修改 `pyproject.toml`、`tools/verify.py`、README、status及已有调查报告。

## 6. 实施任务（批准后的TDD清单）

以下保留批准时的TDD任务清单（历史计划，不把这些设计阶段检查框当成完成证明）；实际实现、测试名称和最终结果见§9。测试名按行为拆分，不用计划中的示例名冒充已执行命令。

### Task 1: Contracts、Scope 与有界成本

**Files:** 创建 `profiler/diagnostic_contracts.py`、`profiler/costs.py`、`tests/test_diagnostic_contracts.py`、`tests/test_diagnostic_costs.py`。

**Interfaces:**

- `parse_diagnostic_json(data: bytes) -> dict`：拒绝duplicate key和非有限数值。
- `validate_binding_payload(value: dict) -> dict`、`validate_compile_payload(value: dict) -> dict`、`validate_comparison_payload(value: dict) -> dict`、`validate_bundle_payload(value: dict) -> dict`：返回detached、严格字段对象。
- `scope_digest(scope: dict) -> str`。
- `build_cost_report(spec: dict, *, binding: dict, resolved_refs: dict[str, dict]) -> dict`：返回 WorkloadCostV1；不读网络、Store或文件。

- [ ] 写 `test_binding_types_and_scope_identity`、`test_duplicate_keys_rejected_at_decode`：合法nullable字段；unknown version/extra key、bool整数、NaN/Inf、重复key拒绝；不同build的binding不同，不同case/lengths的scope digest不同。
- [ ] 写 `test_compute_term_keeps_model_scope`，核心断言：`report['terms'][0]['calculation']['outputs']['work_flops'] == 48`、`total_bytes == 52`、`resource_lower_bound_s is None`、`classification == 'model_predicted'`；inputs固定m=2,n=3,k=4,dtype_bytes=2。
- [ ] 写失败测试：tile 5×7×3 / 4×4×2 的 useful=210、padded=512；partial attention scope不能成为public-call total；多term不隐式相加；unknown lengths 不替换为capacity；所有 observed_hbm_bytes=null。
- [ ] 只运行这两个模块，确认失败来源是未实现接口/行为，而非环境导入错误。
- [ ] 实现 schema与上述两个既有模型的包装，不新增通用eval/公式引擎，不修改 models.py。
- [ ] 重跑通过；核对所有输出 unit、classification、reason 和 source ref可追溯。保留 diff，不提交。

### Task 2: 原始材料归档与只读 SDK

**Files:** 创建 `profiler/lloscope_adapter.py`、`tests/diagnostic_fixtures.py`、`tests/test_diagnostic_lloscope.py`。

**Interfaces:**

- `snapshot_dump(artifacts: ArtifactStore, dump_dir: Path) -> dict`：返回 inventory。
- `analyze_dump(artifacts: ArtifactStore, inventory: dict, *, hardware_profile: dict | None = None) -> dict`：返回 analysis + producer。
- `compare_dumps(artifacts: ArtifactStore, before: dict, after: dict) -> dict`：返回原始 comparison_ref + 标准化比较摘要；参数含各inventory/producer/context。
- `normalize_sdk_report(raw: dict, *, inventory: dict) -> dict`、`normalize_sdk_comparison(raw: dict, *, before: dict, after: dict) -> dict`：dependency-free，供重放校验使用。

- [ ] 写 `test_load_and_self_diff_without_manifest_stays_exploratory`：tiny式自建listing可解析，`rows[0]['status'] == 'exploratory'`、`strict_static_eligible is False`、可信delta全null；missing manifest/passes保留null+reason，不出现性能pass字段。
- [ ] 写失败测试：SDK缺失/版本不支持/异常，额外backend plugin拒绝；integer histogram keys可转换，混合键碰撞和非有限值拒绝。
- [ ] 写失败测试：`../`/absolute/drive/UNC、casefold碰撞、符号链接/junction、文件过大/过多、manifest hash不符、导入期间增删改；原目录无新增文件。
- [ ] 写失败测试：compiler/target/flags/shape不同比较、duplicate unit、added/removed、context_conflict；SDK底层状态不可升级，可信delta为null。
- [ ] 运行单模块确认失败；实现以归档字节建镜像、jobs=1和显式profile；测试中禁止 socket、subprocess、inspect、auto_tile、候选/JAX调用，确保只走load/diff。
- [ ] 分别验证无SDK降级与装SDK真实load/diff。真实SDK smoke不能被mock或skip计为通过；嵌套大fixture只读，主测试使用自行编写的小型synthetic fixture且不执行其内容。
- [ ] 重跑通过；前后核对嵌套仓库状态，保留 diff，不提交。

### Task 3: baseline 诊断组装与 Store幂等

**Files:** 创建 `workflow/diagnostics.py`、`tests/test_diagnostic_store.py`。

**Interfaces:**

- `import_compile_attempt(store: ExperimentStore, spec: dict, dump_dir: Path, *, key: str) -> Decision`。
- `compare_compile_attempts(store: ExperimentStore, before_id: str, after_id: str, *, key: str) -> Decision`。
- `capture_baseline_diagnostic(store: ExperimentStore, spec: dict, *, key: str) -> Decision`。
- `read_diagnostic(store: ExperimentStore, bundle_id: str, *, snapshot_id: str | None = None) -> dict`：校验闭包、返回payload，不回填/写记录。
- `capture_diagnostic_inputs(capture, raw: dict, strategy: dict, allowed: dict) -> dict`：供inputs调用，用 `_Capture.record/read/reference` 登记闭包而非直接绕过capture读blob。

导入 spec 固定为 `schema_version,binding,compile_context,hardware_profile`；capture spec 固定为 `schema_version,binding,anchor_parent_id,control_run_ids,snapshot_id,evaluation_id,profile_ids,result_marker_id,compile_attempt_ids,comparison_ids,cost_spec`，缺省项用null/空列表显式表达，不能省略身份字段。

- [ ] 写失败测试：正确parent/Context绑定；anchor祖先/循环；imported parent无Run；同source但不同candidate/build、wrong Task/Context/case/run/profile/evaluation拒绝。
- [ ] 写失败测试：失败Run、correctness失败、未confirmed、预测timing、跨Run祖先Evidence、缺样本/回执/原blob分别显示正确缺证/错误状态；只持有合格aggregate不能冒充完整baseline包。
- [ ] 写失败测试：明确pin较早成功Run后追加失败Run，读取仍是已pin值；冻结时未完成的Run后来成功，原包仍incomplete；将另一个dump声明为同source不能得到已验证source_link；AOT不同target保持separate_compilation。
- [ ] 写 `test_idempotent_marker_does_not_promote`、`test_crash_before_marker_retries`、`test_late_records_cannot_upgrade_snapshot`：same key返回同marker；不同payload抛ConflictError；marker前故障不留下完成记录；snapshot之外record不混入；best/frontier/Run状态/预算等于导入前值。
- [ ] 运行确认失败；实现三个marker写入与完整read-time验证，尽量复用现有parent/receipt/source validators，不复制Evaluator。
- [ ] 重跑通过；所有fixture用临时SQLite/ArtifactStore，与原实验文件完全分离。不提交。

### Task 4: revision 7 与 Analyzer 隔离接入

**Files:** 修改 `profiler/inputs.py/tools.py/analyzer.py/outputs.py/context.py`；创建 `tests/test_diagnostic_inputs.py`、`tests/test_diagnostic_analyzer.py`。

**Interfaces:** 现有 `AnalysisRequest/capture_inputs/load_manifest/AnalysisTools.call` 签名不变；新增条件化诊断字段和上节工具协议。

- [ ] 写失败测试：feature对应revision=7；旧v1/v2和revision1–6黄金输入重放保持原JSON，不补诊断字段；缺feature却伪装rev7/未知版本拒绝。
- [ ] 写 `test_diagnostic_closure_is_exact`、`test_replay_rejects_tampered_summary`、`test_missing_artifact_is_not_upgraded`、`test_replay_without_sdk_or_original_dump`：record/artifact闭包精确；篡改parent/build/summary/raw report/coverage失败；修复旧缺失文件不升级；禁用SDK并移走源dump后，`load_manifest(...).to_dict() == original`。
- [ ] 写失败测试：A路线不读B路线未pin报告；允许明确cross-route parent，但只显示其诊断依赖；工具传任意ID/路径/执行命令拒绝。
- [ ] 写失败测试：static count不成为measured_counter，cost不成为runtime MFU，exploratory delta不可作为严格事实；新字段出现在runtime-delta投影，旧投影不变。
- [ ] 运行确认失败；实施新feature专用分支和分类；TOOL_HELP默认旧表不变，新工具由manifest条件加入。
- [ ] 重跑新测试及 `test_analysis_inputs/test_route_inputs/test_candidate_evidence/test_analyzer/test_context_encoding/test_preparation_delta`。不提交。

### Task 5: 显式设计入口、CLI与端到端

**Files:** 修改 `workflow/design.py/workflow/__main__.py`；创建 `tests/test_diagnostic_workflow.py`、`docs/baseline-diagnostics.md`。

**Interfaces:**

- `begin_design_round` / `_begin_inputs` 增加末尾可选 keyword `diagnostics=None`，仅新feature使用。
- `rsi-workflow llo-import --spec <json> --dump <dir> --key <key>`。
- `rsi-workflow llo-diff --before <marker-id> --after <marker-id> --key <key>`。
- `rsi-workflow diagnostic-capture --spec <json> --key <key>`。
- `rsi-workflow design-begin ... --diagnostics <strategy-to-bundle-json>`（可选）。db/artifacts继续复用现有全局参数。

这三个新命令不连接Knowledge或remote，不调用make_backend；未知/非法输入返回现有CLI错误机制，SDK缺失等已归档的缺证记录用结构化status显式返回，不打印成功性能结论。文档明确它们会向指定Store追加离线证据，不能误用默认路径操作原实验库。

- [ ] 写失败测试：CLI dispatch不建立远端或Knowledge连接；help不建Store；design mapping参与fingerprint、wrong/stale/beyond snapshot bundle被拒绝；未传参数旧行为不变。
- [ ] 写 `test_offline_diagnostic_to_analyzer_publication_replay`：临时Store→synthetic parent既有测量fixture→两个手写dump导入→静态diff→明确snapshot→diagnostic包→新design batch→Analyzer只读工具→合法proposal/Publication重放。断言 `format_revision == 7`、static comparison仍exploratory、旧packet不变、原Controller execution/budget/promotion不变；不运行任何候选。
- [ ] 运行确认失败；实现小幅CLI与design传参，并写schema/命令/限制文档。
- [ ] 运行下节限定验收，逐项记录 actual pass/fail/skip；设计自检明确“不是硬件验收、不是全量通过”。不提交。

## 7. 离线验收命令与成功条件

以下是批准后的可复现命令。实际环境构建与执行结果见§9；不要因为列出了命令就认为对应检查已通过。

### 7.1 环境（只使用新隔离目录）

建议用新目录 `.artifacts/baseline-diagnostic-validation-2026-12-07/venv`，若已存在另选新后缀，绝不覆盖现有环境。SDK为可选，根pyproject不增加依赖。仅从本地已核对源码构建；`--offline` cache缺build工具即记录阻塞，不自动联网安装。

```powershell
uv venv --offline --python 3.12 .artifacts/baseline-diagnostic-validation-2026-12-07/venv
```

先仅安装当前RSI快照，执行无SDK相关测试；后安装本地LLOscope执行完整离线SDK路径：

```powershell
uv pip install --offline --python .artifacts/baseline-diagnostic-validation-2026-12-07/venv/Scripts/python.exe --no-deps .
```

```powershell
uv pip install --offline --python .artifacts/baseline-diagnostic-validation-2026-12-07/venv/Scripts/python.exe --no-deps ./lloscope
```

LLOscope若安装的是0.2.0但代码字节不同，指纹随记录保存，不能复用之前结果。SDK目录不作为dump工作目录；所有处理fixture的Python用`-I -B`，fixture中的Python文件永不import。

### 7.2 新增测试（同一模式逐Task红→绿）

解释器使用新隔离env，显式将受信任测试目录加入路径，不加入dump目录；先导入 `importlib.util`，避免既有fixture的隐式导入顺序问题。测试模块自己载入repo src，所有候选代码仅为数据。

```powershell
.artifacts/baseline-diagnostic-validation-2026-12-07/venv/Scripts/python.exe -I -B -X utf8 -c "import importlib.util, pathlib, sys, unittest; sys.path.insert(0, str(pathlib.Path('tests').resolve())); suite=unittest.defaultTestLoader.discover('tests', pattern='test_diagnostic_*.py'); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())"
```

验收需要新增测试实际运行且无unexpected skip，SDK未安装路径在专门隔离子进程/阻断import测试，真实load/diff路径必须在SDK已装环境通过。符号链接权限导致的platform skip单独列出，Windows junction等可运行用例不可一并省略。

### 7.3 受影响旧接口回归（不跑 all/auxiliary）

```powershell
.venv/Scripts/python.exe -I -B -X utf8 -c "import importlib.util, pathlib, sys, unittest; root=pathlib.Path.cwd(); sys.path[:0]=[str(root/'src'),str(root/'tests')]; names=['test_analysis_inputs','test_route_inputs','test_candidate_evidence','test_analyzer','test_analyzer_evaluation','test_context_encoding','test_context_delivery','test_preparation_delta','test_workflow_design','test_design_boundaries','test_design_cli','test_design_repairs','test_models']; result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names)); sys.exit(not result.wasSuccessful())"
```

```powershell
.venv/Scripts/python.exe -B tools/verify.py smoke
```

超过约2分钟的测试用后台任务，不反复poll。保留stdout/stderr、解释器/SDK版本、选定模块和实际退出码；不得把已知历史数据缺失错误改skip，也不将此前测试结果当成本次结果。

### 7.4 成功标准

- 临时数据完成 import→diff→bundle→opt-in design→Analyzer→replay，物理原dump可移走且replay不需SDK。
- 错parent/Context/build/manifest/hash被拒绝；null/reason、partial、exploratory保持原等级；源码/目标/flags改变的证据不“洗成”实测绑定。
- 普通RSI无LLOscope仍可加载CLI/旧manifest；旧数据无需迁移；new feature不修改best/frontier/Run状态/预算。
- 生产源码只落在本计划清单；其他未提交文件及嵌套仓库未被修改；未执行TPU或候选、未提交/推送。
- 不宣称已经有真实 baseline/LLO 完整诊断、完整MLA FLOPs、MathReview或性能提升；这些仍需新的数据、设计与执行授权。

## 8. 工作记录及交付

2026-12-07本次只读检查：`knowledge-site/content/待办清单/` 无可见文件；`GET http://127.0.0.1:8765/api/note` 返回401。因此设计完成事实暂不能同步真实周记录；不改认证、不创建替代清单。实施完成后若仍不可访问，在交付中继续明确这一未完成项。

最后交付新CLI文档、限定测试记录和精确diff；本计划中的未来研究接口只是边界，不创建额外任务或自动开始其实现。

## 9. 实际交付记录（2026-12-07）

审批入口明确批准后在同一共享checkout原生实施，无提交/推送/分支切换。

- [x] Contracts与有界成本：严格JSON/身份/scope；复用compute_memory、tile；输入描述统一校验；正确解析lengths；只产生有依据的matmul组件总量，不补完整MLA成本。
- [x] 离线SDK：安全inventory、raw SHA与manifest校验、可选SDK、明确缺证/失败；load/diff使用归档镜像、jobs=1与显式profile；读取不依赖SDK。
- [x] Store诊断：三个完成marker、幂等、精确parent/Context/source/config/build、祖先/control、snapshot内Run/Evaluation/Profile和receipt闭包；不改变原控制器和晋升状态。
- [x] Analyzer：显式feature/revision7、冻结工件闭包、只读工具与类别保护；旧路径无新增诊断字段或门禁。
- [x] Design/CLI：显式strategy映射、三个离线命令、已安装包CLI验证、完整临时端到端与冷重放。
- [x] 独立审查问题：原8项和随后报告的4类邻近绕过，均经复现、修正和原审查者窄范围复核关闭。额外覆盖comparison遗漏/拆分歧义unit。
- [x] 限定软件验收：装SDK新测试81（80通过/1权限skip）；无SDK81（70通过/11按条件skip）；旧接口134全部通过；smoke88（87通过/1权限skip）。全部exit 0；完整日志/时长/异常说明见[操作文档](../../baseline-diagnostics.md#2026-12-07-离线验收记录)。
- [ ] 真实周记录同步：content目录不可见且note API 401，未完成；未修改认证、未创建替代清单。

不在本版的硬件采集、真实baseline/原候选执行、producer attestation、完整MLA FLOPs、MathReview、自动搜索和Memory迁移没有实施，也不标记为完成。已知缺历史数据的all/auxiliary未运行。
