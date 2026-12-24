# RSI → Kernel Memory Interface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**状态：用户于 2026-12-09 明确批准“Native 实施”；适配实现、离线验收与审查问题闭环已完成，未迁移、未部署。** 范围135项通过；最终核心整库988项中961通过、26跳过、1项既有研究失败（17>12），不宣称整库全绿。按原三任务顺序在本会话实现；模板所列 executing-plans/subagent-driven-development 技能在本环境未提供，按本契约手动执行 TDD，不因此启动额外编排。

**Goal:** 以 Kernel Memory 作为对外的实验历史读取／结果记录接口，建立 RSI 已归档实验到其公共结果快照的可追溯适配，不增加执行系统。

**Architecture:** 对外接口只有 Pallas Kernel（待优化 kernel）、LLOscope（分析工具）、Kernel Memory（实验记忆）；研究、编排、检查属于 RSI 内部组件。用户批准的本阶段实施保留 RSI `ExperimentStore/ArtifactStore` 为唯一实验事实与原始证据源，由适配器发布可重建的 Kernel Memory 完整快照；内部 Store 不是第四个对外接口。这不是长期存储迁移的授权，不预先决定后续迁移。

**Tech Stack:** 现有 Python 3.12+、RSI 快照／ArtifactRef；可选的 Kernel Memory 公共导入 API、JSON Schema、标准库文件发布与读取；不增加数据库或 Controller。

**Spec:** 本文 §1–§7 为自包含接口契约；§8 为批准后才执行的最小实施与验收计划。

## Global Constraints

- 设计阶段仅写本文与共享交接记录；2026-12-09 用户批准后允许 §8 的适配模块／测试实施。不修改嵌套仓库、研究／LLOscope 源码，不切换分支、不提交或推送、不安装依赖、不联网、不执行 kernel／TPU。
- 不调用 Kernel Memory 的 optimize／execution／decide，不构造第二套 Controller；不迁移、更换或双写实验事实存储。
- 只消费已归档的 `workflow_result.v1` 及其精确 Run／Candidate／Context／Evaluation／receipt；不读取工作目录中的临时 `result.json` 充当实验结果。
- 原始 LLO/HLO、源码正文、profile／数值审查证据继续由 RSI ArtifactStore 保管；公共输入仅允许结果、短说明和可选源码位置。
- 新接口显式 opt-in；未启用时原有 MemoryReader、workflow、Analyzer、promotion、预算与 frontier 行为不变。
- 新实现不得利用当前未完成的 PallasKernels 通用 provider 方案作为已存在 API；不得依赖另一会话正在修改的 LLOscope 私有函数。
- 用户已批准按本文 Native 实施；安装或升级 Kernel Memory、提交仍未获授权。本文 §8 的测试须有实际日志后才标记完成。

## Review Focus

- 不同 Context／provenance／计时边界混入同一 shape 后错误排名：Task 3 验证精确过滤与独立 hints，禁止跨 Context 最优值。
- `profile_failed/invalid/incomplete` 被强行映射成成功或未运行：Task 1 验证不可表达状态留在追溯索引且不生成伪 result。
- 一次只导出一个新 Run，导致旧 kernel／方法／失败记录消失：Task 2 验证完整输入并集、冲突拒绝和旧 generation 保留。
- 多个 correctness case 共享一个 benchmark 被复制为多份性能数据：Task 1 验证唯一计时 case 绑定及聚合未知的隔离。
- 快照之后出现的证据、损坏 ArtifactRef、并发发布或 Windows junction 导致读到不一致结果：Task 1／2／3 分别验证冻结、发布和只读完整性。

---

## 1. 已核实边界：公共快照不是内部 MemoryStore

核对基线：嵌套 `kernel-memory` HEAD 为 `6071505b4387b5cfc2c778595edfabde7dc5f8f2`，核对时工作树干净。包声明版本 `0.2.0`，**不能仅凭包版本判定接口兼容**。

| 边界 | 当前实际接口 | 本方案怎么使用 |
|---|---|---|
| 公共写入 | `validate_memory_input(data)`、`build_memory_input_documents(data)`、`import_memory_input(input_path, output_root, validate_only=...)`／`kmem-import` | 唯一 Kernel Memory 写入通道；输入 `kernel-memory-input` **1.0.0**，输出 compact readable export **2.0.0** |
| 公共输出 | `manifest.json`、kernel／method／shape／attempt／result 文档 | 按 manifest 校验、按 `run_ref` 关联；不是内部事实库 |
| 内部 MemoryStore | 有 Record／payload／journal／内部 config_ref 和 comparison_key | 本阶段不创建、不写入、不把公共目录作为该 Store 打开 |
| 内部读取 | `query_memory(MemoryStore, QueryFilters)`；`export_context(MemoryStore, config_ref)` | 只能读内部 Record；**不能直接消费 kmem-import 输出**。其 Context 是导出的规划上下文，不等于 RSI EvaluationContext |
| RSI 冻结读取 | `ExperimentStore.snapshot_page()`、`MemoryReader.open_snapshot()`、`MemoryView.history_page/search_history()` | 在 RSI 边界校验完整性与引用；不再包装成一个对外存储接口 |

现有公共导入会固定写 `provenance="imported_unverified"`、`comparison_key=null`；校验通过只代表结构与关联通过，不是测量复现或真实性认证。`baseline_run_id` 只是声明本 shape 的基线，不能据此替代 RSI 的 promotion。

来源：[README_MEMORY](../../../kernel-memory/kernel-memory/README_MEMORY.md)、[公共导入](../../../kernel-memory/kernel-memory/src/kernel_memory/services/memory_input.py)、[公共 Schema](../../../kernel-memory/kernel-memory/src/kernel_memory/contracts/memory_input.v1.schema.json)、[内部查询](../../../kernel-memory/kernel-memory/src/kernel_memory/services/query.py)、[内部 Context](../../../kernel-memory/kernel-memory/src/kernel_memory/services/context.py)。

## 2. 输入事实、冻结与身份映射

### 2.1 只打开明确选择的已归档事实

入口接收 `source_namespace`、一个或多个**已经创建的** `snapshot_id`、版本化 catalog；每次请求每个 Task 恰好一个 snapshot，禁止歧义选择，不自动挑 latest，不在 export/query 内创建快照。每个 view root 只接一个 source_namespace，后续变更拒绝。`source_namespace` 是宿主首次配置并持久保存的稳定标识，不是绝对目录、电脑名或每次生成的随机值。

1. 对每个 Task 使用 `MemoryReader.open_snapshot()` 校验分页、引用、覆盖率；用公共 `snapshot_page()` 取得记录，不读取 `MemoryView._body` 私有实现。
2. 从快照中的 `Decision(kind=note, details.type=workflow_result.v1)` 定位结果；核对 `target_id == result.run_id`、Task、job_id、Candidate、Evaluation、Profile、Context、provenance、correctness、timing_validity、latency_ms、confirmed 和 finish RunEvent。
3. 从同一快照的 `execution_request.v1`／`colab_execution_request.v1` 获取原 request/job，使用只读快照门面调用 `make_request/verify_receipt`，真实协议再调用 `validate_stage`。门面仅提供 `get/history/run_state/artifacts.read/verify`，任何缺失依赖立即报错；不得回退到 live Store，也不实例化后端。
4. `workflow_evaluation_intent.v1` 的 receipt 集合／cancelled 必须与 result 一致；Evidence 全链、每个 ArtifactRef 的 digest／size 均核验。同一 Task 的快照之后补录的 receipt 或 LLO 不能倒灌旧快照。
5. `saved` 历史可能只有 EvaluationBundle、没有 workflow_result 或原请求：不伪造 marker，不升级为 real。以 `unprojected: missing_archived_result` 保留索引和原因，公共输入不编造 Run 结果。

复用的是 [evaluation.py](../../../src/rsi_kernel_agent/workflow/evaluation.py) 归档事实及 [execution.py](../../../src/rsi_kernel_agent/workflow/execution.py) 的只读验证，不调用 `integrate_result()` 重放副作用。已有 [import_result_llo/read_result_llo](../../../src/rsi_kernel_agent/workflow/llo_results.py) 关联同一 result 身份；本适配不制造另一个权威 result。

### 2.2 catalog 是归类声明，不是额外测量来源

新增适配器自己的 `rsi-kernel-memory-catalog.v1`（**不是**公共 Kernel Memory schema），最小字段：

- `source_namespace`；`kernels[]:{kernel_id,description}`；`methods[]:{kernel_id,algorithm_id,method_summary,summary_author}`。
- `bindings[]` 每行精确指定 `{task_id,workload_id,case_id,candidate_id,kernel_id,algorithm_id,problem,problem_sources,tuning_sources,code}`。
- `problem_sources`／`tuning_sources` 是 `{record_id | artifact_ref, json_pointer, target_pointer}` 引用清单；绑定到快照记录或归档 JSON，必须能够重建声明值。记录路径与 artifact 路径二选一，不读用户任意本地路径。
- `code` 为可选的公共源码位置对象；没有实际归档位置就省略。真实 PR／Git commit 若提供，必须有来源引用，不从 digest 或当前 checkout 猜测。
- `measurement_bindings[]:{context_id,scope_kind,protocol_digest,source_refs}` 可选，用冻结协议及已归档 producer/runner 的调用边界说明 `public_call|trace|unknown`；context/protocol 必须匹配，不从耗时大小或 scope 文案猜测。缺项为 unknown，不自动认定 public_call。
- `baselines[]` 可选：`{kernel_id,algorithm_id,shape_id,context_id,result_id}`，不是自动选择最低 latency。

同一 Candidate、Workload、case 的 method 归属必须唯一；不同 Workload 可以使用相同 case_id，不因此互相覆盖。Strategy 只是实验路线，**不能默认等于 algorithm**。多个 Plan／tile 可映射同一已确认方法；一个组合方法必须有明确归类，不把一个 Run 复制到多个算法计数。可引用已捕获 `knowledge_link.v1` 的 method_id 和 revision 作为归类依据，但不访问在线 Knowledge，也不把文章描述等同于实际候选实现。

缺少输入／输出 dtype、固定语义或 method 依据时，draft 给出具体缺项，发布拒绝；不凭任务名、`config_name` 或文件名补齐。

### 2.3 ID 和固定问题

定义 `H(x)=SHA256(UTF8(RSI canonical_json(x)))` 的 64 位小写 hex，适配器身份版本为 `rsi-kmem-v1`。公共 IDs 全部满足 `[a-z0-9][a-z0-9_-]{0,79}` 且避开 Windows 保留名；不得直接把含冒号、大写的 RSI ID 当公共 ID，也不得用截断 slug 消除冲突。

| 公共层级 | 映射规则 | 反向索引保留 |
|---|---|---|
| kernel | catalog 明确、合法的 `kernel_id`；代表计算语义家族，不直接用 Task.name | 原 Task.id、contract_revision、Workload.id |
| algorithm/method | catalog 明确、合法的 `algorithm_id`；summary 作者为 `human/agent/unknown`，不声称优化收益 | Strategy／Plan／方法声明及其 revision |
| shape | 新 shape 用 `s-` + Kernel Memory `jcs_digest(problem)` 去掉 `sha256:`；同一 kernel/method 下相同规范化 problem 必须合并；合入既有公共 input 时沿用其已有 shape_id，并在索引记下 hash→ID 别名，不改旧 run_ref | case_id、problem 引用、固定语义的来源 |
| attempt | `a-` + `H(["rsi-kmem-v1",namespace,candidate_id])`；同 Candidate 的重跑归同 attempt，repair 的新 Candidate 是新 attempt | Candidate.id、Plan.id、ParentCandidate.id、source/config/build 三个 digest |
| run | `r-` + `H(["rsi-kmem-v1",namespace,run_id,case_id])`；同一 shape 内跨 attempt 唯一；重跑新 Run 绝不按 CandidateIdentity 去重 | 原 Run.id、result marker.id、Evaluation/Profile/receipt IDs、Context.id |

`problem={input_signature,output_signature,parameters?}`：只放固定输入输出 shape/dtype 和计算语义，如 scale、causal、接口、逻辑布局、必要的有效长度。tile、pipeline、调度开关等放 `attempt.parameters`。seed、输入字节 hash、runtime session、协议、Context、源码／build digest 放私有索引，不塞入 problem 规避重复校验。调参改变实际计算语义时必须换 problem，而不是仍视为同 shape。

catalog 的字典键规范化，tensor 名和 dtype 采用明确来源；不能猜测 dtype 别名或丢掉布局／有效长度。计算问题不能由包括 tuning 的整个 config_digest 代替。Kernel Memory 自己生成 `shape_hash/config_ref/run_ref`；适配器从生成文档反查关联，**不复制其私有 `_ref` 算法**。RSI `H` 和 Kernel Memory JCS hash 是不同契约，不混用。

### 2.4 多 case 与 Context

- formal benchmark 只属于原 request 固定的 case；现有 MLA runner 使用 `protocol.benchmark_case_id`，缺省为冻结 workload 的第一个 case。只有确认归档 runner／协议就是该语义时才采用此缺省；未知 producer 必须显式声明，不能猜 first case。
- 一个 workload 的 correctness 汇总不能作为所有 shape 的独立 verdict。逐 case verdict 必须来自原 correctness receipt 对应 case；只有被计时的 case 能携带该次 latency。若来源只有跨 case 聚合结果，保留未投影索引，禁止把总 latency 复制／平均分到各 shape。§3 的成功／数值失败映射必须同时满足该 case 的 verdict；overall incorrect、但所选 case passed 的冲突组合第一版保留为 unprojected，不把其他 case 的失败强加给它，也不据此升级整个 workflow。
- 同一 problem 的不同 Context 仍属于同 shape，不能往 problem.parameters 塞 Context 造假 shape。Context 身份保留 `(namespace,context_id,H(record_to_dict(context)))`，包括 environment、protocol、provenance；同 id 不同内容是冲突。
- public schema 没有完整 Context 或可信 comparison_key 槽位，所以精确 Context 读取需要随快照一起携带 RSI 追溯索引。只有 public 目录而没有索引时可浏览结果，但不能回答精确 Context／可比最优值。

## 3. 结果、失败、unknown、单位与可信度

### 3.1 固定解释：公共 execution 是 kernel 调用结果，不是整个 workflow 是否完成

下表是适配政策，必须在 `projection.json` 保存原 classification／execution_status／scheduling_status／correctness／timing_validity／confirmed 和 `projection_reason`，不能覆盖 RSI 原值。

| 原始已归档事实 | 公共 execution／correctness／latency | 限制 |
|---|---|---|
| `correct_*`，Run succeeded，正确性通过，正式计时有效且绑定完整 | `succeeded / pass / median_ms*1000` | confirmed 原值仅保留在索引；仍 imported_unverified |
| `correct_inconclusive`，调用成功、正确性通过但 timing unknown | `succeeded / pass / null` | 不把缺测量当零或当最快 |
| 明确调用完成、数值检查失败（`incorrect`＋对应完成的 correctness 输出） | `succeeded / fail / null` | RSI Run 可以为 failed；这里明确区分“算完但算错”和运行异常 |
| 明确 compile stage failed | `compile_error / not_run / null` | 不由失败字符串推断阶段 |
| 已证实的调用异常／benchmark execution_failed | `runtime_error / not_run / null` | 公共非成功结果不能为 correctness pass，旧成功检查仍在索引 |
| 显式取消未完成的前缀 | `cancelled / not_run / null` | 不是“cancelled 请求到达就算取消”；已完成 result 不改成 cancelled |
| 原 producer 明确的超时标记 | `timeout / not_run / null` | 只允许版本化 error_type 白名单或 synthetic 原 request 的 timeout 场景；不 grep message 猜测 |
| 真正未启动的 Run（ready/deferred） | 不生成伪 workflow result；索引 `not_run` | 公共 not_run 虽合法，v1 不为未执行尝试伪造结果事件 |
| running、generation_failed、一般 incomplete、invalid_measurement、profile_failed、语义不明 failed | 公共无可靠等价项：`unprojected` | 保留原 Run／失败／证据引用和原因；不得兜底映射为 succeeded/not_run/runtime_error |

`profile_failed` 即使已有有效 benchmark，也不能在第一版丢掉 workflow 未完成的事实后自动宣称成功；数值仍保留在 RSI，查询返回未投影条目。任何“部分 benchmark 也展示成公共成功”的扩展需单独改变此政策与测试。

映射优先级为：先验证矛盾与绑定 → evaluator 已确认的取消 → 精确超时 → 明确 compile／runtime 异常 → 完成调用的数值失败 → 成功 → 未投影。v1 real 超时白名单仅接受已归档 receipt `outputs.error_type == "TimeoutError"`；synthetic 仅接受原 request 的 `scenario == "timeout"` 且失败发生在 benchmark。其他 error_type 不由名字相似推断超时。`failure_reason` 使用程序生成的短分类说明（最多 512 字符），不复制日志／完整 traceback；原文仍由 ArtifactRef 追溯。

schema 的 `correctness=not_run` 同时用于“没有可用正确性记录”的未知，索引必须区分 `missing/unknown/not_executed`。若执行不成功，公共所有 timing 均 null、correctness 不得 pass；对失效状态保留正 latency 的旧 RSI Evaluation，不照搬其值。

### 3.2 trace 与 public_call 不可替换

- `latency_us` 取选定 Evaluation 对应的**正式 benchmark 中位数**，不取最快样本、当前 best、trace 中某程序的 median、LLO cost model、compile_time 或总 workflow wall time。
- 正式 benchmark 的 `measurement.scope/timing_method/warmup` 逐项从原协议提取；索引记录 `scope_kind=public_call|trace|unknown` 和精确 scope 字符串。没有可靠计时边界时 latency 留 null，并说明原因；不把缺失边界默认成 public_call。
- `public_call` 可能含必要准备／布局转换，应照原 scope 保留；trace kernel-only 数据即使更小，也只作为原 Profile 的证据引用，不进入 public_call latency。同一 Context 的协议本身固定计时边界；如要独立导出 trace 性能需另行定义接口，不在 v1 偷增公共 Run。
- 毫秒转微秒只做一次：`0.50394 ms → 503.94 us`。正、有限、非 bool 是前置条件；null 仍 null，NaN/Infinity/非正 timing 拒绝；不提前舍入，最终显示精度由 Kernel Memory 处理。
- v1 `p90_latency_us=null`：RSI `timing_statistics` 当前记录 p25/p75、不是 p90。不得拿 p95 或 p75 冒充 p90；以后增加从原样本派生 p90 必须固定算法与证据。
- `samples` 仅取已核验 benchmark raw samples 的数量（并与记录统计一致），不能用 profile event 数或 cost.executions；没有原计数就是 null。
- v1 不推导 MFU/MXU/roofline/HBM 等指标，全部 null。后续若支持，必须逐字段指定同 Run、同 case、同 scope、单位与证据类型；静态 MXU≠实测 MXU，逻辑带宽≠实测 HBM，比例为 `1=100%`，不能裁剪估算值伪装实测。外部已合法输入的零值在合并中原样保留。

### 3.3 来源与附件边界

- 公共输出一律 imported_unverified、comparison_key=null；`real/saved/synthetic` 原值、producer、确认状态与验证链仅作索引中的来源信息，不能等同 `trusted_worker`。fixture 自称 real 也不证明实际 TPU 执行。
- `recorded_at` 没有已归档的真实时间就 null，不用导出时间或文件 mtime 代替。
- `environment.device/software` 只复制原 Context／receipt 中有据的设备和版本；不把 Context ID 填软件版本字段。
- `commit` 只能是真实、可追溯 Git commit；Candidate 的 source_digest 即使长 64 位也不能充当 commit。`code` 仅可有 repository_url/path/entrypoint，不得有正文、内容 hash 附件或本地 ArtifactRef。
- 原 LLO/HLO、源码、数值误差报告、MathReview、NPZ、XPlane 留 RSI ArtifactStore。索引只存 ArtifactRef／record_id／digest，不复制原始正文；公共 result 不接受 `raw_llo/source/artifacts/context/evidence_refs` 等额外字段，也不借宽松的 parameters/summary 偷渡。
- `hlo/llo=recorded` 只在所选快照已有精确 result/Run/Candidate/Context 绑定及完整性验证时设置；不会重新编译。现有 result→LLOscope 的 `declared_unverified` 关联继续保留，不能升级为运行时 executable attestation。未收集为 not_collected，已请求但不可用为 unavailable；有 LLO 不代表已有 MFU。

## 4. 完整快照更新：保旧、幂等、并发和恢复

**不向共享 `memory/` 直接导入单个新 Run。** 建议适配器管理一个宿主指定的新目录（例如 `.artifacts/kernel-memory-view/`），不自动覆盖 PallasKernels 的 memory，也不把索引放进会拒绝额外文件的公共输出目录。

```text
<view_root>/
  publish.lock
  current.json                         # 唯一可变指针：revision、generation_id、projection_sha256
  generations/<generation_id>/
    input.json                         # 公共完整输入，位于 memory/ 外
    projection.json                    # RSI 私有追溯／覆盖／版本与内容校验清单
    memory/manifest.json               # Kernel Memory 公共输出 manifest
    memory/<kernel>/...                # 只有生成器列出的公共文件
```

`projection.json` v1 固定包含：`format/schema_version`、`source_namespace`、`adapter_version`、`catalog_digest`、`kernel_memory_revision/input_schema_digest/output_version`、`previous_generation`、`input_sha256/output_content_hash`、`snapshots[]`、`rows[]`、`coverage`、`enrichments[]`。每个 row 保存公共层级 ID／生成的 refs／精确 RSI record IDs 与 digests／ArtifactRefs／Context／原状态／计时边界／字段来源／`projection_status=projected|unprojected|external_unverified` 及原因。不得存新的测量结论。

`snapshots[]` 的每项包含原 snapshot 元数据（含 digest/high_watermark/count）及完整 `{record_id,kind,digest}` 清单；元数据／清单足以做前后覆盖比对，不复制源码或大附件。每次 query 的证据完整性结论只限所发布 generation，不宣称 RSI 后续文件仍在线。

`generation_id="g-"+H(projection)`，projection 不含自身 generation_id；current 记录其精确文件字节摘要。重试相同 snapshots/catalog/base 时，先比较源指纹与投影内容再设置 previous_generation，完全一致则返回原 revision，避免由前驱链接制造无意义新版本。已存在同 generation_id 时必须核验全部字节，不能覆盖。

发布顺序：

1. 初次 `expect_revision=0`；更新必须带当前 revision。读取 current、旧 input、旧索引，校验所有 digest／output manifest；不接受只剩旧 memory/、丢失完整 input 的“反向重建”（结果已舍入，不能恢复所有输入）。
2. 投影新快照；旧 input 与新输入按 `(kernel,algorithm,problem,attempt_id,run_id)` 做完整并集。同 problem 合并 shape；旧 kernel／方法／shape／成功／失败／未投影记录全部保留，不能只保 best 或最近 N 条。
3. 同 namespace、同 Task 的后续快照必须包含旧的不可变记录且内容一致，high_watermark 不倒退；未此次更新的 Task 原样保留。重复运行／重复传入同一结果为 no-op，不因 export 时间产生新 generation。
4. 相同 ID 与相同 payload 幂等；同 Run 的身份、method、problem、Context、原结果、非空指标不同则整次拒绝。catalog 改归类／改固定问题需要显式另案迁移，不隐式移动旧记录。
5. v1 仅允许**有据的追加**：新 Run；此前未投影且后来出现归档 completion 的 Run；同结果新附加的 LLO/HLO 引用及相应 `not_collected/unavailable → recorded`。这些不改变原 correctness/latency，写入 enrichments；旧 generation 完整保留。已投影 Run 不能消失或降级，无关更新不得覆写旧输入。公共 baseline 是唯一可重新计算的引用字段，按 §5 在不再适用时移入带原因的历史声明，而不是删除其 Run。
6. 首次需要纳入既有公共 input 时，显式 `--base-input`，在全新目标生成；保留其所有记录并标 external_unverified，缺 RSI 索引不伪造 Context。冲突拒绝，不按同名强行融合；直接接管未知目录拒绝。
7. 调 `validate_memory_input`／`build_memory_input_documents` 校验**合并后的整体**。在私有 staging generation 写 input；调 `import_memory_input` 输出到该 generation 的 memory，验证 manifest/hash/counts/refs，然后建立精确 run_ref 反向关联。
8. 用 OS 锁保护本 root 的发布（不是复用 Controller 锁），在锁内重查 expected revision／旧指针与摘要，将验证完成的 generation 变为不可变目录，再原子 `os.replace` current.json。输入、索引、输出都在同一 generation，禁止分三次替换 live 文件。
9. 不删除旧 generation；崩溃在指针切换前最多遗留未引用 staging，旧快照仍可读。并发冲突要求重新读取合并，不能 last-writer-wins；Windows 上也测试锁与指针替换。整个 root、输出祖先拒绝 symlink/junction／目录穿越／未受管内容。

现有 KM exporter 只保证逐文件替换，并会移除新输入中不存在的旧 manifest 文件（[output_memory.py](../../../kernel-memory/kernel-memory/src/kernel_memory/services/output_memory.py)）；**它本身不是整个目录的事务或增量合并器**。generation 及 CAS 是拟新增的适配边界，不宣称上游已提供。

`coverage` 必须分别列出真实 Run 数、公共投影的 Run-case 行数、未投影 Run／case 及原因、无 Run 的 Candidate 数、外部无 Context 行数；多 case 不得用行数冒充运行次数。必需身份或已声明证据损坏是阻断错误；不可表达的已知状态是明确的 unprojected，不得静默丢弃。

## 5. 按 method／shape／Context 读取可追溯历史

在 RSI 侧实现公共导出格式的只读 facade，**不调用内部 `query_memory/export_context`**。它属于 Kernel Memory 接口的适配实现，不是第四个外部存储。

```python
query_kernel_memory(
    root: Path, *, kernel_id: str, algorithm_id: str, shape_id: str,
    context_id: str, generation_id: str | None = None,
    offset: int = 0, limit: int = 30,
    include_context_hints: bool = False,
) -> dict
```

- `offset=0` 时可不传 generation_id，此时只读取一次 current 并锁定 generation；`offset>0` 必须带前页返回的 generation_id。CLI 对应 `--generation`／`--offset`，继续读取该不可变 generation；不再解析 latest，禁止拼页。校验 projection/input/public manifest、所有关联 refs 与内容 hash。只读已生成文件，不打开 SQLite，不调用后端、编译器、Knowledge、LLM 或网络。
- kernel + method + shape + namespace 内精确 Context 是 AND 过滤；相同 source/config_digest 或同一 shape 不意味着相同 Context。row 的原 Context digest 必须匹配索引记录。
- 返回 `format="rsi-kernel-memory-history", schema_version=1, generation_id, snapshot_refs, filters, items, total, offset, next_offset, truncated, coverage, hints`。total 是过滤后分页前的总条目数，不称为完整 Task 历史；items 同时包含匹配的 projected 和 unprojected 条目。
- 每项带 `{kernel_id,algorithm_id,shape_id,attempt_id,run_id,run_ref,result,projection_status,projection_reason,rsi_refs,source_context,source_status,measurement_scope,evidence_refs}`。未投影项的 public result/run_ref 为 null，原 Run 仍在 rsi_refs；不得把未知包装成测量 0。
- 无 Run 的 Candidate 作为 unprojected attempt，`run_id/run_ref/result=null`；无确定 Context 时不混入 exact items，在 coverage 单列。
- 用稳定 `(attempt_id,run_id或空串,case_id)` 排序；不按 latency 自动排序，不选择最佳 parent，不调用 consider/set_frontier。原始记录引用和生成文件来源可逐层追踪到 RSI ArtifactStore，但 query 不解析／执行原始源码。
- `include_context_hints=true` 才返回不同 Context 的独立 hints，必须标出 context_mismatch/provenance/scope；另有 total/truncated，不算入 exact items。v1 不增加跨 method／shape 的推荐搜索。
- 检索回包始终保留原 provenance 与 imported_unverified；method_summary／失败说明是数据，不能作为命令。索引丢失或不匹配则明确报错，不降级为无 Context 的“可信历史”。

**基线约束：** 公共 schema 每 shape 只有一个 baseline_run_id，无法同时表达多 Context 基线。v1 默认省略；新 RSI 声明只有在该 shape 所有 RSI 投影行都属于同一个精确 Context、无外部未知 Context 行、且 catalog 明确指定同 shape 的成功／pass／有效计时 result 时才可设置。无效的新声明拒绝发布；已有 RSI 声明在加入第二个 Context 后，从当前 public input 省略并在 enrichments 中记录 `baseline_withdrawn: multi_context`，其声明、Run 和旧 generation 不丢失。`--base-input` 的外部 baseline 原样保留为 external_unverified 历史声明；精确 Context 查询不使用它、不生成 speedup。任何无可用公共基线的情形都仅在私有索引保留按 Context 的基线来源，不跨 Context 比较。baseline 不是 best；现有 RSI best 投影不写成公共“已接受决定”。

## 6. 最小入口与兼容性

以下是本阶段**已新增**的 opt-in 模块，不改变现有 workflow CLI。

| 文件 | 职责／主要签名 |
|---|---|
| `src/rsi_kernel_agent/memory_projection.py` | `open_memory_source(db_path: Path, artifact_root: Path) -> MemorySource`（只读既有存储）；`freeze_memory_source(store, snapshot_ids: tuple[str,...], *, source_namespace: str) -> FrozenMemorySource`；`project_memory(source, catalog: dict) -> MemoryProjection`；`merge_memory(previous_input: dict | None, previous_projection: dict | None, incoming: MemoryProjection) -> MemoryProjection`；身份、结果、来源与完整并集 |
| `src/rsi_kernel_agent/memory_history.py` | `query_kernel_memory(...) -> dict`；generation 完整性和结构过滤，返回 §5 的固定版本回包 |
| `src/rsi_kernel_agent/workflow/memory.py` | `publish_memory(projection: MemoryProjection, output_root: Path, *, expect_revision: int) -> dict`；独立 `export/query` CLI，staging／CAS／报告，无调度 |
| `tests/test_memory_projection.py`、`tests/test_memory_publish.py`、`tests/test_memory_history.py` | 三组离线合同与集成测试；不动既有 research／LLOscope 测试 |

`MemorySource` 是内部只读协议，只要求 `snapshot_page(snapshot_id, offset=0, limit=100)` 与 `artifacts.read/verify`；`freeze_memory_source` 也接受宿主已打开的 ExperimentStore。**审查后调整：SQLite `mode=ro` 仍可能在源目录生成 WAL/SHM，故独立 CLI 对已关闭、checkpointed 数据库做双读稳定性检查，复制到内存再 deserialize/query_only；仅在内存副本规范化 journal header。源有非空 WAL／journal 时明确返回 SOURCE_BUSY，不忽略 WAL、不自动 checkpoint；运行中的宿主使用已打开 Store 的 snapshot_page API。** 检查 schema version、snapshot body/digest/count，不运行 ExperimentStore 初始化。artifact root 必须已存在且非 link，读取校验 digest/size，不创建目录或 put。输入缺失拒绝。此调整保持“对源零写入”，增加了独立 CLI 对活动源的明确限制。

`FrozenMemorySource` 为冻结记录门面：namespace、snapshots 元数据、逐记录 digest、上述只读接口；`MemoryProjection` 为冻结值对象 `{input: dict, projection: dict, diagnostics: tuple[dict,...]}`，返回值深拷贝／canonical JSON 隔离调用方修改。阻断 diagnostic 有固定 code/path/source_refs；unprojected 原因不是阻断错误。空投影无法满足公共 kernels/minItems，返回 `NO_EXPORTABLE_RESULTS` 而不创建伪 kernel；若有 previous_input 则保留旧公共数据并可更新索引。

CLI 用法（需在明确准备好可选依赖的环境运行，以下路径与 IDs 是占位示例）：

```powershell
python -m rsi_kernel_agent.workflow.memory export --db .artifacts/experiments.sqlite --artifacts .artifacts/blobs --snapshot "snapshot:<id>" --catalog memory-catalog.json --output-root .artifacts/kernel-memory-view --expect-revision 0 --dry-run
```

```powershell
python -m rsi_kernel_agent.workflow.memory query --root .artifacts/kernel-memory-view --kernel mla-decode --method dense-aligned-dma --shape "s-<problem-hash>" --context "context:<id>" --limit 30
```

`--snapshot` 可重复；export 实际发布不带 `--dry-run`。dry-run 冻结、投影、合并和校验，但不写 Store、Artifacts、目标目录或指针；query 完全只读。宿主以后可在 `workflow_result.v1` 已归档后显式调用同一入口，导出失败不得回滚／重复实验；v1 不把调用嵌进 Controller。

兼容约束：

- KM 依赖延迟加载；未安装时新 export 返回清楚的依赖缺失错误，旧 RSI 导入和旧命令继续可用。没有隐式 pip／网络、sys.path 指向嵌套源码或自动升级。
- 发布清单记录已批准 KM commit、公共 schema digest、output version、adapter version。只看包版本不够；未知 schema/output 版本或内容变化直接拒绝，升级需回放黄金样例。
- `verify_output_memory` 是输出完整性工具，不代表内部 MemoryStore 的读取 API；不得从内部 config_hash/comparison_key 推导本协议身份。
- RSI contracts/store/artifacts/memory、研究与 LLOscope 当前代码不改；最低范围是三个新模块和测试。旧 MemoryReader 保留内部用途；是否以后让 Analyzer 消费本 facade、是否迁移事实源，均不在此次批准范围内。

## 7. 用户已批准的本阶段范围

用户批准的是：**一个适配器，公共完整快照写入 + 带来源索引的精确历史读取，三个对外接口不变。** 本阶段保留 RSI 内部事实源、KM 作为可重建外部实验记忆；这不预先决定长期存储迁移。

接受此方案意味着同时接受两个公开限制：公共格式不能无损装下所有 RSI 状态／完整 Context，因此需要可校验的伴随索引；跨 Context 不自动排名，第一版无 p90／利用率推导。若要求直接使用 KM 内部 query/context 或使其成为唯一事实库，需要另定迁移契约，不能混进本适配实施。

## 8. 批准后的最小实施与验收计划

勾选依据为 §9 的实际日志；以下早期测试名描述目标场景，最终等价覆盖使用三组 `test_memory_*.py` 中的实际测试名。红绿日志保留，不把可选依赖缺失导致的 skip 算成实现验收。

### Task 1：冻结归档结果并生成严格投影

**Files:** Create `src/rsi_kernel_agent/memory_projection.py`；Test `tests/test_memory_projection.py`（实际可重建 fixtures 放 `tests/memory_fixtures.py`，不保留大数据文件）。

**Interfaces:** Consumes 已存在 `snapshot_page`、`MemoryReader`、`make_request/verify_receipt` 和 KM 公共 schema/builder；Produces §6 的 FrozenMemorySource／MemoryProjection／project_memory，以及稳定 ID 与覆盖统计。

- [x] **先写失败测试：** `test_identity_and_context_mapping` 断言 RSI 大写／冒号 ID 得到合法稳定公共 ID；同 candidate 重跑为 1 attempt/2 runs，repair 为新 attempt；同 problem 不同 tile 合为 1 shape，不同 Context 不改 problem；非法 method、重复归类、缺 dtype 报具体错误。
- [x] **先写边界测试：** `test_result_projection_matrix` 按 §3 全表参数化；`test_ms_scope_unknown_and_count` 断言 `0.50394→503.94`、null 不变、trace median 不替代 public_call、p90 仍 null、样本数不取 profile count；bool/NaN/Infinity/非正 timing 失败。
- [x] **先写可信度测试：** `test_frozen_result_binding` 覆盖错 Run/Candidate/Context、损坏 artifact、缺 receipt intent、快照后的补录不影响旧读；`test_case_scope_and_provenance` 保证多 case benchmark 不复制，synthetic/saved/real 不升级可信度；源码 digest 不是 commit。
- [x] **运行 RED：** 运行下方 projection 测试命令，确认失败来自新接口尚未实现／目标断言，不把环境依赖缺失当设计测试成功。
- [x] **实现最小投影：** 按 §2/§3 落实三个值对象／函数，公共字段 allowlist、严格 ArtifactRef 读取、未投影原因和覆盖统计；不解析任意代码，不调用 Controller 或 producer。
- [x] **运行 GREEN：** projection 测试全部通过；用 KM validator/builder 检查生成 payload，断言 imported_unverified／comparison_key=null 及禁止额外字段；记录实际测试数和退出码。

```powershell
python -m unittest discover -s tests -p "test_memory_projection.py" -v
```

### Task 2：无损合并、版本化发布和恢复

**Files:** Modify 本计划新建 `memory_projection.py` 的 merge；Create `src/rsi_kernel_agent/workflow/memory.py`；Test `tests/test_memory_publish.py`。

**Interfaces:** Consumes Task 1 MemoryProjection；Produces `merge_memory(...)`／`publish_memory(...)`、§4 generation 布局与 export CLI，报告包含 `written/revision/generation_id/counts/coverage`。

- [x] **先写失败测试：** `test_union_keeps_all_history` 以旧输入 2 kernels／多 methods／成功与 compile_error 加一个新 Run，断言旧层级与所有 run key 保留；相同事实重复导出 input/output 字节一致且 written=false，外部零指标不变。
- [x] **先写冲突测试：** `test_conflicting_ids_and_stale_snapshot_rejected` 拒绝同 ID 不同结果／method／problem／Context、回退 snapshot、缺 base input、无管理清单的目录；`test_late_llo_enrichment` 只允许绑定一致的可用性追加，旧 generation 可读；`test_baseline_with_second_context` 断言新增 Context 后仅撤下当前 RSI public baseline 引用、Run 与原声明仍可追溯，外部 baseline 不成为 exact Context 基线。
- [x] **先写恢复测试：** `test_publish_cas_and_crash_points` 模拟 import／verify／rename／pointer 各阶段失败、两 writer 同 expected revision，断言旧 current 完整且不会 last-writer-wins；`test_paths_and_dry_run` 验证 input 在 output 外、额外文件／junction 拒绝、dry-run 零写入。
- [x] **运行 RED：** 运行下方 publish 命令，确认上述行为尚未满足的测试确实失败。
- [x] **实现合并与发布：** 只对新 generation 调 KM import，验证后 CAS 指针；禁止原地导入 live memory，禁止回写 RSI 实验记录；实现 §6 export 参数与清楚的错误码。
- [x] **运行 GREEN：** publish 测试全通过；比较发布前后 RSI record/snapshot/best/frontier 数量与内容不变，原始 artifacts 未替换；Windows lock/junction 无法实测时记 skip，不能算通过。

```powershell
python -m unittest discover -s tests -p "test_memory_publish.py" -v
```

### Task 3：结构化历史读取与端到端兼容验收

**Files:** Create `src/rsi_kernel_agent/memory_history.py`；Modify 本计划新建 `workflow/memory.py` 的 query；Test `tests/test_memory_history.py`；更新本文实际执行记录（批准后）。

**Interfaces:** Consumes Task 2 generation/input/projection/public manifest；Produces §5 `query_kernel_memory` 和固定版本 JSON，供宿主显式消费。

- [x] **先写失败测试：** `test_exact_context_history_and_hints` 构造同 shape 的 real/saved/synthetic、不同协议与不同 scope，断言 exact items 无交叉、hints 独立、缺索引不能冒充精确读；每条可追踪到原 result/Run/Evaluation/receipt。
- [x] **先写分页测试：** `test_pagination_and_unprojected_rows` 断言 total 在分页前计算、所有页无重漏、unknown／profile_failed 的原状态仍可见、无 Run 的候选不伪造 Run；`test_read_locks_one_generation` 在分页过程中发布新 generation，不拼接两个版本。
- [x] **先写安全与兼容测试：** `test_read_integrity_and_no_side_effects` 对损坏 manifest/ref／未知版本报错，spy 断言 read/export 不调用后端、执行／编译、promotion、Knowledge；`test_optional_dependency` 未安装 KM 时旧 RSI 入口可用，新 export 明确失败。
- [x] **运行 RED：** 运行下方 history 命令，确认新 facade 的预期失败。
- [x] **实现读取：** 以 §5 的显式 generation_id 保持跨调用分页一致；只读受管文档，按 AND 过滤、稳定排序、来源与省略计数；补 query CLI，不接 Analyzer／Controller。
- [x] **运行 GREEN 与离线验收：** 新三组77测试及58项相邻旧测试已全部通过，CLI 闭环／不改 facts/best 已验证；最终核心整库988项=961pass/26skip/1failure（既有研究17>12），结果、跳过与并行修改边界已记录在 §9。不以此勾选宣称整库全绿。
- [x] **提交审核材料：** 已给出分阶段命令、退出码、输入／输出 digest、覆盖与 skip，原审查者关闭发现；未执行 TPU 测量、真实性复测或迁移，也未提交 Git。

```powershell
python -m unittest discover -s tests -p "test_memory_history.py" -v
```

## 9. 实施记录（2026-12-09，范围验收与审查闭环完成）

用户已直接批准“Native 实施”。新实现保持三个对外接口，不修改原 RSI contracts/store/artifacts/memory、Controller 或嵌套仓库；没有安装依赖。

### 实际入口

- Python API：`rsi_kernel_agent.memory_projection` 的 `open_memory_source/freeze_memory_source/project_memory/merge_memory`；`rsi_kernel_agent.workflow.memory.publish_memory`；`rsi_kernel_agent.memory_history.query_kernel_memory`。
- CLI：`python -m rsi_kernel_agent.workflow.memory export|query`。这是独立 opt-in 入口，现有 workflow CLI/Controller 不变。
- public KM input 是 1.0.0，compact output 是 2.0.0；入口核验批准源码／schema 指纹，不把包版本 0.2.0 当充分证明。
- 本机 `.venv` 有 Python 3.12.13 和 jsonschema，但没有安装 Kernel Memory。**生产 CLI 此时会明确返回 `KERNEL_MEMORY_UNAVAILABLE`**。离线验收仅在测试进程显式将已批准嵌套源码放入搜索路径；生产代码不修改 sys.path、不自动安装。未来实际部署仍需使用明确准备好依赖的环境。
- Windows 使用 extended path 处理完整 hash 身份形成的深目录；在规范化父路径前先检查链接。审查后独立读取改为 checkpointed 源字节的只读内存副本，避免源 WAL/SHM 副作用（活动源返回 SOURCE_BUSY，宿主已有 Store API 不受此限制）。没有缩短／重算身份来绕过路径长度。

### catalog 最小形状

这是 RSI 侧声明，不是可直接传给 `kmem-import` 的公共输入。下例字段中的 IDs 和问题值必须匹配已创建 snapshot；source_namespace 首次确定后不能换。一个 snapshot 中的每个 Candidate 都必须有明确 binding，否则阻断发布并列出缺项，不静默跳过。

```json
{
  "format": "rsi-kernel-memory-catalog",
  "schema_version": 1,
  "source_namespace": "local-experiments",
  "kernels": [{"kernel_id": "vector", "description": "Synthetic example, not a measurement"}],
  "methods": [{"kernel_id": "vector", "algorithm_id": "elementwise", "method_summary": "Multiply each element by a fixed scale.", "summary_author": "human"}],
  "bindings": [{
    "task_id": "Task:A", "workload_id": "Work:A", "candidate_id": "Candidate:A", "case_id": "tiny",
    "kernel_id": "vector", "algorithm_id": "elementwise",
    "problem": {
      "input_signature": {"x": {"shape": [4], "dtype": "float32"}},
      "output_signature": {"y": {"shape": [4], "dtype": "float32"}},
      "parameters": {"scale": 1}
    },
    "problem_sources": [{"record_id": "Work:A", "json_pointer": "/spec/cases/0/problem", "target_pointer": ""}],
    "tuning_sources": []
  }],
  "measurement_bindings": [],
  "baselines": []
}
```

`problem_sources` 不是说明文字：程序实际读取冻结记录／已绑定 artifact 的 JSON pointer，重建 problem 并逐值比较。可按 `/input_signature`、`/output_signature`、`/parameters` 分开映射；tuning 同理。候选源码 digest 不是 commit，code/commit/pr_url 若提供需 `code_sources` 同样绑定。没有 measurement_bindings 则计时边界为 unknown，latency 保持 null，即使 RSI 中有数字也不自动冒充 public_call。

首次导入历史公共输入可加 `--base-input`；已有 view 禁止重新传该参数。`--expect-revision` 是必须的 CAS 前提。查询下一页必须同时传原 `--generation` 与 `--offset`；不能只用 offset 继续 latest。

### 当前已验证状态

最终范围回归 `final-scoped-2.log` **135 pass／185.878s／exit0**，其中适配器 **77 pass**（projection37、publish27、history13），另58项既有 MemoryReader／Store／Contracts／Workflow execution 测试通过。真实协议仅由 CPU fixture 重放，未执行 TPU/kernel；实际 Windows lock／junction／sharing retry／发布中断／恢复均有测试证据。

独立进程 CLI `cli-acceptance-residual.log` exit0：3个 RSI Run →2个公共结果+1个 invalid/unprojected；dry-run 不建目标、重复发布 written=false、query total=3，原 facts/best 不变。最新输入 SHA-256 为 `332cc1a5800b16068f688fcd44ece978899e3e6e8a9134e71f2ee8a7cd5ba8e1`，公共 content_hash 为 `sha256:ea5229cd5ee8dfba52cae3e082182765cbf4914adc146e7a919de8e2c1811d03`。generation 还绑定私有来源索引；这里仅将输入和公共输出 hash 用作此次验收证据，不声称跨独立 fixture 的 generation 必然相同。同一事实源的重复发布已验证幂等。

无 KM 环境 `no-kmem-residual.log` **116 tests = 41 pass +75明确skip／15.832s／exit0**，75项可选集成测试不能算通过；它们已在显式离线源码环境运行。现有已安装 LLOscope 的隔离环境 `llo-sdk-residual.log` **3 pass／7.735s／exit0**。KM 仍未安装到默认 `.venv`；未改系统运行依赖。

独立审查已经关闭原发现及四个相邻遗漏；最终核心整库 **988 tests = 961 pass +26 skip +1 failure／1369.851s／exit1**。77项适配测试在整库运行中再次全部通过；唯一失败仍为研究重复校验17>12，不宣称整库全绿。

证据均在 `.artifacts/kernel-memory-validation-2026-12-09/`：

| 日志 | 作用 |
|---|---|
| `projection-red.log` / `projection-green-2.log` | 新投影从缺失接口的失败到首轮通过 |
| `projection-evidence-red.log` / `projection-green-3.log` | timing 祖先、分类与 LLO 绑定的红绿验证 |
| `publish-red.log` / `publish-green-3.log` | 完整快照、CAS、历史保留与 Windows 深路径 |
| `history-red.log` / `adapter-green-1.log` | 精确 Context 读取／CLI 的红绿验证 |
| `adapter-controls-2.log` | 加强后的三组39测试合跑 |
| `real-protocol-controls.log` / `publish-controls.log` | 多 case／profile failure／锁／junction／中断控制 |
| `cli-acceptance.json` | 子进程完整链路、输入 hash 与输出 content_hash |
| `no-kmem-legacy.log` | 未安装 KM 时旧系统39测试通过 |
| `llo-sdk-control.log` | 现有 SDK 环境的归档 LLO 可用性读取 |

### 完整回归结果（首轮）

`core-regression-1.log`：`tests/` 全量 discovery **927 tests，903 pass、23 skip、1 failure，1757.620s，exit1**。失败名为 `test_research_regressions.ResearchRegressionTests.test_repeated_rounds_do_not_revalidate_ancestors_exponentially`，`tests/test_research_regressions.py:144` 期望基础快照读取次数 ≤12，实际17。使用没有 KM 测试搜索路径的独立进程复现仍为17（`research-failure-isolated-2.log`），该进程未导入三个新 Memory 模块。本次未修改 research 源码或此断言，也不把完整回归说成全绿。

同轮 `test_pk_ingress.PkFreezeTests.test_config_and_source_directory_links_are_rejected` 自身通过，但旧版 subprocess 输出读取线程有 `UnicodeDecodeError`。拥有该文件的会话已改为捕获 bytes，当前 `tests/test_pk_ingress.py:536–537` 无 text=True；已核验 `junction-utf8-recheck.log` 定向1 pass／exit0 无线程异常，`ingress-final.log` 38 pass，无 UnicodeDecodeError（两日志在 `.artifacts/pk-ingress-validation-2026-12-09/`）。这是另一会话修复，不改写首轮整库失败记录。23项 skip 主要为当前环境无 LLOscope SDK、Windows 符号链接权限及特定系统启动文件；skip 不是 pass。

### 独立审查闭环

初审返回 **Changes required**；原实现保留在 `review-original/`，发现已转为永久回归。第一轮修复后的原32个探针均达到预期（12个不安全输入正确拒绝、20个行为控制正确），实际 Windows sharing retry 与非空 WAL 的零写入拒绝也经审查者确认。

复核仍发现4项遗漏，已补 `review-residual-red.log`（4tests，1failure+4errors，含subcase）并修复为 `review-residual-green.log`（4pass／8.951s）：终态事件先于 completion marker 的正常追加窗口、不同 Workload 同名 case、非法/空 base input 的结构化错误、Decimal 指数限制与 traps。最终审查者仅重放这4个原复现并检查对应实现／永久测试，`reviewer-residual-closure.jsonl` 均满足预期，报告在此定向范围内无剩余缺陷。没有将定向闭环表述成穷尽正确性证明。

审查修复对应表为 `.artifacts/kernel-memory-validation-2026-12-09/review-closure.md`；最终3个模块指纹为 `review-residual-identities.json`。关键边界包括外层 Run/Context、Workload/case provenance、严格类型／tuning、只读 evaluator 重放、全局 ID 与发布前完整性检查、晚完成／晚 LLO、alias／placeholder／baseline、IR role、Git revision 语义、单次冻结读取、无上下文依赖的十进制指数移位，以及 Windows 并发和零源写入。

### 最终整库回归与交付边界

- `core-regression-final.log`：四项相邻遗漏修复前启动，尚未结束时由本会话停止，日志保留；没有结尾汇总，**不是一次通过或完整失败的验收运行**。
- `core-regression-residual-final.log`：最终核心 discovery **988 tests，961 pass／26 skip／1 failure，1369.851s，exit1**。唯一失败名与首轮相同，仍为研究历史重复校验17>12（日志1463–1474）；77项 Memory 适配测试再次通过。26项 skip 为缺少可选 LLOscope SDK、Windows 符号链接权限、缺少 Debian 系统启动文件；未把它们算通过。
- 运行开头/结尾均匹配 `review-residual-identities.json` 的三个适配模块，日志末尾 `FROZEN_SOURCE_DRIFT: []`。主会话在运行期间修改研究源码／测试／文档，所以**整仓并未冻结**；`concurrent-research-boundary.json` 是通知时观察而非补造整仓起始身份，`acceptance-final-identities.json` 是结束观察，确认研究两文件已变化、适配器与8个受保护核心文件未变。本次结果不能验收后来研究修复，也不覆盖历史17>12失败。
- `final-regression-counts.json` 保存本轮计数；本轮没有执行网站/site与auxiliary测试，不能把核心988项说成 `tools/verify.py all` 通过。
- `protected.json` 的8个原 RSI 核心文件 hash 未变；嵌套 Kernel Memory 工作树干净、HEAD 保持批准版本。
- 周记录目录 `knowledge-site/content/待办清单/` 在本 checkout 仍不可用；本任务禁止联网，未调用 note API、未补造周清单。只能在实际可访问记录时按最终已确认结果补记，不将未部署或未测 TPU 写成已完成。

### 可重放的实际验证命令

从仓库根目录运行；以下仅测试进程显式加载已批准的本地 Kernel Memory 源码，没有安装依赖或修改生产 sys.path。§8 的简写命令若在无 KM 环境执行，会明确跳过可选集成，不能替代本节的显式验收。

最终范围测试（135项；当前日志 `final-scoped-2.log`）：

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -c 'import sys,unittest; from pathlib import Path; sys.path[:0]=[str(Path("src").resolve()),str(Path("tests").resolve()),str(Path("kernel-memory/kernel-memory/src").resolve())]; names=["test_memory_projection","test_memory_publish","test_memory_history","test_memory","test_store","test_contracts","test_workflow_execution"]; r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names)); sys.exit(not r.wasSuccessful())'
```

整库核心 discovery（与项目 `core` 的测试范围相同，额外启用本地 KM 可选集成；不代表 site/auxiliary 也已跑过）：

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -c 'import sys,unittest; from pathlib import Path; sys.path[:0]=[str(Path("src").resolve()),str(Path("tests").resolve()),str(Path("kernel-memory/kernel-memory/src").resolve())]; r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests")); sys.exit(not r.wasSuccessful())'
```

无 KM 兼容验证：使用相同 `-I -B -X utf8` 与 `loadTestsFromNames`，仅添加 `src/tests`，不加 `kernel-memory/kernel-memory/src`；模块选前三组适配测试及 `test_memory/test_store/test_contracts`。对应 `no-kmem-residual.log`，结果116tests=41pass/75skip。实际子进程 CLI 重放脚本 `cli_acceptance.py` 和日志在上述证据目录；不依赖真实测量或已安装 KM。

## 10. 设计阶段历史记录（实施前）

- 2026-12-09：已只读核对公共 schema／导入与输出、内部 query/context、RSI contracts/store/memory/artifacts、归档 workflow_result/receipt 和现有 result-LLO 关联入口；形成本文。
- 文档检查：9 个本地文件引用均存在，实施勾选项均未标完成。实际用本机 PowerShell 验证；PATH 的 `python`/`python3` 仅解析到 WindowsApps 别名而未运行检查，未据此声称 Python 测试通过。
- 本次未实现任何适配函数、未生成或覆盖实验 memory、未执行测试／kernel／TPU、未安装或联网、未提交推送。§8 所有验收均待批准实施后执行。
- 本地 `knowledge-site/content/待办清单/` 本次查找不可用；遵守本次仅写方案、不联网的边界，未访问周记录 API、未补造周清单。待主会话有权访问周记录时，只能记录“接口方案完成待批”，不能勾选“Kernel Memory 已接入”。
