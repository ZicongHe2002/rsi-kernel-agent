# Baseline 诊断包与离线 LLOscope

此入口把**已有** baseline 与编译材料固定给 Profiler/Analyzer；它不编译、不运行候选、不连接 TPU、不改变预算、best/frontier 或执行协议。事实仍只保存在既有 ExperimentStore/ArtifactStore。

此页说明实际使用和验证边界。

## 能做什么 / 不能证明什么

- `llo-import`：逐字节归档本地 dump，调用可选 SDK `load`，保存 raw JSON、静态摘要与离线 HTML；LLOscope 0.3.1、0.3.4 的 HTML 包含可用的内置 Viewer。
- `llo-import --result <ID>`：把导入记录关联到已有 `workflow_result.v1`；result、Run/candidate/Context 必须一致，不重写原结果或性能结论。
- `llo-export`：从已归档导入记录导出 JSON/HTML，不需要原 dump 或 SDK。
- `llo-diff`：两个已归档导入记录的 SDK 静态比较，保留 matched/exploratory/ambiguous/incompatible/added/removed。
- `diagnostic-capture`：固定 parent、anchor、已有 Run/Evaluation/Profile、明确 snapshot、成本与 LLO refs。
- `design-begin --diagnostics`：显式选择每路线的诊断包，采用包内明确 Run，不改为 latest Run。
- Analyzer 的 `diagnostic` 工具只读本次输入已固定的 summary/cost/llo/comparison，不执行 SDK 或任何外部操作。

**外部 dump 与 source bytes 的关系仍是 `declared_unverified`。** `CandidateIdentity.build_digest` 是构建 recipe 摘要，不是 executable 摘要。当前 runner 没有绑定 LLO 文件清单的 producer attestation，所以同 compiler/target/flags、甚至静态 diff 为 matched，都不能证明它是测量时执行的程序。已知编译上下文不同时为 `separate_compilation`，否则为 `unverified`。

静态 bundle/spill 数是 listing 计数，不乘真实循环次数；schedule floor 是模型下界，不是 device cycles；逻辑 bytes 不等于 HBM counter；SDK FLOPs 不自动成为任务的 semantic FLOPs。没有完整 MLA 成本公式时必须保留未知，不能用 attention 组件量除以 full-cache public-call 时间并称为 MFU。

## 安装与环境

核心 RSI 仍无 LLOscope 运行依赖；只有执行新导入/比较时需要可选 SDK。普通 CLI、旧 manifest 与已归档诊断的读取/replay不需要 SDK。

支持 SDK **0.2.0、0.3.1 或 0.3.4、InspectionReport schema 3**，未知版本和额外 backend plugin 仍明确拒绝/标记 unsupported。新导入采用 `adapter_revision=3`，指纹包含 SDK Python 与 HTML/JS/CSS/JSON 资源；旧 revision 1/2 归档按各自原有版本策略与请求 digest 重放，同 key、同材料不会因默认 SDK 升级而重新分析。输入根目录和 SDK 安装环境必须可信，dump 内容只作数据。

Viewer 随 0.3.1、0.3.4 包内置；0.2.0 仍可输出普通静态 HTML，但不宣称具有新 Viewer。`LLOSCOPE_TPU_VIEWER` 自定义源码不在已固定的 SDK 指纹内，因此本适配器不使用该覆盖：HTML 会报 failed，已解析 JSON 不受影响。

推荐新建隔离环境，目录已存在时改用新的名字；不要覆盖原环境。下面只使用本地缓存，不自动联网：

```powershell
uv venv --offline --python 3.12 .artifacts/diagnostic-env
```

```powershell
uv pip install --offline --python .artifacts/diagnostic-env/Scripts/python.exe --no-deps .
```

```powershell
uv pip install --offline --python .artifacts/diagnostic-env/Scripts/python.exe --no-deps ./lloscope
```

若本机离线缓存缺少 resolver选择的构建器版本，安装会失败，不会联网。本次验证使用已有缓存 `hatchling==1.32.4` 后以 `--no-build-isolation` 安装本地SDK成功；这是验证环境选择，不修改嵌套仓库的build要求：

```powershell
uv pip install --offline --python .artifacts/diagnostic-env/Scripts/python.exe hatchling==1.32.4
```

```powershell
uv pip install --offline --no-build-isolation --python .artifacts/diagnostic-env/Scripts/python.exe --no-deps ./lloscope
```

不要安装 `[tpu]` extras 来做离线 dump 分析。本功能只调用 `load` 和报告渲染，不调用 `inspect`、AOT 编译、auto_tile、check 策略门禁或远端执行；无需 JAX、libtpu 或 cycle-analyzer。

新版 LLOscope 的 cycle 估算发生在上游 `inspect --cycle-tool <profile>` 阶段。已有 dump 的 `manifest.modules[trace].cycle_tool` 在新静态摘要的 `entry_cycle_models` 中独立分类为 `model_predicted / whole_entry`；引用的 JAXPR 路径与完整摘要须匹配归档。0.3.1、0.3.4 的原始 SDK JSON 带该记录并逐字核对；0.2.0 不提供该字段，保留它的 raw JSON 原样，RSI 摘要从已校验 manifest 读取，不因此丢弃可用的静态分析。只有 LLO、没有原估算时不补算，不把缺值填零，不将入口周期分配给单个 call。分类成本可能重叠，不求和冒充总数；这些数值不进入 benchmark 或 best。

## 离线操作顺序

**始终显式传 `--db` / `--artifacts`。** 下列路径是示例，必须换成你已检查过的Store与导入材料，不能通过创建空库“补出”历史baseline。命令会追加离线记录；`--help`不会建Store。

### 1. 固定导入声明

`import.json` 顶层必须恰为：

```json
{
  "schema_version": 1,
  "binding": "替换为下述 IdentityBindingV1 对象",
  "compile_context": {
    "mode": "unknown",
    "compiler": {"jax": null, "jaxlib": null, "libtpu": null, "xla_build": null},
    "target": {"backend": "google_tpu", "topology": null, "mesh": null, "device_kind": null},
    "flags": {
      "XLA_FLAGS": null,
      "LIBTPU_INIT_ARGS": null,
      "codegen_flags": null,
      "JAX_ENABLE_X64": null,
      "JAX_DEFAULT_MATMUL_PRECISION": null
    },
    "basis": {}
  },
  "hardware_profile": null
}
```

上面的 binding 字符串只是占位说明，不是可提交的schema样例。IdentityBindingV1必须包含：

| 字段 | 来源 |
|---|---|
| `task_id,workload_id,context_id,parent_id` | 既有精确Store记录，不根据shape相等推导 |
| `candidate_id,candidate_identity` | 必须等于ParentCandidate；identity为source/config/build三摘要 |
| `source_ref,config_ref,build_ref` | 实际ArtifactRef `{digest,size}`；分别匹配identity |
| `source_bundle_ref` | real要求完整源码包；synthetic或导入历史可null |
| `case_id` | Workload中case；无cases的通用历史输入用`workload` |
| `specialization_ref,input_manifest_ref` | 可null；已提供字段必须与所选case、固定config/Workload/source entry一致；若已有correctness回执，还必须在其原始工件闭包中 |
| `run_id` | 可null；有值必须测量该candidate与Context |
| `provenance` | 从Context读取，不由调用方重新标成real |

compile_context有值的compiler/target/flags字段，需要 `basis["compiler.jax"]={"artifact_ref":...,"path":[...]}` 这样的逐字段JSON证据；值与引用字段必须类型和值完全相等。缺值用null，不把未记录flags写成空列表。原manifest与归档 `lloscope-aot-target.txt` 中已知compiler/target冲突不能被全null声明遮盖；target marker与manifest互相冲突会拒绝。

硬件profile默认null，不使用内置峰值猜测。指定时必须含 `name,vmem_bytes,peak_bf16_tflops,hbm_bw_gbps,basis_ref`，basis_ref是已归档依据；这些是模型参考，不是实测性能。

```powershell
.artifacts/diagnostic-env/Scripts/rsi-workflow.exe --db D:/experiments/rsi.sqlite3 --artifacts D:/experiments/artifacts llo-import --spec D:/evidence/import.json --dump D:/evidence/dump --key parent-static-1
```

返回一个 `Decision`，其中 `details.type=llo_compile_attempt.v1`、`payload_ref`指向完整结果。SDK缺失/不支持/解析失败的记录可能成功归档，但其analysis状态不是parsed，不能据命令正常返回宣称分析可用。路径/身份/哈希错误则拒绝。

原目录只读；限制为4096文件、每文件64MiB、总计512MiB、深度32。拒绝链接/junction/路径穿越/不可移植名称/大小写碰撞。整个清单和每个原始文件都有摘要；manifest已有指纹被校验，不会重写。仅有 HLO 或 manifest 占位 unit、没有实际解析出的 LLO pass 证据时 analysis 为 failed，不以非空占位列表报 parsed；部分 trace 有真实材料时保留 partial 报告。旧 key 重试在读取目录前确定已存 adapter revision，按原 manifest 规则核对同一批字节；新 key 仍使用新校验，不因旧数据兼容而放宽。

### 1a. 实验 result 已有之后：直接交给 LLOscope

输入是**完整 dump 目录**，不是只挑一份 `.txt`。保留 manifest、同次编译的 final listing、schedule、resources、allocations，以及原有 cycle JAXPR。缺失的 pass 会体现在 coverage 中，不会重新编译补齐。

`--result` 指 Store 中的 `workflow_result.v1` Decision ID，不是任意 `result.json` 路径。继续使用上面的 `import.json` 身份声明：`run_id` 是此次 Run；`parent_id` 是指向此次 candidate 的 ParentCandidate，不是此次 candidate 的上游父版本。关联校验通过不代表外部 dump 已绑定实测 executable，链接仍保持 unverified/separate_compilation。

```powershell
.artifacts/diagnostic-env/Scripts/rsi-workflow.exe --db D:/experiments/rsi.sqlite3 --artifacts D:/experiments/artifacts llo-import --result RESULT_MARKER_ID --spec D:/evidence/import.json --dump D:/evidence/dump --key result-llo-1 --output-dir D:/evidence/analysis-new
```

新选项返回 `{marker, compile_attempt_id, analysis, files}`；不使用 `--result`/`--output-dir` 时仍返回原 Decision 格式。宿主也可以直接调用：

```python
from rsi_kernel_agent.workflow.llo_results import import_result_llo, read_result_llo, export_compile_attempt

link = import_result_llo(store, result_id, import_spec, dump_dir, key="result-llo-1")
linked = read_result_llo(store, link.id)
files = export_compile_attempt(store, linked["compile_attempt_id"], new_report_dir)
```

成功解析时导出 `import.json`（身份、清单、状态）、`evidence.json`（SDK 原始报告）、`summary.json`（RSI 分类摘要），成功渲染时另有 `report.html`。`analysis.html` 独立记录 available/partial/failed/unavailable 与 Viewer 能力，HTML 失败不会丢弃已解析 JSON。SDK 不可用等情形仍可导出 `import.json` 和明确原因。

导出目录必须不存在，即使是已有空目录也拒绝覆盖。若导出失败，已追加的导入/关联仍在 Store；使用新的输出目录重试导出，不必重新运行实验：

```powershell
.artifacts/diagnostic-env/Scripts/rsi-workflow.exe --db D:/experiments/rsi.sqlite3 --artifacts D:/experiments/artifacts llo-export --attempt COMPILE_ATTEMPT_ID --output-dir D:/evidence/analysis-another
```

这一入口是**显式的结果后处理调用**，尚未自动挂到 Controller/Evaluator 完成事件，也不采集远端缺失的 LLO。保存的 JSON/HTML 可在删除原 dump、未安装 SDK 的进程中读取和导出；HTML 含完整 LLO，仅本地归档，不自动分享。

### 2. 比较两份固定dump

```powershell
.artifacts/diagnostic-env/Scripts/rsi-workflow.exe --db D:/experiments/rsi.sqlite3 --artifacts D:/experiments/artifacts llo-diff --before llo-import:BEFORE_ID --after llo-import:AFTER_ID --key parent-candidate-static-1
```

这里的 `BEFORE_ID/AFTER_ID` 必须替换为上一步实际返回的ID。两个导入必须同Task/Workload/case、同SDK指纹/profile；SDK改变须用新key重新导入，不修改旧记录。v1不接受自定义AB axes、review pair、跨backend或unit名字强行配对。

`strict_static_eligible` 要求SDK明确matched、无context conflict、RSI编译上下文完整一致，且冻结原报告能够复核unit身份、静态值、delta算术和manifest provenance；比较行必须覆盖全部选定unit，不能把重复call site拆成伪matched行；两侧listing/schedule/resources/allocations必须齐全且对齐。implementation/provider/seed等上下文字段不能被伪造的matched标记抹除。有效输入signature（shape/dtype/layout）以及lengths或输入NPZ摘要也必须已知、一致；已提供的seed、数组sha256/storage_dtype均参与比较。缺layout/lengths等信息时保留unknown，不因同case或同source推断相同范围。

其他行的 `trusted_delta=null`，但不篡改raw SDK给出的matched/exploratory等状态；`issues`说明RSI额外缺证。读取/replay重建这些校验但不调用SDK。revision 2/3 会先核对 cycle 数据与原 manifest 相等；独立 cycle 模型记录不作为静态指令上下文差异，也不产生 cycle 差值。旧 revision 1 保留原比较规则。上述全部条件仍只涉及**静态材料可比性**，不是source或executable attestation，更不构成性能pass/fail。

### 3. 固定baseline诊断包

先在既有Store生成明确的snapshot（Python API `store.create_snapshot(task_id,key)`，或使用已有 `cards --key`取得snapshot）。它必须包含全部所需Run/Evaluation/Profile及刚导入的LLO markers。

`capture.json`顶层字段固定为：

```text
schema_version=1
binding=<IdentityBindingV1>
anchor_parent_id=<初始anchor，必须在parent祖先链上>
control_run_ids=[]
snapshot_id=<明确snapshot ID>
evaluation_id=<明确Evaluation ID，缺少则null>
profile_ids=[]
result_marker_id=<workflow_result.v1 ID，缺少则null>
compile_attempt_ids=[]
comparison_ids=[]
cost_spec=null
```

```powershell
.artifacts/diagnostic-env/Scripts/rsi-workflow.exe --db D:/experiments/rsi.sqlite3 --artifacts D:/experiments/artifacts diagnostic-capture --spec D:/evidence/capture.json --key round-parent-diagnostic-1
```

`runtime.availability`区分 `verified_existing_measurement/incomplete/unavailable/failed`。已验证表示既有Context协议下的证据链完整，不表示稳定提升、统计显著性或新硬件运行。正确性、原始多样本计时、Profile、原执行意图与回执分别核对；只拿到聚合latency/confirmed布尔不能冒充完整包。real Profile必须包含workflow_result选定的Profile，且有受支持的同Run Evidence与已验证profile report工件；空的available Profile不能满足完整基线。

初始anchor、本轮parent和control不互相覆盖。缺数据保留原因；同key重试返回原记录，改变输入要新key；后来补上blob不会升级旧包。包完成标记在所有证据保存之后append，中断可能留下无引用blob，但不留下半个“完成”包。

### 4. 供逐路线设计使用

建立strategy→bundle-ID的JSON，例如：

```json
{"strategy-A": "baseline-diagnostic:ACTUAL_ID"}
```

在既有 `design-begin` 命令附加 `--diagnostics <该文件>`。原来的assessments/parents/knowledge等参数不变；本功能不自动改变其处理规则。诊断包必须已经在本轮snapshot中，且与选定parent/Context一致。

未传mapping：旧request/manifest/packet行为不变。传入的路线：AnalysisRequest仍为schema2，新增feature flag与environment pin，其manifest format revision为7。没有新增全局“诊断ready”强制门禁，也不绕过旧执行/正确性门禁。

## 成本报告最小接口

`cost_spec={scopes:{scope_id:ScopeV1},terms:[...]}`。用 `profiler.diagnostic_contracts.scope_digest(scope)`得到scope_id，不能手填另一个范围的摘要。

ScopeV1字段：`case_id,boundary,component,input_signature,effective_lengths,length_basis_refs,invocations,included_ops,excluded_ops,coverage`。boundary为public_call/attention_core/kernel_unit/component；invocations当前只支持1；未知lengths用null。

每term固定：`id,role,model,inputs,input_bindings,scope_id,evidence_refs,assumptions`。

- role semantic/algorithm只使用compute_memory；padding只使用tile。
- `input_bindings`覆盖每个inputs字段：`{ref,path}`对固定JSON值严格校验，或 `{assumption}`指向明确假设文本。`dtype_bytes`、tile和hardware参数引用的末级字段必须是同名参数，不能用恰好相等的shape整数替代；缺少该字段时应明确写假设。
- workflow组装提供 `config/specialization/inputs/workload` 引用；不接收任意执行表达式。
- `length_basis_refs`的字符串指定上述引用；解析所选case对象的`lengths`字段，不把整个JSON对象当作lengths数组。没有对应字段不能声明已知lengths。
- scope的input_signature与固定config/case/specialization/manifest的`input_signature/input_arrays/arrays`统一核对；多个别名、同名形状/dtype/已知layout/hash互相矛盾时拒绝，不采用“第一个字段优先”。证据缺失保留未知。
- 每term保留已有calculate返回的公式、单位、假设、遗漏成本。
- partial/unknown scope、不止一个term或存在假设输入时，不生成完整scope总值；组件数值仍可供分析。v1只允许证据绑定的单个dense matmul组件总量：boundary为component/kernel_unit、component和唯一included op为matmul，两个输入形状必须是[m,k]/[k,n]，dtype宽度与模型一致。public_call/attention_core的完整总量保持null，单写coverage=complete不能补出完整公式。
- `observed_hbm_bytes`当前始终未知；没有自动MFU/TFLOP/s字段。

## 验证

以下检查只涉及软件及临时合成工件。真实SDK测试读取自建dump，不运行内核；real-protocol fixture只验证既有回执格式，不构成TPU测量。

```powershell
.artifacts/diagnostic-env/Scripts/python.exe -I -B -X utf8 -c "import importlib.util,pathlib,sys,unittest; root=pathlib.Path.cwd(); sys.path[:0]=[str(root/'src'),str(root/'tests')]; result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests',pattern='test_diagnostic_*.py')); sys.exit(not result.wasSuccessful())"
```

```powershell
.venv/Scripts/python.exe -B tools/verify.py smoke
```

旧接口定向回归范围和完整命令见实施计划§7。本副本已知缺历史 `baseline-repair-runtime2-job.json`，本任务不复跑all/auxiliary、不伪造该文件、不把相关测试改skip。

Windows无符号链接创建权限时，该用例会明确skip；独立Windows junction用例仍需执行。SDK不存在时真实SDK测试明确skip，不能把它当完成SDK验收；应在安装SDK的隔离环境运行。

## 2026-12-07 离线验收记录

批准范围内的实现与限定验收已完成；没有Git提交/推送。以下均为本轮实际运行，不代表硬件或全仓验收。

| 检查 | 实际结果 |
|---|---|
| 新诊断测试，隔离环境安装LLOscope 0.2.0/schema3 | 81项：80通过，1项Windows symlink权限skip，33.288秒，exit 0 |
| 新诊断测试，无SDK环境 | 81项：70通过，10项SDK用例按条件skip、1项symlink权限skip，22.688秒，exit 0；SDK用例已在上行实际执行 |
| 13个受影响旧接口模块 | 134通过，425.803秒，exit 0 |
| `tools/verify.py smoke` | 88项：87通过，1项Windows symlink权限skip，5.323秒，exit 0 |
| 已安装wheel的CLI，仓库外临时cwd | 5组help无写库；两次import→diff→capture通过，新增Run=0、best/Run状态不变 |
| 无SDK独立子进程冷重放 | 删除原dump后，归档诊断payload严格相等，exit 0 |
| 临时端到端 | 两份dump→比较→诊断包→显式design→Analyzer只读工具→Publication重放通过（包含在新诊断测试） |
| 独立审查后的复核 | 原8项发现及4类已报告邻近复现均修复；复核仅覆盖这些场景，不等同无缺陷保证 |
| 范围检查 | 禁止修改的核心/runner文件无diff；两个嵌套仓库干净；仍在原main/HEAD；`git diff --check`无错误 |

Windows junction测试实际通过，未随symlink测试一起跳过。测试中出现asyncio慢任务提示，但没有失败；离线构建最初因未缓存的hatchling版本失败，改用已有缓存1.32.4后成功，未联网。新增故障测试均使用临时SQLite、合成receipt或手写静态文本，没有伪造原历史工件。

本轮强化的边界包括：伪造matched/重复或遗漏比较unit拒绝；缺pass不升strict；config/输入descriptor别名冲突拒绝；不同lengths/seed/数组摘要不混用；空/错误Profile不能满足完整baseline；成本总量不靠scope自称complete；AOT target冲突可见。

日志位于忽略目录 `.artifacts/baseline-diagnostic-validation-2026-12-07/`：`diagnostic-tests-final.log`、`no-sdk-final.log`、`regression-acceptance.log`、`smoke-final.log`、`installed-final.log`。这些是本地软件验收材料，不是正式硬件实验结果。

没有运行已知缺历史文件的all/auxiliary；没有执行TPU或原候选。2026-12-07周记录未同步：真实content目录不可见，note API仍为401；未改认证或建替代个人记录。

## 2026-12-09 Result → LLOscope 适配验证

新版源码支持两版 SDK，result 关联通过额外 `result_llo.v1` marker 保存；原 `workflow_result.v1` 不变。当前已完成的软件验证：

| 检查 | 实际结果 |
|---|---|
| 新适配测试（修复后） | 17 项；0.3.1 下 16 通过、1 项旧 SDK 专属跳过；0.2.0 下 7 通过、10 项新版专属跳过，两环境合计覆盖全部用例 |
| 0.3.1 下诊断＋适配（修复前） | 94 项：93 通过、1 项 Windows symlink 权限跳过 |
| 安装 wheel 后同套回归（修复后） | 98 项：96 通过、2 跳过（1 项旧 SDK 专属、1 项 symlink 权限） |
| 原 0.2.0 环境兼容（修复后） | 98 项：87 通过、11 跳过（10 项要求 0.3.1、1 项 symlink 权限） |
| 项目 smoke | 88 项：87 通过、1 项 symlink 权限跳过 |
| 原已安装 revision 1 真正生成的归档 | 新代码在无 SDK 进程中重放 import/comparison/bundle 全等，同 key 重试返回原记录 |
| 安装版 CLI | 仓库外 cwd：导入随仓 LLO fixture、关联 synthetic result、导出 JSON/HTML 成功 |
| 无 SDK 冷导出 | 独立进程导出的 HTML 与原报告字节一致，无需重新分析 |
| Controller 真实软件路径的 result 后处理 | 使用 SyntheticBackend 完成 6 个 job 后关联其中一个实际产生的 workflow_result；JSON/HTML 导出通过，Controller 状态、预算、best/frontier 和原 result 不变 |

修复前完整核心回归：869 项，845 通过、23 跳过、1 失败（1185.439 秒，exit 1）。指定独立审查返回 3 项适配问题：0.2.0 的 cycle manifest 兼容、revision1 重试校验顺序、无 LLO 的 manifest 占位误报成功。三项均已补红灯测试并修复；新测试共 17 项，在新旧 SDK 环境分别验证适用用例。

修复后的完整核心回归已结束：**948 项，26 条 failure、19 条 error、41 项 skip，exit 1**（1655.331 秒）。failure/error 包含子测试，不能简单相减得到通过数。此次共享工作区已新增其他会话的 PK/Kernel Memory 测试：44 条 PK 报错记录发生在缺 PyYAML 的隔离解释器下，另 1 条为下述已有研究重放失败。适配用例无失败，源码与修复后摘要一致。

显式设置 `RSI_PK_METADATA_PYTHON` 为已有 PyYAML 6.0.4 的项目解释器后，PK 入口 **38 项全部通过**（18.348 秒），未安装依赖或修改 PK 模块。该重跑单独记在 `pk-explicit-interpreter.log`，不把原始整仓失败改记为通过。41 项 skip 包括可选 Kernel Memory 包缺失 36 项、Windows symlink 权限 3 项、旧 SDK 专属 1 项、Debian 启动文件缺失 1 项。

**本次离线适配已完成实现、指定审查修复与软件验证；整仓仍非全绿，硬件和未覆盖的可选模块不在本次通过声明内。**

研究输入/回归另跑 19 项，18 通过、1 失败；修复前两套唯一失败均为 `test_repeated_rounds_do_not_revalidate_ancestors_exponentially`，在无 SDK 环境和原未修改诊断模块对照下均为 17 次读取，超过上限 12。本次不修改该研究模块或阈值。

日志、验收记录和可打开的示例在 `.artifacts/lloscope-update-2026-12-09/`；本地示例说明明确区分 synthetic result 与随仓 LLO。未运行 TPU、AOT、真实 cycle SDK 或浏览器交互验收。没有提交或推送。

## 未纳入本版

受控compiler producer attestation、runner自动LLO采集、真实baseline/TPU执行、完整MLA成本模型、双路线自动搜索、MathReview验证、稳定性能确认策略、Memory迁移均未实现。诊断coverage不是这些门禁的替代品。

周记录按AGENTS.md维护；当前真实知识库目录不可见、笔记API返回401时，只报告无法同步，不修改认证或创建替代个人清单。
