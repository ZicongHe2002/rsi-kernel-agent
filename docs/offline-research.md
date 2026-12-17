# 离线研究：诊断、来源与数学审查

新增的是**显式宿主 API**，不是自动优化服务。它把已有 baseline 诊断、原始来源和数学检查固定给 Analyzer；不会编译/执行候选、调用模型服务、联网搜索、发布 Plan 或改变 best/预算。

## 使用顺序

```python
from rsi_kernel_agent.workflow.research import (
    prepare_research, research_manifest, seal_research, revise_research,
)
from rsi_kernel_agent.profiler.analyzer import Analyzer

initial = await prepare_research(store, knowledge_client, spec, key="research-1")
manifest = research_manifest(store, initial.id)
analyzer = Analyzer(manifest, artifacts=store.artifacts)
packet = analyzer.packet()       # 宿主负责模型；模型只使用 packet 中的只读工具
# result = analyzer.advance(response)  # 继续宿主回合，直到真实返回 result
# draft = seal_research(store, initial.id, result, key="draft-1")
# revised = revise_research(store, initial.id, draft.id, host_reviews, key="review-1")
# next_manifest = research_manifest(store, revised.id)  # 新输入、重新研究，不覆盖旧结果
```

这里的 store、KnowledgeClient、spec、response 与 host_reviews 都须由可信宿主显式提供，不自动发现生产库或执行字符串。旧 CLI/MCP、search_sources 与原研究/执行流程不自动切换。

## 准备输入

`spec` 精确字段：

- `schema_version=1`。
- `analysis_request`：合法 AnalysisRequest v2、一个 Strategy，包含 `route_progress=1`、`baseline_diagnostic=1`，其 parent/Context/Run/profile/evaluation/snapshot 全部与已归档诊断一致。不要提前加 `offline_research` 标志或执行/预备阶段字段。
- `case_id`：必须等于诊断 case。
- `problem`：`expression, domain, assumptions, inputs, outputs`。domain/assumptions 是文本数组；每个输入/输出为 `name,shape,dtype`。已有 Workload 描述及诊断绑定的有效输入描述（config、case、specialization、input manifest）必须一致，不能在 Workload 缺字段时忽略其他已归档的 shape/dtype。缺 descriptor 显式为 `declared_with_missing_descriptors`。即便 descriptor 相同，公式仍是宿主声明，不是代码的自动数学提取或等价证明。
- `search_requests,catalog,max_reads`：沿用[定向检索实现](../src/rsi_kernel_agent/scoped_discovery.py)，硬件目标由宿主给定，目录不是 qrels。先核对本地身份，再进行有界 search/fetch。

同 key 同输入返回首次固定结果；改变输入必须新 key。Knowledge 不可用可以归档缺证研究，不能凭空补来源。原始资料引用为 `ResearchSource`，不转换为已审查 MethodRecord。原始 revision 与解码正文 hash 分别保留；未读取候选不成为来源引用。

输入 manifest format revision 为 **8**，feature 为 `offline_research=1`。旧 revision 1..7 保持原行为。`research_manifest()` 和 `load_manifest()` 重放只用存档；不连接 Knowledge，不更新旧缺证状态。研究输入扩展已验证的原基础 manifest，而不是重新从活动存储生成其可用性；后来补回缺失 blob 不会改变同一研究输入。

多轮历史的验证只在一次同步调用内共享结果；同一捕获已验证的完整 ArtifactRef 在依赖合并时无需重复读取，每个 manifest 的冻结清单仍独立检查。新一次调用重新验证记录与字节，篡改或缺失不会被持久缓存掩盖。最多允许 **16 条 `previous_input_id` 链接**（初始输入算0）：缓存保留验证过的实际链长，冷读、预热缓存和同key重试执行同一限制；第17次修订在写入新制品和Decision之前拒绝。循环或旧版已写出的过深输入也会拒绝。这不是跨进程缓存，也不改变 ArtifactStore 的完整性契约。

## Analyzer 输出

原有 proposal 字段不变，仅 opt-in 增加顶层 `research`，其键必须恰好覆盖 `plans` 的 ID。每项包含：

| 字段 | 意义 |
|---|---|
| route_kind | implementation 或 algorithm |
| origin | source_derived、self_derived 或 mixed |
| original / transformed | 固定问题原式与拟议变换/执行组织 |
| domain / assumptions | 明确输入域和所需前提 |
| derivation | 等价性或依赖论证，不是正确性布尔 |
| source_refs | 成功读取且本路线可引用的原始来源；自主推导可为空 |
| review_id | null，或固定宿主 review 对象的 canonical SHA-256 |

每个假设摘要绑定原 Plan 内容、被引用的 observation 正文、calculation 完整记录及其递归依赖、变换/域/前提、problem、Task/Workload/Context/case、parent 三摘要和诊断身份。保留相同观察/计算 ID 但修改其正文，不能继续使用旧审查；换 Plan ID 也会产生新摘要。来源陈述最多是 source_claim，引用文字不验证因果或数学结论。

审查修复强化了假设摘要，修复前生成的研究 draft/review 不作为新版通过证据。旧制品原样保留；要使用同一想法，重新生成草稿并绑定新摘要下的检查记录，不能替换旧摘要或伪造已审查状态。

结果状态：`research_draft`、`research_design_reviewed` 或 `research_refuted`。已审查设计至少要求推导 reviewed_under_assumptions、数值 passed、成本非unknown，且无 failed/refuted。所有状态均为 `executable=False`、`mathematical_proof=False`、`candidate_correctness=not_checked`、`performance=not_measured`；目标精度仍可能 not_checked。

可以返回空 plans 与 needs_research 等原有 outcome，不要求编造方案。后续输入保留旧审查历史；没有提交新审查不会擦掉旧失败。修改变换可重新研究，但不能复用旧 review_id。

`research` 只读工具提供 summary/retrieval/source/review；review 包含完整报告、脚本/输入/日志的已归档内容，二进制证据显式不作为可读正文。Analyzer 没有搜索、shell 或执行工具。

## 宿主数学检查

review 对象精确字段：`schema_version=1, hypothesis_digest, derivation, numerics, finite_precision, cost`；后四项均为 `{status,report_ref}`，report_ref 是 ArtifactRef `{digest,size}`。未做的检查 report_ref 必须为 null；已做的报告与全部附件都必须存在且哈希匹配。

- **derivation**：pending / reviewed_under_assumptions / refuted。报告包含假设摘要、reviewer、status、相同 domain/assumptions、reasoning、counterexamples。
- **numerics**：not_run / passed / failed。报告包含版本/假设摘要/domain、precision、seed、cases/failures、max_abs_error、atol/rtol、exit_code/status，以及 reference/transformed/harness/inputs/log 的五个 `*_ref` 和 independence 说明。参考与变换脚本不能是相同字节，计数和退出结果必须自洽；`rtol=0` 时若 `max_abs_error>atol`，不能声明 passed。`rtol>0` 时仅有最大绝对误差不足以重建逐元素判定，不伪造参考值或据此认证数值正确。
- **finite_precision**：not_checked / checked_in_declared_domain / failed。已做时固定 reviewer、precision、domain、risks、result_ref 与假设摘要/status。
- **cost**：unknown / partial / modeled。报告有 scope、假设摘要、original/transformed 两份现有 calculate() 模型记录，重算验证结果。未建模的转换、同步和资源压力不能当零，也不自动生成加速比。

重要限制：校验器核对**结构、身份、自洽性和可重放模型**，不证明引用原文真确、不认证审阅者身份、不证明脚本确实独立，也不靠脚本不同就认定执行真实。宿主须实际执行审阅后的检查并提交真实报告；不得用模型填充的通过状态冒充实验。不运行任意传入脚本。

`tests/research_math_example.py` 是固定的合成示例：Decimal 独立点积与 float64 转置外积，26 组 A[2,4]/B[4,3] 数据，并用错误的非线性变换检查反例。不是 BF16/TPU/MLA 候选验收，也不是一般符号证明系统。

## 隔离与验证

研究仅追加 `research_input.v1` 与 `research_draft.v1` Decision/Artifact。旧 `validate_result` / `publish_result` 与 Intake 的独立 Publication 读侧均拒绝研究结果；即使构造形似 publication 的 marker，也不能借此绕过研究边界。没有修改数据库 schema、Controller、runner、预算、Oracle 或现有候选。

运行新增软件检查：

```powershell
.venv/Scripts/python.exe -I -B -X utf8 -c "import importlib.util,sys,unittest; sys.path[:0]=['src','tests','knowledge-site']; r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['test_research_inputs','test_research_review','test_research_workflow','test_research_regressions'])); raise SystemExit(not r.wasSuccessful())"
```

固定响应的 Analyzer 回放检验协议，不证明模型实际自主发现了新算法；需要另行标明宿主真实研究的证据。真实 baseline、实际性能收益、个人知识库和硬件均不在本地软件验收中。历史全量缺失的输入不会被本功能制造或跳过。最终运行记录另附于批准方案，未记录前不宣称整体验收完成。
