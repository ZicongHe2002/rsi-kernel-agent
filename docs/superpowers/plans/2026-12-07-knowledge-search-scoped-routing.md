# Knowledge Search Scoped Routing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **状态：Native 实施、限定验收与独立审查闭环完成（2026-12-08）。** 用户明确批准“批准 Native 实施”后执行；112项受影响回归通过，真实MCP23场景/15集成检查通过，独立审查4项发现均修复并关闭。未提交、推送或切换分支；真实库/人工独立标注/硬件适用性不在已验证范围。详见§8。

**Goal:** 在不猜测硬约束、不证明适用性的前提下，把显式目标的阅读候选、机制参考、条件依据和未知项分开，并为有限预算保留可审计的目标／条件阅读机会。

**Architecture:** 保留现有词法候选生成、MCP 和旧 discovery 路径，新建 opt-in `search_scoped_sources`。可信宿主显式提供目标请求及已审阅、revision 锁定的来源目录；分类和配额只决定阅读优先级，不认证硬件适用性。缺声明时进入 unknown；不从正文或评测标签自动补齐。

**Tech Stack:** Python >=3.12、标准库、现有 `KnowledgeClient`/stdio MCP、unittest；无新依赖、向量库、模型或服务。

**Spec:** [原方案 §6.5](2026-12-07-knowledge-search.md#65-技术硬件workload-干扰补集已执行严格目标未全通过)；[技术干扰验收](../../../.artifacts/knowledge-search-validation-2026-12-07/technical-confounders-001/acceptance.md)。后者为本地忽略目录证据，以下保留必要结论，不能假设源码分发含它。

## Global Constraints

- 设计阶段（2026-12-07）仅写本方案；2026-12-08 的新批准允许 §6 新文件及必要交付记录，不授权改旧生产路径、旧计划/语料/分数或认证。
- 不提交、推送、切分支，不动嵌套仓库，不运行硬件、原候选或缺历史输入的 all/auxiliary，不重复旧评测。
- 实施范围不含 Analyzer、诊断、Memory、runner、实验协议、外网接入或通用 NLP；新结果不可自动喂给这些模块改变决策。
- 原 `diagnostic-v1`、`representative-v1`、`technical-confounders-v1` 及其 qrels/权重/阈值/历史报告不改。新契约使用独立 v2 文件，旧失败保持失败记录。
- `AGENTS.md` 周记录仅可登记有依据的完成；实施后尝试原站点 revision 更新，不改认证或另建清单。2026-12-08 已重新确认本地 content 目录缺失、无凭据只读周记录查询返回 401，因此本次尚未同步。

## Review Focus

- 未标注、仅有自由文本或 fixture `declared_*`：必须 unknown，不能变成 target；Task 1 测无声明与伪造字段。
- 版本/声明/quote 冲突：不能任选首个或最新；Task 1/2 测重复冲突、stale、错误 evidence locator。
- 条件参考链、混合覆盖声明：无递归无隐藏读取，多声明不能拼成虚假目标；Task 1/2 测单声明同轴、显式直接条件链接。
- B 不足、共享来源跨目标、读取失败：不能重复扣额或用跨平台资料补目标名额；Task 3 测 B=1/2、顺序、共享和失败。
- 新旧接口混用：老调用完全保持，v2 不降级成 schema1 或宣称语料原子快照；Task 4 测两入口及真实 MCP。

---

## 1. 为什么是契约修正，而不是调权重

技术补集已验证：8 个正例首位正确；两个领域内负例分别读到 CUDA-only、`excludes prefill` 来源；两例 B=2 的条件参考排第5/4，被干扰项挤出。原因是现有 OR 词法匹配没有硬件/workload 约束语义，且 RRF 没有条件名额。它遵守旧契约，**没有把这些来源认证为适用**。

推荐新增明确的调用方协议和来源声明，不从“TPU”“not/excludes”字面自动推断。一切“匹配／冲突”在本方案中均指**声明层的一致／冲突**；声明可能错误、适用性仍 unknown。

## 2. 最小接口及信任边界

### 2.1 新入口，旧路径不变

```python
async def search_scoped_sources(
    knowledge: KnowledgeClient,
    requests: list[dict],
    *,
    catalog: dict,
    max_reads: int = 8,
) -> dict: ...
```

- 位于新 `src/rsi_kernel_agent/scoped_discovery.py`；首版**仅本地 Knowledge**。无 `external` 参数、无新 CLI flag、无 MCP schema 变更。
- 现有 `search_sources(... mode='directed'|'exploratory' ...)` 原样保留。旧 mode 仍只是旧行为，不假装升级为新保证；旧 CLI 和旧返回 schema1 不迁移。
- 可信宿主先加载/验证 catalog，然后调用新函数；工具请求、网页文本、普通 note 正文不能替换这个 catalog 对象。代码不提供“从任意目录自动找配置”功能。
- 初始产品成本：宿主必须准备/审阅结构化目录并显式改用新 API。没有目录的个人库不会自动改善成目标定向；这比引入 MCP 字段、元数据编辑 UI 和自动标注更小，也更保守。

### 2.2 请求：目标由谁给定

每个 request 精确字段：

```json
{
  "request_id": "decode-route",
  "query": "DMA overlap",
  "purpose": "targeted",
  "target": {"hardware": "tpu", "phase": "decode", "density": "dense"}
}
```

- `purpose` 为 `targeted|mechanism`；targeted 的 `hardware/phase/density` 至少一项非 null，mechanism 的 target 必须 null。
- 首版规范值：hardware=`tpu|cuda_gpu|null`；phase=`decode|prefill|null`；density=`dense|sparse|null`。不做 TPU 型号、CUDA 版本、形状/精度的推导；这些未建模条件始终未验证。
- query<=1000 字符；1..8 个唯一 request_id、B=1..32，bool 不接受为 int。相同 query、不同 target 是不同请求；只可共享 search 调用，不可合并分类/配额。
- target 必须由用户或可信工作流输入显式填写；调用方保留其来源。**禁止从 query/诊断文字/文档/词面否定自动填写**。不认识的值输入错误；null 是未约束，不是推断出的任意适用。

### 2.3 来源目录：原文声明，不是 qrels

catalog 为版本化有限 JSON（≤2048 entries、规范 JSON≤2MiB），随结果输出 SHA-256 digest。每条精确绑定 `(document_id, revision)`，一条内容如下：

```json
{
  "document_id": "Research/tpu-pipeline.md",
  "revision": "<原始文件字节 SHA-256>",
  "declaration": {
    "source_kind": "implementation",
    "hardware": {"allow": ["tpu"], "exclude": [], "closed": true},
    "phase": {"allow": ["decode"], "exclude": ["prefill"], "closed": true},
    "density": {"allow": [], "exclude": [], "closed": false},
    "condition_refs": [
      {"document_id": "Research/buffer-ownership.md", "revision": "<SHA-256>"}
    ]
  },
  "reviewed_by": "owner-or-host-review-label",
  "reviewed_at": "2026-12-07T12:00:00+08:00",
  "assertion_kind": "source_declared",
  "evidence": [
    {"field": "hardware", "start": 100, "end": 150, "quote": "<完整原文字串>"}
  ]
}
```

目录外层 `{schema_version:1, entries:[...]}`，source_kind=`implementation|mechanism|condition`。document_id 必须为安全、规范的相对 Markdown ID（禁止绝对路径、`..`、URL、隐藏/链接绕行），revision 为64位小写hex；实际读取继续由 NoteStore 权限/路径边界决定，目录不是授权书。这是新增**宿主侧目录数据**，不写回笔记、不建数据库、不从模型文本自动生成或默认相信来源自写的字段。

规则：

- allow/exclude 只取对应规范枚举且无重复；`closed=true` 表示审阅者确认原文声明该维度是封闭范围，不能仅因列举一个例子就设置。支持跨设备的文档可列多个 allow，但这仍不是实验验证。
- 每条至少一项 evidence；其 field 为 `source_kind|hardware|phase|density|condition_refs`。每个非空/closed 的维度、source_kind、非空 condition_refs 都需对应 evidence；quote 非空≤2000 字符，最多16项，引用范围按解码文本字符计，整数满足 `0<=start<end` 且 `end-start=len(quote)`。检索前只能验证结构、目录来源及 revision 绑定；完整 fetch 后才能核查 `content[start:end] == quote`。
- condition_refs 是**宿主审阅的依据链接**：父来源必须明确提出对应前提，父 evidence 引用该前提；宿主选择解释它的 condition 来源，后者也须有自己的证据。它不表示父文档原作者背书该链接，也不表示前提已在当前任务成立。缺链接条目／revision不符只记condition_missing，不自动补一个相似来源。
- reviewed_by 是审阅归属标签，不是认证凭据或密码学签名；只有可信宿主已批准的目录才可调度。即使 quote 存在，也只是声明可追溯，不证明声明真实或针对当前任务成立。
- 同 ID 多 revision、重复条目且内容不同、allow/exclude 相交、无证据字段、未知 schema：目录整体拒绝（参数错误、零工具调用），不任选一条。完全相同条目可规范去重。
- 当前 search 行 revision 与目录不符：`unknown/stale_annotation`，不进入目标/条件保留名额。同 ID 在多查询出现不同 revision：现有 `RevisionConflict` 级别隔离，该 ID 不读取，显式 deferred。
- **没有结构化标注：** 所有候选 unknown；targeted 不用它们填目标额度，mechanism 可按未知参考阅读。没有自动 NLP/否定解析，普通文档包含“CUDA-only/excludes prefill”仍不构成可靠冲突，必须有可信目录声明。
- fixture 的 `qrels`、`declared_hardware/workload/scope`、`target` 标签不得传入分类器。新测试中 catalog 是独立输入文件，来自单独的逐源声明设计；qrels 只在跑完后评分。两者来自同一代理时仍须明确非独立人工标注。

## 3. 分类：分组可见，不把所有参考删除

每候选针对每个请求分类，输出 `declared_relation` 和 `lane`，不是全局标签。逐**单条声明**判断所有明确目标维度，不能把两条条件不相容的声明拼成一个 match。首版每文档仅一条矩形scope：多值allow意味着声明覆盖其笛卡尔组合；若原文仅分别支持“TPU decode、CUDA prefill”而不支持交叉组合，不能合并allow，必须保留unknown或拆成独立来源后另行标注。解析器不从正文替审阅者证明这种语义。

- 维度在 exclude，或 `closed=true` 且不在 allow → conflict。
- 否则目标值在 allow → match；否则 → unknown。不从未列举推断 exclude。
- 汇总优先 conflict，其次 unknown；所有已给目标维度 match 才称 match。未给维度不补猜。

| 情形 | lane | 阅读规则 |
|---|---|---|
| targeted + implementation + 所有给定维度声明match | `target_candidate` | 可占目标名额；名称明确是候选，`applicability=unknown` |
| 目标候选的显式直接 condition_refs，且目标revision一致、kind=condition、无声明conflict | `condition` | 可占条件名额；关系可为unknown（有条件依据，不是匹配实现） |
| 明确mechanism/condition但未成为直接条件；或可靠目标conflict | `reference` | 保留摘要、冲突维度、出处；不占目标/条件保留额度 |
| 未标注、stale、给定维度部分unknown、无可信审阅 | `unknown` | 清楚标原因，不冒充target；targeted只展示，不自动读 |

读取后 quote 不符、正文/版本不可用 → `unavailable`，保留尝试记录、不发成功 capture。正文说“已验证”也不能升级 `applicability`。**审查澄清（2026-12-08）：首版每来源仅一个 source_kind，implementation 才能是 target、condition 才能占条件额度，因此同来源跨请求兼任 target 与 condition 不可表达；原先暗示可兼任的示例不成立，不扩展为多角色目录。** 同来源对不同请求可为 target/reference/unknown，condition 来源对不同请求可为 condition/reference；同一请求不能因自引用充当其独立条件，self-link记无效条件、不得多算覆盖。

机制探索没有目标优先级：机制、条件、implementation、unknown 都是可读参考，保留原source_kind；按原相关性/RRF/公平轮次取读，不设置目标名额，也不从匹配词推断硬件适用性。未标注来源仍可通过正常完整fetch读为unknown，不因没有annotation而伪造quote验证；凡使用了annotation的分类则必须在fetch后验证其evidence。新首版不做“自动由targeted退到mechanism”；用户要读跨平台参考时另发显式 mechanism 请求。

## 4. 候选收集、条件链接与预算

### 有界收集与身份

- 每唯一原query照旧使用 `C=min(128,max(32,4*B))`、page_size=50，最多8 query/1024摘要/24页search；只改变调度，不调词法权重。候选排序保持已有每查询rank；融合用 Fraction RRF `1/(60+rank)`，重复query仅投一票。
- 条件查询不凭语义臆造：只跟随**已在有界候选中且声明match的目标条目**的condition_refs；每目标最多4条、每request最多8条、整次调用最多32个distinct linked candidates。超限按父rank、ID稳定截断并deferred；**无递归**，环不展开。
- 链接是可信宿主目录内的local note ID，不是检索文本中的任意URL。候选摘要可来自catalog的ID/revision（标明 `origin=condition_link`、尚未读取），不为每条先做全文 fetch；选中后仍走正常 expected_revision 完整fetch。这新增了有限的“已声明前提”候选通道，必须在结果limits里披露，不能当免费阅读。
- 同来源 `(id,revision)` 全调用最多一次fetch尝试；跨请求分类各自保留（同一文档可对TPU为target、对CUDA为reference）。正文哈希相同但ID不同不合并。

### 调度顺序（预先分配、不退款重试）

使用稳定request_id作同分tie-break；不使用传入顺序。每请求的target队列按RRF降序、该请求原rank升序、来源键升序，机制队列同样排序；条件队列按父目标原rank、condition_refs序号、来源键升序。先完成候选/声明分类，再建立最多 B 个来源尝试的计划：

1. **目标轮**：对每个存在target_candidate的targeted请求选一个未选最高rank目标；跨请求共享来源视为这些请求已有目标机会、不再扣额。轮内按队首相关性/RRF、request_id排序。所有可服务定向请求的首个目标机会优先于条件或参考。
2. **条件轮**：仅针对计划中已有目标来源的请求，为其已选父目标提供一个最高优先直接条件；按父rank、ref顺序、ID排序。跨请求同一条件共享一次；条件不能算成该请求的目标实现配额。缺声明／链接／可用候选 → `condition_missing`，不拿跨平台参考假装补齐。
3. **剩余轮**：定向请求只可继续读剩余target或已选父目标的condition；显式mechanism请求用普通参考/unknown队列。每请求每轮最多一个未选来源，稳定RRF顺序。无符合池的候选就留空，不强行花完B。定向reference/unknown不自动借用剩余目标额度。

| 场景 | 明确保证与限制 |
|---|---|
| 单targeted、B=1 | 最多一次目标尝试，条件/参考deferred；无目标候选则0读，参考仍可见，不用它填空 |
| 单targeted、B=2 | 有目标+有效直接条件时各一次尝试；没有条件时明确missing，可用第二名额读另一目标；无第二目标则留空 |
| N个目标请求、B<N | 最多服务B个独立来源，按确定排序列出未服务请求；不能保证所有路线都覆盖 |
| 多请求、B=N | 先保证首目标机会，通常无条件名额；要同时覆盖每个条件通常需更多预算，不作固定充分性承诺 |
| 文档被共享 | 一个来源尝试覆盖多个请求中相应的lane机会；不得把某请求的reference当该请求target，query重复不能重复获配 |
| 目标读取失败 | 失败消耗1名额，无自动补读/读新revision。其已计划条件仍可读取，标 `orphan_condition`，不记该请求目标成功 |
| 条件读取失败或超长 | 消耗名额、`condition_unavailable`；不改读跨平台参考、不伪称条件已覆盖 |
| 数据在search/fetch间变化 | 原expected_revision拒绝，成功capture为空；重试须新调用、另预算。已知跨query版本冲突的ID在计划前隔离、不扣正文额度 |

B计来源级尝试，分页仍不另计；全文≤240000字符，错误/部分读取不成为成功来源。每个候选状态为 `not_selected|planned|read|unavailable`；把“分配机会”与“成功完整读取”分别记录。未被候选上限收集到的项只报告total/returned，不声称不存在目标/条件或全库完整。

## 5. v2返回、兼容成本与回退

新入口固定 `schema_version=2, contract='scoped_reading.v1'`；不复用旧 mode 字段掩盖行为变化。返回：

- `requests`：显式请求副本；`catalog_digest`、`policy_version`。
- `candidates`：去重来源键、ID/revision、origin；每request的 `lane/declared_relation/reasons/source_kind`。可见候选摘要不是已读证据。
- `read_plan`：来源键、服务的 `(request_id,lane)`、计费attempt；`documents`：原capture形状不变，仅有完整验证成功者。
- `reading_status`：逐来源attempt/outcome及`parent_target_read`；`deferred`：request/source/reason（`candidate_limit|target_missing|target_unknown|conflict_reference|condition_missing|budget_limit|revision_conflict|read_failed|invalid_declaration_evidence`）。
- 原真实 `request_log`、availability、unknowns；`limits`披露B、C、linked limits；`knowledge_corpus_snapshot_consistent=False`、`combined_atomic_snapshot=False`；`applicability='unknown'`。不得输出“匹配来源可直接用于目标”的布尔字段。

参数/目录结构错误在任何工具调用前拒绝；个别搜索或读取异常保留其他请求结果和partial。无catalog可传合法空目录：targeted产生unknown/target_missing而非悄悄调用旧路径；不支持v2的调用方继续使用旧入口。撤回新入口不会改变旧资料/MCP/数据库；没有自动迁移，也没有隐藏feature flag。

**取舍：** 本期不把新保证接进现有CLI。实际用户流程若要使用，可信宿主需显式采用新Python API并提供目录；追加CLI/UI、来源标注工具或更广硬件枚举需另评审。首版不要求用户先决定这些扩展才能验证新契约。

## 6. 文件范围与顺序TDD

| 文件 | 批准后的变更 |
|---|---|
| 新 `src/rsi_kernel_agent/retrieval_scope.py` | 严格数据验证、canonical目录digest、逐请求声明关系与lane分类 |
| 新 `src/rsi_kernel_agent/scoped_discovery.py` | 有界search/条件链接/配额/去重、真实fetch与v2结果；沿用KnowledgeClient，不调用旧函数偷读额外正文 |
| 新 `tests/test_retrieval_scope.py`、`tests/test_scoped_discovery.py` | 契约、调度/失败边界与真实MCP集成；测试用目录和qrels分开 |
| 新 `tests/fixtures/knowledge_search/scoped-routing-v2.json`、`scoped-routing-catalog-v1.json` | 独立测试语料/标签与可实际提供给宿主的声明目录，运行前封存 |
| 新 `tests/fixtures/knowledge_search/scoped-routing-attribution-v1.json` | 审查发现聚合验收缺口后新增的独立版本逐请求 oracle；原冻结文件不变，绑定原文件哈希 |
| 新 `tests/scoped_search_acceptance.py` | 本地可复现三视图对照：旧自由检索、新targeted、新mechanism；不改旧evaluator质量规则 |

保持 `search_policy.py/server.py/mcp_server.py/knowledge.py/knowledge_mcp.py/discovery.py/workflow/__main__.py`、旧测试和三份旧fixture不改。若新helper确需复用旧私有调度器，优先新模块内小型纯函数而非重构相邻流程；不复制客户端分页/版本校验。

### Task 1：请求／目录验证与声明分类

**Interfaces:** `validate_requests(requests: list[dict]) -> list[dict]`；`validate_catalog(catalog: dict) -> dict`；`classify_source(request: dict, annotation: dict | None) -> dict`，输出仅`declared_relation/lane/reasons`。

- [x] 写 `test_explicit_target_only`：仅query含TPU但target=null的targeted输入拒绝；mechanism+null有效；unknown枚举拒绝，0工具调用。
- [x] 写 `test_missing_or_stale_annotation_is_unknown`、`test_closed_and_open_scope`：未标注不match；allow=[]/closed=false为unknown；closed CUDA对TPU为conflict；只提到CUDA但open不推断排他。
- [x] 写 `test_conflicting_catalog_rejected`、`test_fixture_labels_are_not_source_metadata`：重复冲突/allow-exclude交集/无evidence拒绝；candidate附qrels/declared_*不影响分类。
- [x] 命令A仅加载新模块，观察上述行为缺失导致失败；实现最小标准库验证/分类，重跑通过。catalog不自动从正文解析。

### Task 2：候选收集与条件目录

**Interfaces:** `collect_candidates(knowledge, requests, catalog, *, max_reads) -> dict`（async）；返回按来源去重的候选、每请求lane、实际search日志和deferred，**不fetch**。`validate_annotation_evidence(document: SourceDocument, annotation: dict) -> None` 检查锁定quote切片。

- [x] 写 `test_candidates_do_not_read_bodies`：8请求最大24search页、≤1024普通摘要；condition refs总≤32；相同query不同target共享search不共享分类。
- [x] 写 `test_condition_link_outside_lexical_top_is_bounded`：条件来源不在词法topC但存在有效直接链接时可见；cap外明示deferred；不读任意URL/递归链/fixture路径。
- [x] 写 `test_revision_disagreement_quarantines_id`、`test_condition_revision_and_quote_fail_closed`：多查询异版本隔离，stale annotation不占保留名额；选后quote错误不产生成功capture。
- [x] RED→实现→GREEN；复用 `KnowledgeClient.search/fetch_document`，不取消既有gap/next_offset/revision保护。

### Task 3：目标／条件轮与v2读取

**Interfaces:** `plan_reads(candidates: dict, requests: list[dict], *, max_reads: int) -> dict` 为纯函数；公开异步 `search_scoped_sources` 使用Task 1/2并执行该计划，严格按§4/5返回。

- [x] 写 `test_b1_never_backfills_conflict_or_unknown`、`test_b2_reserves_direct_condition`：有match时目标+条件；无match时0目标读取且reference可见；unknown不等于match。
- [x] 写 `test_budget_shortage_is_explicit`、`test_shared_doc_is_per_request_classified`：B<N不承诺全覆盖，输入全排列计划稳定；共享来源只扣一次且不把对另一目标的reference算target。
- [x] 写 `test_failure_consumes_slot_without_retry`、`test_orphan_condition_is_not_target_success`：fetch错误/超长/stale均扣attempt，不补新来源；父失败不伪称成功目标／条件闭包。
- [x] 写 `test_mechanism_keeps_cross_target_references`、`test_no_annotation_targeted_vs_mechanism`：targeted目标空而参考/unknown可见；另一个显式mechanism调用可读它们，原文限制保留，applicability始终unknown。
- [x] RED→实现→GREEN；查询/目录错误先拒绝，正文写入次数0；不新增benchmark规则来补看起来成功的数字。

### Task 4：冻结新契约验收、兼容与独立审查

**Interfaces:** `tests/scoped_search_acceptance.py --fixture PATH --catalog PATH --output NEW_DIR`，输出退出码、逐例候选分组/读取/失败、源码与数据指纹；无质量成功则非零退出，缺目录不假装推理出目标。

- [x] 在运行前封存两个新文件：保留旧技术例文的原始bytes或单独版本新增文档；目录字段逐条附原文切片与解释，quote/condition link不由qrels生成。新qrels与目录各有digest。
- [x] 四类失败改为明确新断言：CUDA-only、excluded-prefill在有效目录下 **target lane为空、reference可见且不占目标B1**；另发mechanism请求可读。两个B2例在显式直接condition link存在时读匹配实现+条件；缺link时只记missing，不伪装解决。新 query 与显式 target 分离的范围说明见 §8。
- [x] 同文档去掉目录/改revision/造错quote的负控：无目录全部unknown，目标预算不用；stale不match；quote错误不能成为成功目标/条件。新结果不得声称“普通文本已理解”。
- [x] 真实stdio MCP验证排名与读取（不mock排序）：封存`query/offset/limit`、完整capture/revision/BOM/CRLF/Unicode、两请求顺序、B=1/2/N不足、page_size=1/50、fetch31字符、错误revision、失败计费、权限/隐藏路径/只读。
- [x] 回归旧字面/意图排序与公平读取：旧入口仍产schema1；新v2不隐式传给旧下游。三个旧fixture哈希不变，旧技术补集原失败exit1保留；不能将v2分流胜利重命名为原“全空”目标通过。
- [x] 运行A/B/C并独立审查仅新范围；记录passed/failed/skipped、未知/缺标注范围。真实库和人工独立标注仍不可用时列未验收，不能以合成分数替代。无提交步骤。

## 7. 验收语义、命令与已批准取舍

**旧负例目标需要改的不是标签，而是新契约：** “全部候选必须为空”与“保留有价值的跨平台机制参考”冲突。旧补集及失败报告原样留存；v2分别断言 `target_candidate=0`、`reference可见`、`target_attempts=0`，再单独机制探索验证可读性。两个分组不能相加宣称目标召回；reference不能为target指标充数。新语料是针对已知失败设计的契约测试，不叫独立holdout。

仓库根目录复现命令（长于约2分钟后台执行；实际运行记录见 §8）：

**A：新契约与旧Knowledge回归**
```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -c "import importlib.util,sys,unittest; sys.path[:0]=['src','tests','knowledge-site']; s=unittest.defaultTestLoader.loadTestsFromNames(['test_retrieval_scope','test_scoped_discovery','test_knowledge_search','test_knowledge','test_knowledge_mcp','test_knowledge_discovery']); r=unittest.TextTestRunner(verbosity=2).run(s); raise SystemExit(not r.wasSuccessful())"
```

**B：现有MCP／权限／词法策略回归**
```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -c "import importlib.util,sys,unittest; sys.path[:0]=['knowledge-site']; s=unittest.defaultTestLoader.loadTestsFromNames(['test_search','test_mcp','test_server','test_auth_http','test_navigation']); r=unittest.TextTestRunner(verbosity=2).run(s); raise SystemExit(not r.wasSuccessful())"
```

**C：新版本真实MCP契约验收**
```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 tests/scoped_search_acceptance.py --fixture tests/fixtures/knowledge_search/scoped-routing-v2.json --catalog tests/fixtures/knowledge_search/scoped-routing-catalog-v1.json --output .artifacts/knowledge-search-scoped-v2-run-001
```

推荐用户批准时接受的最小取舍：**新Python入口、不改MCP/CLI；可信宿主维护来源声明目录；targeted不自动用unknown/reference补空；显式条件链接才能保证B2条件机会**。这些选择让接口与预算可测试，但意味着未标注旧库只能作机制探索，且不会自动解决现有CLI上的所有目标干扰。

未决外部输入不是实现者可猜的事实：谁维护真实目录、真实来源如何人工审阅、何时授权真实库快照。目前无答案，实施验收只用明确标注的合成目录；不阻止搭建最小接口，也不假称真实上线完成。

**设计阶段边界（历史）：** 2026-12-07 仅完成方案与静态核查。2026-12-08 用户另行批准 Native 实施后，才开始下面记录的代码和测试工作。

## 8. Native 实施记录（2026-12-08，Asia/Shanghai）

### 已实施接口

仅新增 §6 的两个生产模块、两个单元测试、新验收脚本及两份独立 fixture；没有给 MCP/CLI 加字段，也没有迁移旧调用方。

```python
from rsi_kernel_agent.scoped_discovery import search_scoped_sources

# knowledge: 已配置的 KnowledgeClient；approved_catalog 由可信宿主单独加载并审阅。
result = await search_scoped_sources(
    knowledge,
    [{"request_id": "decode", "query": "DMA overlap", "purpose": "targeted",
      "target": {"hardware": "tpu", "phase": "decode", "density": None}}],
    catalog=approved_catalog,
    max_reads=2,
)
# result["candidates"] 仅为分流候选；result["documents"] 才是完整读取成功的捕获。
# result["applicability"] 始终为 "unknown"。
```

宿主如需阅读跨平台资料，显式传 `purpose="mechanism", target=None`；没有隐式退回、未标注推断或自动目录发现。目录 quote 查验只证明该声明确实出现，不证明它正确或可用于当前硬件。目录 `closed` 不可由“举例某设备”自动推断；本合成目录对仅举例的来源保留 open。

### TDD 与冻结

- 请求/目录模块：先观察 9 项缺模块行为失败，再实现并通过。
- 分流/预算模块：先观察 14 项缺模块行为失败；补充条件剩余轮次反例，先复现错误读到 ref2 而非 ref1，再修正为保持条件队列的父 rank/ref 顺序。当前两个模块共 26 项通过。
- 验收设施：2 项保护测试先失败，再实现封存校验和成功捕获/分流指标校验。测试标签不进入生产分类器。
- 运行前封存 15 文档、23 场景。原技术补集 13 份正文原字节复用，另增 BOM/CRLF/中文/emoji 和未标注来源；新 catalog 独立逐源声明，非从 qrels 自动生成。
- fixture 文件 SHA-256：`707f1ce2e369cd3112d509732185ed07f430c9eabf9e8f2a318cc397f9a13535`。
- fixture manifest：`a8834fcb2519d43d46288b43cf65ea300b6febba74570088aa412582427fc1e3`。
- catalog 文件 SHA-256：`684e5f5e3e22f1feedaf086ace4b05f52c9ac196dd7f32857511b73a59d92f05`。

### 当前验证证据

所有下列路径在本地忽略目录 `.artifacts/`，不是源码分发必有文件。

| 验证 | 结果 | 证据 |
|---|---|---|
| A + 验收设施保护测试 | 107 pass，exit0，23.980s | `scoped-knowledge-regression-001.log` |
| B 网站/MCP/权限/词法 | 64 pass + 1 skip，exit0，34.297s；skip 为 Windows 账户不能创建符号链接 | `scoped-site-regression-001.log` |
| C 首次运行 | 23/23 场景通过，但总 exit1；权限探针误以为 stdio 读取需要 HTTP token | `knowledge-search-scoped-v2-run-001/`、`scoped-acceptance-001.log` |
| C 修正探针后 | 23/23 场景（正序/反序共46执行）和15集成检查通过，exit0 | `knowledge-search-scoped-v2-run-002/`、`scoped-acceptance-002.log` |
| 旧路径与语料边界 | 11 个启动时指纹一致 | `scoped-preserved-files.json` |

首次失败没有抹掉；修正的是验收设施对既有权限边界的假设，不是产品认证：本地 stdio search/fetch 原本直接读 NoteStore，HTTP API 和写操作另需认证。复跑实际验证本地读取仍可用、无凭据 HTTP 返回401、错误令牌写入被拒绝；新检索路径自身只调用 search/fetch。

实际场景包括：CUDA-only/排除 prefill 的来源无目标额度且参考可见；显式机制探索可读；pipeline/sparse B2 目标+直接条件；设备/阶段/稠密度对称正例；B<N、共享目标/条件、查询顺序；空目录、stale、伪 quote、缺 link、目标/条件删除、源变更、超长条件。成功 capture 校验 ID、原始字节 revision、完整解码正文和 coverage；真正 MCP 分页 1/50、fetch31字符、读中变更、隐藏/越界路径均实测。

### 不能外推的边界

- **新请求把机制 query 与显式 target 分开**。两领域内负例的 query 为 `tensorcore mma`、`paged cache`，不是旧 fixture 的完整 `TPU ...` 字串。三视图使用同样的新 query/B/corpus；不得把新分流得分当成旧硬件限定查询的原“候选全空”目标通过。
- 保持旧 OR 候选生成意味着宽查询仍可召回机制无关但声明目标一致的其他来源；该实现不增加机制相关性证明/否定 NLP。可信目录只能判断来源声明与显式目标，不会修复所有词法误召回。
- 原 `technical-confounders-v1` 报告仍为 `objectives_passed=false/exit1`；三个旧 fixture、旧排名权重、旧结果不改、不重跑。旧原始反例没有被重命名成成功。
- 这是已知失败指导的合成契约集，非人工独立 holdout、真实个人库或硬件适用性验收；未做性能/硬件试验。CLI 仍为旧 schema1，宿主必须显式采用新 Python API。
- 周记录暂未写入：2026-12-08 本地 `knowledge-site/content` 不存在，无凭据只读 `/api/notes?q=2026-12-07` 返回401。没有读取凭据、修改认证或另建周清单。
- 独立审查返回的三个 Important（2实现缺陷、1验收缺口）及随后一个相邻日志隔离问题均已先复现、修复，并由原审查者独立关闭。最终无残留阻断发现；不是仅以绿灯测试代替审查。

### 独立审查修复与复验

原审查因服务端503中断后，仅恢复同一代理一次，没有修改网关、模型或凭据；随后实际返回 `With fixes`。审查确认：

1. 第二个搜索分页失败时，已返回页面中的冲突 revision 被忘记，仍可能读取其他查询的同ID。修复为保留真实搜索响应中的保守身份观察；失败查询仍不进入候选/排名，已知冲突先隔离。测试覆盖失败查询在前/在后两种顺序。
2. 全局32条条件候选上限原先按request顺序耗尽，较早请求的第二父目标链接挤掉较晚请求第一父目标。修复为先按父rank/ID全局排序，再施加每请求和全局限制；五请求B10验证首目标和首条件均有机会，输入反转稳定。
3. 原验收只看跨请求lane集合，交换每请求lane并伪造双目标额度也能通过。新增逐请求target/condition精确集合、reference/unknown存在性、按顺序的服务计划、plan/status/capture身份对应及条件父目标状态；六个结果篡改负控验证拒绝行为。

三个修复测试首先失败（3测试、4失败子项），见 `.artifacts/scoped-review-red.log`。原fixture/catalog保持字节不变，另封存 `scoped-routing-attribution-v1.json` 为逐请求期望文件：file SHA256 `fbd39bfec2cd1d27f4d748db0232ee6a13ab2af0e6bcbd9f6c2fcda303330bc1`，manifest `3462679c70e780730750c2d56ce969c37e31479798c7b6ba53bd1699612f255a`；以原fixture/catalog SHA绑定，不从执行结果或生产分类器生成。这是审查后补强，不冒充原先已验证。

修复后的 **110项 Knowledge/契约/验收保护测试通过，exit0，22.113s**，日志 `.artifacts/scoped-knowledge-review-fixes.log`。真实MCP `.artifacts/knowledge-search-scoped-v2-run-003/` **23/23场景两种顺序及15/15集成检查通过，exit0**，逐请求断言均通过。网站相关生产文件未变，保留此前64pass+1skip，不为相同源码重复运行B。旧11文件身份仍匹配启动值；以下为该次run003身份，最新日志修复身份见下一节：

- retrieval_scope：`33fea9a093079c4010b429662b37bed2e5be8c0f8d24d2f0561c423e1f4ec662`
- scoped_discovery：`f2f9a664f6e9c867d2cfcb96786447c80906b6b66f1b5a067cd5788bd3e8a625`
- scoped_search_acceptance：`faedb6c06bb0e3982df084b919e696061f5da69a118d8ba28e71c6deb7f5bdf6`

审查范围排除项已逐项处理：无关旧修改不动；真实库/独立人工/适用性仍未验收；旧严格全空失败不改；单source_kind无法兼任target和condition的矛盾示例已在§3澄清而不扩展功能。

### 相邻日志隔离修复与最终验证

同一审查者独立复核关闭原三项，随后确认一处相邻失败隔离问题：响应含 lone surrogate 时，摘要哈希构造抛错，尚未设置status的日志条目让后续版本观察扫描KeyError，丢失其他请求的可用结果。执行者先用search/fetch两项负控复现（`.artifacts/scoped-log-isolation-red.log`，2failures，exit1），再修改新模块日志：创建时即有unavailable状态；摘要构造和transport统一受保护；日志错误以不含正文的类型原因转KnowledgeError；扫描安全跳过非成功条目。未改旧客户端或服务。

最终受影响回归 **112pass，exit0，22.990s**，证据 `.artifacts/scoped-knowledge-closure.log`；真实 MCP **23/23场景、15/15集成检查通过，exit0**，证据 `.artifacts/knowledge-search-scoped-v2-run-004/`、`.artifacts/scoped-acceptance-004.log`。原fixture/catalog/新增归属oracle均未变；旧11指纹仍匹配启动值。最终源码匹配run004：`scoped_discovery.py` SHA256 `488d9a7cd89ae9cd019f5da4fc399c1e3691e6369c32bc27faf01a3133f8d2b7`；`test_scoped_discovery.py` SHA256 `f53ffcfd3cc1382fd01ffb750c6c3e2cb7ab67a5dc9b55a3a16ca9fb9f89d9a5`。其余生产与验收脚本沿用run003身份；旧网站代码未变，不重复B。

审查证据 `.artifacts/scoped-independent-review.md` 保留初始503、恢复、三项发现、修复、复核关闭及相邻日志问题。**最终独立结论：剩余日志隔离问题关闭，在约定 scoped-reading 契约内无残留阻断发现，Ready to merge: Yes。** 审查者额外运行8个有界内存控制，确认健康读取、两个查询顺序的畸形搜索隔离、普通搜索失败隔离、畸形目标读取计费且条件为orphan、条件读取畸形/普通失败计费不fallback、取消继续传播；检查了112测试及run004证据/身份而未重复完整套件。执行者最后再次核对源码/数据身份与通过的run004一致。该审查结论不授权提交/合并/推送，本次没有执行这些动作。

