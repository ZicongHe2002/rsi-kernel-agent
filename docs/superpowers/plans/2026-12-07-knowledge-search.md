# Knowledge Search Minimal Improvement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **当前状态：用户已于 2026-12-07 明确批准 Native 实施；实现与验收记录见 §6。** 上述技能模板不授权自行提交；本会话按可用技能顺序 TDD，最后独立审查，不并行写共享目录。

**Goal:** 不引入向量数据库，以可解释的机制词检索、相关性排序和跨查询公平阅读，改善冻结语料上的检索结果，同时保留现有来源及版本保护。

**Architecture:** 在笔记服务新增一个纯函数搜索策略模块，由 `NoteStore.listing` 调用；MCP 参数及返回形状不变。`search_sources` 先汇集有上限的候选，再融合、去重和公平选择，最后沿用 `KnowledgeClient.fetch_document` 完整读取。旧新版在相同字节、mtime、qrels、查询及预算下，通过各自独立进程的真实 stdio MCP 对比。

**Tech Stack:** Python >=3.12、标准库、现有 MCP/Pydantic、unittest；无新增运行依赖、模型调用或网络服务。

**Spec:** [优化流程调查 §8](../../optimization-workflow-review-2026-12-07.md#8-knowledge-search实测结论与改进方向)，限于本任务指定的查询、排序、预算和验收范围，不实施该报告的其他建议。

## Global Constraints

- 方案阶段仅写本文件；用户后续批准的实施严格限于下列搜索文件。不提交、不推送、不切分支，不动嵌套仓库，保留已有修改。
- 用户批准后的实现也只涉及下列搜索文件；不改 Analyzer、诊断模块、Memory、runner、协议、外网 CLI 接入或方法审查逻辑。
- Markdown 原始字节的 SHA-256 revision、ID、分页单位、完整读取和只读保证不变；搜索评分不是来源支持、硬件适用性、数学正确或性能证据。
- 测试只使用隔离临时语料；不运行 TPU，不重跑已知缺历史数据的全量测试，不制造缺失历史数据。
- 现有诊断语料是构造案例，不是个人知识库统计；本轮核查 `knowledge-site/content/` 不存在，未尝试读取凭据或绕过认证。
- 周记录遵循 `AGENTS.md`：只记录实际完成及验证结果。方案阶段未同步；实施阶段对 2026-12-07 当周进行了无凭据只读可达性检查，本地清单目录不存在、`/api/notes?q=2026-12-07` 返回 401，故仍**未同步周记录**。未改认证、未另建替代清单；后续可访问时通过 `/api/note` revision 检查合并，冲突重读。

## Review Focus

- 同一术语多义、文档只有相关词而没有原词：不能把 DMA 自动等同于双缓冲；Task 2 测相关词只能加分、不能单独召回。
- 分类路径、代码标识符、中文长串和标点：保留完整字面匹配，空词项不得变成全库查询；Task 2 测路径、Unicode、无词查询。
- 重复查询、共享来源和矛盾 revision：不能重复占额、累加重复查询权重或任选一个版本；Task 3 测三种情况。
- 预算小于非空查询数、读取失败或候选只在截断范围之后：不能虚称公平覆盖或语义完整；Task 3 测预算不足和显式 deferred。
- 独立部署笔记服务及长页/BOM/CRLF：搜索模块不能强迫安装 RSI 包，也不能改变正文或 revision；Task 4 跑原有协议与来源保护测试。

---

## 1. 已核查基线与文件边界

现有 `NoteStore.listing` 是整串子串匹配、更新时间倒序；`search_sources` 每查询只取 `max_reads` 个候选，按插入顺序聚合后截断，因而早查询可耗尽预算。`KnowledgeClient.search/fetch_document` 已检查连续页、计数、ID、revision；不另造客户端。

- 基线提交：`f69c23bc9ffbe6e2d4c886fc8723c35d83c4afaf`。本轮 `git diff --quiet HEAD --` 已确认下列四个生产文件及 `knowledge_mcp.py` 与该提交一致。
- 诊断文件存在：`.artifacts/workflow-module-audit-2026-12-07/synthetic-corpus-and-qrels.json`，16 篇、6 literal + 6 intent + 1 negative；全部正例 ID 存在。SHA-256：`3e8fe824f6386ce56a9504fadfe57c06240186a69c7c15b570e335438c3efb15`。
- 报告中的 6/6 字面命中、0/6 意图命中、DMA 相关项第 11 是**已有报告结果**，本次没有重跑。新的旧新实验必须重新计算，不抄这些数值作为验收输出。

| 文件 | 批准实现后的唯一职责 |
|---|---|
| 新建 `knowledge-site/search_policy.py` | 查询拆解、固定术语表、纯函数相关性排序；独立于 RSI 包 |
| 修改 `knowledge-site/server.py:127-156` | 收集安全可读笔记后调用排序，保持返回字段及 excerpt 逻辑 |
| 修改 `knowledge-site/mcp_server.py:84-88` | 仅更新 search 文档：非空相关性排序，空查询仍最新优先 |
| 修改 `src/rsi_kernel_agent/discovery.py:54-180` 及相邻私有 helper | 候选上限、跨查询融合/公平预算、明确遗漏；不改后续方法审查 |
| 新建 `knowledge-site/test_search.py`；修改 `knowledge-site/test_mcp.py` | 搜索策略测试；将非空 `tpu` 的“最新优先”断言改成相关性断言，分页断言保留 |
| 新建 `tests/test_knowledge_search.py` | 预算、版本去重、评测输入/指标及真实 MCP 检索集成测试 |
| 新建 `tests/fixtures/knowledge_search/{diagnostic-v1,representative-v1}.json` | 可分发、冻结的语料、mtime、查询分组及人工 qrels |
| 新建 `tools/eval_knowledge_search.py` | 只读旧新对比、文件指纹、分项指标与原始检索轨迹 |

`src/rsi_kernel_agent/knowledge.py`、`knowledge_mcp.py` 和现有 `tests/test_knowledge*.py`（除新文件外）只作回归对象，不改方法筛选、提取、存储或审查接口。

## 2. 冻结的行为决定

### 2.1 查询与相关性：先做可解释词法方案

新增内部接口：

- `plan_query(query: str) -> QueryPlan`。
- `score_note(note: dict, plan: QueryPlan) -> tuple[int, int, int, int] | None`：返回下面定义的评分元组，非候选返回 None，供排序和离线解释共用。
- `rank_notes(notes: list[dict], query: str) -> list[dict]`：输入含正文，返回同样的笔记对象按排名排列，不改字段、不修改内容、不写文件。
- `QueryPlan` 为不可变对象：`normalized: str`、`groups: tuple[TermGroup, ...]`、`glossary_version: str`、`literal_only: bool`；`TermGroup` 为不可变的 `key: str`、`aliases: tuple[str, ...]`、`related: tuple[str, ...]`。

规则：

1. 检索副本做 NFKC、casefold、空白折叠；不修改原文、ID 或 revision。原有 `casefold().strip()` 的整串匹配作为保底，旧字面命中不得因分词丢失。
2. 最长优先、非重叠识别术语；拉丁词需词边界，中文术语可嵌在连续句子中。剩余拉丁/数字标识符保留 `_-/.'` 内部字符，剩余中文连续串作为完整词项，不做任意单字/二元片段扩散。固定英文停用词仅 `a/an/the/is/are/of/for/to/and/or/how/can`，不删除 `not/no/without`。
3. 相同概念合并一次，每组别名最多 8 个，相关词最多 4 个；最多 32 个组，超过则整个查询回退字面检索，不静默截掉后半句。空白查询仍列全库；非空但拆不出词的查询只做字面匹配，绝不当成空查询。
4. 首版术语表版本 `mechanism-terms-v1`，只存一般概念和中英文表达，不存问题全文、文档 ID、目录优先级或 qrels。初始概念为 register spilling/spill/寄存器溢出、double buffering/双缓冲、overlap/重叠、online softmax/在线 softmax/在线归一化、attention/注意力、block/blocks/分块、reduction/归约、streaming/流式、merge/合并、baseline/基线、drift/漂移、timing/计时、cache/缓存、DMA/direct memory access/直接内存访问。词形只显式列入经审阅的别名，不做通用词干猜测。
5. 允许弱相关词，但必须独立标识：首版仅 DMA 组的 `transfer/data movement/数据搬运/传输`。它们**只在文档已命中 DMA 组主词时加分，不能单独召回**；不把 DMA、overlap、double buffering 合并为同义词。不把“注意力分块归约”直接映射成某种算法答案。
6. 候选需命中完整字面查询或至少一个主词组。评分按元组降序：`(完整查询命中, 命中主词组数, 主词字段分, 弱相关字段分)`。字段权重：文件标题及正文围栏外 ATX 标题合并为一个字段，权重 6；分类权重 3；其余正文权重 1。每组在每字段最多计一次，别名数、重复词和正文长度不增加分数。弱相关词仅为对应已命中主词组贡献分数。
7. 同分才按 `(updated, id)` 倒序，保留现有稳定 tie-break；空查询保持原排序。无持久索引/缓存，避免产生新的失效机制。完整语料排序后才切页，excerpt 仍是原有前 180 字符预览，不冒充命中证据。

本方案不理解任意自然语言或否定逻辑；只返回候选供完整阅读，不从词匹配生成适用性或效果断言。未覆盖术语保持字面行为，不能以放宽到全库填满结果。

### 2.2 接口、分页与版本：不改协议

- `NoteStore.listing(query="")` 返回 `notes/categories`；MCP `search(query, offset, limit)`、`fetch(id, offset, limit)` 的参数、限制、工具集合和注解不变，返回键和类型不增加。
- `search` 的 `results/total/next_offset` 表示**新策略下所有匹配项**及其分页，不再承诺非空查询最新优先；空查询、分类列表、权限过滤、隐藏/链接路径规则不变。
- `KnowledgeClient.search` 的 `complete` 仍只指本次分页覆盖，不是语义召回率；`snapshot_consistent=False`、`knowledge_corpus_snapshot_consistent=False`、`combined_atomic_snapshot=False` 保持。
- fetch 仍按字符分页，原始文件字节 revision 与解码正文 hash 不混用。错误 expected revision、跨页版本/标题/长度变化、重复 ID、错误 next_offset 继续拒绝；不自动读最新版本替代锁定来源。
- 网站搜索也调用 `listing`，因此非空查询排序会同时改变；这是批准范围内的行为变更，不改变认证或访问控制。

### 2.3 候选、去重与公平阅读

保持 `search_sources(knowledge, queries, *, mode='exploratory', external=None, max_reads=8)` 及现有返回键/类型。`mode` 仍仅是标签，不引入新路线协议。设 `B=max_reads`，仍为 1..32，原始输入仍为 1..8 个查询、每个至多 1000 字符。

- **查询去重：** 使用 casefold + 首尾清理 + 空白折叠的 key；同 key 只检索一次，代表文本取原输入中词典序最小的文本以消除顺序影响。保留返回 `queries` 的原输入，日志保留实际发出的文本；不改写外部适配器请求。
- **候选额度：** 本地每个唯一查询 `C=min(128,max(32,4*B))` 个摘要，`KnowledgeClient.search(..., page_size=50, max_results=C)`；最多 1024 个本地摘要、24 次本地 search 页调用。先取得全部查询的候选再开始 fetch。外部适配器若已由宿主注入，保持每查询 search limit=B、现有安全校验/读取接口不变；不新增联网入口。
- **来源去重：** 本地 key=`('knowledge', id)`；同 ID 同 revision 合并成员查询及各自排位，只读一次。同 ID 不同 revision：整个 ID 排除，availability 标 partial，`unknowns/deferred` 记录版本冲突，不取第一个或最新版本。外部继续用已校验的精确 URL；不按正文 hash 合并不同 ID/通道，也不新增 URL 归一化或重定向策略。
- **融合：** 每来源 `RRF=sum(1/(60+rank_q))`，rank 从 1 开始，用标准库 `Fraction` 精确求和以避免浮点累加顺序影响；每唯一原始查询最多贡献一次，内部别名不形成额外投票。不比较不同通道的原始相关性分值。每个查询/通道候选队列按 RRF 倒序、原排位升序、来源 key 升序稳定排序。
- **公平选择：** 按轮遍历非空原始查询组，每轮每组至多选一个尚未选择的来源；组内本地/外部交替取非空队列（本地先）。每轮组顺序用本轮待选队首的 RRF 倒序，再用查询 key，不能使用调用者输入顺序。已由其他查询选择的同一来源直接共享，不再占额；跳过重复项，空队列的额度归其他查询。选满 B 或无剩余来源时结束。
- **保证边界：** B 足够覆盖非空查询组时，每组至少有一次来源阅读机会，或由已选共享来源覆盖；不是保证每组找到相关文献。B 不足时按上述稳定规则选择，并明确列出未覆盖组。对单个查询且两个通道都有候选，B>=2 时两通道各有一次机会。
- **读取计费：** 一次来源级 fetch/read 尝试计一个额度，不是每页一个额度。失败、超长或 stale 也占额，不自动退款重试；选择完成后依次调用原完整 fetch，正文上限 240000 字符。最多 B 次来源尝试，绝不先读正文再丢弃。对已读取来源保留原 provenance/locator/coverage/hash。
- **遗漏与空结果：** 摘要截断沿用 `deferred` 的 `Search result limit`、total/returned；已知但未选来源用 `Source read limit`，未覆盖查询明确附 query；失败/版本冲突进入 `unknowns`。零候选记“本轮该查询未命中”，availability 仍 available，不混作 outage、不虚构方法、不自动保存假设。固定扩展已在检索内执行，不递归扩写、扩大为全库或自动联网。

扩展解释、策略版本和逐项评分仅写入**离线评测报告**（通过 `plan_query/score_note` 重建）；生产 MCP 和 discovery 返回不增加解释字段。原 request_log 继续只记录实际工具调用，不伪造 expansion 工具请求。

## 3. 冻结语料与验收门槛

### 数据冻结

1. `diagnostic-v1` 保存已有 16 篇/13 查询原文与 qrels，标记 synthetic；显式用 UTF-8 LF bytes 和 `mtime=1700000000+文档清单序号` 构建，所以新的 revision 由实际写入字节确定，不沿用历史运行的 Windows 换行 hash。补充噪声/顺序/版本用例作为单独 case，不改原标签。
2. `representative-v1` 在调权重前冻结：至少 24 篇、8 个机制/来源家族（LLO/实现和算法各 4）；每家族一条字面及一条意图改写，再加 8 条无相关结果查询，共至少 24 条。包含中英交叉、较新词面噪声、多义缩写和硬件/工作负载干扰，不能只扩写原来的六个问题。
3. 每条正例人工标全文档相关 ID 集及支持章节/原文片段，未相关项为 0；负例明确空集合。标注不从搜索输出反推。按机制/来源家族隔离 dev/holdout，各含 4 家族的 8 条正例和 4 条负例；同一文档或改写家族不能跨分区。
4. JSON 保存原始 bytes 的 base64、ID、mtime、SHA-256、查询、语言、路线、split、qrels 和标注理由；记录整体 manifest hash。实现不得读取评测 qrels；冻结后不因失败改标签、分区或阈值。词表仅基于 dev 和领域术语审阅修改，变更留版本。已用于调参的 holdout 不再称独立留出集。
5. 没有可授权复制的真实笔记时，可用仓库文档的有来源摘录及人工场景构建该代表性 fixture，但必须标为 **repository/synthetic proxy**。不能将其称为真实库统计。真实库验收需另外获准的脱敏快照和人工标注；此项不会由本次工程验收自动完成。

### 旧新对比方法与成功定义

- evaluator 从指定基线提交用 `git archive` 导出 `src/rsi_kernel_agent` 和 `knowledge-site` 到全新临时源码目录，不 checkout、不切分支；候选版本同样固定源码快照。两个版本分别在独立进程中用实际 stdio MCP 搜索/读取，禁止用 mock 排序器代替 E2E。
- 语料目录与启动脚本目录分离；禁止从语料目录导入代码。运行 Python `-I -B`，记录 Python/MCP/Pydantic 版本、源码指纹、语料/qrels/词表 hash、参数、命令、完整结果及错误；记录旧版是否按预期重现，不静默跳过或改用当前版冒充旧版。
- 两版使用相同 B=8、查询批次、文档 bytes 和 mtime；报告旧/新各自实际候选上限和调用次数。排序对照在两版均直接调用 `KnowledgeClient.search(query, max_results=C)`，再分别运行原生 `search_sources` 评估端到端预算效果，区分“排序改善”和“多取候选”的影响。
- 输出每查询 `Recall@1/3/8`、`MRR@8`、首相关项排位、`CandidateRecall@C`；Recall 分母是全部相关 ID，不把单例 Hit 当多文档 Recall。负例不进入 Recall 分母，单报错误命中率。
- 输出每查询/批次的 `ReadHit@B`（是否实际完整读到至少一个相关来源）、`ReadRecall@B`（实际读取的相关 ID 比例）、失败/截断/版本冲突、未覆盖组、调用量。按 literal/intent、语言、LLO/算法和 dev/holdout 分开列，保留逐例结果，不能只报混合均值。

| 验收项 | 固定门槛（批准后执行，当前未测） |
|---|---|
| 诊断语料 | 字面仍 6/6 命中；6 条意图逐例报告，至少 5/6 在 top 8，负例 0 命中；这是诊断回归，不是泛化结论 |
| 独立 holdout | 正例 macro Recall@8 >=0.80 且不低于旧版；intent Recall@8 严格改善，literal Recall@8 不下降，MRR@8 不低于旧版；4 条无相关结果查询均为空 |
| 预算效果 | holdout 正例单查询 ReadHit@8 >=0.80 且不低于旧版；跨查询批次另报 ReadHit/Recall，不以单查询结果代替 |
| 较新噪声 | 原 DMA 案例中相关项进入 top 8；固定正文、只改变噪声 mtime，不得压过分数更高的相关项 |
| 顺序与公平 | `['DMA','online softmax']` 及逆序 B=2、8 读取相同 ID/revision 集且均含两类相关来源；3 查询所有排列、8 查询固定 shuffle 也一致（忽略日志时间和返回原 queries 顺序） |
| 相关项在预算之外 | rank=B+1 的候选在 C 内时必须进入候选集合；若仍未读，应逐项 deferred，不能声称无此来源；rank>C 时以 total/returned 报候选截断，不假装知晓其 ID 或语义完整 |
| 硬性保护 | 来源尝试<=B、无重复读取/写入；页连续、正文原样、错误 revision 必拒绝；独立启动/权限/来源回归全通过。错误不能以 quality 平均分抵消 |

未达门槛则报告失败和具体 case；不通过增加例外规则、修改 qrels、降低阈值或隐藏负例“修好”指标。

## 4. 执行任务（批准后，按顺序 TDD）

### Task 1：冻结评测输入与旧版基线

**Files:** 新建两份 fixture、`tools/eval_knowledge_search.py`、`tests/test_knowledge_search.py` 的数据/指标测试。

**Interfaces:** `load_fixture(path: Path) -> dict` 校验 hash/mtime/ID/qrels/split；`evaluate(args) -> dict` 产出逐例及分组报告。CLI：`--corpus PATH --baseline-ref REF --output DIR [--baseline-only]`；baseline-only 用旧版运行两次验证复现性，不执行候选质量门槛。输出目录必须不存在；数据不完整或基线缺失直接非零退出。

- [ ] 写 `test_fixture_hash_qrels_and_split_validation`：坏 hash、未知 qrel ID、同来源跨 split 均拒绝；写 `test_recall_uses_all_relevant_documents`，对 relevant={a,b}、top=[a,x] 断言 Recall=0.5，MRR=1；空相关集 Recall=null。
- [ ] 用命令 A 单独运行新测试，确认因 evaluator/校验缺失失败，而不是导入或环境错误。
- [ ] 实现冻结加载、临时旧版导出及真实 MCP 评测；只执行 search/fetch，不启动生产网站、不创建 auth 文件。
- [ ] 命令 A 通过；给命令 C 追加 `--baseline-only` 跑 old-vs-old，除时间戳外结果/指标完全相等；人工 holdout 标签在看到检索输出前冻结，基线报告随后封存。

### Task 2：查询拆解和服务端相关性

**Files:** 新建 `search_policy.py/test_search.py`；修改 `server.py` 的 listing、`mcp_server.py` 文档及 `test_mcp.py` 非空排序断言。

**Interfaces:** 实现 §2.1 的 `TermGroup/QueryPlan/plan_query/score_note/rank_notes`，只依赖标准库；NoteStore 在删除 content/生成 excerpt 前完成排序。

- [ ] 写 `test_bilingual_concepts_not_query_answer_mapping`、`test_related_terms_cannot_retrieve_alone`、`test_relevance_precedes_mtime`、`test_repetition_does_not_boost_score`、`test_literal_paths_unicode_and_no_token_fallback`、`test_headings_inside_fences_are_not_heading_boosts`。明确断言：spill/寄存器溢出共享概念；DMA 与 double buffering 不同组；只有 transfer 的文档不匹配 DMA；强匹配旧文高于弱匹配新文；重复词不加分；`RSI/Methods` 旧字面结果保留；空白仍浏览，纯标点未匹配返回空。
- [ ] 命令 B 观察新增测试失败，然后按 §2.1 实现最小纯函数策略；不读 fixture/qrels，不增加持久索引。
- [ ] 命令 B 通过。`test_chinese_body_and_category_search_with_pagination` 仍验证 total/连续页，但 `tpu` 应先返回分类强匹配 `机器学习/TPU/执行笔记.md`；另外保留空查询最新优先的独立断言。

### Task 3：跨查询去重、候选融合与公平预算

**Files:** 仅修改 `discovery.py` 的 search_sources 路径和相邻私有 helper；测试加入 `tests/test_knowledge_search.py`。

**Interfaces:** 新增纯 helper `_select_candidates(queues: dict, max_reads: int) -> list[tuple[str, dict]]`；queues key 为 `(query_key, channel)`、value 为保留原 rank 的候选列表。helper 执行 RRF/稳定公平选择，不读取正文；revision 冲突在调用 helper 前排除，返回沿用现有 capture 读取循环。

- [ ] 写 `test_queries_are_order_invariant`、`test_read_budget_covers_nonempty_queries`、`test_shared_source_and_duplicate_query_cost_once`、`test_conflicting_search_revisions_are_not_first_wins`、`test_candidate_cap_is_distinct_from_read_budget`、`test_failed_fetch_consumes_attempt`、`test_budget_smaller_than_query_count_is_explicit`、`test_zero_results_are_not_outage`。具体断言：正逆序 selected ID 集相等；B>=非空组数时各组有尝试/共享覆盖；同 ID/revision fetch 一次；冲突 ID 不 fetch；B=8 对每查询最多取32候选且<=8来源尝试；B=1 两组有明确 deferred；失败无自动重试；零结果不写记录、不更改 available。
- [ ] 命令 A 确认新预算测试失败，再按 §2.3 改为“收集全部候选→排除冲突→融合公平选择→读取”；保留原安全验证、capture 和 archive 行为。
- [ ] 命令 A 通过；使用假外部适配器验证单查询 B=2 两通道各一次，仍不联网。

### Task 4：真实 MCP 回归与冻结旧新验收

**Files:** 集成测试补在 `tests/test_knowledge_search.py`；仅根据验收结果补本方案状态，不改其他报告冒充已通过。

**Interfaces:** 复用现有 `TemporaryKnowledgeSite`、`StdioKnowledge` 和 `KnowledgeClient`；evaluator 使用 Task 1 CLI，结果保存在忽略的全新 `.artifacts/knowledge-search-<run-id>/`。

- [ ] 增加 `test_actual_stdio_ranked_pages_and_read_budget`：51 个以上结果、page_size=1/50、fetch page_size=31、UTF-8 BOM/CRLF/中文/emoji；结果无重复/缺页、正文原样、revision 为原 bytes hash。
- [ ] 增加 `test_actual_stdio_stale_revision_never_becomes_evidence`：旧 expected revision、跨 fetch 页变化都拒绝且不产生 capture；不弱化现有同 total 也无法证明语料快照的限制。
- [ ] 运行命令 A、B；只报告实际通过/失败/跳过。已知 `importlib.util` 独立启动依赖通过启动命令显式预载，不为此修改无关测试。
- [ ] 对两个冻结 fixture 分别运行命令 C；首次候选结果严格按 §3 门槛判定。输出 raw ranking/read traces、旧新表、来源/章节核验及局限；失败留待修复，不能宣称真实知识库已验收。
- [ ] 人工审查限定 diff：只有文件表内搜索变更，无方法审查/诊断/协议/认证变更；语料、认证文件和生产笔记无写入。提交/推送继续不在本方案授权内。

### 验证命令（均为批准并实现后；当前未执行）

在仓库根目录运行。预计超过两分钟的测试/评测应后台执行并等待真实退出结果，不重复启动。

**A — 搜索客户端、预算、评测及现有知识回归：**

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -c "import importlib.util, sys, unittest; sys.path[:0]=['src','tests','knowledge-site']; s=unittest.defaultTestLoader.loadTestsFromNames(['test_knowledge_search','test_knowledge','test_knowledge_mcp','test_knowledge_discovery']); r=unittest.TextTestRunner(verbosity=2).run(s); raise SystemExit(not r.wasSuccessful())"
```

**B — 笔记搜索、MCP 和受影响 HTTP 访问控制：**

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -c "import importlib.util, sys, unittest; sys.path[:0]=['knowledge-site']; s=unittest.defaultTestLoader.loadTestsFromNames(['test_search','test_mcp','test_server','test_auth_http','test_navigation']); r=unittest.TextTestRunner(verbosity=2).run(s); raise SystemExit(not r.wasSuccessful())"
```

**C — 旧新对比；将输出目录后缀换成新的 run-id，不能覆盖旧报告：**

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 tools/eval_knowledge_search.py --corpus tests/fixtures/knowledge_search/diagnostic-v1.json --baseline-ref f69c23bc9ffbe6e2d4c886fc8723c35d83c4afaf --output .artifacts/knowledge-search-diagnostic-run-001
```

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 tools/eval_knowledge_search.py --corpus tests/fixtures/knowledge_search/representative-v1.json --baseline-ref f69c23bc9ffbe6e2d4c886fc8723c35d83c4afaf --output .artifacts/knowledge-search-representative-run-001
```

成功意味着 A/B 全部相关测试通过、C 完整生成报告且达到门槛；脚本退出码须同时反映硬性错误与质量门槛失败。Task 1 的 old-vs-old 模式只验证复现性并报告旧版质量，不因旧版未达新版门槛阻止建立基线；通过显式 `--baseline-only` 开关调用，不得把它用于最终候选验收。

## 5. 历史设计交付与批准

方案阶段仅核查源码/测试/诊断输入并交付设计。用户随后于 2026-12-07 明确回复“批准 Native 实施”，本会话依此在限定搜索范围内实施；未授权提交、外网接入、TPU 或认证变更。

## 6. 实施记录（2026-12-07）

### 6.1 实际行为与必要澄清

- 新增独立 `search_policy.py`；保留字面兼容路径，按固定概念表拆解，中英别名只用于候选检索。正文/标题/分类评分、时间 tie-break、零结果和非空无词回退已实现。
- `QueryPlan` 增加内部 `literal` 字段保留正规化前的旧子串匹配；单个无空白分类路径（例如 `机器学习/TPU`）作为整体标识符，不将其拆成 OR 查询。这些不改变 MCP 参数或返回 schema。
- `search_sources` 使用 `min(128,max(32,4*B))` 候选额度、精确 Fraction RRF、稳定查询轮转与双通道交替；同 revision 来源只读一次，冲突 ID 全部排除，失败占阅读额度，未覆盖查询保持原 knowledge/external 通道值。
- 客户端/传输、完整 fetch、方法审查和 archive 路径保持不变；MCP 仅更新搜索描述，生产修改未触及其他会话的诊断/工作流文件。
- 评测工具复制两版源码到独立临时目录、锁定相同 fixture bytes 与 mtime，通过真实 stdio MCP 运行；输出原始轨迹、每查询/分组/批次指标、引用章节和策略解释。额外硬门禁检查局部失败、重复读取、错误 revision/正文及章节错配，不让均值掩盖失败。

### 6.2 语料边界与冻结身份

**与原设计的差异：** 目前没有人工标注者或可访问的真实笔记。本次代理自行编写机制隔离的合成场景并在实现前冻结，fixture 明示 `Agent-authored ... not human-reviewed`。它是工程代理基准，**不是人工独立留出集，也不构成个人真实库验收**；缺失的人工复核未伪装为完成。实现后没有修改 qrels、分区或阈值，没有根据 holdout 调词表。

| fixture | 内容 | manifest SHA-256 |
|---|---|---|
| diagnostic-v1 | 原诊断 16 篇、13 查询；原 qrels 保留，UTF-8 LF bytes/mtime 显式冻结 | `3ebe70ddab089823b0e8964e137ff33473dd20f7a1aa39a2f53d5e366099750a` |
| representative-v1 | 24 篇、24 查询；8 个机制家族，dev/holdout 各 4 家族；每正例两个相关来源 | `9b7ed7267b80b575aa410c05f867a3cca91fe21293d17695cc6aeb181ecca488` |

独立审查首次因服务端 403 quota 中断；随后恢复原代理完成审查，确认两项 P2：Unicode/重复分隔符被拆成无关词，以及列表中的围栏代码被识别成标题。两项均已通过新增失败用例复现并修复。定向复核又发现中文句子内混合别名边界、列表续行围栏缩进两个相邻问题，也已分别复现修复，包含重音/组合字符与顶层围栏反例。原审查代理最终使用独立只读探针确认原始与相邻发现全部闭环；27 项聚焦测试及下面最终限定回归/冻结评测通过。该结论是限定范围审查，不是零缺陷或真实库质量保证。审查过程见 `.artifacts/knowledge-search-validation-2026-12-07/independent-review.md`。

审查指出原代理集的 distractor 主要为行政／多义词、negative 主要在领域外，不能证明技术硬件/workload 干扰覆盖。现已以**独立冻结补集**补齐并执行该覆盖（§6.5），未改原 holdout；补集严格目标未全通过，反而明确暴露目标不匹配与条件来源挤出，不能据此声称泛化或真实库质量达标。

### 6.3 已执行验证与结果

| 检查 | 实际结果 |
|---|---|
| 新增评测测试 RED→GREEN | 初版 4 项因 evaluator 缺失失败后通过；章节约束、hard capture、固定输入副本与批次指标各自补充失败复现后通过 |
| 搜索排序 RED→GREEN | 新增 11 项初版均失败，策略实现后全部通过 |
| 公平预算 RED→GREEN | 初版 10 项中 9 项失败、1 项原通道保证通过；实现后通过，另补最大额度和 channel 兼容边界 |
| A：知识/发现/真实 stdio MCP（最终审查闭环版） | **79 项全部通过**，25.056s，exit 0；日志 `knowledge-review-closure.log` |
| B：笔记搜索/MCP/HTTP/权限（最终审查闭环版） | **65 项：64 通过、1 跳过**，34.354s，exit 0；Windows 无 symlink 权限，日志 `site-review-closure.log` |
| 项目 smoke（最终审查闭环版） | **88 项：87 通过、1 跳过**，5.294s，exit 0；同类 Windows symlink 权限限制，日志 `smoke-review-closure.log` |
| 语法/范围 | 8 个相关 Python 文件 AST 通过；`git diff --check` 通过；Knowledge 客户端/传输和 discovery 后半段 archive/方法审查与 HEAD 完全相同 |
| 最终 old-vs-old | 两份语料均通过重复运行一致性检查，exit 0；`diagnostic-baseline-final/report.json`、`representative-baseline-final/report.json` |
| 最终质量对比（审查闭环版） | `diagnostic-review-closure/report.json` 与 `representative-review-closure/report.json` 全部门槛通过，exit 0；当前生产指纹匹配，fixture bytes 与分组指标保持不变 |

结果目录：`.artifacts/knowledge-search-validation-2026-12-07/`（Git 忽略，不假设源码分发包含这些报告）。计数是各套件各自结果，不相加宣称唯一测试数。未执行已知缺历史 fixture 的全量回归。

| 冻结语料指标 | 旧版 | 新版 |
|---|---:|---:|
| 诊断字面 Hit@8 | 6/6 | 6/6 |
| 诊断意图 Hit@8 | 0/6 | 6/6 |
| 诊断负例错误命中 | 0/1 | 0/1 |
| DMA/softmax B=2、8 批次 ReadRecall（原顺序/逆序） | 0 / 0.5 | 1 / 1 |
| 代理 holdout 正例 macro Recall@8 | 0.5 | 1.0 |
| 代理 holdout intent Recall@8（4 条） | 0 | 1.0 |
| 代理 holdout literal Recall@8（4 条） | 1.0 | 1.0 |
| 代理 holdout MRR@8 / 单查询 ReadHit@8 | 0.5 / 0.5 | 1.0 / 1.0 |
| 代理 holdout 负例错误命中 | 0/4 | 0/4 |
| 代理 dev 四查询批次 ReadRecall@8 | 0 | 0.75 |
| 代理 holdout 四查询批次 ReadRecall@8 | 0 | 0.875 |

**不能省略的限制：** dev 批次中 cache 查询未读到相关来源；holdout 批次的 accumulation 查询只读到两个相关来源中的一个。两批次正逆序结果一致，但 RRF 融合与共享候选仍可能消耗额度，公平阅读机会不等于每查询必有相关证据。没有为提高这些结果修改词表、标签或权重。未给出单独 qrel 的诊断 `DMA` 查询只报告已冻结的 batch 标签覆盖，逐查询指标为 null，不反推标签。

### 6.4 尚未完成与保留边界

- 独立审查已闭环其全部局部发现；技术硬件/workload 干扰验收已补齐执行但严格目标未全通过（§6.5）。人工标注独立复核和真实个人语料验收仍未完成，不能由代理分数替代。
- 周记录未同步：本地 `content/待办清单` 缺失、无凭据只读 GET 返回 401；未读取凭据、修改认证或创建替代清单。
- 无提交、推送、分支切换、嵌套仓库写入或 TPU 执行；其他会话已有修改保留。
- 上方 Task 清单为原始批准方案，实际执行/未完成范围以本节为准；其中人工 holdout 标签要求没有被代理标注冒充完成。

### 6.5 技术硬件／workload 干扰补集（已执行，严格目标未全通过）

新增 `tests/fixtures/knowledge_search/technical-confounders-v1.json`：13 篇技术来源、10 查询（8 正例／条件参考、2 领域内负例）、14 阅读场景，运行前冻结文档 bytes/mtime、查询、qrels、目标硬件/workload、干扰理由和具体预期。覆盖 TPU 与 CUDA/GPU、decode/prefill、dense/sparse、跨目标条件参考与明确排除条件。manifest SHA-256 为 `631d92b7d2e4226f297dfb4f054fab7d92184a345ee062949bb60eb9e7feba4e`；文件 SHA-256 为 `3a06876b78439f15b7e3a40e2c94153be63d9c2d171a01ff1f99a6fcc634c60e`。

补集代理编写，作者已知当前设计，**不是独立人工 holdout 或真实库验收**。两个旧 fixture、原权重/阈值/分数、四个生产搜索文件及原 evaluator 字节均保持不变。本轮只新增补集、`tests/knowledge_confounders.py`、`tests/test_knowledge_confounders.py` 与验收记录；runner 复用原 evaluator 的真实 stdio worker，不用 mock 排序。

结果：真实 MCP/来源完整性基础设施通过；**预声明严格目标未全通过，主命令 exit 1**。正反向重复执行不作为独立样本：排名旧版 9/10、新版 8/10；8 条正例／条件来源为 7/8→8/8，两个领域内负例空候选目标为 2/2→0/2。阅读场景旧版 11/14、新版 10/14（含两次顺序运行则22/28→20/28）。设施自检14项通过、exit0；无生产变化，未重跑整套产品回归。

| 补充验收类 | 逐例结果与不足 |
|---|---|
| 设备限定、workload限定 B1 | TPU/CUDA decode、TPU prefill DMA、TPU prefill softmax、TPU sparse、TPU dense 六例两版首位/B1均正确；有条件 associative reduction 也正确并保留前提 |
| 中英限定改写 B1 | `TPU decode 双缓冲 DMA overlap`：旧版空，新版正确读取 TPU decode 来源 |
| 设备领域内负例 | `TPU tensorcore sparse mma`：旧版空；新版11候选、首位/B1为 CUDA-only 原文，严格目标失败 |
| workload领域内负例 | `TPU prefill paged cache`：旧版空；新版9候选、首位/B1为明确 excludes prefill 的 decode-only 原文，严格目标失败 |
| B2条件参考 | TPU decode、TPU sparse 两例：旧版只读直接正例；新版第二名额读了 CUDA干扰项，条件参考分别排第5/第4且deferred；两版均未满足“直接正例+条件参考”目标 |
| 跨设备/跨workload B2 | 两版均为两个查询分别读到匹配原文；正逆序结果集一致 |

候选相关性与适用性证明严格分开：不匹配原文被读取**不等于**系统认证它适用于目标。实际问题是词面 OR 候选与覆盖评分不理解设备硬约束、排除语义或条件参考优先级；例如 `excludes prefill` 仍为 prefill 加分。新增硬过滤或条件/多样性预算策略会改变设计；本轮按授权停在复现、影响及证据报告，未调权重或扩大产品逻辑。原两集通过分数原样保留，不拿它们覆盖此补集的失败。

证据目录 `.artifacts/knowledge-search-validation-2026-12-07/technical-confounders-001/`：`acceptance.md` 为逐例解释，`report.json` 保留每项预期/失败，`baseline.json`/`candidate.json` 为真实请求、排名、读取与deferred，`fixture.json` 为同字节封存输入；设施自检日志在上一层 `technical-infrastructure.log`。

首次命令（exit **1**，重跑必须换新 output）：

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 tests/knowledge_confounders.py --corpus tests/fixtures/knowledge_search/technical-confounders-v1.json --baseline-ref f69c23bc9ffbe6e2d4c886fc8723c35d83c4afaf --output .artifacts/knowledge-search-validation-2026-12-07/technical-confounders-001
```

设施自检（exit **0**，14 tests）：

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -c "import sys,unittest; sys.path[:0]=['tests','knowledge-site']; s=unittest.defaultTestLoader.loadTestsFromNames(['test_knowledge_search.EvaluationTests','test_knowledge_confounders']); r=unittest.TextTestRunner(verbosity=2).run(s); raise SystemExit(not r.wasSuccessful())"
```
