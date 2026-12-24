# 离线研究接入：双路线与自主算法探索

> **状态：2026-12-09 已批准的Native离线研究实施完成。** 原六项审查及追加暖缓存深度问题经限定独立复核关闭，研究38项通过；最终项目all的core/site/auxiliary均exit0（跳过另计）。没有执行原候选或TPU、提交或推送。新的四kernel/method1执行桥另见独立草案，不计入本期完成范围。

**目标：** 对一个 kernel、一个 case，接通“已有基线诊断 → 固定检索来源 → Analyzer 研究 → 数学/数值审查 → 可复查的实验方案草稿”。

**架构：** 复用现有诊断、定向检索、Analyzer 与唯一 Store/ArtifactStore；宿主先准备并冻结输入，Analyzer 只读这些材料。算法路线既能借鉴来源，也能从公式、shape 和依赖主动提出变换，不新增自动联网或任意代码执行工具。

**技术：** Python 3.12+、现有标准库/MCP/unittest；第一版不引入符号证明框架、向量库或新的模型服务。

**依据：** [模块与流程调查](../../optimization-workflow-review-2026-12-07.md)、[基线诊断接口](../../baseline-diagnostics.md)、[定向检索契约](2026-12-07-knowledge-search-scoped-routing.md)，以及用户提供的《Kernel 理论下界与优化思路：对话整理》。材料中的硬件参数与案例收益不作为本项目的已验证事实。

## 1. 接通后的流程

```text
已有 baseline 诊断 + 精确 parent / Context / case + 固定数学问题
    ↓
宿主：显式目标 + 经审阅的来源目录 → 定向检索并冻结完整捕获
    ↓
Analyzer：两类研究，可以交叉，不能互相替代证据
    ├─ 实现/LLO：编译与运行证据 → 机制假设 → 单变量实验草稿
    └─ 算法：已有方法 + 自主等价变换 → 数学推导与成本比较
                                         ↓
                         宿主组织独立数学/数值检查，固定检查证据
                                         ↓
                    新一版输入 → Analyzer 保留/修改/否决研究草稿
                                         ↓
                         输出实验方案；仍不可自动执行或晋升 best
```

这不是一次模型回答后直接执行：先提出假设，再用独立检查修订。检查缺失时保留 `needs_research`，不凑候选数量，也不把“准备了检查步骤”写成“检查通过”。

## 2. 自主算法探索纳入哪些方向

| 方向 | 主动寻找什么 | 必须检查的前提与代价 |
|---|---|---|
| 等价转置与布局 | 如 `(AB)^T = B^T A^T`，改变硬件映射、减少 padding | 有效 FLOPs 不一定下降；核对上下游布局与转换开销 |
| 矩阵链重排/线性吸收 | `(AB)C` 与 `A(BC)` 的计算量、中间张量和可复用性 | 不跨越 softmax/Norm/激活任意移动；考虑预计算摊销和有限精度 |
| 分块/在线归约 | 用可合并状态避免物化大中间结果，或增加并行度 | 证明覆盖与合并不变量，检查 mask、空块、尾块及额外归约 |
| 公共表达式/有效域 | 重复计算、动态长度之外的无效工作、共享输入 | 只能利用任务保证，不能缩小输入域、改变完整输出或 cache 语义 |

这些是生成假设的检查表，不是硬编码答案或必胜优化顺序；须先确认当前实现是否已采用。DMA/双缓冲主要检查依赖和生命周期，不因需要论证就一概归为算法创新。

**来源与类别分开：** `route_kind=implementation|algorithm` 描述主研究路线；`origin=source_derived|self_derived|mixed` 描述想法来源。自主推导可没有论文引用，但必须绑定问题、父源码与假设，不能伪装为来源支持。

## 3. 数学审查分层，不输出一个笼统“正确”

每个算法假设保存原式/新式、shape/dtype、适用域、假设、变换摘要与父身份；审查必须绑定该摘要，修改推导或前提后旧审查失效。

| 层 | 必须留下的证据 | 不能推出什么 |
|---|---|---|
| 等价性审阅 | 推导/不变量、前提、反例分析、审阅归属 | 第二个模型赞同不等于证明；程序只能校验证据结构和绑定 |
| 独立数值检查 | 独立参考与变换实现、脚本摘要、输入/seed、精度、误差与日志 | 有限测试不是对全域的形式证明，也不是实际候选验收 |
| 有限精度审查 | BF16/FP32、归约顺序、溢出、mask/空块/尾块的风险与检查结果或缺项 | 实数等价不代表逐位一致；未测目标精度保持未知 |
| 成本/可行性 | FLOPs、逻辑 bytes、中间空间、布局/同步代价，范围和假设一致 | 模型估算不代表运行时 counters、时延或加速比 |

状态分别记录：推导 `pending/reviewed_under_assumptions/refuted`；数值 `not_run/passed/failed`；有限精度 `not_checked/checked_in_declared_domain/failed`；成本 `modeled/partial/unknown`。不设置由引用、目录标签或文字自评触发的 `mathematically_proven=true`。

研究草稿可以保留未知并列出下一项检查；实质算法变换未经推导审阅和独立数值检查，不能标记为已审查的实验设计。目标精度、实际候选正确性及性能仍须明确列为后续验证，研究就绪不代表可执行。

## 4. 最小接入边界

- **统一输入身份：** 固定诊断包、Task/Workload/Context/case、精确 parent、源码/config/build、Memory 快照及检索请求/目录摘要；不由查询词猜硬件，不把外部 LLO 与实测 executable 自动等同。
- **原始资料单独建引用：** `search_scoped_sources` 的完整成功捕获作为研究来源保存，保留 ID/revision、正文 hash、coverage、逐请求 lane、缺项和失败日志。未读取候选只作检索状态，不当已读证据；原始来源不能直接塞成 `MethodRecord` 或自动写入方法库。
- **冻结与重放：** 原始 revision 与解码正文摘要分开校验；重放只读存档，不取最新网页/笔记。后续检查形成新版本，不回填旧输入的缺证状态。
- **Analyzer 不新增执行能力：** 只读诊断、资料和审查记录；数学检查由宿主审阅后的本地检查脚本完成并留证，不执行检索内容或模型字符串中的命令。
- **输出仍是草稿：** 保留假设、具体改动、变体、证据、反例/代价、正确性矩阵、性能范围与停止条件；未验证的自主想法不丢弃，但不能越过后续门禁。
- **兼容性：** 新功能显式 opt-in；旧 MCP/CLI、检索入口、旧 AnalysisRequest/manifest 重放和旧 Plan 行为不变。新输入采用独立 feature 标识和 manifest revision；同步修改 capture/load/引用校验，不能向现有严格 schema 随意追加字段。
- **隔离执行链：** 研究成果作为不可执行的 Artifact/Decision 记录保存，不直接调用要求源码草稿与 CPU checks 的现有 `seal_preparation_route`，不发布 Publication，不进入 Intake/Controller，不改预算/best/frontier。

## 5. 按顺序落地的三个小阶段

### 阶段一：诊断与检索输入桥接

- 新增 `workflow/research.py`，定义显式宿主准备/读取入口，将已有诊断与 `search_scoped_sources` 捕获绑定并归档；不给 Analyzer 搜索或写库权。
- 在 `profiler/inputs.py`、`context.py`、`tools.py` 增加 opt-in 研究来源与完整重放；新契约校验放 `profiler/research.py`，复用原 ArtifactStore。
- **先写失败测试：** 错 parent/case/目录摘要拒绝；未读来源不能引用；来源/正文篡改拒绝；有缺项保持未知；断开 Knowledge 后仍能重放；未启用的新旧入口结果不变。

### 阶段二：双路线草稿与数学审查往返

- `profiler/analyzer.py` 提示模型分别从来源和计算结构提出假设；`outputs.py` 仅对新 feature 启用扩展草稿字段和审查绑定，不改旧 Plan 契约。
- `profiler/research.py` 校验分层审查记录及假设摘要；宿主提交有证据的新审查输入，Analyzer 再修订。首次示例选小尺寸矩阵转置，并加“非法跨非线性重排”的反例，不把示例当 MLA 优化完成。
- **先写失败测试：** 自主想法无论文仍可记录；伪造来源/旧审查复用拒绝；只填 `passed` 无脚本/结果证据拒绝；反例失败不得变为已审查设计；无足够证据可返回 `needs_research`。

### 阶段三：一个 case 的离线贯通验收

- 新增 `tests/test_research_inputs.py`、`test_research_review.py`、`test_research_workflow.py`，覆盖上述边界、真实本地 MCP 捕获与冷重放；文档说明宿主怎样提供显式目标、来源目录和检查证据。
- 首先用明确标注的 synthetic 数学/编译材料贯通两类研究；已有真实 parent 资料不足时如实停在缺证，不造 baseline 或把 fixture 标成真实测量。
- 断言仅增加研究记录，Run、best、预算与执行队列不变；独立参考能发现故意错误变换，审查记录改动能被拒绝；受影响旧诊断/Analyzer/Knowledge 回归与独立代码审查完成。
- 宿主模型真实提出方案与固定响应的协议测试分开报告；测试回放不能证明模型具有自主发现能力，更不能证明 kernel 有性能提升。

三个阶段共享同一条输入/审查链，顺序完成，不并行改同一组文件。具体接口字段与测试命令在实施前按上述边界固定；本简版不预写整套程序。

## 6. 本期不做与验收结论

不迁移 Memory、不自动外网搜索、不自动采集/编译 LLO、不做完整 MLA FLOPs 推断、不执行原候选/TPU、不自动多轮调优；近似算法/量化若改变语义需新批准契约。独立数学脚本只在小规模、明确域内验证变换，不替代现有 Oracle、完整 BF16 cache 输出和输入不可变要求。

**本期成功标准：** 一份可冷重放的离线研究包，包含来源借鉴与自主推导两种起源的研究草稿，数学/数值/成本记录可追溯，失败或缺证不会升级为结论，且不触发执行。目标 kernel 的真实收益仍未验证。

旧冻结语料、旧失败记录与其他会话改动保留；不提交/推送/切分支。历史全量缺输入问题不通过补造或 skip 解决。周记录遵循 `AGENTS.md`；此前真实库访问受阻，本轮未重探、未改认证或创建替代清单。

## 7. 首轮实施历史（2026-12-09，修复前证据）

以下数字和文件计数对应独立审查前的快照，不代表审查修复后的代码；当前修复与验收见 §8。

已新增 `workflow/research.py`、`profiler/research.py`，仅在 `profiler/inputs.py/tools.py/analyzer.py/outputs.py` 接入 opt-in。当前 `context.py` 的无损引用节点已能承载新引用，无需改动。使用说明见[离线研究指南](../../offline-research.md)。

实际接口：`prepare_research(store, knowledge, spec, key=...)` → `research_manifest(store, input_id)` → 宿主驱动 Analyzer → `seal_research(...)`；宿主固定检查后 `revise_research(store, input_id, draft_id, reviews, key=...)` 产生新输入。研究结果不能传入旧 validate_result/publish_result，原候选与执行路径不改变。

### 已完成的局部验证

- 新输入8项先失败再通过；双路线/审查最初出现不支持新schema与错误事实升级，随后17项通过。
- 补充失败保留、问题descriptor绑定、完整审查阅读与成本门禁反例：先3失败1错误，修复后4通过。
- 最新新增研究套件24项通过（107.330s）；包含真实本地MCP、两类草稿、固定数学检查、断开来源后的新进程重放和执行状态不变。
- 受影响旧接口122项：120通过、2项因无可选SDK跳过；另用已有SDK环境运行10项诊断集成全部通过，并实际验证手写LLO fixture经SDK解析后进入研究manifest v8。均无硬件执行。
- 完整网站99项：98通过、1项Windows符号链接权限跳过，exit0。核心完整套件与独立审查仍在后台，未宣告完成。
- 离线wheel构建/安装、仓库外无SDK导入新API及旧CLI help通过，help不写文件；安装的跨盘hardlink回退为copy，无安装失败。
- 实施前161个Python文件身份已固定；本轮只改变上述4个原文件，其他157个保持原样。新文件另外记录身份。

本会话还读取合成数学输入，实际选择工具与两个不同起源的研究草稿：来源启发的转置通过26组Decimal/float64独立数值比较；错误非线性例子出现17组失败；自主分块草稿无检查，保持pending。前者同样未检查BF16/硬件且无性能结论，Store中Run为0。这是单次宿主示例，不是独立模型能力或真实kernel有效性评测。

证据目录：`.artifacts/offline-research-validation-2026-12-09/`；`host-example/README.md`解释宿主响应与数值检查边界。2026-12-09再次只读检查原周记录入口：本地目录仍缺，HTTP401；未同步，未改认证或创建替代清单。最终证据将在审查/回归实际收尾后更新。

## 8. 原六项审查修复与当前验证（2026-12-09）

原审查发现已逐项补回归并修改；其中历史重放开销此前仍为17>12，用户要求继续修改后已进一步定位。当前仅新增的生产修改位于 `workflow/research.py` 的依赖合并，不放宽测试阈值、不改变其他接口。先前五项修复与同步调用内历史 memoization 也一并进入本次复核。

| 原发现 | 已实施的修复与验证边界 |
|---|---|
| 修复缺失blob改变同一研究manifest | 扩展已固定的基础manifest；缺证状态不由活动文件重新生成，补回字节不改变原manifest或阻止原结果封存 |
| 同ID换观察/计算正文仍复用审查 | 假设摘要包含引用的观察正文、计算记录及递归计算依赖；正文改变使旧review失效 |
| 忽略diagnostic固定的输入descriptor | 使用诊断归档的有效输入描述，核对specialization/input manifest中的shape、dtype，缺字段不视为允许矛盾 |
| 数值passed自相矛盾 | rtol=0时，max_abs_error不能超过atol；不借相对容差报告反推没有提供的参考值 |
| 多轮祖先重复重放 | 同步调用内记忆已验证输入/草稿；依赖合并只读取当前捕获尚未验证的完整ArtifactRef，依旧检查每份manifest的冻结清单和大小；新调用重新检查字节 |
| Publication读侧接受research | `workflow/intake.py`独立拒绝offline_research，不仅依赖公开发布API的拒绝 |

### 本次已取得的证据

- 原开销测试再次红灯：基础manifest读取17次，上限12。调用栈确认语义重放已被复用，重复发生在依赖闭包向已有捕获合并时。新增回归先验证重复合并仍读8份已验证制品，随后最小修复。
- 四组研究测试 **36 pass／49.977s／exit0**。除旧24项与六类审查回归外，新增同捕获去重、不同manifest清单不能越界、同digest异size拒绝、基础/检索/草稿/review多类字节跨调用篡改与恢复检查。
- 合成历史深度0/1/2/3/4的真实基础manifest读取由 **3/10/17/24/31 → 3/7/11/15/19**；每次顶层调用的manifest语义验证数为1/2/3/4/5，草稿回放数为0/1/2/3/4。完整依赖闭包仍会产生额外读取，不声称所有I/O都线性或没有成本。原17>12场景现在11≤12，阈值未改。
- `host-example-v2/`在新独立Store重建原宿主提出的两个想法；重新获取本地MCP合成来源、生成新摘要及检查记录，旧`host-example/`不覆盖。26组Decimal/float64检查0容差失败、错误非线性17组失败；无SDK独立进程冷重放保留一个reviewed、一个draft，Run数0。这是旧想法的更新重放，不是第二次自主发现或真实kernel验证。
- 本次离线wheel构建成功，57个包内Python文件与当前源码逐字节一致；新隔离环境安装自产wheel后，在仓库外冷重放新版示例及调用旧CLI help均通过，help不写文件。跨盘hardlink回退为copy是安装警告，不是失败。未修改默认运行环境或安装KM/JAX。
- 已有LLOscope 0.3.1隔离环境运行诊断/研究84项：**82 pass、2 skip／68.060s／exit0**。跳过分别为Windows符号链接权限与0.2.0专属用例；未计为通过。证据`review-closure/sdk-regression.log`。
- 主会话在本轮研究修复后显式加载已批准的本地KM源码，补跑三个Memory适配模块：**77 pass／154.421s／exit0**，证据`review-closure/memory-compatibility.log`。未安装KM，不把默认无KM环境的skip计为通过，也不覆盖Memory会话先前整库的17>12失败记录。
- 原周记录目录仍缺，本次只读API检查HTTP401；未更新周记录、未改认证或造替代文档，证据`review-closure/weekly-access.json`。

### 深度边界修复（2026-12-09，限定复核已关闭）

- 原错误仅计算未缓存的递归栈，未把缓存祖先的实际链接数计入限制；`revise_research`也未在发布前拦截第17次修订。
- 新增两个永久回归，均使用真实API构造16条有效历史链接，而非伪造通过状态：第16层可冷读、seal、manifest重放与合法重试；第17层两次请求均应拒绝且记录/制品零变化；旧版过深归档在冷读、预热第15层、第16层及同key重试均应拒绝。
- 修复前`depth-red.log`：2tests，5个failure报告（含subtest），184.095s，exit1。根因与独立probe一致，不是缺依赖。
- `workflow/research.py`的缓存项增加已验证的真实链接深度，命中缓存时也核对总深度；写入新revision之前检查原输入深度小于16。保持原初始深度0及16链接上限，无格式迁移，不写新的永久深度字段。
- 定向`depth-green.log`：**5 pass／186.169s／exit0**，包括两个新增边界、cycle/excessive及原重复读取回归。拒绝第17层时逐项比较Record和Artifact文件字节，确认零新增／变更。
- 完整研究套件`research-depth-green.log`：**38 pass／238.712s／exit0**。
- 原限定审查者独立执行probe后关闭该P2及直接相邻边界：合法16层冷/暖读、manifest/load、seal/read及同key重试成功；新17层两次拒绝、artifact put与record append调用均为0；旧17层归档在冷态及预热0/8/14/15/16层后均拒绝；失败缓存清理、后续合法读取和冷/暖循环检测一致。`reviewer/depth-fix-evidence.json`记录详细断言及源码摘要，主会话已核对摘要与当前文件一致。最终`all`结果见下节。

### 最终回归与边界

- 先前`review-closure/all-regression.log`在深度修复前已完成core990项（889pass/101skip）和site99项（98pass/1skip），进入auxiliary后由主会话停止，避免继续把改变中的源码当作冻结验收；日志原样保留，无最终all成功结论。101skip含可选依赖缺失，不当通过。
- 深度修复后的项目`tools/verify.py all`完成，证据另存`review-closure/depth-fix/`：**core992项（891pass/101skip，1378.941s）、site99项（98pass/1skip，40.400s）、auxiliary383项全部通过（1659.169s）**，三个退出码均0。合计1474项、1372pass/102skip；182个受检Python文件运行前后及结束后再次核对一致。可选依赖缺失的skip不记为通过，带依赖接口验收另见下项。
- 原辅助测试再次复现缺失`baseline-repair-runtime2-job.json`。在两份既存静态测试副本中找到同字节job与62字节config，均与2026-11-29/30存档清单SHA/size一致；已按原字节恢复这两个缺失文件，未改测试/生产代码/Store/结果。恢复明细在`auxiliary-input-restoration.json`；原模块 **8 pass／0.200s／exit0**，红灯日志保留。这是静态测试依赖恢复，不是历史TPU执行或真实性认证。
- 深度修复后的新wheel另存`depth-package/`：57个Python文件集合及字节均与当前源码一致，隔离安装后仓库外冷重放与旧CLI help通过；原wheel保留。最终wheel SHA-256为`94a9305f986c18dc196bb0275311493958c8b4724fdf25b119b0636496f840df`。
- 原审查代理无法恢复（工具报告没有transcript）；替代只读审查者已复核原六项：第1/2/3/4/6项关闭，第5项的指数重放、清单隔离与跨调用篡改检查通过，暖缓存深度遗漏也经上节独立复核关闭。原失败probe保留在`review-closure/reviewer/depth-boundary-final.log`，不被修复后日志覆盖。
- 最后研究代码下的三接口/检索联合验收另存`interfaces-final-v2/`：**288项，286 pass、2 skip／217.987s／exit0**。真实SDK0.3.1、显式本地KM源码、显式PK元数据解释器共同运行；所测Python源码前后身份一致。两个skip为Windows符号链接权限及SDK0.2.0专属测试。第一次wrapper引用不存在的测试模块，在测试启动前失败，已保留失败记录并修正清单后独立重跑，不计作生产缺陷或通过。
- 证据目录为 `.artifacts/offline-research-validation-2026-12-09/review-closure/`。2026-12-09再次确认周记录目录缺失、API401，未同步，未绕过认证。未提交、推送、运行原候选/TPU或改变实验预算；真实执行接口缺口在后续四kernel方案中处理。

