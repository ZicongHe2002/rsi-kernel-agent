# Method1 方案优化 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将当前“检索、数学推导、静态分析、固定模板、TPU 实测”流程升级为能够缓存稳定证据、发现可执行新方案、使用编译证据排序候选，并以较少的无效 TPU 测量推进下一轮优化的闭环。

**Architecture:** 保留现有三份 YAML、冻结输入和相邻原版基线。把方案优化拆成五层，知识快照层、方法判新层、硬件感知 Analyzer 层、可组合候选生成层和分级 TPU 验证层。主机侧检索、推导、CPU、lowering 和 LLOscope 可以并行，单卡 TPU 仍按固定顺序串行测量，以保留原始证据的可比性。

**Tech Stack:** Python 3、JAX/Pallas、ExperimentStore、Memory、KnowledgeClient、本地 Knowledge Site、LLOscope、Mosaic、TPU v6e、pytest。

**Spec:** `docs/tpu-structural-rounds-06-08.md`、`docs/tpu-structural-research-1194.md`、`src/rsi_kernel_agent/workflow/tpu_research.py`。

## 当前进度

截至 2026 年 12 月 16 日，三个 kernel 已完成八轮 TPU v6e 实验。GQA 从第二轮开始使用固定的 D256 输入，MLA Forward 和 MLA Decode 沿用固定 YAML。第八轮 Job 1231 的关键数据如下。

| Kernel | 当前保留实现 | 当前设备时延 | 相对同形状原版 | 第八轮状态 |
|---|---|---:|---:|---|
| GQA Forward | `gqa-d256-heads4-q128` | 84.543 µs | 约快 8.03% | 没有新的可晋升方案 |
| MLA Decode | `mla-decode-contiguous-cache-alias-b4096-pipeline-row` | 257.926 µs | 约快 67.17% | 没有新的可晋升方案 |
| MLA Forward | `mla-fwd-a09-tri256` | 43.963 µs | 约快 7.15% | 没有新的可晋升方案 |

第八轮完整验证覆盖 18 个 CPU 条目、24 个 Mosaic 模块、33 次 TPU 调用、99 个 XPlane 窗口、1,980 个设备样本和 11 份完整 Decode Cache。ExperimentStore / Memory 恢复验证通过，累计达到 141 个候选和 257 次运行。

## 当前组件判断

| 组件 | 当前状态 | 真实证据 | 需要改进的地方 |
|---|---|---|---|
| Knowledge Search | 已接入 | 每个 kernel 读取 12 份本地文档，检查 17 个方法索引。GQA、Decode、Forward 分别执行 3、2、4 个检索请求 | `knowledge_corpus_snapshot_consistent=false`，适用性仍为 `unknown`，部分结果因预算延后读取 |
| Method Extraction | 已接入 | 每轮重新提取 2、2、3 个来源方法并核对 revision 和摘录 | 当前重复提取相同来源，缺少按证据变化触发的新方法扩展 |
| Method 判新与准入 | 已接入 | 每个 kernel 审查 10 个候选，准入 coverage 完整，状态为 `research_design_reviewed` | `global_relation=unknown`，没有发布新 Method，也没有确认全局新颖性 |
| 数学成本模型 | 已接入 | 每个 kernel 每轮执行 11 个 `calculate`，包括原版和 10 个候选 | 逻辑成本没有覆盖真实 HBM、编译器调度、对齐和 stall |
| Mathematical Research | 已接入 | 每个 kernel 800 组缩小检查，三者合计 2,400 组，失败数为 0 | 检查通过只代表推导和有限精度范围成立，不能代表 TPU 更快 |
| LLOscope | 已接入 | 每轮 44 个编译单元和 176 份编译产物 | 当前仍以静态清单为主，运行时二进制关联保持 `unverified` |
| Analyzer | 已接入但职责较窄 | 每个 kernel 记录 latency、calls、copies、allocation、static-listing，并执行 11 个模型计算 | 三轮 `winner_selected=false`，没有把编译证据转成可校准的性能排序 |
| RSI Controller | 已接入 | 从上一轮研究记录生成 A、B、C，保存父候选、源码和证据身份 | 当前只有少量单项改写模板，组合候选大多无法落地成源码 |
| ExperimentStore / Memory | 已接入 | 每轮写入候选、运行、反馈和快照，并完成恢复校验 | 记录完整，检索缓存和研究复用仍不足 |

## 为什么当前看起来很慢

### 一轮运行的墙钟时间很长

第八轮从监控开始到研究摘要完成约 71 分钟。

- PENDING 约 21 分钟
- STARTING 约 12 分钟
- TPU 实际执行约 22 分钟
- 结果审计、回收、反馈和研究摘要约 16 分钟

单个 Job 内包含 33 次串行 TPU 调用。每个 kernel 采用原版、A、原版、B、原版、C、原版、B、原版、A、原版的交错顺序。这个协议用于抵消设备漂移和相邻基线差异，测量可信度较高，执行速度较慢。

### 每个候选都带着完整证据成本

一轮还要完成 18 项 CPU 和 lowering、24 个 Mosaic 模块、44 个 LLOscope 单元、99 个 XPlane 窗口和 Decode Cache 校验。研究阶段还要完成每个 kernel 的 10 个候选审查、800 组数值检查和 11 次数学模型计算。

### 搜索和研究在重复做相同工作

第六至第八轮的检索请求和来源提取结果基本相同。由于知识快照一致性没有通过，系统无法安全地把这一批结果当作永久稳定的可复用快照。于是每轮重新读取文档、重新提取方法、重新生成相似候选。

### 数学收益没有直接映射到硬件收益

第八轮 GQA 的提前归一化减少了一部分逻辑缩放项，但调度包从 8,227 增加到 9,419，实际慢约 16.90%。Decode 的逻辑除法项从 65,536 降到 128，调度包没有变化，实际时延几乎不变。MLA Forward 的逻辑除法项大幅减少，设备时延只变化约 0.055%。

这说明当前成本模型能说明“表达式做了什么”，Analyzer 还不能说明“编译器会怎样排程，以及 TPU 会在哪个阶段等待”。

### 优化收益停滞的直接原因

第八轮每个 kernel 有 10 个研究方案，但只有 3 个单项方案具备当前源码模板。三个 kernel 的 9 个可执行单项路线都已经有历史 TPU 测量记录，剩下的组合路线没有对应的安全源码生成器。因此第八轮得到 `no_untried_supported_rewrite`，没有办法自动进入下一轮。

## 方案优化的目标

下一步不应继续重复搜索相同文档和相同单项改写。方案优化要完成以下闭环。

1. 知识检索得到一致的、可缓存的工作负载快照。
2. 方法判新清楚区分已知方法、近似重复、未证实新假说和快照不完整。
3. Analyzer 将 LLOscope 静态结果、历史实测和数学成本合并成候选优先级。
4. Controller 能把高优先级组合方案生成成可验证源码。
5. TPU 只测经过 CPU、lowering 和静态风险筛选的候选。
6. 只有重复区间不重叠且改善至少 1% 的方案才允许替换 A。

## 实施计划

### Task 1: 固定并缓存 Knowledge Search 快照

**Files:**
- Modify `src/rsi_kernel_agent/discovery.py`
- Modify `src/rsi_kernel_agent/workflow/tpu_research.py`
- Modify `src/rsi_kernel_agent/knowledge.py` if the client response lacks a stable snapshot token
- Test `tests/test_knowledge_search.py`
- Test `tests/test_tpu_research.py`

**Interfaces:**
- Add `build_search_cache_key(workload_id, source_revision, queries, policy_version, max_reads) -> str`.
- Add `load_or_search_snapshot(client, spec, *, cache_dir) -> dict`.
- Add `assert_atomic_search_snapshot(snapshot) -> None`.

**Steps:**
- [ ] Use the catalog digest, query list, source revision list, policy version and read budget in the cache key.
- [ ] Persist the exact document id, revision, excerpt digest, read order and deferred items.
- [ ] Reuse a cache only when every key field matches exactly.
- [ ] Mark `combined_atomic_snapshot=false` as an evidence warning and block novelty promotion when it remains false.
- [ ] Add tests for cache reuse, changed revision invalidation, deferred reads and inconsistent snapshot rejection.
- [ ] Run `pytest -q tests/test_knowledge_search.py tests/test_tpu_research.py`.

**Acceptance:** The next dry run has one reproducible Search snapshot per kernel. A changed weekly note or Method revision invalidates the snapshot instead of silently mixing revisions.

### Task 2: Make Method novelty explicit and evidence-bound

**Files:**
- Modify `src/rsi_kernel_agent/discovery.py`
- Modify `src/rsi_kernel_agent/workflow/tpu_discovery.py`
- Modify `src/rsi_kernel_agent/workflow/tpu_research.py`
- Test `tests/test_knowledge_discovery.py`
- Test `tests/test_scoped_discovery.py`
- Test `tests/test_research_review.py`

**Interfaces:**
- Add `classify_method_relation(option, inventory, *, snapshot_consistent) -> dict`.
- Return one of `known`, `near_duplicate`, `new_hypothesis`, `unknown_snapshot`.
- Return `evidence_refs`, `closest_method_id`, `historical_strategy_ids`, and `reason`.

**Steps:**
- [ ] Compare canonical operation signatures and normalized structural changes before text matching.
- [ ] Include historical candidate source hashes and measured job identities in the relation result.
- [ ] Treat `unknown_snapshot` as a review hold. It cannot be published or automatically admitted.
- [ ] Keep `new_hypothesis` separate from a confirmed new Method. Confirmation still requires source review and a successful experiment.
- [ ] Store relation decisions in `options.json`, `decision.json` and the final Memory feedback.
- [ ] Add negative tests showing that missing applicability, mixed revisions and text-only similarity cannot confirm novelty.
- [ ] Run `pytest -q tests/test_knowledge_discovery.py tests/test_scoped_discovery.py tests/test_research_review.py`.

**Acceptance:** Each candidate has a machine-readable novelty relation. The report can explain whether a candidate was rejected because it was known, duplicated, unverified or genuinely new in the current evidence scope.

### Task 3: Extend Analyzer into a calibrated hardware-aware ranker

**Files:**
- Modify `src/rsi_kernel_agent/profiler/analyzer.py`
- Modify `src/rsi_kernel_agent/profiler/models.py`
- Modify `src/rsi_kernel_agent/workflow/tpu_research.py`
- Test `tests/test_analyzer.py`
- Test `tests/test_analyzer_evaluation.py`
- Test `tests/test_models.py`

**Interfaces:**
- Add `calculate("compiler_proxy", inputs, evidence_refs=(), assumptions=())`.
- Add `Analyzer.rank_candidates(candidates, *, baseline, history) -> list[dict]`.
- Each ranked result must include `score`, `confidence`, `risk_factors`, `evidence_refs`, `predicted_direction` and `promotion_blockers`.

**Steps:**
- [ ] Keep mathematical cost outputs separate from compiler proxy outputs.
- [ ] Use baseline-relative changes in scheduled bundles, spills, scoped allocation, copies and HLO call count.
- [ ] Use historical TPU pairs only for calibration and direction checking. Do not turn an unverified proxy into a latency claim.
- [ ] Add a disagreement record when mathematical cost predicts improvement but compiler proxy predicts regression.
- [ ] Make the ranker return `unknown` confidence when the compiler output is not bound to the executed binary.
- [ ] Preserve `winner_confirmed=false` until the existing repeated-device rule passes.
- [ ] Add fixtures for the R8 GQA normalization regression and the R8 Decode normalization near-tie.
- [ ] Run `pytest -q tests/test_analyzer.py tests/test_analyzer_evaluation.py tests/test_models.py`.

**Acceptance:** Analyzer can rank candidates for measurement and explain disagreement. It still cannot promote a candidate from static evidence alone.

### Task 4: Build a composable candidate generator

**Files:**
- Modify `tools/tpu_structural_templates.py`
- Modify `src/rsi_kernel_agent/workflow/tpu_discovery.py`
- Modify `tools/tpu_structural_round.py`
- Create `tests/test_tpu_candidate_frontier.py`
- Extend `tests/test_tpu_structural_batch.py`

**Interfaces:**
- Add `compose_rewrite(kernel, ops, arm, source) -> bytes`.
- Add `supported_rewrite_matrix(kernel, arm, *, compiler_features) -> list[dict]`.
- Each result must include `ops`, `source_sha256`, `template_version`, `required_features` and `unsupported_reasons`.

**First implementation wave:**
- GQA `base2+peel` and `normalize+peel`
- MLA Decode `base2+stripe` and `base2+normalize`
- MLA Forward `panel+normalize` and `panel+rope`

**Steps:**
- [ ] Apply transformations through stable source anchors and reject ambiguous anchors.
- [ ] Validate operation order against `validate_ops` before composing source.
- [ ] Generate a new source hash and retain the parent source hash.
- [ ] Run a syntax check, full-shape CPU check and lowering check for every composed candidate.
- [ ] Reject a composition when any transformation changes the frozen input/output contract, cache ABI or declared YAML shape.
- [ ] Add tests for successful composition, ambiguous anchors, incompatible operations, source hash lineage and cache preservation.
- [ ] Run `pytest -q tests/test_tpu_candidate_frontier.py tests/test_tpu_structural_batch.py`.

**Acceptance:** Each kernel has at least one new executable combination with a reproducible source hash and a CPU/lowering test. A candidate without a template remains explicitly unavailable instead of being silently dropped.

### Task 5: Add an adaptive measurement budget without weakening final evidence

**Files:**
- Modify `tools/tpu_structural_round.py`
- Modify `tools/tpu_structural_run.sh`
- Modify `tools/tpu_structural_verify.py`
- Create `tools/tpu_measurement_budget.py`
- Test `tests/test_tpu_round_runner.py`
- Extend `tests/test_tpu_structural_batch.py`

**Interfaces:**
- Add `plan_measurement_budget(candidates, rank, *, screen_limit, confirm_limit) -> dict`.
- Add `verify_measurement_budget(plan, evidence) -> None`.

**Steps:**
- [ ] Keep one complete original/A bracket for each kernel in every round.
- [ ] Use CPU, lowering, compiler proxy and mathematical disagreement to select a small screening set.
- [ ] Mark screening measurements as exploratory. They cannot replace the A control or trigger promotion.
- [ ] Run the full three-window confirmation protocol only for candidates with a positive screening direction and acceptable risk.
- [ ] Preserve all candidate identities and record why a candidate was skipped.
- [ ] Keep the current 1% repeated non-overlap rule for promotion.
- [ ] Add tests ensuring a skipped candidate remains in Memory and cannot be mistaken for a failed candidate.
- [ ] Run `pytest -q tests/test_tpu_round_runner.py tests/test_tpu_structural_batch.py`.

**Acceptance:** A future round measures fewer unpromising candidates while preserving complete evidence for every candidate that can affect the selected A.

### Task 6: Parallelize host-side work and reuse immutable artifacts

**Files:**
- Modify `tools/tpu_structural_run.sh`
- Modify `tools/tpu_structural_round.py`
- Modify `src/rsi_kernel_agent/workflow/tpu_research.py`
- Create `tools/tpu_host_pipeline.py`
- Test `tests/test_tpu_round_runner.py`

**Steps:**
- [ ] Run the three kernel Search, Method Extraction, mathematical checks and CPU checks concurrently on the host.
- [ ] Run independent LLOscope imports concurrently after compile artifacts are sealed.
- [ ] Serialize only Store writes and final archive publication.
- [ ] Reuse immutable fixture, YAML, source and compiler artifacts by SHA-256.
- [ ] Record per-stage start and end times in `integration.json`.
- [ ] Do not parallelize TPU calls on the same single-chip job until the paired-baseline evidence protocol is separately validated.
- [ ] Run the host pipeline in a temporary campaign directory and verify the final Store restore.

**Acceptance:** Host-side time becomes measurable by stage, and repeated rounds do not redo unchanged work. TPU evidence remains equivalent to the existing serial protocol.

### Task 7: Run a complete offline round-9 rehearsal

**Files:**
- Create `.artifacts/tpu-campaign-20261214/round-09-dry-run/`
- Modify or create the corresponding dry-run script under `tools/`
- Test `tests/test_tpu_offline.py`
- Test `tests/test_tpu_method1.py`

**Steps:**
- [ ] Use the three frozen YAML files without changing input shapes, dtype, seed or tolerances.
- [ ] Require `combined_atomic_snapshot=true` for any candidate marked `new_hypothesis`.
- [ ] Require at least one executable composed candidate per kernel.
- [ ] Run Knowledge Search, Method Extraction, Method review, mathematical research, cost model, LLOscope, Analyzer, Controller and Memory in the same run.
- [ ] Confirm Analyzer produces a ranked measurement set and records every disagreement.
- [ ] Confirm the CPU and lowering gates pass before an upload plan is created.
- [ ] Confirm incremental upload size, source hashes, fixture hashes and YAML hashes before TPU submission.
- [ ] Stop the rehearsal if any component is missing a bound evidence reference.

**Acceptance:** The dry run creates a complete, replayable plan for the next TPU round without submitting a hardware job.

### Task 8: Submit one controlled TPU validation round

**Files:**
- Use the generated round directory and its sealed `plan.json`
- No direct edits to frozen YAMLs or fixture files

**Steps:**
- [ ] Upload only the sealed incremental package after the CPU and lowering report is complete.
- [ ] Submit one `tpu-v6e-1` job with the existing audit and recovery path.
- [ ] Preserve the fixed original/A control order.
- [ ] Collect only the bounded audit package and verify its hashes.
- [ ] Run LLOscope, Analyzer, feedback and Memory restore after collection.
- [ ] Promote a candidate only when repeated device intervals do not overlap and the improvement is at least 1%.
- [ ] If no candidate passes, retain A and record the exact blocker. Do not manufacture a new Method or a performance claim.

**Acceptance:** At least one kernel either receives a stable new A or produces a complete reasoned rejection with no loss of historical evidence.

## 推荐的实现顺序

先做 Task 1、Task 2 和 Task 3。它们解决当前证据不稳定、判新不清楚和 Analyzer 不能排序的问题。然后做 Task 4，让数学研究结果能够真正落到可执行源码。Task 5 和 Task 6 用于缩短后续轮次的墙钟时间。最后执行 Task 7 的离线排练，再决定是否执行 Task 8。

首轮组合方案优先考虑以下方向。

- GQA 先尝试 `base2+peel` 和 `normalize+peel`，同时检查额外归一化是否抵消因果区域裁剪收益。
- MLA Decode 先尝试 `base2+stripe`，重点观察缓存重读、流水线和 exp2 改写的交互。
- MLA Forward 先尝试 `panel+normalize` 和 `panel+rope`，重点观察 A09 三角面板、投影复制和归一化位置之间的调度变化。

这些方案只代表下一轮的候选方向。它们必须经过新的 Knowledge Search 快照、数学检查、CPU、lowering、LLOscope 和 Analyzer 排序后才能进入 TPU。

## 全局约束

- 三个输入 Shape 固定为 `gqa_fwd_seq_len_1024.yaml`、`mla_fwd_lastest.yaml` 和 `mla_decode.yaml`。
- 不修改冻结输入、参考输出、dtype、seed、atol、rtol 和 Decode Cache ABI。
- 不使用静态成本模型单独晋升候选。
- 不把 `winner_selected` 或 `selected` 的研究结果写成 TPU 性能结论。
- 不把 `global_relation=unknown` 写成已确认的新 Method。
- Search 快照不一致时允许继续做离线假设研究，但阻止新颖性确认和自动发布。
- 所有 TPU 结论继续使用相邻原版、重复测量、非重叠区间和至少 1% 改善规则。
- 所有候选都保留父候选、源码 SHA-256、输入 fixture SHA-256、YAML SHA-256 和编译证据引用。

## Review Focus

- **知识快照混用**。同一轮的文档 revision 不一致时，测试必须阻止新颖性确认，并保留 deferred 原因。
- **数学收益与编译回归冲突**。成本减少但调度包增加时，Analyzer 必须输出 disagreement，不得自动判定更快。
- **组合改写破坏 BF16 或 Cache ABI**。CPU 全形状检查和 Decode 缓存逐字节检查必须覆盖新组合。
- **候选来源丢失**。任何复用或组合都必须能回溯到父候选、Method、源码和编译证据。
- **测量预算误报**。被筛掉的候选必须在 Memory 中标记为 skipped，不能写成 failed，也不能进入 winner 统计。

## 验证命令

离线组件回归可以先执行。

```powershell
.venv\Scripts\python.exe -B -X utf8 -m pytest -q tests/test_knowledge_search.py tests/test_knowledge_discovery.py tests/test_scoped_discovery.py tests/test_research_review.py
.venv\Scripts\python.exe -B -X utf8 -m pytest -q tests/test_analyzer.py tests/test_analyzer_evaluation.py tests/test_models.py
.venv\Scripts\python.exe -B -X utf8 -m pytest -q tests/test_tpu_research.py tests/test_tpu_structural_batch.py tests/test_tpu_round_runner.py
```

完整验收必须使用新建的 round-09 dry-run 目录，并检查以下结果。

- Search 快照一致性为 true，或明确处于离线假设模式且没有进入晋升路径。
- 三个 kernel 都有至少一个新的可执行组合方案。
- Analyzer 对每个候选给出 score、confidence、risk_factors 和 evidence_refs。
- 数学和 CPU 检查全部通过，失败候选有明确失败原因。
- TPU 提交包只包含 sealed plan 允许的源文件和增量内容。
- Memory 恢复后历史实验身份、父候选和原始证据保持不变。

## Handoff

这份计划只定义下一阶段的实现边界，当前没有修改生产代码，也没有提交第九轮 TPU 任务。实现前应先执行 Task 1 的测试设计，再逐项落地。任何新候选都要经过离线排练，排练通过后才能进入 TPU。
