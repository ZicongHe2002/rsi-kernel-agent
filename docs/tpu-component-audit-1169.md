# 三个 kernel 的输入、Method 与组件审计

2026 年 12 月 15 日 · 范围为 12 月 14 日启动的实验，截止第四轮 Job 1169。此次复核在本地完成，未申请 TPU、修改默认配置或发布 Method。

**第二至第四轮使用同一批输入和参考输出。** CPU 检查、TPU 测量和结果复核均有记录。早期两批本地检索和部分成本计算可以重现。第三、四轮由宿主脚本按上轮实测结果列出候选，未找到这两轮重新检索、逐项审查 Method 或将实测结果回写到方法库的记录。因此，目前能从归档追到部分知识与实测结果的关系，不能把整轮收益归因于自动研究流程。

[输入与 SHA-256](../.artifacts/tpu-campaign-20261214/audit-1169/input-audit.json) · [Method 与全部候选](../.artifacts/tpu-campaign-20261214/audit-1169/method-inventory.json) · [检索回放](../.artifacts/tpu-campaign-20261214/audit-1169/search-replay.json) · [组件核查与实测对照](../.artifacts/tpu-campaign-20261214/audit-1169/component-summary.json)

## 1. 哪些输入改过

[第一轮](tpu-round-01-1074.md)用 `gqa_fwd.yaml`，GQA 的 head_dim 为 128。[第二轮](tpu-round-02-1126.md)按指定文件切换到 D256，重新生成了 Q、K、V 及参考输出，重新测了 D256 基线。两组耗时不能直接做优化前后对比。两个 MLA 的输入与参考二进制文件从第一轮起相同。Flex 从第二轮起未进入这个三项批次。

| 固定 YAML | 第二至第四轮的输入 | 输出与允许的变化 |
|---|---|---|
| [gqa_fwd_seq_len_1024.yaml](../PallasKernels/pallas_kernels/configs/gqa_fwd_seq_len_1024.yaml) | Q `[2,32,1024,256]`，K、V 各 `[2,8,1024,256]` | 输出 `[2,32,1024,256]`。`q_compute_heads` 改变一组同时处理的头数，实际 Q/KV 头数保持 32/8。 |
| [mla_decode.yaml](../PallasKernels/pallas_kernels/configs/mla_decode.yaml) | Q `[8,16,576]`，新 KV `[8,576]`，缓存 `[8,16384,640]`，长度 `[8]` 为 int32 | 输出 `[8,16,512]` 及完整 160 MiB 缓存。`block_size`、缓冲调度、内部广播和缓存别名可变。 |
| [mla_fwd_lastest.yaml](../PallasKernels/pallas_kernels/configs/mla_fwd_lastest.yaml) | 7 个输入，B2、H8、S1024，Q/KV 潜在维度 1536/512，非旋转、旋转、值维度 128/64/128 | 输出 `[2,8,1024,128]`。变化在因果分块、投影组织及 `block_rq`、`block_rkv`。 |

核对每份完整 ZIP 与封包、提交及发布回执的 SHA-256，逐一读取包内清单文件。工作区 YAML 与冻结快照只差换行。三个作业全部 52 个候选条目的配置除 `tiling` 外均与各自锁定值一致，源码差异另计。BF16、seed 0、单设备和 `atol=rtol=0.01` 保持一致。设备复核记录也指向同一套 fixture。

**文件数更正**　第四轮计划中写了 30 个文件。以三份实际 ZIP 为准，共 29 个，即 14 个输入张量、4 个参考张量和 11 个元数据文件，逐文件 SHA-256 完全相同。[切换配置和复用逻辑](../.artifacts/tpu-campaign-20261214/round-02/build.py#L57) · [配置锁](../.artifacts/tpu-campaign-20261214/round-04/yaml-locks.json) · [逐文件摘要](../.artifacts/tpu-campaign-20261214/round-04/fixture-hashes.json)

## 2. 现在有多少个 Method

[默认本地知识库的实际查询](../.artifacts/tpu-campaign-20261214/audit-1169/current-methods.json)通过 `build_server()` 调用 `KnowledgeClient.find_methods()`，当前返回 **0 条**，不可读取条目也为 0。此处只涵盖本工作区 `knowledge-site/content/RSI/Methods`。网站 API 检查时未连接到服务，查询使用进程内 MCP。其他机器或外部知识库的数量未知。

| Kernel | 两批归档提取的 MethodRecord | 第二至第四轮去重变体 | 第四轮去重变体 | 第二至第四轮候选显式绑定的 method_id |
|---|---:|---:|---:|---:|
| GQA Forward | 2 | 7 | 3 | 0 |
| MLA Decode | 2 | 15 | 6 | 0 |
| MLA Forward | 3 | 8 | 4 | 0 |
| 合计 | **7** | **30** | **13** | **0** |

- 7 条按 `method_id` 去重，只计三个目标 kernel，状态均为 `source_supported`，且 `mechanism=unknown`、`optimization_category=unclassified`、`local_experiment_refs=[]`。目前无法从这些记录确认有多少个新机制已通过方法审查。
- 变体按同一 kernel 的配置哈希和该 kernel 源文件哈希联合去重，剔除原版和重复测量。第四轮 13 个变体加 3 个原版、3 个复测副本，共 19 个条目。`method_label` 是描述文字，`method1` 是 TPU 提交流程名。两者都不计入 Method 数。
- 按 YAML 的算法选择看，第二至第四轮每个 kernel 各走一条主分支，即 GQA `resident`、Decode `contiguous`、Forward `assume_a09_safe=True`。同一主分支下可以有多个实现机制。第一轮还试过 GQA `streaming` 及 Forward 稳定在线 softmax。

| Kernel | 归档中的来源章节 | 第四轮实际变动位置 |
|---|---|---|
| GQA | Explicit geometry and numeric K-stage merging、Instruction-memory bounded head traversal | [对角块掩码](../.artifacts/tpu-campaign-20261214/round-04/replay/gqa-diagonal.patch)，头分组与 Q/KV 分块 |
| Decode | Non-paged signoff implementation、Compute Flow | [缓存别名、双缓冲与单行广播](../.artifacts/tpu-campaign-20261214/round-04/replay/mla-decode-alias-pipeline-row.patch)、[提前写回](../.artifacts/tpu-campaign-20261214/round-04/replay/mla-decode-early.patch) |
| Forward | Grouped projection、Fixed-shift contract、Computation | [A09 因果前缀分块](../.artifacts/tpu-campaign-20261214/round-04/replay/mla-fwd-a09-tri256.patch)，调整投影分块 |

以上并列展示文档章节和实现，具体能追到同一个候选的关系见第 3 节。原始记录见[第一批](../.artifacts/tpu-campaign-20261214/knowledge/source-methods.json)、[第二批](../.artifacts/tpu-campaign-20261214/knowledge-next/methods.json)和[第四轮配置与补丁索引](../.artifacts/tpu-campaign-20261214/round-04/replay/variants.json)。

另有 [2026 年 11 月 12 日的历史导入回执](../knowledge-site/manifests/phase3-2026-11-12/history-knowledge-import.json)，当时保存并回读了 10 条记录，含 Forward 5 条、Decode 4 条、通用性能计量 1 条，GQA 0 条。当前本地目录没有这些笔记文件。历史来源、工作负载和记录粒度都不同，不能与本批 7 条直接相加。[历史方法及适用边界](phase3/optimization-methods.md)

## 3. 检索和数学优化起了什么作用

[首批检索](../.artifacts/tpu-campaign-20261214/knowledge/REPORT.md)覆盖固定版本的内核文档、YAML、历史案例和实验材料。[第二批检索](../.artifacts/tpu-campaign-20261214/knowledge-next/summary.json)还加入了已写出的候选与补丁。两次都使用项目的 MCP `search`、`fetch` 和 `search_scoped_sources`，查询范围是本地整理的资料。两次 `applicability` 均为 `unknown`。本次在临时副本回放，命中文档集合、正文、版本、覆盖范围及提取出的记录一致。

| 归档 | 查询 | 分页读取 | 完整读到的文档 | 与设备作业的关系 |
|---|---:|---:|---:|---|
| [第一批原始记录](../.artifacts/tpu-campaign-20261214/knowledge/search.json) | 8 | 20 | 16/16 | [第一轮计划](../.artifacts/tpu-campaign-20261214/knowledge/plan.json)绑定原始检索摘要及作业清单，包含 D128 GQA 和 Flex。 |
| [第二批原始记录](../.artifacts/tpu-campaign-20261214/knowledge-next/search.json) | 8 | 23 | 19/21 | [离线方案](../.artifacts/tpu-campaign-20261214/knowledge-next/experiment-plan.json)有 22 个条目、40 次计划调用。实际第二轮为 14 个条目、25 次调用。下表三个 MLA 候选与离线条目完全一致，输入摘要也一致。 |

第二批的[检索脚本](../.artifacts/tpu-campaign-20261214/knowledge-next/search.py#L15)先放入候选记录，再运行查询。能确认检索为候选提供了资料、出处和验证依据。现有时间顺序无法证明检索先提出了这些候选。GQA 的离线 `merge2` 分析针对 D128，D256 需要独立分析。

### 从计算量假设追到实测

第二轮同卡交替运行，降幅为 `1 − 候选 p50 / 前后两次原版 p50 的均值`。以下结果每个变体只有一次独立调用。所有计算量与字节数均为逻辑量，具体耗时来自设备。

| 候选 | 事先记录的结构变化 | 原版均值 → 候选 p50 | 设备结果 |
|---|---|---:|---|
| [Forward tri256](../.artifacts/tpu-campaign-20261214/knowledge-next/corpus/candidate/mla-fwd-a09-tri256.md) | 每头矩形 QK 对数从 `1024²` 变为 `256 × (256+512+768+1024)`，减少 37.5%。有效因果对仍为 524,800。 | 47.337 → 44.140 µs | 耗时降低 **6.75%**，第三、四轮继续复测同一实现。 |
| [Forward qpanel4](../.artifacts/tpu-campaign-20261214/knowledge-next/corpus/candidate/mla-fwd-a09-qpanel4.md) | Q 投影静态矩阵乘由 12 次降至 6 次，FP32 累加块由 1 MiB 增至 2 MiB。 | 47.338 → 49.496 µs | 耗时增加 **4.56%**。单看矩阵乘次数会误选。 |
| [Decode 单行广播](../.artifacts/tpu-campaign-20261214/knowledge-next/corpus/candidate/mla-decode-contiguous-new-row-broadcast.md) | B1024 下两次调用之间的新 KV 中间值从 `[8,1024,640]` 缩至 `[8,1,640]`，逻辑大小从 10 MiB 降至 10 KiB。 | 786.070 → 782.486 µs | 单独使用时耗时降低 **0.46%**。第三轮在缓存别名、双缓冲与 B2048 上加单行广播，307.258 → 274.056 µs，降低 **10.81%**。 |

[计算脚本](../.artifacts/tpu-campaign-20261214/knowledge-next/mechanisms.py) · [计算结果与 IR 摘要](../.artifacts/tpu-campaign-20261214/knowledge-next/mechanisms.json) · [第二轮实测](tpu-round-02-1126.md) · [第三轮组合实现](../.artifacts/tpu-campaign-20261214/round-03/build.py#L28) · [第三轮实测](tpu-round-03-1155.md)

首批 [17 条成本模型记录](../.artifacts/tpu-campaign-20261214/knowledge/cost-models.json)含 Flex。调用项目 `calculate()` 复算后，8 条 `compute_memory` 和 9 条 `live_memory` 与归档一致。另有手工推导的前缀覆盖、静态矩阵乘、临时缓冲大小和数值界限。未找到本批运行 `prepare_research`、`seal_research`、`revise_research` 及对应推导、数值、有限精度、成本四项审查的记录。

第四轮的[候选构造](../.artifacts/tpu-campaign-20261214/round-04/build.py#L55)和[配对比较](../.artifacts/tpu-campaign-20261214/round-04/evidence/factors.json)显示，Decode 保持缓存别名、双缓冲和单行广播，仅把块长从 2048 调到 4096，p50 从复测均值 274.056 降到 257.944 µs，降低 5.88%。同块长提前写回带来的差异均小于 0.03 µs。GQA 对角掩码与 Forward 双投影分块的降幅仅 0.04% 和 0.34%，窗口中位数有重叠。单次探索结果不足以确认稳定收益或性能上限。

## 4. 哪些组件在实际作业中运行了

| 作业 | CPU 报告通过 | 离线 v6 布局模块通过 | 设备图、数值、计时全通过 | XPlane 窗口 / 设备样本 | 完整 Decode 缓存匹配 |
|---|---:|---:|---:|---:|---:|
| [1126](tpu-round-02-1126.md) | 14/14 | 21/21 | 25/25 | 75 / 1,500 | 13/13 |
| [1155](tpu-round-03-1155.md) | 19/19 | 27/27 | 35/35 | 105 / 2,100 | 15/15 |
| [1169](tpu-round-04-1169.md) | 19/19 | 27/27 | 35/35 | 105 / 2,100 | 15/15 |

核对三轮 CPU 报告、公开 HLO 与布局记录的摘要，以及归档中 285 份原始 XPlane 与已解析步骤的对应关系。用已解析的 5,700 个样本复算 95 次 p50。每次调用含 3 个窗口，每窗 20 个样本。Forward 的 A09 保守上界最大 0.567141，限值 40，全局和每 512 token 分段的相对 L2 最大 0.002779，限值 0.02。Decode 双调用缓存核对基于已归档的完整输出哈希和逐字节校验记录。本次没有重新运行硬件或下载远端完整编译归档。

| 组件 | 证据与边界 |
|---|---|
| 输入锁定、CPU、上传、TPU、归档 | [CPU 报告](../.artifacts/tpu-campaign-20261214/round-04/admission.json)、[布局检查](../.artifacts/tpu-campaign-20261214/round-04/layout/summary.json)、[提交回执](../.artifacts/tpu-campaign-20261214/round-04/state/submission.json)、[设备复核](../.artifacts/tpu-campaign-20261214/round-04/evidence/report.json)、[Decode 缓存与 HLO](../.artifacts/tpu-campaign-20261214/round-04/evidence/decode-abi.json)可相互核对。 |
| Knowledge Search 和成本模型 | 两批检索与首批计算均可回放。第三、四轮 [构造脚本](../.artifacts/tpu-campaign-20261214/round-03/build.py#L75)和[本轮计划](superpowers/plans/2026-12-15-yaml-round04.md)按前轮结果组织实验，未见新一轮搜索或自动模型排名。 |
| Method、Strategy、Memory | 存在原始章节和候选描述。未找到这些作业的 Method 判新、路线准入、Method 与 Strategy 关联、通过 ExperimentStore 回写成功或失败历史的记录。 |
| Profiler、Analyzer、Controller | 设备数据有 XPlane、HLO 和数值复核。未找到这些作业的 LLOscope 分析报告、Analyzer 研究决策或 RSI Controller 调度记录。SkyPilot 作业控制与项目内 RSI Controller 是不同组件。 |

### 本次本地测试与代码入口

34 个测试模块，**483 项通过、0 项失败、2 项跳过**，另有 229 个子测试通过。跳过项分别要求旧版 LLOscope 0.2.0 和 Windows 符号链接权限。结果覆盖所选接口和集成用例。实际作业调用以各轮脚本、清单和产物为准。[主测试 XML](../.artifacts/tpu-campaign-20261214/audit-1169/components.xml) · [补充测试 XML](../.artifacts/tpu-campaign-20261214/audit-1169/integration.xml)

- 检索与记录可看 [search_scoped_sources](../src/rsi_kernel_agent/scoped_discovery.py#L321)、[extract_method](../src/rsi_kernel_agent/knowledge.py#L156) 和 [find_methods](../src/rsi_kernel_agent/knowledge.py#L339)。
- 方法判新和路线准入可看 [validate_method_review](../src/rsi_kernel_agent/discovery.py#L428)、[admit_strategy](../src/rsi_kernel_agent/workflow/exploration.py#L128) 以及[原规划第 6 节](superpowers/plans/2026-12-11-cpu-validation-and-tpu-readiness.md#L144)。
- 数学建模和研究审查可看 [calculate](../src/rsi_kernel_agent/profiler/models.py#L195)、[审查逻辑](../src/rsi_kernel_agent/profiler/research.py#L85)、[研究工作流](../src/rsi_kernel_agent/workflow/research.py#L159) 和[使用说明](offline-research.md)。
- 本次复核脚本包括[输入与候选](../.artifacts/tpu-campaign-20261214/audit-1169/audit_inputs.py)、[回放检索](../.artifacts/tpu-campaign-20261214/audit-1169/replay_search.py)、[查询当前索引](../.artifacts/tpu-campaign-20261214/audit-1169/current_methods.py)和[核对归档与实测](../.artifacts/tpu-campaign-20261214/audit-1169/verify_components.py)。`.artifacts` 链接指向本机归档，单独复制文档不会带上这些文件。
