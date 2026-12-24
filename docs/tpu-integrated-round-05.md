# 第五轮集成验证与 TPU 证据

2026-12-15 · 单设备 v6e · Job 1194 · 上一轮 Job 1169

## 设备结果

**Job 1194 成功。** [逐次结果](../.artifacts/tpu-campaign-20261214/round-05/evidence/report.md)中，33 次设备调用全部通过计算图、精度和计时检查。从精简审计包复算了 99 个不同的 XPlane 窗口，每个窗口 20 条设备样本，合计 1,980 条。11 次 [Decode 的 160 MiB 缓存及别名检查](../.artifacts/tpu-campaign-20261214/round-05/evidence/decode-abi.json)均通过，缓存与参考逐字节相同。Forward 的全局及分窗最大相对 L2 为 0.002779，阈值 0.02。

[配对比较](../.artifacts/tpu-campaign-20261214/round-05/evidence/comparison.json)以微秒为单位。A、B 各取两次调用的 p50 均值，C 只测一次。A 是上一轮复测对照，B 是上一轮挑战者，C 是新参数。表中相对变化的分母依次为 A、B。三者都与各自相邻的原版基线分开记录。

| 内核 | A 耗时 | B 耗时 | C 耗时 | B 比 A 降低 | C 比 B 增加 |
|---|---:|---:|---:|---:|---:|
| GQA D256 | 84.659 | 84.652 | 88.022 | 0.009% | 3.981% |
| MLA Decode | 274.078 | 258.028 | 262.140 | 5.856% | 1.594% |
| MLA Forward | 44.272 | 44.243 | 44.306 | 0.065% | 0.142% |

- **Decode** 的 B4096 两次为 258.038 和 258.018 µs，比 B2048 的均值低 5.86%，比相邻的原版基线低约 67.16%。继续加大到 B8192 后，单次测得 262.140 µs。成本模型的 QK 分块迭代数从 4 降到 2，实际延迟增加了 1.59%。迭代数不足以预测速度。
- **GQA** 对角掩码比对照少约 0.008 µs。K 合并数减半后耗时增加约 3.98%。**Forward** 两个复测方案的取值范围重叠。两组 A、B 的均值差都小于 0.1%，尚不能据此确认稳定收益。
- 三个新探索配置本次都慢于各自 B。保留现有 YAML 和生产默认设置，未选定正式赢家。LLOscope 证据来自第一轮。第五轮核验了原始 XPlane 和 HLO，未下载 2.78 GB 完整编译归档。

## 结果回写与恢复

[五轮历史](../.artifacts/tpu-campaign-20261214/round-05/history/memory-5.json)共 87 个候选条目、158 次设备调用、153 次有效计时。三个内核的 [反馈](../.artifacts/tpu-campaign-20261214/round-05/evidence/comparison.json)分别带有可检索的 Strategy、Context、Controller ID 和 Method 版本，各关联 11 次评估。首次写入的 GQA 父候选记录按追加式存储保留，正式查询使用 `method1.feedback.v2`。已在单独目录解压 [Memory 备份](../.artifacts/tpu-campaign-20261214/round-05/history/memory-1194.zip)，检查 SQLite 完整性、330 个内容寻址文件和 3 个反馈快照。[恢复回执](../.artifacts/tpu-campaign-20261214/round-05/history/memory-1194-receipt.json)含备份摘要。

[首次入库报告](../.artifacts/tpu-campaign-20261214/round-05/evidence/first-import.json)保留原始摘要。[可复核报告](../.artifacts/tpu-campaign-20261214/round-05/evidence/report.json)对应现存的 99 份解析文件。两次测量字段一致，差异来自报告生成时间和解析文件中的临时路径。后续复算在临时目录中执行，逐一比较事件和样本。重复收集[之前](../.artifacts/tpu-campaign-20261214/round-05/history/pre-replay.json)与[之后](../.artifacts/tpu-campaign-20261214/round-05/history/after-replay.json)的 1,382 条记录、24 个快照、2,170 个关联及关键文件摘要一致。

## 从历史到本轮候选

[集成验证记录](../.artifacts/tpu-campaign-20261214/round-05/integration.json) 汇总每个内核的编译分析、判新、研究审查和调度记录 ID。[完整入口](../tools/tpu_campaign.py) 默认复核并导出本地回执。第五轮采用预先指定的三组机制假说，检索与分析基于本地语料和现场留存数据。Analyzer 接收主机编写的假说、证据和判定，执行约束检查及封存。本轮没有调用在线大模型搜索或自动发明新算法。

| 内核 | 原始提取 | 按历史来源重建 | 已审查的历史候选 | 第五轮检索 / 阅读 | 数值用例 |
|---|---:|---:|---:|---:|---:|
| GQA Forward | 2 | 0 | 19 | 2 / 7 | 24 |
| MLA Decode | 2 | 4 | 28 | 2 / 10 | 54 |
| MLA Forward | 3 | 5 | 19 | 2 / 10 | 10 |

另有 1 条共享的历史计时核算方法。共 17 条可回读 Method。7 条按归档文档和标题重新提取，逐字段核对。10 条保留历史 ID，以[历史方法表](phase3/optimization-methods.md)及导入清单重建，使用新来源版本，历史原笔记字节未恢复。全部保留来源支持级别。[方法清单与原版本回执](../.artifacts/tpu-campaign-20261214/round-05/history/methods.json)可查询具体 ID、摘录与来源。

[前四轮 Memory 快照](../.artifacts/tpu-campaign-20261214/round-05/history/memory-4.json)覆盖 Job 1074、1126、1155、1169，共 69 个候选条目、125 次设备调用。每个 Job 单独建立 Context，存入原始 run_id、配置及源文件摘要、计时样本和报告。历史证据标为 saved。120 次计时有效，另 5 次 Flex 执行通过、计时无效。未确认历史赢家。归档缺少当时的 Strategy 和 Method 选择决策，回填按内核建立路线，链接对应内核的来源记录供回溯。第一轮 GQA D128 与其余 D256 用不同 Workload 保存。

## 真实编译分析

完整 Job 1074 的归档摘要与发布回执相符，按 run_id 从对应编译目录提取 16 个文件，逐项核对清单。下表是静态编译列表中的 spill 数量，不能换算为实测延迟或带宽。原始环境没有完整编译参数，自动关联仍为 declared_unverified 和 unverified。第四轮以计时、图检查和独立诊断支持研究，未借用第一轮 LLO 替代当前源码证据。

| LLOscope 报告 | 列出的 bundles | 列出的 VMEM spills | Analyzer |
|---|---:|---:|---|
| [GQA D128](../.artifacts/tpu-campaign-20261214/round-05/diagnostics/gqa_fwd/report.html) | 7,737 | 8,649 | [需要研究](../.artifacts/tpu-campaign-20261214/round-05/diagnostics/gqa_fwd-analyzer.json) |
| [Decode attention / prepare](../.artifacts/tpu-campaign-20261214/round-05/diagnostics/mla_decode/report.html) | 2,619 / 1,633 | 1,517 / 0 | [需要研究](../.artifacts/tpu-campaign-20261214/round-05/diagnostics/mla_decode-analyzer.json) |
| [Forward](../.artifacts/tpu-campaign-20261214/round-05/diagnostics/mla_fwd/report.html) | 12,702 | 7,557 | [需要研究](../.artifacts/tpu-campaign-20261214/round-05/diagnostics/mla_fwd-analyzer.json) |

## 搜索、判新与数学研究

每个任务读取完整的 17 条索引和对应任务的所有候选源文件。每组都复用了既有机制，判新结论为 same / tried / reuse，新增 Method 和新增 Strategy 均为 0。Controller 只接受该批已通过审查的复用路线。新的结构化分叉需要独立走 admit_strategy，本轮未发生实测分叉。

| 内核 | 检索记录 | 准入记录 | 数学复核与成本 | 研究结论 | 调度回执 |
|---|---|---|---|---|---|
| gqa_fwd | [阅读来源](../.artifacts/tpu-campaign-20261214/round-05/research/gqa_fwd-search.json) | [对照机制](../.artifacts/tpu-campaign-20261214/round-05/research/gqa_fwd-admission.json) | [差分与建模](../.artifacts/tpu-campaign-20261214/round-05/research/gqa_fwd-math.json) | [已审查](../.artifacts/tpu-campaign-20261214/round-05/research/gqa_fwd-reviewed.json) | [离线候选](../.artifacts/tpu-campaign-20261214/round-05/research/gqa_fwd-controller.json) |
| mla_decode | [阅读来源](../.artifacts/tpu-campaign-20261214/round-05/research/mla_decode-search.json) | [对照机制](../.artifacts/tpu-campaign-20261214/round-05/research/mla_decode-admission.json) | [差分与建模](../.artifacts/tpu-campaign-20261214/round-05/research/mla_decode-math.json) | [已审查](../.artifacts/tpu-campaign-20261214/round-05/research/mla_decode-reviewed.json) | [离线候选](../.artifacts/tpu-campaign-20261214/round-05/research/mla_decode-controller.json) |
| mla_fwd | [阅读来源](../.artifacts/tpu-campaign-20261214/round-05/research/mla_fwd-search.json) | [对照机制](../.artifacts/tpu-campaign-20261214/round-05/research/mla_fwd-admission.json) | [差分与建模](../.artifacts/tpu-campaign-20261214/round-05/research/mla_fwd-math.json) | [已审查](../.artifacts/tpu-campaign-20261214/round-05/research/mla_fwd-reviewed.json) | [离线候选](../.artifacts/tpu-campaign-20261214/round-05/research/mla_fwd-controller.json) |

稠密单头矩阵乘模型按 A、B、C 计算。GQA 的 QK tile 迭代数为 8、8、16，模型没有覆盖掩码开销。Decode 的 QK tile 迭代数为 8、4、2。Forward 的 Q 投影迭代数为 6、3、2。模型用于检查整除、填充及计算分块，未预测硬件时延。代数推导在有限实数、可见行非空等条件下成立，独立 FP64 稠密参考与 FP32 小算子差分最大绝对误差低于 1e-6。BF16 整体执行由单独的全尺寸 CPU 和 TPU 检查负责。

## 第五轮设计和输入

每项按 A、B、C、B、A 依次运行，首尾以及每两次试验之间插入同一个原版基线。每个内核 6 次基线、5 次试验，合计 33 次调用。A 和 B 各重复两次，C 是新配置，只能给出探索性结论。每次调用独立统计，避免把同一次调用的 60 个样本当成 60 次独立实验。

| 内核 | A 对照 | B 上轮较快的配置 | C 探索配置 |
|---|---|---|---|
| GQA D256 | Heads4 Q128 | 加对角掩码优化 | 对角掩码并合并 2 个 K tile |
| MLA Decode | alias pipeline row B2048 | B4096 | B8192 |
| MLA Forward | tri256，RQ/RKV 256 | RQ/RKV 512 | RQ 768，RKV 512 |

[三份 YAML 锁](../.artifacts/tpu-campaign-20261214/round-05/yaml-locks.json)对应 gqa_fwd_seq_len_1024.yaml、mla_fwd_lastest.yaml 和 mla_decode.yaml。[29 个冻结文件](../.artifacts/tpu-campaign-20261214/round-05/fixture-hashes.json)与第二至四轮一致，包括 14 个输入、4 个参考、11 个元数据文件。未改 shape、输入数据、容差、seed、dtype 或设备数。GQA 的 Q 为 [2,32,1024,256]，K/V 为 [2,8,1024,256]。Decode 保持 B8 H16 S16384 和 160 MiB 缓存。Forward 保持 B2 H8 S1024。

[CPU 准入](../.artifacts/tpu-campaign-20261214/round-05/admission.json)通过 18 项，包含 12 个不同配置和 6 个复测项。[Mosaic 布局](../.artifacts/tpu-campaign-20261214/round-05/layout/summary.json)通过 24 个模块。完整包 276,614,836 字节，SHA-256 为 a7e4c58c3d9778357a3ba198e1eccf997dfcf43f9a8ed59007608daba71e531a。通过已核验的第二轮共享基包增量上传 1,536,956 字节，离线还原并校验 1,714 个文件。12 月 15 日 17:06（上海时间）提交 Job 1194，单张非 Spot v6e。[调度状态](../.artifacts/tpu-campaign-20261214/round-05/job-status.json)与[复核日志](../.artifacts/tpu-campaign-20261214/round-05/collect-verified.log)单独保存。服务端已发布归档，作业状态为 `SUCCEEDED`。

## 自动化验证范围

这次提交时由我指定三组假说及 A、B、C 参数，Controller 按审查结果安排复测。在 Job 1194 执行期间，我将参数选择改为[按历史数据生成](../src/rsi_kernel_agent/workflow/tpu_proposals.py)。保留[提交时的研究脚本](../.artifacts/tpu-campaign-20261214/round-05/history/research-as-submitted.py)以便区分这两个阶段。

[空库重跑记录](../.artifacts/tpu-campaign-20261214/round-05/history/empty-store-replay.json)从新建的 ExperimentStore 开始。只导入 Job 1074、1126、1155、1169，使用本地知识库和 Job 1074 的编译文件，执行检索、方法提取、判新、LLOscope、Analyzer、数学研究及 Controller。生成结束后才与已提交的第五轮候选核对。三个内核共 15 个非基线条目的源码摘要、完整配置和顺序一致。此次重跑未使用第五轮计时，也未申请新设备。

| 内核 | 选取对照 A 和挑战者 B 的依据 | C 的生成规则 | 可查证据 |
|---|---|---|---|
| GQA | 第四轮同一工作负载下复测的配置为 A，其他配置中 p50 最小的为 B | 在 B 的实现上将 KV 合并数逐级减半，选择第一个可整除且本实现未试的值 | [GQA 参数选择](../.artifacts/tpu-campaign-20261214/round-05/research/gqa_fwd-proposals.json) |
| Decode | 同一规则，按来源文件和参数区分实现 | 逐级加倍 block size，限制在序列长度可整除的范围内 | [Decode 参数选择](../.artifacts/tpu-campaign-20261214/round-05/research/mla_decode-proposals.json) |
| Forward | 同一规则 | 固定 KV 投影，按 128 增大 Q 投影分块，要求能整除 1536 | [Forward 参数选择](../.artifacts/tpu-campaign-20261214/round-05/research/mla_fwd-proposals.json) |

该规则针对第四轮的单一复测对照。当前机制、搜索方向和代数论证仍由主机提供。Analyzer 检查证据与输出约束。Controller 生成试验清单，Method1 负责上传和设备调度。完整入口依赖本机冻结的实验目录。未将该批任务接入通用 `Controller.run_until_idle` 后端。

[测试汇总](../.artifacts/tpu-campaign-20261214/round-05/test-summary.json)按用例名称去重后共 1,054 项通过。主环境初跑有 7 项因 JAX 缺失而失败、6 项跳过，随后分别在 CPU JAX、Windows、历史 LLOscope 环境复测通过。Controller、归档导入、候选与传输相关的定向测试共 58 项通过。

## 本地复核

在项目根目录的 WSL 环境运行以下命令，使用本机的归档、知识库、实验数据库和隔离 Python 环境。此入口限定当前实验目录和本轮设计。离线研究稿始终不可执行。由 Controller 的 prepare_tpu_batch 读取审查后的证据并另存配对候选，再由 Method1 处理真实设备提交。未把回放数据伪装成 Colab 或模拟运行。

    ~/.cache/rsi-campaign-20261214/host/bin/python -B tools/tpu_campaign.py --verify
    ~/.cache/rsi-campaign-20261214/host/bin/python -B .artifacts/tpu-campaign-20261214/round-05/cold_replay.py

--prepare 包含离线准备。--submit 使用已核验的提交路径和回执，已有 Job 时复用原任务。--collect 跟踪当前任务，下载精简归档，重新解析 XPlane、核对输出并写回 Memory。目录位于 .artifacts/tpu-campaign-20261214/round-05，本地工作库位于 ~/.cache/rsi-campaign-20261214/round-05/memory。所需历史归档和实验环境并未提交到 Git。
