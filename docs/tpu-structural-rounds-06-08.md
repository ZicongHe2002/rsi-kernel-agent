# TPU v6e 第 6 至 8 轮结构实验

**三轮均完成，三个内核继续保留 A。** 第 6 轮的拆分方案全部变慢。第 7 轮的换底和第 8 轮的倒数复用均没有达到 1% 的改善门槛。第 8 轮的 GQA 提前归一化慢了 16.90%。三个任务都完成了 CPU、TPU、编译分析、研究审查和 Memory 回写。

2026-12-16，单芯片 `tpu-v6e-1`，非 Spot。每轮以同一任务中的旧实现 A 为对照，B 为主要变体，C 为探索变体。表中的时间单位为 µs，取每次完整调用的设备时延中位数，再对同方案的两次调用求均值。C 只有一次调用。`B 相对 A` 为时延变化，负数表示更快。每个内核的顺序为原版、A、原版、B、原版、C、原版、B、原版、A、原版。只有重复测量区间不重叠、均值改善至少 1% 的方案才可作为下一轮对照，筛选结果不等于统计显著性或正式晋升。

## 输入与验证

三份配置沿用 `gqa_fwd_seq_len_1024.yaml`、`mla_fwd_lastest.yaml` 和 `mla_decode.yaml`。GQA 的形状为 B2、Hq32、Hkv8、S1024、D256，Forward 为 B2、H8、S1024，Decode 为 B8、H16、S16384。每轮校验 29 份冻结文件、配置哈希、BF16、seed、容差和设备数。变体以对照的 tiling 为起点，在隔离目录只改一个内核源文件。控制器保存实际父候选与源码哈希，设备计时的前后参考仍使用原版。

每轮验收覆盖 18 个 CPU 条目、24 个 Mosaic 模块、33 次 TPU 调用、99 个原始 XPlane 窗口、1,980 个设备样本、11 份完整 160 MiB Decode 缓存。每个调用分别归档编译器输出，Decode 分析 prepare 和 attention 两个单元。LLOscope 的 44 个单元共使用 176 份编译文件。下表的静态调度包数使用主计算单元，Decode 不含 prepare。文件按 Job、运行 ID、编译组及 SHA-256 绑定。编译器没有提供将静态清单与实际执行二进制逐一对应的证明，运行时关联仍为 `unverified`。静态调度包数、VMEM 溢出记录与实测时延分开解读。

### 配置和上传内容

三个内核均使用 `seed=0`、`atol=rtol=0.01`。每个内核的 A、B、C 使用相同配置。与原版 YAML 相比，GQA 沿用此前候选的 `q_compute_heads=4`、`q_compute_tile=128`，Decode 沿用 `block_size=4096`。Forward 的配置与 YAML 相同。实验只修改隔离目录中的实现，保留原版作为相邻参考。

| 轮次 | 完整 ZIP（字节） | 增量上传（字节） | 从封存 ZIP 回放 |
| --- | ---: | ---: | --- |
| 6 | 279,862,322 | 4,374,969 | [源码及 NumPy 结果](../.artifacts/tpu-campaign-20261214/round-06/host-replay.json) |
| 7 | 279,864,094 | 4,380,622 | [源码及 NumPy 结果](../.artifacts/tpu-campaign-20261214/round-07/host-replay.json) |
| 8 | 279,884,100 | 4,378,851 | [源码及 NumPy 结果](../.artifacts/tpu-campaign-20261214/round-08/host-replay.json) |

按每轮的控制器记录和 A 的源码重新生成 B、C，18 份变体与提交包逐字节一致。每个内核每轮独立做一次完整形状的 NumPy 数学核对，共 56,819,712 个输出元素，超出容差的元素为 0。三份 Decode 更新后的缓存均与冻结参考逐字节相同。这项检查覆盖数学变换和冻结输入，具体 Pallas 变体还分别经过 CPU 预检和设备验证。

## 第 6 轮 · Job 1211

| 内核 | A | B | C | B 相对 A | 静态调度包 A / B / C |
| --- | ---: | ---: | ---: | ---: | ---: |
| GQA | 84.449 | 97.325 | 91.457 | +15.25% | 8,227 / 9,811 / 8,993 |
| MLA Decode | 257.853 | 279.439 | 283.934 | +8.37% | 7,784 / 8,647 / 9,007 |
| MLA Forward | 43.885 | 46.192 | 50.630 | +5.26% | 11,262 / 12,587 / 14,342 |

三个对照均保留。GQA 将前缀和 128 宽的对角块拆开，B 全部拆分，C 只拆分终点大于 512 的块。实际仍保留对角掩码和额外合并，未实现理想的逐行裁剪。Decode 在第 256 或 512 个特征处分段计算 QK，PV 分为两段。B 的静态溢出记录由 3,831 降至 3,442，同时调度包由 7,784 增至 8,647，时延上升。Forward 分别计算内容与位置点积，B 保持 256 列，C 使用 512 列。HLO 中参数 2、3 的复制仍存在。

本轮从 Job 1194 的已审研究记录生成实验，回收后按本轮编译输出再次分析。每个内核读取 12 份知识文档，索引共 17 个方法，按 GQA、Decode、Forward 顺序重新提取 2、2、3 个来源方法。审查 30 个备选方案的推导、成本、精度与负例，2,400 组缩小差分检查无失败。三个优先方案的全量 NumPy 对照均通过。Memory 恢复验证覆盖累计 105 个候选、191 次运行。后续选择 GQA 和 Decode 的二进制指数路径以及 Forward 分块归约。

[本轮核验清单](../.artifacts/tpu-campaign-20261214/round-06/integration.json) · [候选准入](../.artifacts/tpu-campaign-20261214/round-06/controller-variants.json) · [设备证据](../.artifacts/tpu-campaign-20261214/round-06/evidence/report.md) · [LLOscope](../.artifacts/tpu-campaign-20261214/round-06/diagnostics/summary.json) · [研究与 Analyzer](../.artifacts/tpu-campaign-20261214/research/1211/b9124dc7aa0c1078/summary.json) · [Memory 恢复](../.artifacts/tpu-campaign-20261214/round-06/history/memory-1211-receipt.json)

## 第 7 轮 · Job 1218

| 内核 | A | B | C | B 相对 A | 静态调度包 A / B / C |
| --- | ---: | ---: | ---: | ---: | ---: |
| GQA | 84.690 | 84.678 | 85.929 | −0.014% | 8,227 / 8,227 / 8,348 |
| MLA Decode | 257.925 | 257.917 | 258.477 | −0.003% | 7,784 / 7,715 / 7,826 |
| MLA Forward | 44.311 | 50.822 | 72.674 | +14.69% | 11,262 / 14,107 / 21,558 |

GQA 与 Decode 都测试了原生 `exp2`。B 在计算分数差之后换底，C 在求最大值之前换底。GQA 的 A、B 有相同的静态调度包和溢出记录数，Decode 的 B 少了 69 个主计算调度包。两组时延差均小于 0.02%，不能确认收益。Forward 将掩码、指数、归约与 PV 放在每个因果块内，B 使用 256 列，C 使用 128 列。B 理论减少 6,291,456 个指数项，但静态调度包增加 2,845，设备时延上升。没有足够的硬件计数器证据将退化归因到某一种指令。

第七轮回收后，三个内核各读取 12 份知识文档，共重新提取 7 个来源方法。30 个备选方案完成推导、成本和精度审查，2,400 组缩小差分检查无失败。三个优先方案均通过全量 NumPy 核对。Memory 恢复后累计 123 个候选、224 次运行。控制器保留 A，在下一轮检验归一化位置和倒数复用。

[本轮核验清单](../.artifacts/tpu-campaign-20261214/round-07/integration.json) · [候选准入](../.artifacts/tpu-campaign-20261214/round-07/controller-variants.json) · [设备证据](../.artifacts/tpu-campaign-20261214/round-07/evidence/report.md) · [LLOscope](../.artifacts/tpu-campaign-20261214/round-07/diagnostics/summary.json) · [研究与 Analyzer](../.artifacts/tpu-campaign-20261214/research/1218/55eb4dcbf31c8343/summary.json) · [Memory 恢复](../.artifacts/tpu-campaign-20261214/round-07/history/memory-1218-receipt.json)

## 第 8 轮 · Job 1231

控制器从 Job 1218 的三份审查记录选出 `rewrite-normalize`。设 `p_i = exp(s_i - m)`，`Z = Σp_i`，`N = Σp_i V_i`。在分母完整、分数有限且 `Z > 0` 时，`N/Z = N × (1/Z) = Σ((p_i/Z) V_i)`。BF16 舍入和归约顺序会引入差异，因此要单独检查精度。

| 内核 | B | C | 成本模型对 B 的预测 |
| --- | --- | --- | --- |
| GQA | 单阶段完整分母可见时，先归一化概率再舍入到 BF16 并计算 PV | 输出直接除以分母 | 少 16,777,216 个输出缩放项，多 37,748,736 个概率缩放项 |
| MLA Decode | 每头计算一次倒数，缩放 512 个特征，保留空长度保护 | 分两次各处理 256 个特征 | 逻辑除法项从 65,536 降至 128 |
| MLA Forward | 乘倒数后转置 | 转置后乘倒数 | 逻辑除法项从 2,097,152 降至 16,384 |

这些是按表达式计算的操作数。实际指令数还取决于编译优化。第八轮的[候选审查](../.artifacts/tpu-campaign-20261214/round-08/controller-variants.json)、[CPU 准入](../.artifacts/tpu-campaign-20261214/round-08/admission.json)、[Mosaic 核对](../.artifacts/tpu-campaign-20261214/round-08/layout/summary.json)和[提交前研究](../.artifacts/tpu-campaign-20261214/research/1218/55eb4dcbf31c8343/summary.json)分别记录了本轮实验依据。

| 内核 | A | B | C | B 相对 A | 静态调度包 A / B / C |
| --- | ---: | ---: | ---: | ---: | ---: |
| GQA | 84.543 | 98.831 | 84.564 | +16.90% | 8,227 / 9,419 / 8,227 |
| MLA Decode | 257.926 | 257.944 | 257.949 | +0.007% | 7,784 / 7,784 / 7,784 |
| MLA Forward | 43.963 | 43.938 | 46.321 | −0.055% | 11,262 / 11,262 / 11,587 |

GQA 提前归一化的两次测量分别为 98.823 和 98.838 µs。相较 A，B 的静态溢出记录减少 1,476 条，调度包增加 1,192 个。直接除法 C 的单次时延接近 A。Decode 三种实现的主计算及 prepare 调度包数分别相同，A、B 的实测区间重叠。Forward 的 A、B 调度包数相同，两次 B 的均值仅低 0.024 µs。转置后缩放的 C 多 325 个调度包，单次时延高 5.37%。本轮 Forward 的全局及分段相对 L2 误差最大为 0.002779，低于 0.02 上限。

[本轮核验清单](../.artifacts/tpu-campaign-20261214/round-08/integration.json) · [设备证据](../.artifacts/tpu-campaign-20261214/round-08/evidence/report.md) · [Decode 缓存与别名](../.artifacts/tpu-campaign-20261214/round-08/evidence/decode-abi.json) · [LLOscope](../.artifacts/tpu-campaign-20261214/round-08/diagnostics/summary.json) · [研究与 Analyzer](../.artifacts/tpu-campaign-20261214/research/1231/3f9ccbd14d644aab/summary.json) · [Memory 恢复](../.artifacts/tpu-campaign-20261214/round-08/history/memory-1231-receipt.json)

## 三轮结论

三轮共验证 54 个 CPU 条目、72 个 Mosaic 模块、99 次 TPU 调用、297 个原始 XPlane 窗口及 5,940 个设备样本。33 次 Decode 的完整缓存和两段 HLO 别名检查均通过。上传工具沿用已上传的基础包，三次增量上传合计 13,134,442 字节，重建的完整 ZIP 合计 839,610,516 字节。结果回收使用带哈希的审计包，未下载完整的远端结果 ZIP。

三个内核的 A 在第八轮相对各自相邻的原版仍有优势。将每次 A 与它前后两次原版的中点比较，再对两次下降百分比取平均，GQA、Decode、Forward 分别为 8.03%、67.17%、7.15%。这些改善来自此前已经存在的候选。第六至八轮没有新的变体达到替换 A 的条件。

### 各组件的实际输入和输出

每轮的 `integration.json` 将源研究 `study_before`、候选准入 `controller`、本轮复盘 `study_after`、反馈 `feedback` 与快照 `snapshot` 串在一起。第六轮使用 Job 1194 的 HLO 研究作为起点。此后三轮复盘均读取各自 Job 的 HLO 和 LLOscope 数据。第七、八轮的 `study_before` 路径分别与第六、七轮的 `study_after` 一致。

| 组件 | 每轮实测或核验内容 | 第八轮示例 |
| --- | --- | --- |
| Knowledge Search | 每个内核各取 12 份本地知识文档，按版本读取，检查 17 个方法的索引 | [GQA 检索](../.artifacts/tpu-campaign-20261214/research/1231/3f9ccbd14d644aab/gqa_fwd/search.json) |
| Method Extraction | 每轮按 GQA、Decode、Forward 顺序从文档原文重新提取 2、2、3 个来源方法，并核对摘录 | [Forward 的 extracted 和 coverage](../.artifacts/tpu-campaign-20261214/research/1231/3f9ccbd14d644aab/mla_fwd/research.json) |
| Method 判新与准入 | 比对已有方法、代码、历史计划和实验，批准已有路线的隔离试验，`route_action=retry`，`global_relation=unknown` | [三份正式审查及源码哈希](../.artifacts/tpu-campaign-20261214/round-08/controller-variants.json) |
| 数学成本模型 | 每个内核核算原实现和 10 个备选方案，合计 33 次计算，核对 Analyzer 输出和模型结果 | [Decode 成本和假设](../.artifacts/tpu-campaign-20261214/research/1231/3f9ccbd14d644aab/mla_decode/options.json) |
| Mathematical Research | 每轮 30 个方案在声明的假设下审查推导、成本及有限精度，2,400 组缩小差分检查和对应负例均符合预期 | [GQA 推导和检查](../.artifacts/tpu-campaign-20261214/research/1231/3f9ccbd14d644aab/gqa_fwd/options.json) |
| LLOscope | 每轮逐次检查 176 份编译产物，覆盖 44 个单元，三轮共 528 份文件和 132 个单元 | [GQA B 的静态分析](../.artifacts/tpu-campaign-20261214/round-08/diagnostics/r08-gqa-fwd-normalize-b__repeat-1/lloscope.json) |
| Analyzer | 核对当轮编译记录、观测值、设备用时和审查结果，第七轮起记录各方案的静态差值 | [Forward 分析](../.artifacts/tpu-campaign-20261214/research/1231/3f9ccbd14d644aab/mla_fwd/analyzer.json) · [比较及决策](../.artifacts/tpu-campaign-20261214/research/1231/3f9ccbd14d644aab/mla_fwd/decision.json) |
| RSI Controller | 从上一轮审查记录生成三组 A/B/C，逐一核对父候选、源码、复测及调度顺序 | [对照和反馈](../.artifacts/tpu-campaign-20261214/round-08/evidence/comparison.json) |
| ExperimentStore / Memory | 每轮增加 18 个候选记录、33 次运行和 3 个反馈快照，恢复备份后检查历史检索。第八轮后累计 141 个候选、257 次运行 | [恢复回执](../.artifacts/tpu-campaign-20261214/round-08/history/memory-1231-receipt.json) |

自动发现以本地知识库、结构改写规则和已有 Pallas 模板为边界。三轮共审查 90 个方案实例，包含跨轮重复，来源方法的重新提取也会重复。全局新颖性尚未证实，没有向知识库发布新 Method，也没有自动晋升候选。

第八轮复盘时，三个内核各自支持的三个单项模板都已有真机记录。`selected=null` 和 `cpu.status=no_reviewed_option` 对应后续候选筛选。第八轮自身的提交前检查为 `pre_tpu_cpu=passed`，后续筛选为 `next_check=no_untried_supported_rewrite`。本次止于 Job 1231，未提交第九轮。

## 在本机复核

在仓库根目录的 WSL 中运行以下两条离线命令。第一条从本地封存的输入 ZIP 重新生成变体，并对数学变换执行 NumPy 核对。第二条检查各轮证据，使用每次调用的 60 个设备样本重算中位数，生成分轮 `integration.json`。命令需要本机 `.artifacts/tpu-campaign-20261214` 中的历史输入、输出、备份及研究档案，不申请 TPU。

```bash
OPENBLAS_NUM_THREADS=2 ~/.cache/rsi-campaign-20261214/host/bin/python -B tools/tpu_structural_replay.py 6 7 8
~/.cache/rsi-campaign-20261214/host/bin/python -B tools/tpu_structural_verify.py 6 7 8
```

[三轮复核日志](../.artifacts/tpu-campaign-20261214/round-08/verify-all.log) · [完整形状回放日志](../.artifacts/tpu-campaign-20261214/round-08/host-replay.log)

定向回归共 455 个不同测试用例通过。组件套件在主环境通过 419 项，3 个 Windows 专项和 1 个 LLOscope 0.2.0 兼容性用例在对应环境补跑通过。另外，TPU 运行器通过 19 项，结构实验通过 13 项。结构测试包含源码变更拦截、静态清单差异、重复机制过滤、BF16 舍入、设备时延重算和恢复路径。恢复脚本现在只接受已有提交意图，缺少记录或参数拼错都会退出。测试使用隔离的模拟客户端，不会新建硬件任务。

[组件](../.artifacts/tpu-campaign-20261214/round-08/component-tests.log) · [Windows](../.artifacts/tpu-campaign-20261214/round-08/windows-tests.log) · [旧版 LLOscope](../.artifacts/tpu-campaign-20261214/round-08/legacy-tests.log) · [运行器](../.artifacts/tpu-campaign-20261214/round-08/runner-tests.log) · [结构实验](../.artifacts/tpu-campaign-20261214/round-08/structural-tests.log)
