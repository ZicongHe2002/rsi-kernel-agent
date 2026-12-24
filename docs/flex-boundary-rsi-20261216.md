# Flex Attention 连续 Packed 前向的三轮 RSI 优化

2026-12-16 · `perf/flex@a6d3f52` · TPU v6e-1 · BF16 causal B1/H96/S8192/D128 · 共享 16 段连续 ID · 无 bias

**第三轮单窗口内核 S 把主核耗时从 3.865143 ms 降到 2.504221 ms，减少 35.21%，Useful MFU 从 3.1529% 升到 4.8664%。** 对照和候选在 Job 1311 同一进程中正反序各测一次。S 的主核 p90 为 2.504312 ms。当前交付为独立实验实现，PallasKernels 的生产注册和默认 YAML 保持原状。

[内核与分派](../tools/flex_boundary_window.py) · [覆盖条件、成本与判定](../tools/flex_boundary.py) · [三轮原始计时和精度](flex-boundary-rsi-20261216.json) · [Job 1311 LLOscope](../.artifacts/flex-boundary-r3-a6d3f52/job-1311/llo/S/report.html)

## 同作业直接对照

| Job 1311 | Host p50 ms | Device p50 ms | Useful MFU | Issued MFU | 对 P08 主核降幅 |
|---|---:|---:|---:|---:|---:|
| B · P08 原配置 | 4.035850 | 3.865143 | 3.1529% | 11.6204% | — |
| W · 第二轮胜者 | 3.694845 | 3.534843 | 3.4475% | 22.2360% | 8.55% |
| **S · 单窗口 1024 × 1408** | **2.647905** | **2.504221** | **4.8664%** | **24.6614%** | **35.21%** |

- B → S 节省主核 1.360922 ms，速度为原来的 1.543 倍。Host 降低 34.39%，Useful 和 Issued MFU 分别增加 1.7135 和 13.0410 个百分点。
- W → S 再省主核 1.030622 ms，降低 29.16%。Host 降低 28.34%，Useful 和 Issued MFU 分别增加 1.4189 和 2.4255 个百分点。
- 同事 Job 1212 的 P08 为 3.790250 ms，Useful 3.2152%，Issued 11.8501%。与 S 跨作业相比，主核耗时相差 33.93%。进程、编译预算和采样安排有差异，归因采用上表同作业结果。[历史路径核对](flex-a6d3f52-path-audit.md)说明了 Job 1281 的 146.108936 ms 对应通用 ID 路径，本轮只从其 Memory 读取历史。

## 每轮做了什么

每轮从前一轮的 ExperimentStore 快照读取候选、结果与证据。用项目的 Analyzer、知识检索和 `extract_method` 检查可复用机制，结合成本模型设计候选，使用 Controller 和 `choose_jobs` 做准入与预算选择。我根据上一轮证据设计候选，脚本完成 CPU、离线编译、封包、真机测量、XPlane 复算及 Memory 写入。下表为各作业全部实测点，配置按 Q / KV DMA / K 计算块排列。单窗口的 DMA 宽与计算宽相同。降幅按合并样本 p50 对同作业父版计算，正数为更快。

### 第一轮 · Job 1300 · 缩小分块没有收益

| 版本 | Q / DMA / K | Host ms | Device ms | Useful MFU | Issued MFU | 对 B 降幅 |
|---|---|---:|---:|---:|---:|---:|
| **B 原版** | 512 / 2048 / 512 | 4.020575 | **3.853936** | 3.1621% | 11.6542% | — |
| M 缩小 DMA | 512 / 512 / 512 | 4.322720 | 4.143621 | 2.9410% | 10.8395% | −7.52% |
| K 缩小 K | 512 / 2048 / 256 | 5.646015 | 5.469956 | 2.2279% | 7.0565% | −41.93% |
| Q 缩小 Q | 256 / 2048 / 512 | 5.808950 | 5.619313 | 2.1687% | 6.8689% | −45.81% |
| T 三项缩小 | 256 / 512 / 256 | 7.209230 | 7.013956 | 1.7375% | 4.0023% | −81.99% |

M 的逻辑 KV 读取从 1.913 GB 降到 0.805 GB，静态指令束从 10,980 降到 3,225，但每头工作块从 19 增到 32，主核慢了 7.52%。因此保留 B，下一轮改为尝试减少块数和在线归并次数。

### 第二轮 · Job 1308 · 同时放大 Q 和 K

| 版本 | Q / DMA / K | Host ms | Device ms | Useful MFU | Issued MFU | 对 B 降幅 |
|---|---|---:|---:|---:|---:|---:|
| B 原版 | 512 / 2048 / 512 | 4.035725 | 3.870903 | 3.1482% | 11.6032% | — |
| WQ 加大 Q | 1024 / 2048 / 512 | 4.195715 | 4.029809 | 3.0241% | 15.3252% | −4.11% |
| WK 加大 K | 512 / 2048 / 1024 | 4.103070 | 3.929264 | 3.1015% | 17.1462% | −1.51% |
| **W 加大 Q、K** | 1024 / 2048 / 1024 | 3.689140 | **3.523890** | 3.4583% | 22.3051% | 8.96% |
| C 合并掩码分支 | 512 / 2048 / 512 | 4.024659 | 3.851214 | 3.1643% | 11.6625% | 0.51% |
| V 向量行状态 | 512 / 2048 / 512 | 4.196550 | 4.014755 | 3.0354% | 11.1874% | −3.72% |
| VQ 向量行状态加大 Q | 1024 / 2048 / 512 | 5.037225 | 4.851129 | 2.5121% | 12.7306% | −25.32% |
| VW 向量行状态加大 Q、K | 1024 / 2048 / 1024 | 4.053985 | 3.883146 | 3.1383% | 20.2415% | −0.32% |

单独放大 Q 或 K 均变慢，联动调整后每头非空计算块从 32 减到 14。W 只需改变分块配置，正反序主核降幅为 8.976% 和 8.936%，对照漂移 0.038%。C 的小幅变化未达准入阈值。向量行状态的初稿因 VMEM 超限在 AOT 阶段被拒，表中是换用 `jnp.tile` 后通过编译的版本。第三轮重测 W 仍有收益。

### 第三轮 · Job 1311 · 每个 Q 块一次完成 softmax

| 版本 | Q / DMA / K | Host ms | Device ms | Useful MFU | Issued MFU | 对 W 降幅 |
|---|---|---:|---:|---:|---:|---:|
| B 原版 | 512 / 2048 / 512 | 4.035850 | 3.865143 | 3.1529% | 11.6204% | −9.34% |
| W 加大 Q、K | 1024 / 2048 / 1024 | 3.694845 | 3.534843 | 3.4475% | 22.2360% | — |
| **S** | 1024 / 1408 / 1408 | 2.647905 | **2.504221** | 4.8664% | 24.6614% | 29.16% |
| A | 1024 / 1536 / 1536 | 2.775430 | 2.620561 | 4.6504% | 25.7090% | 25.86% |
| L | 1024 / 2048 / 2048 | 3.383570 | 3.224528 | 3.7793% | 27.8581% | 8.78% |
| N | 512 / 1280 / 1280 | 2.903210 | 2.749571 | 4.4322% | 20.4190% | 22.22% |
| X | 2048 / 2432 / 2432 | 3.790201 | 3.634907 | 3.3526% | 29.3467% | −2.83% |

对连续分段，每个 Query 的合法键恰好是 `start[q] ≤ k ≤ q`。段首单调不减，所以一个 Q 块 `[b,e)` 所需的键都在 `[start[b],e)` 内。取 `left = max(0, e - window)`，只要每块都满足 `left ≤ start[b]`，一个 `[left,left + window)` 就能装下全部合法键。多读到的键继续由原掩码排除，因果语义没有截断。每行都能看到自己，因此不会出现全掩码行。

在冻结的 16 段输入上，Q1024 的 8 个块分别需要至少 1024、1408、1282、1116、1024、1396、1252、1072 个键。第二块从 1024 开始，其首行段首是 640，必须读到 2047。宽 1408 正好够用。S 用 `pl.Element` 将 KV 起点按 128 对齐，保留 P06 的 Q 预缩放、BF16 输入、FP32 累加、`exp2` 以及 P08 的单次掩码。每个 Q 块一次完成 QK、softmax 和 PV，省掉跨 KV 块的行状态维护和归并。

| 静态成本与 LLOscope | B | W | S |
|---|---:|---:|---:|
| 每头 KV 工作块 / 非空计算块 | 19 / 32 | 10 / 14 | 8 / 8 |
| 逻辑 KV 字节数 | 1,912,602,624 | 1,006,632,960 | 553,648,128 |
| Issued FLOPs | 412,316,860,416 | 721,554,505,728 | 566,935,683,072 |
| 指令束 | 10,980 | 14,185 | 5,331 |
| VMEM fill / spill | 3,348 / 3,344 | 14,128 / 12,230 | 6,872 / 5,602 |
| 离线 scoped VMEM 字节数 | 4,046,848 | 9,117,696 | 9,052,160 |

逻辑读取量按调度矩形计算，实际 HBM 流量还受复用影响。LLOscope 统计来自编译结果，无法独立归因耗时。X 的 Issued MFU 最高，但它做了更多被掩掉的矩阵计算，耗时反而超过 W。以正确性、主核耗时和 Useful MFU 选优。

## 测量和验收范围

- 固定 `perf/flex@a6d3f52fb45efaba63fb4311d8f98acdc6609cb9`，JAX/JAXLIB 0.11.2、libtpu 0.0.48.1。原版分块来自 `flex_attention.yaml`。三个作业使用同一份 Q/K/V、ID 和按头生成的参考输出，种子为 0。分段长度为 `[257,383,509,641,769,421,557,559,263,389,521,647,773,431,563,509]`。
- 每个版本每个顺序预热 10 次，另测 60 次完成同步的 Host 调用和 20 次带 XPlane 的主核执行。Host 与 Device 分开采样，不能相加。预建调度或窗口元数据、编译、输入传输及参考计算均未计时。Device 通过 enqueue、run、queue、设备和核标识定位程序，再按 `program_id` 和时间包含关系匹配唯一的 `flex_attention_fwd`。
- 报表对每版的 120 个 Host 样本和 40 个 Device 样本分别取合并中位数。晋级时比较两个顺序各自的主核中位数，要求两次都比父版快逾 2%，且对照漂移不超过 2%。通过者按两次主核中位数的平均值选最快。S 正反序 2.504186 / 2.504226 ms，较 B 降 35.187% / 35.243%，较 W 降 29.156% / 29.166%。B 和 W 漂移为 0.088% 和 0.015%。
- MFU 百分数按 `100 × FLOPs / (Device_ms × 918e9)` 计算。每个合法 Q/K 对计 QK 和 PV 的两次乘加。Useful FLOPs 为 `4 × 96 × 128 × Σ[n(n+1)/2] = 111,872,507,904`，其中 n 为段长。Issued FLOPs 计调度矩形内全部位置，包含被掩掉的部分。
- 20 个可执行体均先在 CPU 串行 interpret 检查第 0 和 95 头，随后离线编译。每个 TPU 测量窗口前都核对全量 96 头的 100,663,296 个值。40 次全量验证均通过，`atol = rtol = 0.001`，最大绝对误差 0.000244140625，最低余弦相似度 0.9999967357。相同版本两次输出哈希相同。不同分块会改变 BF16 运算次序，跨版本按误差验收。
- 每版 HLO 均检查单个 TPU custom call 和 `s32[8192]` 紧凑段首。真机 HLO 头的末尾有额外 mesh `frontend_attributes`，去掉这部分后与 AOT 的入口布局一致。未抬高 32 MiB scoped VMEM 预算。实机编译包的四份 JF 输出均经 LLOscope 解析，指令束和 VMEM fill、spill 等四项静态计数与 AOT 一致。

## 接入方式与边界

在项目根目录、含 JAX 和该版 PallasKernels 及其 `jax_ops` 依赖的环境中使用。`ids` 为 Q/KV 共用的 `[1,S]` 连续 `int32` 段 ID，`q、k、v` 均为 `[1,H,S,128]` 的 BF16，序列长度是 2048 的正整数倍。

```python
import jax
from tools.flex_boundary_window import prepare_packed

call, metadata, route = prepare_packed(ids, rows=1024, window=1408)
forward = jax.jit(call)
y = forward(q, k, v, metadata).block_until_ready()
```

在 JIT 外准备计划，`route` 为 `window` 时使用单窗口，覆盖不全时返回 `p08` 并使用原版 CSR。每次布局变化都要重新检查覆盖并构造元数据，保持函数与元数据配套。多层共享相同布局时可以复用。一个 ID 在不相邻的多段重复出现会被明确拒绝，上层应使用通用 ID 路径。该入口只处理共享连续 ID、等头、无 bias 的因果前向。

[额外 CPU 验证](../.artifacts/flex-boundary-r3-a6d3f52/extra.json)覆盖 8192 长度的 40 个短段、3 个长段和单个整段，首项走单窗口，后两项回退 P08。另有 2048 长度的边界测试，覆盖恰好够宽、少一个合法键、短段和不连续 ID。**S 的 TPU 收益仅在 Job 1311 的这组 16 段输入上验证。** 未测其他分段的真机收益、每次重建调度的端到端成本、Dense、反向、LSE 或 GQA。W 已在两个作业中复现。生产启用前仍需独立作业和真实分段分布验证。

## 复算与证据

[JSON](flex-boundary-rsi-20261216.json) 包含 800 个主核时长（ps）、2,400 个 Host 时长（ns）、40 次全量精度记录、输入哈希、每版分块、成本、静态计数、作业包摘要和快照。以下第一条命令只依赖 Python 标准库，可离线重算 p50、p90、两类 MFU 及晋级判定。第二条在已可导入 JAX、PallasKernels 和 `jax_ops` 的 Linux 环境中运行，测试类内部持有 CPU 排他锁。两条依次执行。

```bash
nice -n 12 taskset -c 0,1 env PYTHONPATH=src:tests python3 -B -P -m unittest test_flex_boundary -v
nice -n 12 taskset -c 0,1 env FLEX_WINDOW_CPU_TEST=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="src:tests:${PYTHONPATH}" python3 -B -P -m unittest test_flex_boundary_pallas -v
```

以下链接指向工作区内的归档。三个作业的 ExperimentStore 分别保存了 91、142、125 条记录。第二、三轮从上一轮快照回读结果，下一轮的父版分别为 B 和 W。

| Job | 记录 | 主核 XPlane | LLOscope 与 Memory |
|---|---|---|---|
| 1300 | [结果](../.artifacts/flex-boundary-r1-a6d3f52/results.json) · [真机报告](../.artifacts/flex-boundary-r1-a6d3f52/job-1300/report.json) | [200 次](../.artifacts/flex-boundary-r1-a6d3f52/job-1300/xplanes.zip) | [编译证据](../.artifacts/flex-boundary-r1-a6d3f52/runtime-llo.json) · [快照回执](../.artifacts/flex-boundary-r1-a6d3f52/memory-receipt.json) |
| 1308 | [结果](../.artifacts/flex-boundary-r2-a6d3f52/results.json) · [真机报告](../.artifacts/flex-boundary-r2-a6d3f52/job-1308/report.json) | [320 次](../.artifacts/flex-boundary-r2-a6d3f52/job-1308/xplanes.zip) | [编译证据](../.artifacts/flex-boundary-r2-a6d3f52/runtime-llo.json) · [快照回执](../.artifacts/flex-boundary-r2-a6d3f52/memory-receipt.json) |
| 1311 | [结果](../.artifacts/flex-boundary-r3-a6d3f52/results.json) · [真机报告](../.artifacts/flex-boundary-r3-a6d3f52/job-1311/report.json) | [280 次](../.artifacts/flex-boundary-r3-a6d3f52/job-1311/xplanes.zip) | [编译证据](../.artifacts/flex-boundary-r3-a6d3f52/runtime-llo.json) · [快照回执](../.artifacts/flex-boundary-r3-a6d3f52/memory-receipt.json) |

已直接读取 Job 1311 的 [ZIP](../.artifacts/flex-boundary-r3-a6d3f52/state/rsi-flex-boundary-r3-a6d3f52.zip) 中的 `payload/src/`，`flex_boundary_window.py` 与 `flex_boundary.py` 均与本次交付的 `tools/` 源码逐字节相同。单窗口源码 SHA256 为 `1bbadeb9a6e16115b4a168fc8053aefaa365e480714f5af300319b6d29ea2cd2`。
