# Flex Attention · 同一提交下的两条 Packed 路径

2026-12-16 · `perf/flex@a6d3f52` · BF16 causal B1/H96/S8192/D128 · TPU v6e-1

**连续 16 段的性能参考为 Job 1212 的 3.790250 ms。** Job 1281 关闭了连续分段优化，测得的加速比仅适用于通用 ID 路径。此前的 3.51× 来自 3 段对齐输入，2.54× 来自 16 段非对齐输入。两者都不能描述在同事 P08 之上的增益。

## 按主核设备时间对齐

| 输入与方法 | 主核 p50 ms | Useful MFU | Issued MFU |
|---|---:|---:|---:|
| Dense · Job 1212 原版 | 6.849931 | 26.2310% | 32.7848% |
| Dense · Job 1281 原版 | 6.862158 | 26.1843% | 32.7264% |
| 16 段连续 · Job 1212 原版 | 3.790250 | 3.2152% | 11.8501% |
| 16 段通用 ID · Job 1281 BP，48 MiB 上限 | 146.108936 | 0.0834% | 0.3074% |
| 16 段通用 ID · Job 1281 P3，Q128 | 57.620899 | 0.2115% | 0.6272% |

Job 1212 来自同事汇总和[提交中的文档](../.artifacts/flex-path-check-a6d3f52/branch-flex-attention.md)，未取得其原始 XPlane。Job 1281 从 [XPlane](../.artifacts/flex-a6d3f52/job-1281/xplanes.zip) 提取 `flex_attention_fwd`，按程序 ID 和设备时间区间匹配，分别对 120、300、60 个主核事件合并取中位数。[复算明细](../.artifacts/flex-path-check-a6d3f52/pooled-ops.json)。原报告采用公开前向的设备时间，并对多次基线 p50 求平均，两种口径应分开阅读。

Dense 主核相差约 0.18%。按本地 16 段的有效计算量 111,872,507,904 FLOPs 和 Q512 分块的调度量 412,316,860,416 FLOPs，代入 3.790250 ms 和 918 TFLOP/s，得 3.2152% 与 11.8501%。这说明计算口径吻合。P3 改为 Q128 后调度量会改变。

## 为什么分段数据连续仍会走通用路径

16 个段各自连续，段边界没有全部对齐到 tile。两者可以同时成立。[Job 1281 入口](../.artifacts/flex-a6d3f52/common_flex.py) 强制 `contiguous_segments=False` 并使用两个独立的 ID 参数。分支文档说明 Job 1212 用连续分段并在计时前准备 schedule。以下 HLO 由本地固定版本重新生成。

| 调用条件 | 主核的分段元数据 |
|---|---|
| 通用路径，与 Job 1281 BP 归档一致 | `s32[1,8192,128]` 和 `s32[1,8,8192]` |
| 开启连续分段，Q 与 KV 各用一个独立参数 | 仍有两张 ID 表，并增加 `s32[8192]` |
| 开启连续分段，在被追踪函数中用同一个参数构造 `SegmentIds(ids, ids)` | 仅 `s32[8192]` |
| 用 Packed 分块预建连续 schedule，底层前向直接接收 schedule，省略 IDs | 仅 `s32[8192]` |

已用冻结的 16 段逐位置核对两种 mask，2,276,052 个有效因果配对、19 个活动 KV 大块和 32 个非空内块均相同。预建入口的单头 CPU 前向与参考输出逐元素比较通过，共 1,048,576 个值，最大绝对误差 0.000244140625。[检查脚本](../.artifacts/flex-path-check-a6d3f52/audit.py) · [检查结果](../.artifacts/flex-path-check-a6d3f52/audit.json)

## 编译证据和验证范围

通用原版在 Job 1281 编译时 VMEM 不足。将上限调到 48 MiB 后，BP 的 scoped VMEM 实际分配为 34.89 MiB，静态排程为 154,205 个指令束。原版预建连续 schedule 在本地 v6e 离线编译成功，未加 VMEM 补丁，实际分配 3.86 MiB，静态排程 10,980 个指令束。[编译对照](../.artifacts/flex-path-check-a6d3f52/replay/compare.json) · [连续分段 LLOscope](../.artifacts/flex-path-check-a6d3f52/replay/prebuilt/report.html)

本次没有新提交 TPU 作业。Job 1212 和 1281 在编译预算、调度构建位置和采样方式上也有差异。两次作业间的耗时比不能归因于一个开关。要判断 P1 或 P3 在连续分段上能否继续提速，应以 `a6d3f52` 原版预建 schedule 为对照，分块变化时重建 schedule，在同一设备配对测量，并分列 Host、主核 Device、Useful 和 Issued MFU。
