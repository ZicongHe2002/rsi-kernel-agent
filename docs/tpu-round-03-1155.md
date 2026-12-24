# 第三轮 TPU v6e 实测 · Job 1155

2026 年 12 月 15 日，单张非 Spot v6e，平台终态 `SUCCEEDED`，测量退出码 0。**MLA Decode 的设备 p50 从相邻原版的 785.72 µs 降到 274.06 µs**，约为原版的 2.87 倍速度。比第二轮最快方案在本轮的复测均值再降 43.12%。新组合各有一次独立运行，保留为候选，未改写默认配置。

| 组别 | 第二轮最快方案在本轮的两次 p50（µs） | 本轮保留方案 | p50（µs） | 相对本轮原版降幅 | 相对复测均值降幅 |
|---|---|---|---:|---:|---:|
| GQA D256 | 86.224、86.242 | heads4 + Q128 | 84.711 | 10.16% | 1.76% |
| MLA Decode | 481.866、481.831 | 缓存别名 + B2048 + 双缓冲 + 单行广播 | 274.056 | 65.12% | 43.12% |
| MLA Forward | 44.341、44.432 | 保留 A09 tri256 | 44.387 | 7.19% | 同一方案 |

每个变体前后各跑原 YAML 基线。相对原版的耗时降幅按 `1 − 变体 p50 / 两侧原版 p50 均值` 计算。第二轮最快方案在每组首尾按相同源码、配置和输入独立执行两次。Forward 表中取这两次 p50 和各次降幅的算术平均。相对复测均值的比较统一使用本轮数据，避免跨作业的设备差异。

## 三组结论

- **Decode** 的缓存别名 + B2048 两次 p50 均值为 481.848 µs。加双缓冲后为 307.258 µs，再把 prepare 和 attention 之间传递的新 token 从重复块缩成单行，降至 274.056 µs。单行广播在双缓冲基础上额外降低 10.81%。最快组合三个窗口的中位数为 274.097、274.006 和 273.989 µs。优化前后 HLO 都有两个 Mosaic 调用，第二个调用的输出 1 与输入 3 声明别名。公开 JIT 捐赠参数 2，所有采样步骤都重新创建输入，计时覆盖整个公开调用。
- **GQA** 的 `q_compute_heads=4` 配 `q_compute_tile=128` 比单用 heads4 再低 1.76%。[第二轮](tpu-round-02-1126.md)中单用 Q128 则慢了 23.83%。分块组合的结果不能靠单项降幅相加推断。本轮 D256 的原版范围为 94.234–94.302 µs，和第二轮约 92 µs 有差异。
- **Forward** 的 tri128 和 tri512 均慢于复测的 tri256。将归一化也分到独立的 256 列面板后，耗时升至 50.974 µs，比相邻原版多 6.63%。保留 tri256。A09 保守上界最大值为 0.567141，限值 40。全局和按 512 token 分段相对 L2 的最大值为 0.002779，低于 0.02。

## 全部设备对照

每次调用预热和采样分 3 个窗口。每窗预热 5 步，采样 20 步。以 XPlane 显式步骤号和 `device_duration_ps` 还原 60 个样本的合并中位数。表中耗时单位为 µs。负降幅表示变慢。

| 变体 | 左基线 | p50 | 右基线 | p90 | 相对原版降幅 |
|---|---:|---:|---:|---:|---:|
| `gqa-d256-heads4` | 94.266 | 86.224 | 94.302 | 86.404 | 8.55% |
| `gqa-d256-heads4-merge2` | 94.302 | 86.991 | 94.290 | 87.106 | 7.75% |
| `gqa-d256-heads4-q128` | 94.290 | 84.711 | 94.286 | 84.874 | 10.16% |
| `gqa-d256-heads4-repeat` | 94.286 | 86.242 | 94.234 | 86.387 | 8.51% |
| `mla-decode-contiguous-cache-alias-b2048` | 785.883 | 481.866 | 785.617 | 483.145 | 38.67% |
| `mla-decode-contiguous-cache-alias` | 785.617 | 555.689 | 785.818 | 556.480 | 29.28% |
| `mla-decode-contiguous-cache-alias-b4096` | 785.818 | 463.469 | 785.648 | 465.061 | 41.01% |
| `mla-decode-contiguous-cache-alias-b2048-row` | 785.648 | 456.462 | 785.739 | 457.420 | 41.90% |
| `mla-decode-contiguous-cache-alias-b2048-pipeline` | 785.739 | 307.258 | 785.608 | 308.470 | 60.89% |
| `mla-decode-contiguous-cache-alias-b2048-pipeline-row` | 785.608 | 274.056 | 785.826 | 274.593 | 65.12% |
| `mla-decode-contiguous-cache-alias-b2048-repeat` | 785.826 | 481.831 | 785.691 | 483.359 | 38.68% |
| `mla-fwd-a09-tri256` | 47.786 | 44.341 | 47.792 | 44.676 | 7.21% |
| `mla-fwd-a09-tri128` | 47.792 | 47.722 | 47.790 | 47.983 | 0.14% |
| `mla-fwd-a09-tri512` | 47.790 | 45.321 | 47.771 | 45.582 | 5.15% |
| `mla-fwd-a09-tri256-panels` | 47.771 | 50.974 | 47.841 | 51.234 | -6.63% |
| `mla-fwd-a09-tri256-repeat` | 47.841 | 44.432 | 47.887 | 44.692 | 7.17% |

## 输入与验证范围

| 原始 YAML | 沿用 Job 1126 的完整输入 |
|---|---|
| `gqa_fwd_seq_len_1024.yaml` | B2，Hq32，Hkv8，S1024，D256 |
| `mla_decode.yaml` | B8，H16，S16384，Lkv512，R64，缓存 [8,16384,640]，lengths 为 int32 |
| `mla_fwd_lastest.yaml` | B2，H8，S1024，Q/KV 潜在维 1536/512，非旋转/旋转/值维度 128/64/128 |

工作区三个 YAML 的哈希在实验前后相同。完整输入、参考输出、数据类型、seed 0、BF16 和 `atol=rtol=0.01` 延续第二轮。仅在隔离副本修改计算分块或内核。19 个条目含 3 组复测副本，全部通过 CPU 全尺寸 interpret 和 TPU lowering，27 个 Mosaic 模块通过 v6 离线布局检查。设备侧运行 Python 3.11.15、JAX/jaxlib 0.8.1、libtpu 0.0.30。

35 次串行调用的图、数值、设备计时均通过独立复核。105 个原始 XPlane 窗口没有重复，合计 2,100 个样本。15 次 Decode 均返回完整 160 MiB 缓存，与参考逐字节相同。HLO 和输出检查覆盖所有 35 次调用。窗口之间的重复采样无法代替不同作业上的独立复测，尤其应复测新选出的 Decode 和 GQA 组合。

## 传输与复现

两次整包上传都在 GCS 传输时中断，未触发 TPU 申请。改为复用第二轮保留的完整 ZIP，通过官方 CLI 上传 3,855,803 字节差异包，比重新上传 279,884,615 字节的完整包节省 98.62% 的单次传输量。共享基包、差异包、重建 ZIP 均独立核对 SHA-256。新 CLI 在全新本地目录复现出同样的两个 ZIP。完整输入包可单独使用。

远端完整结果 3,065,962,045 字节，发布端回读校验通过。下载到本地的复核包共 13 片、104,658,915 字节，已检查分片和整包摘要、CRC 及清单。按原始清单复算输入归档，恢复 43 个哈希和长度相同的重复张量。4,270 个编译输出文件名保留原名映射。完整编译器 dump 保留在远端。

[实验计划](superpowers/plans/2026-12-15-yaml-round03.md) · [传输说明](tpu-method1.md) · [配置锁](../.artifacts/tpu-campaign-20261214/round-03/yaml-locks.json) · [CPU 检查](../.artifacts/tpu-campaign-20261214/round-03/admission.json) · [布局检查](../.artifacts/tpu-campaign-20261214/round-03/layout/summary.json) · [离线重放](../.artifacts/tpu-campaign-20261214/round-03/cli-replay.json)

[平台状态](../.artifacts/tpu-campaign-20261214/round-03/state/job-status.json) · [发布清单](../.artifacts/tpu-campaign-20261214/round-03/state/publication_manifest.json) · [逐次复核](../.artifacts/tpu-campaign-20261214/round-03/evidence/report.md) · [原始样本解析](../.artifacts/tpu-campaign-20261214/round-03/evidence/report.json) · [配对比较](../.artifacts/tpu-campaign-20261214/round-03/evidence/comparison.json) · [Decode HLO 和缓存](../.artifacts/tpu-campaign-20261214/round-03/evidence/decode-abi.json)

[复现包](../.artifacts/tpu-campaign-20261214/round-03/rsi-r03-1155-replay.zip) 含原 YAML、配置覆盖、源码补丁、复测对照和复核数据。基于 `89600868fbec8616ae7163ad4a1a3e12bdc40965` 在隔离目录验证了补丁、应用后源码 SHA-256 和配置加载结果。[完整输入 ZIP](../.artifacts/tpu-campaign-20261214/round-03/state/rsi-four-1215-r03-yaml.zip) 包含全部候选、运行器、输入及参考输出。
