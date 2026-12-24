# 第四轮 TPU v6e 实测 · Job 1169

2026 年 12 月 15 日，单张非 Spot v6e，平台终态 `SUCCEEDED`，测量退出码 0。**MLA Decode 的 B4096 方案最值得复测**。在第三轮最快的双缓冲、单行广播和缓存别名基础上，将 `block_size` 从 2048 调到 4096，设备 p50 从本轮两次复测的均值 274.056 µs 降到 257.944 µs，降低 5.88%。输入形状和完整缓存输出保持不变。

| 组别 | 第三轮最快方案在本轮的两次 p50（µs） | 本轮观测最低的改动 | p50（µs） | 较相邻原版降幅 | 较复测均值降幅 |
|---|---|---|---:|---:|---:|
| GQA D256 | 84.640、84.615 | heads4 + Q128，仅对角块加因果掩码 | 84.596 | 8.51% | 0.04% |
| MLA Decode | 274.048、274.063 | B4096，保持原写回位置 | 257.944 | 67.18% | 5.88% |
| MLA Forward | 44.331、44.432 | A09 tri256，RQ 与 RKV 均为 512 | 44.230 | 6.64% | 0.34% |

每个探索方案在本作业中各执行一次。表中筛选出的候选都快于两侧原版和两次复测。GQA 和 Forward 的窗口中位数与第三轮方案有重叠，保留原方案作稳定对照。所有新候选均待跨作业复测。

## 每项改动的影响

- **Decode** 的 B1024、B2048、B4096 分别测得 323.894、274.056、257.944 µs。B4096 三窗中位数为 257.982、257.900、257.900 µs，均低于 B2048 两次复测的六窗中位数。相邻原版均值为 785.878 µs。三种分块各自提前启动写回后，p50 变化均小于 0.03 µs。B4096 提前写回为 257.966 µs，保留原写回顺序即可。
- **GQA** 的对角掩码比上轮方案本次复测均值仅低 0.031 µs。两者的窗口中位数范围分别为 84.574–84.611 和 84.588–84.664 µs。将 KV 合并数从 4 改为 2 时，p50 上升到 87.661 µs，较复测均值慢 3.58%。
- **Forward** 仅加大 Q 投影分块测得 44.401 µs，仅加大 KV 投影分块测得 44.376 µs，两个都调到 512 时测得 44.230 µs。组合比复测均值低 0.152 µs。组合的窗口中位数范围为 44.159–44.367 µs，复测范围为 44.279–44.465 µs。

## 全部设备对照

每组在两次复测之间插入各项探索，每个变体前后各运行一次原版。耗时单位为 µs。相对原版降幅按 `1 − 变体 p50 / 两侧原版 p50 均值` 计算。相对上轮最快方案的降幅以同一张卡、本次作业两次复测的 p50 均值为分母。

| 变体 | 左原版 | p50 | 右原版 | p90 | 较两侧原版降幅 |
|---|---:|---:|---:|---:|---:|
| `gqa-d256-heads4-q128` | 92.426 | 84.640 | 92.489 | 84.716 | 8.45% |
| `gqa-d256-heads4-q128-merge2` | 92.489 | 87.661 | 92.449 | 87.891 | 5.20% |
| `gqa-d256-heads4-q128-diagonal` | 92.449 | 84.596 | 92.475 | 84.739 | 8.51% |
| `gqa-d256-heads4-q128-repeat` | 92.475 | 84.615 | 92.446 | 84.850 | 8.49% |
| `mla-decode-contiguous-cache-alias-b2048-pipeline-row` | 786.029 | 274.048 | 785.921 | 274.571 | 65.13% |
| `mla-decode-contiguous-cache-alias-b1024-pipeline-row` | 785.921 | 323.894 | 785.914 | 324.216 | 58.79% |
| `mla-decode-contiguous-cache-alias-b4096-pipeline-row` | 785.914 | 257.944 | 785.842 | 258.770 | 67.18% |
| `mla-decode-contiguous-cache-alias-b1024-pipeline-row-early` | 785.842 | 323.901 | 785.949 | 324.228 | 58.79% |
| `mla-decode-contiguous-cache-alias-b2048-pipeline-row-early` | 785.949 | 274.054 | 785.839 | 274.725 | 65.13% |
| `mla-decode-contiguous-cache-alias-b4096-pipeline-row-early` | 785.839 | 257.966 | 785.766 | 259.013 | 67.17% |
| `mla-decode-contiguous-cache-alias-b2048-pipeline-row-repeat` | 785.766 | 274.063 | 785.616 | 274.516 | 65.12% |
| `mla-fwd-a09-tri256` | 47.366 | 44.331 | 47.397 | 44.694 | 6.44% |
| `mla-fwd-a09-tri256-rq512` | 47.397 | 44.401 | 47.388 | 44.668 | 6.31% |
| `mla-fwd-a09-tri256-rkv512` | 47.388 | 44.376 | 47.426 | 44.568 | 6.39% |
| `mla-fwd-a09-tri256-both512` | 47.426 | 44.230 | 47.325 | 44.657 | 6.64% |
| `mla-fwd-a09-tri256-repeat` | 47.325 | 44.432 | 47.338 | 44.641 | 6.13% |

## 实验边界和验证

| YAML | 冻结的工作负载 |
|---|---|
| `gqa_fwd_seq_len_1024.yaml` | B2，Hq32，Hkv8，S1024，D256 |
| `mla_decode.yaml` | B8，H16，S16384，Lkv512，R64，完整缓存 [8,16384,640]，长度为 int32 |
| `mla_fwd_lastest.yaml` | B2，H8，S1024，Q/KV 潜在维度 1536/512，非旋转、旋转及值维度分别为 128、64、128 |

使用 [Job 1155](tpu-round-03-1155.md) 的三份 YAML、同一组输入和参考输出。冻结目录中 29 个文件的 SHA-256 均与第三轮一致，包括 14 个输入张量、4 个参考张量和 11 个元数据文件。固定 seed 0、BF16 和 `atol=rtol=0.01`。三组均在隔离副本上运行，未修改生产源码或默认 YAML。本轮不包含 Flex。

CPU 验证覆盖全部 19 个条目的全尺寸 interpret、输出及公开 HLO。27 个 Mosaic 模块通过离线 v6 布局检查。预演中，移除单次 head 循环和原方案产生相同布局，上传前换为对角掩码并重跑验证。最终有 16 个不同的布局组合和 3 个刻意设置的复测副本。另有 4 项配置锁测试和 48 项上传、还原和运行器测试通过。

设备环境为 Python 3.11.15、JAX/jaxlib 0.8.1、libtpu 0.0.30，设备标识为 TPU v6 lite。35 次调用均通过公开图、数值和计时复核。每次 3 窗，每窗预热 5 步，采样 20 步。按显式步骤号回读 105 个互不重复的原始 XPlane 窗口，共 2,100 个设备样本。每次 p50 和 p90 来自该次合并的 60 个样本。三个窗口属于同一次运行。

Decode 计时覆盖公开 JIT 中的 prepare 和 attention，捐赠参数索引为 2。优化前后均核对两次 Mosaic 调用，所有变体在第二次调用使用输出 1 与输入 3 的缓存别名，中间新 token 形状为 [8,1,640]。15 次调用的完整 160 MiB 缓存均与参考逐字节相同。

Forward 的 A09 保守上界最大为 0.567141，限值为 40。全局和每 512 token 的相对 L2 最大为 0.002779，限值为 0.02。

## 归档与复现

复用 Job 1126 的完整基包，通过官方 CLI 上传 2,126,782 字节增量。完整输入 ZIP 为 277,279,801 字节，单次上传量减少 99.23%。本地在空目录中重建了相同的两个 ZIP，分别核对 SHA-256。远端结果为 3,057,188,304 字节，发布端回读校验通过。完整编译器输出保留在远端。本地下载 13 片，共 101,168,696 字节。复核包通过分片、整包摘要、CRC 和原始清单校验。复算输入归档后，按清单哈希和长度还原 44 份重复张量。

复现包包含三个原版和所有探索及复测配置。4 份源码补丁分别基于 `89600868fbec8616ae7163ad4a1a3e12bdc40965` 验证，逐一检查补丁应用后的源码 SHA-256 及 registry 加载结果。完整输入包包含运行器、固定依赖、源码、输入和参考输出，可单独使用。

[复现包](../.artifacts/tpu-campaign-20261214/round-04/rsi-r04-1169-replay.zip) · [完整输入包](../.artifacts/tpu-campaign-20261214/round-04/state/rsi-four-1215-r04-yaml.zip) · [复核包](../.artifacts/tpu-campaign-20261214/round-04/state/audit.zip) · [文件摘要](../.artifacts/tpu-campaign-20261214/round-04/checksums.json)

[实验计划](superpowers/plans/2026-12-15-yaml-round04.md) · [传输说明](tpu-method1.md) · [三份配置锁](../.artifacts/tpu-campaign-20261214/round-04/yaml-locks.json) · [CPU 检查](../.artifacts/tpu-campaign-20261214/round-04/admission.json) · [布局检查](../.artifacts/tpu-campaign-20261214/round-04/layout/summary.json) · [离线重建](../.artifacts/tpu-campaign-20261214/round-04/cli-replay.json)

[平台终态](../.artifacts/tpu-campaign-20261214/round-04/state/job-status.json) · [发布回执](../.artifacts/tpu-campaign-20261214/round-04/state/publication_manifest.json) · [逐次复核](../.artifacts/tpu-campaign-20261214/round-04/evidence/report.md) · [原始样本解析](../.artifacts/tpu-campaign-20261214/round-04/evidence/report.json) · [配对比较](../.artifacts/tpu-campaign-20261214/round-04/evidence/comparison.json) · [同分块对照](../.artifacts/tpu-campaign-20261214/round-04/evidence/factors.json) · [缓存与 HLO](../.artifacts/tpu-campaign-20261214/round-04/evidence/decode-abi.json)
