# 第二轮 TPU v6e 实测 · Job 1126

2026 年 12 月 14 日，`shared-v6e` 单卡非 Spot，平台终态 `SUCCEEDED`，测量退出码 0。14 个方案、25 次串行调用全部通过图、数值与原始设备计时复核。本轮最值得复测的是 **MLA Decode 缓存别名 + B2048**，完整调用的设备中位数为 481.67 µs，相对前后基线均值降低 38.71%。

## 三个指定配置

| 配置 | 固定输入 | 与首轮的关系 |
|---|---|---|
| `gqa_fwd_seq_len_1024.yaml` | B2，Q 头 32，KV 头 8，S1024，D256 | 首轮 `gqa_fwd.yaml` 为 D128。本轮依照指定 YAML 重新生成 Q/K/V 与参考输出，独立建立 D256 基线。 |
| `mla_fwd_lastest.yaml` | B2，H8，S1024，Q/KV 潜在维度 1536/512，非旋转/旋转/值维度 128/64/128 | 7 个输入和参考输出与首轮逐字节一致。 |
| `mla_decode.yaml` | B8，H16，S16384，Lkv512，R64，cache `[8,16384,640]` | 4 个输入及 2 个参考输出与首轮逐字节一致。 |

三个 YAML 的工作区文件在实验前后的 SHA-256 均一致。冻结快照中的对应 YAML 与工作区版本仅换行符不同，加载后的配置逐字段相等。共同使用 BF16、seed 0、单设备、`atol=rtol=0.01`。Decode 的 lengths 保持 int32。候选只改变列出的分块参数或内核实现。Flex 在首轮缺少主机步骤与设备事件的显式关联，本轮仅测用户指定的三个配置。

## 设备对照

每次调用有 3 个独立采样窗口，每窗预热 5 次，再采集 20 个步骤。按原始 XPlane 的 `device_duration_ps` 和显式步骤编号计算 60 个样本的合并中位数。每个变体左右各运行一次原版基线。耗时降幅为 `1 − 变体 p50 / 左右基线 p50 的算术平均`。正值表示耗时缩短。表中计时单位均为 µs。

| 组别 | 方案 | 左基线 | 右基线 | 变体 p50 | 耗时降幅 |
|---|---|---:|---:|---:|---:|
| GQA D256 | merge2 | 91.984 | 92.029 | 95.309 | −3.59% |
| GQA D256 | **heads4** | 92.029 | 91.981 | **86.109** | **+6.41%** |
| GQA D256 | Q128 | 91.981 | 92.026 | 113.924 | −23.83% |
| MLA Decode | B2048 | 785.837 | 785.909 | 711.163 | +9.51% |
| MLA Decode | 缓存别名 | 785.909 | 785.826 | 555.636 | +29.30% |
| MLA Decode | 双缓冲 | 785.826 | 786.012 | 564.948 | +28.12% |
| MLA Decode | **缓存别名 + B2048** | 786.012 | 785.891 | **481.674** | **+38.71%** |
| MLA Decode | 双缓冲 + B2048 | 785.891 | 786.093 | 536.781 | +31.71% |
| MLA Decode | 新行广播 | 786.093 | 786.048 | 782.486 | +0.46% |
| MLA Forward | **A09 tri256** | 47.350 | 47.324 | **44.140** | **+6.75%** |
| MLA Forward | A09 qpanel4 | 47.324 | 47.351 | 49.496 | −4.56% |

## 结果如何使用

- **Decode** 的缓存别名、双缓冲与 B2048 三项单独复测都重现了[首轮](tpu-round-01-1074.md)的改善方向。本轮缓存别名配 B2048 比单用缓存别名再低 13.31%，双缓冲配 B2048 比单用双缓冲再低 4.99%。这两项是同轮不同变体间的描述性比较。优化前后 HLO 均确认缓存别名方案在第二个 Mosaic 调用上声明输出 1 与输入 3 别名。13 次 Decode 的完整 160 MiB 缓存输出均与参考字节一致。计时涵盖 prepare 和 attention 两次 Mosaic 调用。
- **GQA** 的 `q_compute_heads` 从 2 调到 4 后在 D256 组内最快，实际输入头数还保持 32/8。原 YAML 的 Q256、KV256 和 merge4 保持不变。
- **MLA Forward** 的 tri256 在 A09 分支按 256 列处理因果前缀，保留全长输入。5 次实测的全局和每 512 token 分段相对 L2 最大值为 0.002779，阈值为 0.02。
- 本轮每个变体只有一次独立调用。建议下一轮在原 YAML 和冻结输入上交替复测三组最快方案。Decode 同时保留单用缓存别名作为对照，便于判断增大分块带来的额外收益。保留现有默认值，本轮没有提交第三轮作业。

## 验证与复现

[执行计划](superpowers/plans/2026-12-14-yaml-round02.md) · [原始配置与摘要](../.artifacts/tpu-campaign-20261214/round-02/yaml-locks.json) · [CPU 预检](../.artifacts/tpu-campaign-20261214/round-02/admission.json) · [布局检查](../.artifacts/tpu-campaign-20261214/round-02/layout/summary.json)

14 个方案先通过全尺寸 CPU interpret 与 TPU lowering，再通过官方 CLI 上传 277,824,213 字节输入 ZIP，申请单卡运行。21 个 Mosaic 模块额外通过离线 v6 布局检查。运行端为 Python 3.11.15、JAX/jaxlib 0.8.1、libtpu 0.0.30，单进程、单设备 `TPU v6 lite`。

远端完整 ZIP 为 2,332,310,131 字节，已在共享盘回读校验。3,050 个不兼容的编译输出文件名均保留映射。本地下载 10 个复核分片，共 83,109,622 字节，核对每个分片、整包、CRC、原始清单和文件摘要。用已上传的冻结输入重建相同 SHA-256 的输入归档，按清单恢复 33 个内容重复的输出张量。75 个原始 XPlane 窗口在本地复算得到 1,500 个合格设备样本。完整编译器 dump 保留在远端，未整包下载。

[平台终态](../.artifacts/tpu-campaign-20261214/round-02/state/job-status.json) · [发布回执](../.artifacts/tpu-campaign-20261214/round-02/state/publication_manifest.json) · [逐次复核](../.artifacts/tpu-campaign-20261214/round-02/evidence/report.md) · [原始样本解析](../.artifacts/tpu-campaign-20261214/round-02/evidence/report.json) · [Decode 缓存和 HLO](../.artifacts/tpu-campaign-20261214/round-02/evidence/decode-abi.json)

[三组候选复现包](../.artifacts/tpu-campaign-20261214/round-02/rsi-r02-1126-replay.zip) 包含两个源码补丁、三个原始 YAML、配置覆盖和复核结果。已在隔离副本验证补丁应用后的源码哈希和配置加载结果。[完整实验输入 ZIP](../.artifacts/tpu-campaign-20261214/round-02/state/rsi-four-1214-r02-yaml.zip) 另含全部 14 个方案、输入、参考输出和启动程序。
