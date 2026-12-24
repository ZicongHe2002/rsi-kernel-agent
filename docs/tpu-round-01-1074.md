# 首轮四个 kernel 实测与复核

2026 年 12 月 14 日，单卡 TPU v6e，method1。全部测量来自 Job 1074。Job 1097 仅在共享池主机的 CPU 上复核既有数据，没有追加 kernel 测量。

## 结论

17 个方案全部执行，30 次数值和计算图检查全部通过。25 次调用具有合格设备计时，形成 11 组相邻基线对照。4 个变体比前后两次基线都快。Flex 没有合格的设备基线，四项完整有效反馈轮次仍未达成。

每个合格调用取 3 个窗口、每窗 20 个 `device_duration_ps` 的合并中位数。两侧基线各自取中位数，再取算术平均。耗时降低比例为 `1 − 变体中位数 / 两侧基线均值`。正值表示耗时缩短。每个变体仅测一次独立调用，结论用于筛选复测对象。

| kernel | 变体 | 左、右基线 µs | 变体 p50 µs | 耗时降低 |
|---|---|---:|---:|---:|
| GQA Forward | `resident-q256` | 78.922、78.911 | 71.257 | **+9.71%** |
| GQA Forward | `streaming-kv512` | 78.911、78.914 | 121.564 | -54.05% |
| GQA Forward | `resident-heads2` | 78.914、78.856 | 82.846 | -5.02% |
| GQA Forward | `streaming-kv512-q256` | 78.856、78.938 | 109.019 | -38.18% |
| MLA Decode | `b512` | 785.801、785.808 | 981.056 | -24.85% |
| MLA Decode | `b2048` | 785.808、785.795 | 711.015 | **+9.52%** |
| MLA Decode | `cache-alias` | 785.795、785.693 | 555.564 | **+29.29%** |
| MLA Decode | `double-buffer` | 785.693、785.705 | 564.786 | **+28.12%** |
| MLA Forward | `a09-qkv512` | 47.398、47.390 | 76.593 | -61.61% |
| MLA Forward | `online-baseline` | 47.390、47.401 | 60.019 | -26.63% |
| MLA Forward | `a09-g2` | 47.401、47.431 | 51.651 | -8.93% |
| Flex Attention | `k512` | 不合格 | — | — |
| Flex Attention | `fused-state` | 不合格 | — | — |

## 正确性与计时

- 按原始输入和参考输出独立复算，MLA Decode 的 9 次缓存输出均逐字节相等。MLA Forward 的全局与每 512 个 token 分段相对 L2 误差最大值为 0.00291369，小于 0.02。全部调用都通过优化前后的公开 HLO 检查。
- 本地核对了 180 份结果 JSON 和 90 份原始 XPlane 文件的 SHA-256，再从原始 XPlane 解析出 75 个合格窗口，共 1,500 个合格设备样本，与远端复核逐样本一致。
- Flex 的 3 次基线和 2 次变体均通过数值与图检查。15 个窗口各有 20 个主机步骤与 20 个设备程序事件。所有 300 个设备事件的消费者关联键在主机侧都缺少匹配的生产者，导致 `step_num` 为空。不能按事件顺序补编号。

## 失败与恢复

- Job 1074 在北京时间 16:46:33 开始，17:01:17 完成计算，17:07:34 以 `FAILED` 结束。原始 ZIP 的 20,780 个文件中有 3,755 个 `dump_jf` 文件名包含平台不允许的字符，例如 `<late-finalization>`。它们影响了 30 次调用的归档。
- Job 1097 把与原始发布回执一致的 ZIP 复制到私有盘，复算整包 SHA-256，重建清单并核对每次调用的原始清单。共验证 23,320 条文件记录，其中包括输入 tar 的 2,540 个逻辑成员。保留原始任务的失败状态和原发布清单缺失的事实。
- 已用全部真实路径重放修复，3,755 个路径可安全改名且保留原名映射。重放使用测试内容，实际 TPU 新包仍需在下次测量验证。

## 下一轮建议

先复测 Decode 的 `cache-alias`、`double-buffer`、`b2048` 和 GQA 的 `resident-q256`，各自与原始基线交替。MLA Forward 保留 A09 基线。Flex 先单独验证 XPlane 关联，再安排性能对比。

## 本机证据

- [逐调用复核](../.artifacts/tpu-campaign-20261214/verify-1074/evidence/report.md) · [完整分析 JSON](../.artifacts/tpu-campaign-20261214/verify-1074/evidence/report.json) · [本地复算](../.artifacts/tpu-campaign-20261214/verify-1074/local-replay.json)
- [原始发布回执](../.artifacts/tpu-campaign-20261214/round-01-shared/publication_manifest.json) · [复核回执](../.artifacts/tpu-campaign-20261214/verify-1074/evidence/audit.json) · [Flex 关联诊断](../.artifacts/tpu-campaign-20261214/verify-1074/flex-context.json)
- 首轮输入 ZIP SHA-256 为 `1d2df68707a0ed998f6f6eb1d1a6db7991522ea7a2156f0b227233461888adbf`。
- 首轮结果 ZIP SHA-256 为 `e9116c754923dd2cdfbda7d9d622c9a62696a64b9ca4b05e3d2389d63b87cd95`。
