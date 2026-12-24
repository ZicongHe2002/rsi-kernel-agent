# TPU v6e 第十轮 · 分母融合验证

本轮在 Job 1419 同一张卡上复测第九轮 Job 1303 保留的方案 A。冻结 gqa_fwd_seq_len_1024.yaml、mla_decode.yaml、mla_fwd_lastest.yaml、29 份 fixture、原始 reference、BF16、seed 0 和 atol=rtol=0.01。B、C 沿用各自 A 的有效 tiling 和调用边界。原版相邻穿插，按 A/B/C/B/A 运行。

## 三项技能的测前审查

- `audit-optimize-kernels` 复查 [第九轮设备结果](../.artifacts/tpu-campaign-20261214/round-09/evidence/report.md) 和 [LLOscope](../.artifacts/tpu-campaign-20261214/round-09/diagnostics/summary.json)。GQA、Decode、Forward 的 A 分别为 84.795、257.888、44.624 µs，主单元静态调度包为 8227、7784、11262。第九轮三项 B 均未稳定改善 1%。本轮检验省去独立归约能否抵消新增矩阵工作。静态计数不代表实测周期，runtime_link 未证实。
- `research-with-evidence` 结合 [研究封存](../.artifacts/tpu-campaign-20261214/web-research/1303/bb6d4767d7458515/summary.json)、本地 17 项 Method、三份 upstream 及 JAX Pallas 的 details 和 matmul 页面。网页的布局及累加示例促使 B 显式对齐，并加入 C 以隔离舍入。网页只提供设计线索，不能证明新颖性或加速。各组 research.json 的 web_archives 记录可回读的知识库 ID、revision 及内容 SHA-256。
- `verify-math-and-numerics` 令 p 为可见键的移位指数，遮蔽项为零。按列线性有 p[V,1] = [pV,Σp]，Forward 使用转置等价式。B 在 V 右侧复制 128 个常数列，复用同一轮 BF16 概率、FP32 点积，外部只保留原宽度。C 将相同 BF16 概率再转回 FP32 独立求和，保留原 PV。两者都改变了 A 的 FP32 分母，须检查逐元素容差。Decode 每段均以 exp(m_old−m_new) 缩放旧分子、分母，保留空行保护、原地追加一次及完整 160 MiB cache。Forward 保留 A09 安全检查、tri256、固定 shift 和全局及 512 窗相对 L2 ≤0.02。

GQA B2/Hq32/Hkv8/S1024/D256、Decode B8/H16/S16384/Dv512、Forward B2/H8/S1024/Dv128。额外 128 列按 2×128×面板配对数计算，B 分别增加 9,663,676,416、536,870,912、2,684,354,560 次源级浮点操作，单列代数下界仅为上述数值的 1/128。编译器可能折叠冗余列。C 保留独立归约。小规模 2400 组及全量 NumPy 18,939,904 个输出元素已通过。完整尺寸代理使用稳定行最大值，真实分块、A09 shift 与实际舍入另由 Pallas 和设备核验。

CPU、TPU lowering、布局、完整缓存或调用数有任一失败均停止上传。设备要求 33 次调用、99 个原始窗口、1980 个样本、44 个 LLOscope 单元及 176 份 pass，缺失则不升格。A、B 两次复测区间不重叠且平均时延下降至少 1% 才建议复测确认，C 只测一次。结果写入本地 Memory 后恢复验证，不自动发布赢家。
## 提交前本地回放

- [第十轮正式计划](../.artifacts/tpu-campaign-20261214/round-10/plan.json) 的 `round-skills.json` 已通过三项技能检查，计划哈希为 `e4c3522dfeea7ca5e1a25392c8bcb3918185dedc39d23336fc55b6b47197b8e0`。
- [CPU 与 lowering](../.artifacts/tpu-campaign-20261214/round-10/cpu-summary.log) 为 18/18，[Mosaic 布局](../.artifacts/tpu-campaign-20261214/round-10/layout/summary.json) 为 24/24。完整 ZIP 为 279,858,585 字节，增量包为 4,375,412 字节，两个包都通过回读和 delta roundtrip。
- [测前 Memory 恢复回执](../.artifacts/tpu-campaign-20261214/round-10/history/memory-preflight-receipt.json) 的本地快照 SHA-256 为 `5d64a8fa3067d3ee8faf9ece267b1e99bd59d4991d32c5b7c6f22bfcdc7849ce`，包含第十轮三份研究和 Controller 记录，恢复后的 SQLite integrity、foreign-key 和 artifacts 哈希均通过。这个快照没有新增设备 Run 或反馈。
- [父版本 LLOscope 回放](../.artifacts/tpu-campaign-20261214/round-10/parent-lloscope/summary.json) 使用真实 Job 1303 的 audit ZIP 和 LLOscope 0.3.4 重新解析 33 次调用、44 个单元和 176 份 pass，指标与既有记录一致，`runtime_link` 保持 `unverified`。
- [本轮本地 AOT 汇总](../.artifacts/tpu-campaign-20261214/round-10/aot-lloscope/summary.json) 对 18 个候选的 24 个调用单元完成 v6e:1x1 compile-only 编译，并用 LLOscope 0.3.4 解析 96 份 pass。每个报告的状态为 `parsed`，HTML、raw report 和 normalized summary 都已保存到内容寻址对象库。第十轮 fold-B Decode attention 的静态调度包为 9625，而第九轮父版本同单元为 7784，这个差异说明静态结果不能替代真机计时。
- [本轮 AOT/LLOscope Memory 回执](../.artifacts/tpu-campaign-20261214/round-10/history/memory-aot-receipt.json) 已将三组 Decision、三份快照和 108 个本轮内容寻址证据引用写入本地 ExperimentStore，其中包含全部 LLOscope pass、raw report 和 summary。临时恢复库通过 SQLite integrity、foreign-key、快照记录、原始证据摘要和 79,063,013 字节内容寻址产物的重新读取校验，`recovery_artifacts_verified` 为 `true`。这部分是本地静态证据持久化，尚未创建 device Run，也没有发布 winner。
- 提交前的离线回归为 200 passed、3 skipped、57 subtests passed。此时只验证了测前材料。

## Job 1419 已提交

SkyPilot 已登录。旧流程被拦在 Method1 的服务地址校验，原因是 Tools 登录会把账号和密码放进连接地址。本次保留地址校验，用进程生命周期内的匿名内存文件单独提供认证信息。已核对 Job 1303 身份，队列未发现同名或其他活跃的 RSI 作业。指定分支的本地版本为 `1aaeff0`，队列查询使用该版本。上传与提交使用包含 `skypilot-job upload`、共享池路由和 `run` 的已锁定 Tools 客户端 `20c921e`。

[上传回执](../.artifacts/tpu-campaign-20261214/round-10/state/delta-upload.json) 记录了第二轮共享基包和本轮增量包。仅传输 4,375,412 字节，设备端按 [任务 YAML](../.artifacts/tpu-campaign-20261214/round-10/state/rsi-four-1216-r10-yaml.yaml) 还原完整 ZIP 并验证 SHA-256。[提交回执](../.artifacts/tpu-campaign-20261214/round-10/state/submission.json) 对应 `shared-v6e`、单卡 `tpu-v6e-1`、非 Spot。独立的 [本地回放](../.artifacts/tpu-campaign-20261214/round-10/host-replay.json) 已复算三组源码、29 份固定文件和 18,939,904 个输出元素，超差为零。当前设备进度以 [作业状态](../.artifacts/tpu-campaign-20261214/round-10/state/job-status.json) 和 [监控记录](../.artifacts/tpu-campaign-20261214/round-10/watch.log) 为准。

## 第十轮测后验收与组件回写

Job 1419 已完成，状态为 `SUCCEEDED`。独立验收读取并重放了 33 次完整调用、99 个原始 XPlane 窗口和 1,980 个设备样本。11 份 MLA Decode 完整缓存均为 160 MiB，缓存与 HLO alias 检查通过。原始输入恢复、图边界、数值检查和调用身份均通过。

### 设备结果

A 是上一轮保留的方案，B 是本轮分母融合，C 是 BF16 分母舍入对照。表中的 A、B 为两次重复的完整调用 Device p50 算术平均，C 为一次诊断调用。原版均值使用本轮六次穿插基线。

| Kernel | 本轮原版均值 µs | A 均值 µs | B 均值 µs | C µs | B 相对 A | 结论 |
|---|---:|---:|---:|---:|---:|---|
| GQA Forward D256 | 93.008438 | 84.568438 | 94.100313 | 85.008125 | -11.271% | 保留 A |
| MLA Decode | 785.867917 | 257.959375 | 262.486875 | 258.278125 | -1.755% | 保留 A |
| MLA Forward | 47.369792 | 43.958125 | 43.636875 | 45.053750 | +0.731% | B 方向未达到 1% 门槛 |

本轮没有确认 winner。MLA Forward 的 B 方向虽然重复测量一致，但平均改善只有 0.731%，低于预设的 1% 门槛。`runtime_link` 保持 `unverified`，LLOscope 的静态调度信息没有被当作真实周期。

### LLOscope 与 Memory

- 真机 LLOscope 覆盖 44 个编译单元和 176 份 pass。
- GQA 主调用的 A、B、C 调度包为 8,227、9,529、8,304，VMEM spill 为 6,975、5,104、6,292。
- MLA Decode attention 主调用的 A、B、C 调度包为 7,784、8,059、7,801，VMEM spill 为 3,831、3,751、3,856。前文的 9,625 是本地 AOT fold-B 结果，不是真机 Job 1419 的结果。
- MLA Forward 主调用的 A、B、C 调度包为 11,262、11,092、11,757，VMEM spill 为 6,067、6,423、6,457。
- 本轮 Memory 反馈产生 3 个 snapshot。恢复回执包含 323 个 Run、177 个 Candidate、1,048 个 Decision、338 个 Evidence 和 2,484 个内容寻址 artifacts，SQLite integrity、foreign-key 和恢复后证据读取均通过。

静态证据显示 GQA 和 Decode 的 B 方案增加了调度工作，和设备结果一致。MLA Forward 的静态包略少，但 spill 增加，且真实收益不足以过入围门槛。

### Knowledge Search、Method 和数学链路

每个 kernel 的测后研究均读取 12 份本地知识库文档和 3 份外部资料。外部正文已保存到 `knowledge-site/content/RSI/Sources/`，研究文件中的 revision、正文 SHA-256 和引用区间均通过回读校验。三组继续使用 17 项 Method 索引，本轮重新提取 GQA、Decode、Forward 各 2、2、3 项已绑定 Method。

每组 Analyzer 产生 10 个候选、11 次成本计算和 800 个数值检查，失败数为 0。数学模型明确记录了 128 个对齐常数列带来的额外点积成本。按源级运算量，GQA、Decode、Forward 的额外点积分别为 9,663,676,416、536,870,912、2,684,354,560。该模型同时标注了 padding、DMA 重叠、编译器分配和实际同步成本未被静态模型覆盖。

测后 Controller 的结果是三组均为 `selected=null` 和 `cpu=no_reviewed_option`。原因不是 Knowledge Search 没有命中，而是本轮 10 个候选中，有可执行模板的候选都已经在历史 Job 或本轮 Job 1419 测过，其余候选只有研究描述，尚未有对应的安全源码模板。因此系统没有把未实现的候选自动送入 TPU。

### 最终回放与测试

- [独立设备验收报告](../.artifacts/tpu-campaign-20261214/round-10/evidence/report.md)
- [设备比较与 Memory 反馈](../.artifacts/tpu-campaign-20261214/round-10/evidence/comparison.json)
- [独立计时复算](../.artifacts/tpu-campaign-20261214/round-10/evidence/timings-audit.json)
- [真机 LLOscope 汇总](../.artifacts/tpu-campaign-20261214/round-10/diagnostics/summary.json)
- [Memory 恢复回执](../.artifacts/tpu-campaign-20261214/round-10/history/memory-1419-receipt.json)
- [测后网页研究摘要](../.artifacts/tpu-campaign-20261214/web-research/1419/5974401b95522a2e/summary.json)
- [第十轮结构化回放](../.artifacts/tpu-campaign-20261214/round-10/integration.json)

工作流回归为 155 passed、29 skipped、30 个子测试通过，运行器专项为 19 passed。扩展组件回归为 180 passed、4 skipped、35 个子测试通过。宿主机全量测试日志中仍有 7 个失败，它们都来自该宿主环境缺少 JAX，专用 JAX 环境中的运行器专项已通过。

## 下一步方案优化边界

下一轮若要继续自主发现新方法，需要先补齐 `tpu_discovery.py` 中研究候选到安全源码模板的映射，至少覆盖当前显示为 `template_available=false` 的单轴和组合候选。实现后必须重新经过 CPU 数值门、TPU lowering、Mosaic 布局、最新编译证据绑定和本地 Memory 预演，再允许 RSI Controller 生成上传候选。本轮没有擅自启动第十一轮。
