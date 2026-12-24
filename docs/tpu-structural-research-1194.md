# Job 1194 之后的结构搜索、推导与编译证据

2026-12-15 · 单设备 v6e · `tools/tpu_campaign.py --insights`

三份 YAML、29 个冻结文件、设备数量和默认实现均保留。Controller 从第五轮归档选出了三个值得继续实现的方案。三个方案的 NumPy 实现都在原始输入上通过了数值检查。新方案尚无 Pallas 编译和 TPU 性能结果。该入口只写独立的离线研究记录。

[本次汇总](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/summary.json) · [两次回放核对](../.artifacts/tpu-campaign-20261214/research/1194/replay-check.json) · [原始设备报告](tpu-integrated-round-05.md)

## 研究选择

| 工作负载 | 第五轮观察 | 优先研究的改法 | 全量 CPU 相对 L2 |
| --- | --- | --- | ---: |
| GQA D256 | 复测均值 84.6594 和 84.6516 µs，差 0.0092% | 保留 Heads4 Q128 对照。将因果区域拆成稠密前缀与逐行可见的对角部分，分别计算再合并 | 0.00213714 |
| MLA Decode | B4096 两次均值 258.0278 µs，B8192 单次 262.1400 µs | 保留 B4096。分段累积 QK，在得到权重后分段重读 V。B8192 仍需复测 | 0.00165829 |
| MLA Forward | 复测均值 44.2716 和 44.2428 µs，区间重叠。HLO 对参数 2、3 有直接复制 | 保留 tri256 对照。将内容点积与位置点积分开，尝试沿输入原布局消费位置编码 | 0.00215125 |

对照按源码摘要和完整配置分组。每次调用只计一个 p50。当前策略设置了 1% 的实用差异门槛，复测范围重叠或差异不足时保留原对照。只测一次的探索项可触发补测。该规则不提供显著性检验，也不更新 best。

**Decode 的反例**。在相同源码下，B4096 到 B8192 的最大循环次数由 4 降到 2，attention 调用在优化 HLO 中的 `used_scoped_memory_configs` 空间 1 区域从 20,926,464 增至 41,992,192 字节，观察到的延迟增加 1.594%。因此系统优先检查临时数据的生存期。该关联不能确定变慢的原因。特征分段的理想单块工作集由 5 MiB 减至 2.5 MiB，但重读全部 V 可能增加 128 MiB 逻辑读取。实际流量和同步成本待测。

## 三项改动

### 自主发现

[搜索代码](../src/rsi_kernel_agent/workflow/tpu_discovery.py)读取源代码语法、输入几何、复测结果和 HLO。系统检查五种可组合的操作，包括键分区树归并、增广 V 合并分母、分段累积特征并重读 V、分离位置点积、拆分因果前缀与对角。它按当前证据枚举单操作和可组合的双操作，过滤缺少条件的机制并排序。替换 HLO 的复制或内存信息会改变可选方案和排序。排名只用于确定实验优先级。

本地知识检索分别读取 11、12、12 份资料，按固定版本重新提取 2、2、3 个相关章节。判重覆盖 17 条 Method 和 GQA、Decode、Forward 各 25、34、25 个历史候选源码记录。匹配精确机制签名或检测到历史近似描述时，系统降低其探索优先级。三个内核共生成 6、6、9 份研究方案，跨内核去重后有 12 种变换组合。旧库中有些方法缺少结构签名，文本检索也可能漏掉同义表述。**21 份研究方案仍是待审假说，未向正式库新增 Method**。查重使用已有 `validate_method_review`，缺少正式准入时不生成执行任务。

### 数学与数值

[代数检查器](../src/rsi_kernel_agent/profiler/attention.py)从每行可见的键集合出发，使用状态 $(m,Z,N)$，其中 $Z=\sum_i e^{s_i-m}$，$N=\sum_i e^{s_i-m}V_i$。合并两个不相交的区间时取共同最大值 $m$，将每个区间的分母与分子同时乘以 $e^{m_j-m}$ 后求和。最终取 $N/Z$。空分区跳过，整行无可见键、非有限分数和浮点位级一致性均在结论范围外。

- GQA 将第 $i$ 行的可见区间拆成 $[0,a)$ 和 $[a,i]$，其中 $a$ 是当前查询块起点。理想情况下少算 4,161,536 个被掩码的位置，额外引入归并。实际编译可能补齐这些位置。
- Decode 利用内积按特征分区可加和、输出列可拼接的性质。缓存更新独立于重读，只执行一次。
- Forward 利用 $[q,r]\cdot[k,t]=q\cdot k+r\cdot t$。需在缩放和指数之前合并。能否消除两个复制要复查新实现的 HLO。

每份方案检查 91 种小规模分区的索引覆盖和重数，再进行 80 组独立 FP64 对照、FP32 运算与 BF16 权重舍入检查。共 1,680 组，FP32 最大绝对误差 8.28e-8 以内，BF16 权重舍入试算最大绝对误差 0.001404 以内。刻意将分母加一的负对照全部被检出。检查范围有限，未声称形式证明。

[全量 CPU 实现](../src/rsi_kernel_agent/profiler/attention_cpu.py)另行验证排名最高且审查通过的方案。三份原始输入共 18,939,904 个输出元素，按原 `atol=rtol=0.01` 比较，超差为零。Decode 的 167,772,160 字节缓存逐字节一致。当前只为表中的三种单操作提供全量检查，若首选组合暂缺实现或检查失败，Controller 会保留研究记录并撤回推荐。

### 编译证据与决策

[证据读取](../src/rsi_kernel_agent/workflow/tpu_compiler.py)以同工作负载最新的 Method1 Job 为准，校验 ExperimentStore 固定的报告、归档与成员摘要、运行身份、配置、源码、环境、优化 HLO 的 Mosaic 程序体和原始 XPlane 文件。此次核对 33 次调用和 99 个窗口，计时来自既有合格报告。替换为第四轮归档、缺失调用、篡改源码摘要、修改计时、移除最新任务五种情况均被拒绝，见[负例记录](../.artifacts/tpu-campaign-20261214/research/negative-bindings.json)。

[Controller 研究入口](../src/rsi_kernel_agent/workflow/tpu_research.py)向 Analyzer 提供当前调用的编译 Profile 和计时。Analyzer 按可验证字段记录观察，并用 [attention 成本模型](../src/rsi_kernel_agent/profiler/models.py)重算原方案与各变换，共 24 次。每个方案关联推导、数值、有限精度和成本审查，最终回读封存的研究稿与独立数据库备份。

当前使用 Job 1194 的优化 HLO。精简包缺少完整 LLO 编译 pass，未引用第一轮 Job 1074 的调度报告。完整归档约 2.78 GB，接口未按 Range 返回所需片段，本次已中止整包下载。[新版打包器](../tools/tpu_method1_launcher.py)在 256 MiB 的未压缩预算内保留完整的四文件 pass 组。用第五轮清单推演可保留 176 个文件，覆盖 33 次调用。新打包器还需在后续设备任务上验证。

## 查证与复跑

| 内核 | 计算与来源 | 编译与决策 | 全量 CPU |
| --- | --- | --- | --- |
| GQA | [搜索](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/gqa_fwd/search.json) · [方案与推导](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/gqa_fwd/options.json) | [HLO](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/gqa_fwd/decision.json) · [Analyzer](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/gqa_fwd/analyzer.json) | [回执](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/gqa_fwd/cpu.json) |
| Decode | [搜索](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_decode/search.json) · [方案与推导](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_decode/options.json) | [HLO](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_decode/decision.json) · [Analyzer](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_decode/analyzer.json) | [回执](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_decode/cpu.json) |
| Forward | [搜索](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_fwd/search.json) · [方案与推导](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_fwd/options.json) | [HLO](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_fwd/decision.json) · [Analyzer](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_fwd/analyzer.json) | [回执](../.artifacts/tpu-campaign-20261214/research/1194/f6f45e47e25eacae/mla_fwd/cpu.json) |

在本机 WSL 项目根目录运行，依赖现有知识库、Store 备份、审计包及冻结输入。入口不会申请设备。原第五轮提交与审查脚本保留以供复核。

```bash
OPENBLAS_NUM_THREADS=2 ~/.cache/rsi-campaign-20261214/host/bin/python -B tools/tpu_campaign.py --insights
~/.cache/rsi-campaign-20261214/host/bin/python -B tools/tpu_campaign.py --verify
```

[最新研究版本](../.artifacts/tpu-campaign-20261214/research/1194/latest.json)只在三个内核均完成且恢复检查通过后更新。两次独立回放的快照 ID 和清单摘要可不同，21 个假说摘要、方案、成本、数值检查、CPU 回执和优先级均相同。原第五轮复核也通过了 29 个冻结文件、18 项 CPU 记录、24 个布局模块和提交 ZIP 校验。[定向回归记录](../.artifacts/tpu-campaign-20261214/research/regression.xml)覆盖 172 个测试与 73 个子测试。
