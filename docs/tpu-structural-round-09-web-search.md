# TPU v6e 第九轮 · 网页检索与组合优化

2026-12-16（上海时间） · Job 1303 · 单芯片 `tpu-v6e-1` · 非 Spot · `SUCCEEDED`

**三个 kernel 都保留原对照 A。** 33 次设备调用全部通过图、精度和计时核验。GQA 和 MLA Forward 的主要新方案分别慢了 2.73% 和 14.07%。MLA Decode 只快了 0.019%，没有达到 1% 的替换门槛。第九轮已回写 Memory，未启动第十轮。

[整体验收与网页引用计数](../.artifacts/tpu-campaign-20261214/round-09/integration.json) · [33 次设备明细](../.artifacts/tpu-campaign-20261214/round-09/evidence/report.md) · [对照和重复值](../.artifacts/tpu-campaign-20261214/round-09/evidence/comparison.json) · [第六至八轮](tpu-structural-rounds-06-08.md)

## 哪个方案快

每个内核按原版、A、原版、B、原版、C、原版、B、原版、A、原版执行。每次取三个 XPlane 窗口共 60 个设备样本的中位数。表中原版取六次调用的均值，A 和 B 各取两次调用的均值，C 只测一次。所有时间单位均为 µs。正的变化表示耗时增加。

| Kernel | 本轮原版 | A 旧方案 | B 主要变体 | C 探索变体 | B 相对 A | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| GQA Forward | 94.152 | **84.795** | 87.111 | 88.941 | +2.730% | 两次 A 均更快 |
| MLA Decode | 785.694 | **257.888** | 257.839 | 258.402 | −0.019% | 差异太小，保留 A |
| MLA Forward | 47.725 | **44.624** | 50.900 | 50.958 | +14.066% | 两次 A 均更快 |

筛选要求重复区间不重叠，均值至少改善 1%。Decode 的 A 两次为 257.910625、257.866250 µs，B 为 257.855000、257.823750 µs。区间分开，但均值只差 0.049063 µs，Analyzer 给出 `inconclusive_retest`。C 缺少独立复测。三组 `winner_confirmed` 均为 `false`。

把两次 A 分别与前后相邻原版的中点比较，再对降幅求平均，GQA、Decode、Forward 的时延分别低 9.94%、67.18%、6.48%。这些优势来自已有实现。本轮实测保留值折合 **0.084795、0.257888、0.044624 ms**。本轮设备报告未提供统一口径的全调用有效 FLOPs 与 MFU，以下逻辑运算数只用于解释方案。

## 输入与上机前的方案

Controller 从 [Job 1231 的封存研究](../.artifacts/tpu-campaign-20261214/round-09-dry-run/research/1dcc0413f625fa97/summary.json) 读取实测和编译证据，生成[三组候选](../.artifacts/tpu-campaign-20261214/round-09/controller-variants.json)。[YAML 锁定记录](../.artifacts/tpu-campaign-20261214/round-09/yaml-locks.json)和 [29 份冻结文件哈希](../.artifacts/tpu-campaign-20261214/round-09/fixture-hashes.json)均通过核对。三组继续使用 BF16、seed 0、`atol=rtol=0.01`，仅在隔离目录写入变体。

| Kernel 与输入 | 组合与数学依据 | B 与 C 的区别 |
| --- | --- | --- |
| `gqa_fwd_seq_len_1024.yaml`，B2/Hq32/Hkv8/S1024/D256 | `base2-peel`。利用 `exp(x) = 2^(x log₂e)`。只拆最后 128 个 query，前缀与对角段以 896 为界，用共同最大值合并权重。 | B 对减去最大值后的差值做换底，C 在求最大值之前缩放。 |
| `mla_decode.yaml`，B8/H16/S16384 | `base2-normalize`。在完整分母 `Z > 0` 时用 `N × (1/Z)`，每头复用倒数。保留空长度保护、一次追加、缓存别名和完整输出。 | B 缩放差值，C 在在线最大值更新前缩放分数。 |
| `mla_fwd_lastest.yaml`，B2/H8/S1024 | `normalize-panel`。A09 固定平移下，每个 256 列面板裁掉因果不可见的键，做局部归约，分母完整后复用倒数。 | B 在转置前缩放，C 在转置后缩放。 |

## 编译结果怎样解释时延

[LLOscope 清单](../.artifacts/tpu-campaign-20261214/round-09/diagnostics/summary.json)按主计算单元统计。Decode 的 prepare 单独核验。下表三个数依次为 A、B、C。

| Kernel | 静态调度包数 | 静态 VMEM spill 条目 | HLO 报告的最大作用域分配（字节） |
| --- | ---: | ---: | ---: |
| GQA Forward | 8,227 / 8,540 / 8,683 | 6,975 / 7,103 / 7,908 | 20,959,232 / 21,573,632 / 21,479,424 |
| MLA Decode | 7,784 / 7,715 / 7,826 | 3,831 / 3,832 / 3,832 | 20,926,464 / 20,926,464 / 20,922,368 |
| MLA Forward | 11,262 / 14,115 / 14,042 | 6,067 / 4,599 / 5,061 | 24,758,272 / 24,909,824 / 24,909,824 |

- **GQA** 的模型按理想逐行裁剪计算可省工作量。实际模板保留对齐后的掩码，只拆末面板。B 增加了 313 个静态调度包和 614,400 字节分配。后续应按实际面板边界估算，并计入额外合并。
- **Decode** 的模型将逻辑除法从 65,536 项减到 128 项。B 的主计算减少 69 个调度包，分配大小未变，实测改善不到 0.05 µs。继续调整指数写法的收益证据很弱。更有价值的验证是分开测量 prepare 与 attention，并检查缓存数据搬运。
- **Forward** 的模型减少 6,291,456 个指数项和 2,080,768 个逻辑除法项。B 的静态 spill 条目少了 1,468，调度包却增加 2,853，入口复制仍为参数 3、2。优先检查面板拆分引入的重复归约与调度，再决定是否继续缩窄面板。

三组 `runtime_link=unverified`。每份清单能追溯到本轮调用的归档与哈希，静态清单和实际运行的二进制之间仍缺少逐一绑定证据。上面的解释用于提出可检验的原因，实际快慢以设备时间为准。

## 网页检索实际做了什么

**上机前**每组读取了 12 份本地文档和同样的 3 页 JAX 官方文档，分别涉及矩阵乘法、TPU 内核写法和流水线。Bing RSS 没有提供通过筛选的来源。三组组合源自已有数学规则和 Pallas 模板，网页为来源比对、风险提示和 Analyzer 引用提供材料。

**测后**在同一份 Job 1303 归档上加入 OpenAlex 搜索与 arXiv 摘要。每个内核保留 12 份本地读取，另取两页 JAX 文档和一篇对应机制的摘要。第一版 GQA 读到的通用推理论文没有被候选引用。将查询收窄到分组查询注意力的推理成本后，5 个候选引用了相关摘要。[初版复盘](../.artifacts/tpu-campaign-20261214/web-research/1303/189e1aabc96f94ce/summary.json)和[最终复盘](../.artifacts/tpu-campaign-20261214/web-research/1303/973fcd2eb45a3ef7/summary.json)分别保存。测后论文没有影响已经上机的源码。

| 测后报告 | 去重返回 URL | 完整读取 / 被引用 URL | 引用论文摘要的候选 | 摘要与风险检查 |
| --- | ---: | ---: | ---: | --- |
| [GQA](../.artifacts/tpu-campaign-20261214/web-research/1303/973fcd2eb45a3ef7/gqa_fwd/research.json) | 29 | 3 / 3 | 5 / 10 | arXiv 2503.09579，核对 query 与 KV 的分组及因果分块 |
| [Decode](../.artifacts/tpu-campaign-20261214/web-research/1303/973fcd2eb45a3ef7/mla_decode/research.json) | 28 | 3 / 3 | 7 / 10 | arXiv 2506.02523，核对 latent attention 归一化、缓存与带宽假设 |
| [Forward](../.artifacts/tpu-campaign-20261214/web-research/1303/973fcd2eb45a3ef7/mla_fwd/research.json) | 30 | 3 / 3 | 9 / 10 | arXiv 2307.08691，核对面板任务划分及同步 |

`abstract` 仅表示摘要已完整读取。`extracted_text` 指抽取的网页文本。`search.request_log` 可查看查询、引擎和响应摘要，`search.documents` 保存正文与哈希。`options[].web_evidence` 记录匹配的字符范围和风险，`analyzer.proposal.research[方案 ID].source_refs` 保存来源引用。验收脚本重新检查搜索与读取记录、正文哈希、引用身份、风险和区间。匹配关键词不能证明论文中的方案适用于当前硬件，也不能证明新颖性或性能。

## 组件与验证记录

| 环节 | 已核实的结果 |
| --- | --- |
| Knowledge Search、Method Extraction 与准入 | 每组检索同一份 17 条 Method 索引，按原文分别重提取 2、2、3 条来源方法。三组均完成审查，`global_relation=unknown`，未新增正式 Method。 |
| Mathematical Research、成本模型与 Analyzer | 测前和最终测后各审查 30 个候选，各完成 33 次成本计算和 2,400 组数值检查，FP32 和 BF16 舍入代理均无失败。各组有独立负对照。 |
| RSI Controller、CPU 与 lowering | 三组优先方案通过完整尺寸对照。[18 项 CPU 和 lowering](../.artifacts/tpu-campaign-20261214/round-09/admission.json)全部通过，[24 个 Mosaic 模块](../.artifacts/tpu-campaign-20261214/round-09/layout/summary.json)布局通过。12 个不同 lowering，另有 6 个完全相同的重复项。 |
| 自动上传与独立复现 | [增量重建](../.artifacts/tpu-campaign-20261214/round-09/delta.log)用 4,383,679 字节增量恢复 279,906,752 字节完整 ZIP，共 3,809 个文件。[独立回放](../.artifacts/tpu-campaign-20261214/round-09/host-replay.json)逐字节复现 6 份变体，三组共 18,939,904 个输出元素无超差。 |
| TPU、LLOscope 与反馈 | 33 次调用、99 个原始 XPlane 窗口、1,980 个设备样本均通过复算。[11 份完整 Decode 缓存](../.artifacts/tpu-campaign-20261214/round-09/evidence/decode-abi.json)每份 160 MiB，逐字节一致。LLOscope 覆盖 44 个编译单元、176 份编译文件。 |
| ExperimentStore 与 Memory | [恢复回执](../.artifacts/tpu-campaign-20261214/round-09/history/memory-1303-receipt.json)确认 3 个反馈快照，累计 159 个候选和 290 次运行。研究副本恢复后已回放 Analyzer 草稿。 |
| 回归测试 | [研究与工作流](../.artifacts/tpu-campaign-20261214/round-09/component-tests-final.log)通过 210 项及 54 个子测试，[运行器](../.artifacts/tpu-campaign-20261214/round-09/runner-tests-final.log)通过 19 项。 |

## 如何启用和复查

通用 Knowledge Search 默认离线。`--web` 会将查询文件中的词发送给公共搜索服务，请只放可公开的技术关键词。项目的 TPU 入口用固定的公开查询映射，仅对机制类请求启用网页搜索。定向请求留在本地。外部服务失败时保留可用的本地结果，并在 `availability` 和日志中标记。正文读取限受信 HTTPS 域名，外部文字不执行。

在仓库根目录，使用已安装项目和 MCP 依赖的 Python 环境。将下面两项公开查询保存为 `queries.json`。

```json
["grouped query attention inference cost", "JAX Pallas TPU matrix multiplication pipelining details"]
```

```bash
python -m rsi_kernel_agent.workflow knowledge-search --website knowledge-site --queries queries.json --max-reads 6 --web
```

[真实 CLI 对照](../.artifacts/tpu-campaign-20261214/round-09/cli-verification.json)中，去掉 `--web` 读取 6 份本地文档，外部请求为 0。启用后读取 4 份本地文档、1 份摘要和 1 份网页正文。在线结果可能变化。以下命令从本地归档复核本轮，无需联网、上传或申请 TPU。

```bash
python -B tools/tpu_structural_verify.py 9
python -B tools/tpu_structural_replay.py 9
```

[网页提供器](../src/rsi_kernel_agent/web_search.py) · [检索调度](../src/rsi_kernel_agent/scoped_discovery.py) · [公开查询](../src/rsi_kernel_agent/workflow/tpu_research.py) · [候选与风险匹配](../src/rsi_kernel_agent/workflow/tpu_discovery.py) · [验收脚本](../tools/tpu_structural_verify.py) · [回归用例](../tests/test_web_search.py)

## 下一步为什么先停在第九轮

三个内核各有 10 个已审查的方案，其中各有 4 个具备可执行模板，已分别在 Job 1211、1218、1231、1303 测过。其余每组 6 个方案仍需实现并验证。测后 `selected=null` 与 `no_untried_supported_rewrite` 表示没有现成且未测的方案。建议先补充一项能改变实际数据搬运或归约方式的实现，核对输入、数值和 lowering 差异，再决定是否值得启动新一轮。
