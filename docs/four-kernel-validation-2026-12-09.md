# 用户授权的四 kernel 多轮验收（2026-12-09）

## 已明确的范围

- 先修复软件缺陷，验证三个外部接口及内部组件，再判断是否能进入真实kernel验证；失败继续定位修复，不把失败转换成通过。
- 外部接口为PallasKernels、LLOscope、Kernel Memory；保持现有RSI事实与证据链，不另建Controller或第二权威result。
- 目标为GQA forward、MLA forward、MLA decode、Flex Attention，替代此前“两个kernel各两轮”的试验规模。
- 使用用户指定的 `IS-Model-Framework/Tools` 的 `feat/tpu-job-submission` 分支、method1托管任务；不切到method2或独立集群，不运行默认示例。
- 每轮设备测试结束后先停止排队，读取结果、检查正确性和测量、分析多种method，再在确有下一轮候选时提交下一次TPU任务；不预排无限队列、不并发占用同一TPU。
- 输入shape、dtype、数值门槛、单Pallas call边界固定；允许经检查的tiling、算法、数据布局和调度变化。算法等价性、有限精度、CPU/TPU正确性、实测性能分别验证。
- 分析阶段生成MD、候选实验清单、ZIP；分析本身不修改kernel或启动实验，执行阶段再消费经核对的候选。
- 参考成功与失败历史，保留无收益和失败结果；用户喊停即停止新实验提交。无可行方案、身份/正确性/测量不可信时不强行凑轮次。
- 不提交或推送Git，不上传凭证、无关文件或整个脏工作区；代码与结果上传需逐清单界定。

## 当前实际核查

- 首次调用`audit-optimize-kernels`曾返回Unknown skill。后续已在项目根目录实际找到`audit-optimize-kernels/`，已读取`SKILL.md`、合同及执行约束，按该目录的实际内容使用；尚未安装进全局技能目录，不声称slash命令已注册。README声明它是由历史报告重建的可移植版，案例参数/收益不是本轮事实。
- method1官方分支可经已登录的GitHub CLI只读访问。后续已按精确commit `a81fcf67052d12b299fa5bb1131c8e396e1781ca`重新下载到新的隔离输入目录 `.artifacts/tpu-method1-input-a81fcf6-20261209/`，校验API blob SHA-1及本地SHA-256；最初按分支名获取的副本保留但不作为后续执行依据。未登录TPU服务、未执行提交命令。
- WSL Ubuntu可运行，Python3.12.3、git可用，可访问 `/mnt/d/rsi-kernel-agent`。Windows独立环境已安装SkyPilot0.14.3，但导入因缺少Unix的`resource`模块失败；不把安装完成当客户端可用。WSL独立venv相同版本安装成功，`make_authenticated_request`和`InfraInfo.from_str`兼容性自检通过，未联系TPU服务或提交任务。用户登录另行交互进行，不改主项目默认环境。
- 分支README默认按需单卡v6e共享池，每台机器同一时刻一个任务，结果写`TPU_OUTPUT_DIR`。精确commit客户端先以YAML资源调用`/tpu/validate`，根据服务端返回的pool和规格提交；不是最初旧副本中固定的`shared-v6e`实现。实际资源支持和权限仍需登录后核对，不能据README推断实时容量。
- 用户截图含登录敏感信息；不复制到文档、代码、命令、输出或制品。按既有TPU skill要求由用户在可信终端交互登录，不读取保存的凭据。
- 分析skill包的21项SHA-256与自带清单一致；已审阅四个工具源码，help入口可用，3项本地smoke通过。它们检验统计/归档/候选清单，不替代数值或设备验收。
- RSI三个接口及检索组件在显式准备依赖的环境中联合执行288项：286通过、2跳过，exit0；跳过为Windows符号链接权限、LLOscope0.2.0专属测试。SDK为0.3.1，KM显式从已批准本地源码加载，PK元数据解释器使用主项目PyYAML；受检查源码运行前后未变。完整RSI all也已完成：core891通过/101跳过、site98通过/1跳过、auxiliary383通过，全部exit0，受检182个Python文件身份一致。它不包含嵌套PallasKernels的全CPU套件。
- 四份基础配置均存在且声明单设备、BF16、atol/rtol=1e-2：`gqa_fwd.yaml`、`mla_fwd.yaml`、`mla_decode.yaml`、`flex_attention.yaml`。其中MLA decode默认contiguous实际含prepare和attention两个Pallas call；不能将其视为单call基线，也不能静默改成dense或丢弃完整cache输出。
- 四个目标已通过现有PK接口实际select/freeze并校验所有引用字节，每个选择261份源码/配置文件；首份快照存于`.artifacts/four-kernel-readiness-20261209/`，仍明确保留5项unresolved execution字段。该快照早于Flex最后的scale标准化修复，必须在最终源码固定后另建新快照，不覆盖原身份。没有创建Run或假称输入/计时已确认。
- 上传前安全门禁：当前PATH仍找不到历史要求的`file_securities_check`；没有取得allow，不进行代码/结果外发。不能把手工白名单核对当作代替组织要求的正式检查。
- 目前没有提交TPU job，没有Job ID，没有真实kernel测量。

## 阶段门禁

1. **研究修复闭环**：16条历史链接合法、17条新修订零写入拒绝、冷/暖与重试一致；限定独立复核、最终源码身份与回归结果归档。
2. **接口/组件软件验收**：PK选择/冻结、诊断与LLOscope、KM写读、Analyzer/数值审查、Intake/Controller/Oracle证据协议。可选依赖skip与真正运行的验收分别报告。
3. **执行桥设计及环境就绪**：冻结四个目标的精确输入/参考/输出/scope、运行环境、源码/配置、测量协议；确认真实执行不局限于旧MLA runner。补齐缺口后才能提交，不绕过现有gate。
4. **真实baseline**：一次托管任务串行测试经过准入的四个目标；正确性、重复计时、真实cycles（若可采）、运行时IR/编译来源分别记录；禁止模型cycles冒充实测。缺必要材料则停止收益判定。
5. **离线分析**：停止排队，按已读取的本地分析skill读取完整证据包和历史，形成有依据的多method候选、理论下界及差距、检查矩阵和停止条件；输出MD/清单/ZIP。
6. **候选执行与迭代**：冻结独立参考与输入，仅改变批准的候选代码/tiling，先软件/数学/正确性门禁，再下一次TPU提交；结果回写KM、LLOscope诊断，下一轮引用本轮历史。用户停止或证据不足则不提交新任务。

以上记录用户要求及已核查事实，不将缺失的执行桥、登录或TPU结果标为完成。目标合同与已定位差异见[执行前合同核对](four-kernel-contract-audit-2026-12-09.md)；实施方案按实际trace/参考/测量接口细化。
