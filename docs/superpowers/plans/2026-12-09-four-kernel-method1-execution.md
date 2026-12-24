# 四 kernel / method1 执行桥实施方案

> **状态：设计草案，尚未实施或提交TPU任务。** 用户已要求先修复软件、验证接口，再使用method1反复运行四kernel优化；此方案补齐当前真实执行链的必要缺口。按Native方式在主会话依次实施，先红后绿，完成后一次限定独立审查。不创建提交或推送，不并行修改共享协议。

**Goal:** 用现有唯一ExperimentStore、Controller和Evaluator承载method1托管任务，使四个kernel的baseline、分析、候选执行、LLOscope和Memory成为可重放的同一条证据链。

**Architecture:** 保留已完成的PK元数据接口，新增显式四kernel执行合同及runner；为原真实request/receipt协议新增`method1.v1`，旧`colab.v1`和synthetic原样重放。method1仅承担已固定任务的传输与排队，job内先实际观察设备再创建Context，然后由原Controller串行驱动本轮计划；本轮结束回收结果并停止提交，离线分析后才构建下一轮。

**Tech Stack:** RSI Python>=3.12、固定JAX0.8.1、PK原loader/get_kernel/CPU reference、Linux TPU运行时、Tools固定commit的method1客户端、已有LLOscope0.3.1/Kernel Memory接口；本地CPU验证与实际TPU测量分开。

**Spec:** [用户范围](../../four-kernel-validation-2026-12-09.md)、[实际合同核对](../../four-kernel-contract-audit-2026-12-09.md)、`audit-optimize-kernels/SKILL.md`。

## 全局约束

- 不修改基准shape、dtype、atol/rtol=0.01、原输入/参考字节与输出语义；不把seed当输入身份。
- 保留完整public call和独立single-call资格；原MLA decode两call未获single-call资格，不改成dense或删cache。
- 同TPU串行执行；每轮完成后停止排队，分析阶段只输出MD/候选清单/ZIP。
- 未知Job ID、丢失intent、下载不完整、配置或设备漂移均阻断，不自动重投或晋升。
- host、device program、custom-call、真实counter cycles分别保存。无真实counter就null，不能用估计或频率反推实测。
- 实际执行环境观察后再固定Context；其他Context历史仅作提示，同卡相邻控制组才作分母。
- 工作目录是白名单构造的新副本，不上传整个工作区、凭证、笔记或无关制品。只写本任务`TPU_OUTPUT_DIR`。
- 参考/输入/数值validator独立且不可由candidate改写；只在已验证scope内比较或晋升。
- 登录由用户在可信终端交互完成；不读取保存凭据、不把密码写入脚本/日志/命令。

## 审查重点

- 每条stage receipt均绑定实际kernel、输入hash、candidate/parent/Context、process及编译来源；改一个字段必须拒绝。
- queue与远端worker状态丢失不能被解释为从未执行；相同提交key不重复创建job。
- 固定参考进程与candidate代码隔离，原始输出可独立复算；报告自称passed不等于独立检查。
- 不同call粒度和不同Context不能合并排名；LLOscope估值不能覆盖原始device时间/真实cycles。
- Memory快照更新后旧研究仍读取原generation，失败实验不能丢失或混作确认收益。

## Task 1：四kernel执行合同与CPU输入桥

**文件**：新增`src/rsi_kernel_agent/workflow/pallaskernels_execution.py`、`tests/test_pk_execution_contract.py`；只修复实际确认的PK registry绑定错误，保留`pallaskernels_input.py`元数据语义。

**接口**：
- 消费`select_pk_config()`和`freeze_pk_selection()`结果，原config-bound runner。
- `prepare_pk_contract(artifacts, frozen_input, *, oracle_spec, input_manifest, output_spec, boundary_spec) -> dict`：只校验、归档，不产生Run或性能结论。
- `read_pk_contract(artifacts, contract_ref) -> dict`：验证闭包并冷读。

- [ ] 红灯：缺少input字节、错shape/dtype、调低门槛、错输出/参考、误把named trace算single call、候选改变fixed配置都拒绝；None结构与tensor ABI分开校验。
- [ ] 固定四个当前默认配置的公共ABI、原reference路径、output_only/full cache要求、允许的tiling字段。允许算法源码变化但不改problem/config语义。
- [ ] CPU subprocess只生成/冻结参考输入和golden，记录完整文件/数组身份；真实TPU能力仍unknown。候选只能读取这些固定字节。
- [ ] 实际CPU运行四个runner的输入生成、参考、TPU lowering；记录未执行TPU。对MLA fwd检查A09声明条件；不通过时阻断而不自动改语义。
- [ ] 对目标registry/CPU验证回归及项目全套；报告真实失败/skip。

## Task 2：同ABI的MLA decode单call准入版本

**文件**：`PallasKernels/pallas_kernels/kernels/mla_decode.py`、对应registry和CPU/TPU测试、`docs/kernels/`计算流程说明；在独立候选副本实施，不覆盖原两call对照。

**接口**：保留四原始输入及attention+完整独立cache输出，零/负/越界长度规则和opaque tail逐字节语义不变。

- [ ] 红灯：原两call不能获single-call资格；补充完整cache、输入不可变、zero/boundary/opaque-tail及固定shape/精度测试。
- [ ] 将原prepare的padding/broadcast长度处理内联到同一个Pallas调用，不挪到计时外；保留逐块cache完整写回、mask与FP32在线状态语义。
- [ ] CPU reference/interpret可用时验收，CPU lowering核对单call且无外移数值操作。实际TPU编译/数值通过前状态保持unqualified。
- [ ] 首次设备批次同时记录原两call完整语义对照与新的单call准入尝试；不把两者伪装为同一固定call合同。单call资格失败不开始该kernel的性能候选迭代，但继续其他独立目标并保留失败。

## Task 3：原执行协议接入method1

**文件**：修改`workflow/execution.py`、`real_protocol.py`、`colab_worker.py`及`profiler/progress.py/tools.py`的显式backend识别；新增`workflow/method1.py`、`tests/test_method1_protocol.py`、`tests/test_method1_backend.py`。不另写Controller、Evaluator或Store。

**接口**：
- `execution_contract()`与`make_request()`从真实Context选择已支持的backend，旧默认`colab.v1`不变。
- `Method1Backend`实现原candidate-stage lookup/submit/poll接口，消费固定intent与job身份；本轮已在一个托管job内，backend不得再次申请机器。
- worker复用原durable spool、process绑定、阶段日志和内容寻址制品；显式backend参数，不伪称Colab。

- [ ] 红灯：旧colab/synthetic字节不变，新method1请求/receipt严格互绑；未知backend、跨job、跨process、错输入hash、错编译/参考全部拒绝。
- [ ] 红灯：远端不通、丢失spool、已提交未知结果返回unknown；same-key重复不重执行，局部失败不触发benchmark或best。
- [ ] 托管入口先取得真实runtime fingerprint与单v6e设备，再创建不可变Context及原Controller预算；用户未指定资源变更不降级/扩容。远端只写本轮明确分配的Task/Run事实，主机等待结果期间不并发修改相同事实；回收验证后导入同一事件序列，不从summary重建另一套结果。失败/中断保留远端intent与完整stage前缀。
- [ ] 复用已有Stage/Evidence/Evaluation路径，新增backend显式支持与协议测试。预算按实际尝试计入，失败也留存。

## Task 4：四kernel runner、测量与编译归档

**文件**：新增`workflow/pk_runner.py`、`workflow/method1_job.py`及对应测试；复用PK的设备绑定/profile解析与RSI原raw receipt验证器，不复制旧MLA专用runner。

**接口**：`pk_runner.CandidateRun`保持现有worker工厂签名和generate→compile→correctness→benchmark→profile顺序；`method1_job.run_round(spec_path, output_root)`只执行输入中有限的一轮。

- [ ] 红灯：runner只支持四个明确目标；生成输入与oracle分离，加载candidate时的源码/配置/输入身份不符立即失败。
- [ ] fresh process中设置实际编译dump，再import JAX；归档StableHLO、before/compiled HLO、Mosaic、实际LLO、executable与call范围。CPU AOT和另一次诊断编译不得标为same executable。
- [ ] 正确性保存原输入/参考/实际输出，可离线独立复算；保留BF16、mask、cache等不同输出判定。数值或图审核失败后不正式计时。
- [ ] 三窗口、各5 warmup+20样本；保存原始时间范围与单位、显式window/pair ID，host和XPlane device值分列；真实cycles没有采集接口时null并说明。
- [ ] 串行运行一个kernel和一个candidate进程；本轮结束后终止设备工作，不自动生成下一批。job结果写入`TPU_OUTPUT_DIR`并关闭文件后生成manifest。
- [ ] 本地使用真实CPU协议测试/明确synthetic设备替身验证故障路径；这不算TPU实测。

## Task 5：结果导入、LLOscope、Memory与下一轮研究

**文件**：新增`workflow/pk_round.py`、`workflow/research_history.py`及测试；在现有`workflow/research.py`/`profiler/research.py`增加显式可选历史输入版本，不修改v1旧存档。

**接口**：
- `import_method1_round(store, directory, *, submission_ref, key) -> dict`：完整清单/原receipt验证后导入原workflow事实，幂等重试不改旧结果。
- `freeze_research_history(store, root, *, kernel_id, algorithm_id, shape_id, context_id, generation_id, key) -> Decision`：固定query结果与generation闭包，供新版本research spec显式引用。

- [ ] 红灯：缺文件、hash错、重复run、跨Context计时、错误call范围拒绝；失败结果能导入但不能晋升。
- [ ] 实际调用`import_result_llo()`与原diagnostic接口，解析/HTML失败保留原LLO及明确缺证；SDK cycles仍model_predicted。
- [ ] 完整union快照publish KM；读取exact Context与独立mismatch hints，归档过滤条件及所有分页，不凭“最近一次”选parent。
- [ ] 新research历史版本冷读只用归档；Memory最新指针改变、文件删改、失败旧记录均覆盖测试。导入数据仍标imported_unverified，需回指RSI已验证receipt。
- [ ] 合成端到端两轮测试证明第二轮真实消费第一轮成功/失败历史；同时断言没有未准入candidate或隐式网络提交。
- [ ] 研究draft保持不可执行：宿主把已审查机制与source draft送入原`begin_preparation`/`seal_preparation_route`及独立CPU checks，再做runtime delta、design、Publication/Intake。新增handoff只绑定research draft与原preparation ID，不能把research结果直接改成Publication或自动跳过检查。

## Task 6：首轮TPU与反复优化

**文件**：每轮独立工作副本、task YAML、上传清单及`report.md`/`plan.json`/`candidates.csv`/ZIP，存于新的`.artifacts/`轮次目录，不覆盖旧结果。

- [ ] 软门禁全部完成后审阅真实YAML的resources/setup/run/workdir/file_mounts与上传清单；限定按需单v6e，客户端固定commit，用户交互登录。
- [ ] method1显式提交本轮YAML，默认等待日志，记录真实Job ID；模糊结果先核对queue/logs而非再提交。
- [ ] 收集结果、逐接口导入验证，停止排队。按analysis skill的PLAN模式生成完整证据分析、理论下界、多method候选及验证/停止条件，不在分析阶段改代码或跑实验。
- [ ] 候选分离实现/数学审查/设备执行，优先单因素。前三个及MLA decode获资格后均迭代；失败/无收益保存。Top2–3至少5组交替配对复测，有预算限制则明确降级而非确认收益。
- [ ] 用户喊停、无可证伪候选、身份/正确性/测量门禁失败时停止新提交；已有结果仍归档分析。

## 验收与当前未完成项

完成标准不是“有4份log”，而是四个目标的独立数值/图资格、原始计时、真实编译证据、LLOscope及Memory可重放，下一轮能引用前轮；每个缺项明确阻断相应结论。

当前研究深度修复已限定复核关闭，38项研究测试通过，带依赖的接口/检索286通过2跳过；完整RSI all的core/site/auxiliary均exit0（1372通过/102跳过）。Flex参考/trace绑定修复后最终177项相关回归通过，限定审查关闭，完整CPU套件运行中；WSL method1客户端安装/接口自检通过，已打开交互登录但成功尚未确认，尚无设备结果。以上新增执行桥任务均未勾选，不能作为已实现功能报告。
