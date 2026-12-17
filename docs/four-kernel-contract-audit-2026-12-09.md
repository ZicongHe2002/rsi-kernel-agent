# 四 kernel 执行前合同核对

2026-12-09。只记录源代码与当前配置可确认的内容；没有真实kernel输出、设备计时或优化收益。

## 固定基线配置

各配置均使用原seed=0、单设备、BF16和atol=rtol=0.01；实际输入字节尚待在独立参考进程中生成并冻结，不能仅以seed相同认定输入相同。

| Kernel | 当前配置shape | 公共输入及必需输出 | 原入口call边界 |
|---|---|---|---|
| GQA fwd | B2/Hq32/Hkv8/S1024/D128 | Q/K/V → O[B,Hq,S,D]，output_only | resident配置；CPU jaxpr确认1 call，TPU验收未做 |
| MLA fwd | B1/H16/S4096/Rq1536/Rkv512/Dn128/Dr64/Dv128 | 7个原始输入 → O[B,H,S,Dv]，output_only | 单Pallas入口；`assume_a09_safe=true`需要输入域检查 |
| MLA decode | B8/H16/N16384/L512/R64 | Q[B,H,576]、new[B,576]、cache[B,N,640]、lengths[B] → O[B,H,512]及完整cache[B,N,640] | **2个Pallas call：prepare+attention**，不满足要求的单call资格 |
| Flex Attention | B1/H2/Q256/KV256/D128 | Q/K/V → O，causal=true，scale=1/sqrt(128) | CPU trace确认1 call，TPU验收未做 |

## 已定位的问题与处理原则

- Flex的legacy registry参考漏绑config的causal与scale已由两项手算CPU回归复现：原本输出noncausal均值3而非前缀均值；scale案例原输出0.66796875而非0.73046875。最小绑定修复后原32项Flex模块通过（27.00s）。原数学reference函数、数值门槛不更改；整体CPU回归与独立复核尚待完成。
- Flex原trace有7个参数（4个None），make_inputs只有3个数组，现有运行时`prepare_entry`会拒绝pytree不一致。已补红灯测试，把4个可选参数设置None默认值，registry保持3个原数组；修复前后完整CPU lowering HLO字节一致（SHA-256 `03b69073351532e74b3307ad024a8b8336d3024d1e115aa477710275a80addc8`），没有移出或改写Pallas计算体。最终Flex与相关registry/device binding模块在审查scale边界修复后177项通过（115.32s），限定独立复核关闭；Pallas完整CPU套件正在运行。
- MLA decode不能静默切换dense、仅计attention、删掉prepare或cache输出来声称单call。建议先把原两call作为未获单call资格的完整语义对照，并实现同ABI的单call融合版本；只有其完整输出与固定参考、图边界、数值资格通过后，才能作为单call优化系列的基线。原两call与新单call分开标识，不混淆历史比较组。
- MLA fwd的A09需在固定输入域内核对post-BF16投影范数、logit bound及V有限性；不能由小随机输入的来源或旧案例推断全域安全。
- 对前三个目标还追踪了实际public wrapper：GQA fwd外层仅jit与一个Pallas call；MLA fwd外层是custom_vjp、memory-space约束与一个Pallas call；MLA decode仍是jit与两个Pallas call。该检查同样没有运行候选或证明TPU编译。
- 所有candidate只消费冻结的输入/参考字节，禁止候选重跑可修改的输入生成器替代固定样本。

## 执行桥缺口（未实现）

- RSI现有真实backend标识仅`colab.v1`，现有`mla_runner`仅支持旧contiguous MLA decode；method1不能伪装为Colab。
- 需要显式`method1.v1`协议接入原request/receipt、预算、Controller和Evaluator，保留旧协议重放，不新增第二Store或第二Controller。
- 设备/工具链必须在托管job内实际观察，再建立不可变Context；不能本地猜设备指纹后补写。
- 同一method1 job内串行完成本轮已准入目标，输出写`TPU_OUTPUT_DIR`；包含原始输入、独立参考、候选输出、验证器身份、各阶段receipt、HLO/Mosaic/LLO、原始profile、计时样本和哈希清单。
- 编译dump在运行时同一编译中开启并绑定executable；CPU AOT dump另标来源，不能充当同一次实际运行的编译证明。
- host同步时延、XPlane device program/custom-call duration、硬件counter cycles分开。当前parser提供device_duration_ps，不提供逐调用真实cycles；无可用counter时cycles=null，不能用LLOscope估值替代。
- 三个计时窗口，每窗口warmup5、20个device样本；诊断profile与正式计时是否同范围、是否有profiling开销分别说明。Top候选再按skill做交替配对确认。
- 通过已有Memory完整快照接口保存成功/失败记录；下一轮显式冻结Memory generation和query结果及准确过滤条件。不同Context的旧记录仅作提示，不作当轮加速比分母。
- 分析阶段只生成MD/候选清单/ZIP；执行阶段再处理可验证的candidate，不执行分析文本中的命令。

## 环境和边界

分析skill已实际读取并通过3项本地工具smoke、21项包内哈希核对。method1客户端固定Tools commit `a81fcf67052d12b299fa5bb1131c8e396e1781ca`，Windows SkyPilot0.14.3导入失败；WSL同版本安装及客户端接口自检通过。已打开交互登录终端，但未确认登录成功；没有提交任务，密码不进入文件、日志或命令。

四个默认配置均通过实际`eval_shape`、jaxpr追踪和CPU侧TPU lowering，输入pytree/shape/dtype与参考输出描述匹配。jaxpr的Pallas call数依次为1/1/2/1。结果在`.artifacts/four-kernel-readiness-20261209/cpu-contract-traces/report.json`；这是符号结构和lowering检查，尚无候选数值执行、真实TPU编译/外层完整图审核或计时资格。

此文为合同核对，不是已实现或已批准的新执行桥计划。下一阶段实施需要保持这些边界并给出TDD接口级验收。
