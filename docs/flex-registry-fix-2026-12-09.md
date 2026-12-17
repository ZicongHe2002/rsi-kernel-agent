# Flex registry 修复与验收记录

2026-12-09。在四kernel接口核对时发现两个既存绑定问题，未启动TPU测试。

## 原因及红灯

1. `reference_functions()`沿用未配置的`flex_attention_reference`，默认`causal=False`且默认scale；但当前config的kernel/trace使用`causal=True`。新增手算数据验证prefix mean与noncausal mean不同，并用可手算softmax数据核对显式scale。`flex-red.log`：2 failed，30 deselected，2.19s，均为数值断言失败而非依赖缺失。
2. `make_inputs()`输出3个数组，trace描述含另外4个None位置，现有`prepare_entry()`严格pytree校验会拒绝。`flex-trace-red.log`：1 failed，32 deselected，0.94s。失败为真实输入结构不匹配。

## 最小修复

- config-bound `reference_functions()`用原reference的partial绑定causal与scale；原reference数学代码、容差、输入recipe不改。
- 内部`_flex_attention_fwd_pallas`的4个可选参数默认None；默认registry trace只传原3数组。仍是同一个原inner JIT入口，公共调用仍可显式传入全部参数；没有外移数值操作或改Pallas计算体。
- 说明更新于`PallasKernels/docs/kernels/flex_attention.md`。

## 验收

- 仅参考绑定修复后原Flex模块：32 passed / 27.00s，`flex-green.log`，源/测试身份前后一致。
- trace修复前CPU lowering：`flex-trace-before.hlo.txt`，SHA-256 `03b69073351532e74b3307ad024a8b8336d3024d1e115aa477710275a80addc8`。
- trace修复前后CPU lowering完整HLO字节一致（同上SHA），参数pytree从7个位置改为3个数组，编译出的张量操作没有变化。
- 最终Flex与相关registry/device binding模块：**176 passed / 122.58s / exit0**，`flex-final-green.log`；源码/测试/工具身份前后一致。唯一warning为既有GQA backward interpret模式提示，不能当成TPU性能验证。
- 限定独立复核确认原三项回归、MHA/GQA/MQA输入/图、实际golden生成；同时发现新绑定需与trace一样将非None的scale转为float：YAML的`5e-1`会被解析为string，原wrapper能lower但新reference抛TypeError。已补永久参数化回归：红灯1 failed/1 passed（1.47s），最小非None转换后2 passed（1.38s）；正在交回同一审查者定向关闭。
- scale边界修复后再次运行同三模块：**177 passed / 115.32s / exit0**，`flex-reviewed-green.log`；检查文件前后未变，唯一warning仍为既有interpret提示。此前176项日志保留，不混作最终版本。
- 同一审查者以实际YAML文件独立复核scale修复：缺省/null/0/0.5/5e-1/"0.5"/"0"分别覆盖causal真假，14组bound reference及实际golden文件通过；6对public/trace CPU lowering与2项永久回归通过，exit0，限定P2关闭。证据`reviewer-flex-boundary-VGLA71/scale-fix-recheck.log`。未发现本修复范围内剩余阻断项。
- 从Pallas项目根目录按`.github/workflows/ruff.toml`运行ruff lint通过。格式检查仅发现本工作树由Git `core.autocrlf=true`产生的CRLF；对HEAD与当前文本使用formatter stdout逐字节比较，除换行为LF外均无格式变化。待全CPU运行结束后仅归一这3个已改Python文件，避免验证中改变文件身份。
- PallasKernels完整CPU套件已启动，结果尚待返回；实际结果返回前不写通过。

所有证据位于`.artifacts/pk-cpu-validation-20261209/`。CPU/Pallas interpret与TPU lowering不等于实际TPU编译、正确性或性能。未提交Git、未申请设备。
