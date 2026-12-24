# 离线研究修复：最终软件验收

2026-12-09（Asia/Shanghai）。本页仅汇总本次已完成的研究修复与RSI软件验收，不代表四kernel已运行或有性能收益。

## 结论

- 原六项研究审查问题及追加的暖缓存深度问题已在限定独立复核中关闭。
- 新增永久回归有真实红绿证据，未修改原读取阈值、未将失败改为skip。
- 研究38项全部通过，完整RSI `tools/verify.py all`退出0；可选接口另在实际准备依赖的环境中运行。
- 当前可继续四kernel执行前软件工作，**尚不能直接提交优化任务**：通用method1执行桥未实现，MLA decode当前两call与单call要求不同，Pallas CPU全套尚待完成（Flex限定复核已关闭），登录和外发安全检查尚未完成。

## 已完成检查

| 检查 | 实际结果 | 证据目录下文件 |
|---|---|---|
| 研究深度红灯 | 2 tests，5个failure报告（含subtest），exit1 | `depth-red.log` |
| 深度定向绿灯 | 5通过，186.169s，exit0 | `depth-green.log` |
| 完整研究 | 38通过，238.712s，exit0 | `research-depth-green.log` |
| 最终core | 992项：891通过、101跳过，1378.941s，exit0 | `depth-fix/all-regression.log` |
| 最终site | 99项：98通过、1跳过，40.400s，exit0 | 同上 |
| 最终auxiliary | 383全部通过，1659.169s，exit0 | 同上 |
| 三接口与检索，带实际可选依赖 | 288项：286通过、2跳过，217.987s，exit0 | `interfaces-final-v2/regression.log` |
| 最终wheel/独立安装 | 57份Python源码集合及字节一致；仓库外冷重放和旧CLI help通过 | `depth-package/package-verification.json` |

完整all合计1474项，1372通过、102跳过；带依赖验收不是额外不重叠的测试计数，不能相加成“独立覆盖总数”。其两个skip为Windows符号链接权限和LLOscope0.2.0专属测试；SDK0.3.1、KM源码与PK元数据解释器均显式指定。

## 关键修复边界

- 基础manifest保持最初缺证状态，后来修复blob不能改变同一冻结研究输入。
- 数学审查摘要绑定引用观察/计算的实际正文及传递依赖，不仅绑定ID。
- 问题shape/dtype与诊断有效输入描述一致；数值报告的rtol=0绝对误差矛盾被拒绝。
- Publication读侧独立拒绝不可执行研究结果。
- 同步验证只复用本次调用内已经校验的依赖闭包，仍逐manifest检查冻结allow-list/大小；下次顶层调用重新校验字节。
- 历史链初始深度0，上限16链接；冷读、暖缓存和same-key retry一致。第17次修订在artifact put/record append之前拒绝，不产生新制品或Decision。
- 合成深度2读取原为17>12，现为11≤12；语义重放不再指数增长，但完整历史依赖读取仍有额外且随历史增长的开销，不声称所有I/O线性。

独立深度probe检查预热0/8/14/15/16层、失败后的缓存清理、合法第16层及循环拒绝；来源SHA与本地代码核对一致。最终all受检182份Python文件运行前后及结束后再次核对一致。

## 历史输入恢复说明

辅助测试缺失的job JSON及其62字节config已从两份先前静态测试副本恢复。两份源均与2026-11-29/30存档清单SHA/size一致，目标原来不存在，未覆盖既有文件、改测试或写实验Store。

恢复发生在最终all运行期间、该测试执行之前；Python身份不变不等于所有测试输入从启动起不变，恢复时刻和来源单列在`auxiliary-input-restoration.json`。最终原测试实际通过；旧失败日志保留。这只证明恢复字节相同，不认证历史job的TPU执行真实性。

## 证据与未完成项

根目录：`.artifacts/offline-research-validation-2026-12-09/review-closure/`。

- 原始失败、被停止的上一轮all、新最终all各自保留，未覆盖或改写结论。
- 最终wheel SHA-256：`94a9305f986c18dc196bb0275311493958c8b4724fdf25b119b0636496f840df`。
- 主默认环境未安装JAX/KM/SkyPilot；新准备环境隔离保存。没有TPU Job ID或设备计时。
- 周一2026-12-07的知识库周记录同步仍受阻：本地目录不存在，8765笔记API返回401；未绕过认证或创建替代周清单。
- 没有Git提交、推送或合并。

后续范围见[四kernel验收](four-kernel-validation-2026-12-09.md)、[合同核对](four-kernel-contract-audit-2026-12-09.md)和[method1执行桥草案](superpowers/plans/2026-12-09-four-kernel-method1-execution.md)。
