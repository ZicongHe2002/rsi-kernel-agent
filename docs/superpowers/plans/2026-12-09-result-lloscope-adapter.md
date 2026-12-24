# Result → LLOscope 离线适配实施方案

## Context

用户要求直接做适配：实验已有 result 与 LLO 后，交给当前 LLOscope 分析，不重新编译。LLOscope 已更新到 d9f4c33（0.3.1），但 RSI 适配器只接受 0.2.0，当前只保存 JSON。此次仅扩展已有离线诊断路径，不实施 PallasKernels 通用 runner、硬件采集或优化循环。

## 方案

复用 `profiler/lloscope_adapter.py` 的 snapshot_dump、镜像、load/diff、摘要验证，复用 `workflow/diagnostics.py` 的身份绑定、追加式 marker、幂等与冷重放。

- 支持经过验收的 0.2.0 与 0.3.1/schema3；新输出明确 adapter_revision=2。旧 revision1 的请求摘要、归一化和重放保持原规则，不把当前版本常量代入旧记录。
- load 后在镜像仍存在时生成 HTML，归档 raw JSON、静态摘要、HTML 和渲染状态。渲染失败不丢掉可用静态结果；缺 SDK/空 LLO/部分 LLO 如实报告。新生产者指纹包含 HTML/JS/CSS 资源，不能只记录 Python 文件。
- 归档已有 `manifest.modules[trace].cycle_tool`，校验引用的 JAXPR 路径/摘要。独立列为 whole_entry/model_predicted；缺值不填零、不分摊给单 call、不生成性能或加速结论。load 不调用 cycle SDK，不需要安装 JAX、cycle-analyzer 或 libtpu。
- `import_result_llo(store, result_id, spec, dump_dir, *, key)` 校验已保存 workflow_result 与 import binding 的 Task/Run/candidate/Context，调用已有导入，追加独立关联 marker；不改原 result、best、预算或执行状态，不因为 result 存在就声称外部 dump 是实测 executable。
- `llo-import` 增加可选 `--result` 与 `--output-dir`。后者把已归档 JSON/HTML 导出到新目录，禁止覆盖已有目录；独立导出 API 可在无 SDK、原 dump 已删除时使用。原命令无新参数仍可用。

## 文件与测试

- 修改 `src/rsi_kernel_agent/profiler/lloscope_adapter.py`、`workflow/diagnostics.py`，新增结果关联/导出模块 `workflow/llo_results.py`，最小修改 `workflow/__main__.py`。
- 新增 `tests/test_lloscope_result_adapter.py`，必要时补充既有诊断测试。先验证新版接受、revision1 冷重放、循环估算不冒充实测、Viewer HTML、result 绑定、导出不覆盖、无编译/网络、失败/缺件保存的红灯，再最小实现。
- 测试两个真实已安装 SDK 环境及无 SDK 环境；运行诊断回归、CLI/smoke 和项目完整 core 套件。已知历史工件缺失如实报告，不造文件或改 skip。
- 更新 `docs/baseline-diagnostics.md` 和当前通用接口方案，将已完成适配与尚未实施 runner/采集分开。

## 当前实现与验收记录

已实现既有 result/dump 的显式后处理，不包含 Controller 自动回调或缺失 LLO 的采集。使用入口见 [Baseline 诊断文档](../../baseline-diagnostics.md:111)。

- 初版新增 13 项测试完成红绿验证；审查后新增 4 项边界/回归用例，总计 17 项。两版 SDK 合计覆盖全部用例。
- 修复后安装版 0.3.1 环境：诊断＋适配共 98 项，96 通过、2 跳过（旧 SDK 专属、Windows symlink 权限各 1）。
- 修复后原 0.2.0 环境：98 项，87 通过、11 跳过（10 项明确需要 0.3.1，另 1 项 symlink 权限）；原环境未升级。
- Smoke：88 项，87 通过、1 项 symlink 权限跳过。
- 安装 wheel 后在仓库外调用 CLI，并在无 SDK 独立进程冷导出，HTML 字节一致。示例与日志见 `.artifacts/lloscope-update-2026-12-09/`，输入明确为测试 fixture，不是 TPU 结果。
- 用原验收环境中未修改的已安装 revision-1 RSI＋0.2.0 SDK 生成真实旧版归档，再由新版源码＋无 SDK 进程冷重放：import、comparison、diagnostic bundle 与原 payload 全等，同 key 重试返回原记录。旧归档仅导出已有 JSON，不伪造 Viewer HTML。
- 指定独立审查返回的 3 项适配缺陷已先补红灯复现并修复，修复记录见 `.artifacts/lloscope-update-2026-12-09/independent-review.md`；没有声称完成第二轮独立复查。
- 修复前完整核心回归：869 项，845 通过、23 跳过、1 失败，1185.439 秒，exit 1；唯一失败为下述现有研究回归。
- 修复后完整核心回归已结束：948 项，26 条 failure、19 条 error、41 项 skip，1655.331 秒，exit 1；failure/error 含子测试，不能直接相减推算通过数。共享工作区已增加其他会话的 PK/Kernel Memory 测试；44 条 PK 报错记录发生在缺 PyYAML 的隔离解释器下，另 1 条为现有研究重放失败。LLOscope 适配没有失败，源码摘要与修复后固定值一致。
- 不安装依赖、不改 PK 源码，显式指定已有 PyYAML 6.0.4 的项目解释器重跑 `test_pk_ingress`：38 通过、0 跳过，18.348 秒，exit 0。此重跑不把前述完整回归改记为通过。
- 全量回归的 41 项 skip：Kernel Memory 可选包未安装 36 项、Windows symlink 权限 3 项、0.2.0 专属 1 项、Debian 启动文件不在 Windows 环境 1 项。Kernel Memory 未覆盖项留给其负责工作验收。
- 另跑研究输入/回归 19 项：18 通过、1 失败。`test_repeated_rounds_do_not_revalidate_ancestors_exponentially` 的基础输入读取为 17 次，超过上限 12；在无 SDK 环境以及换回原已安装、未修改的诊断模块时均同样失败，属于现有研究模块问题，未修改该模块或测试阈值。证据：`research-with-sdk.log`、`research-preexisting-repro.log`。
- 首次未指定版本的离线 MCP 安装因缓存无 `mcp==2.3.0` wheel 失败；随后读取项目 `requirements-dev.txt`，按其固定 `mcp==1.30.0` 成功离线安装到新隔离环境，没有联网或改变原环境。初次完整回归在原项目环境运行，修复后完整回归在含 SDK 0.3.1 的隔离环境运行。
- 周记录目录缺失，API HTTP 401，未同步；无提交、推送或硬件执行。

## 验收

临时 Store 中已有 result + 合成或随仓 LLO fixture → import/result 关联 → raw/summary/Viewer HTML → 离线导出 → 删除原 dump、禁用 SDK 后重放。比较前后 Run/best/预算与原 result 不变。样例不构成真实 TPU 或真实 cycle 估算验证。无提交/推送、无子模块源码修改。按 AGENTS.md 尝试周记录，权限不足则报告，不绕过。
