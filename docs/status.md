# 当前状态与验证边界

更新于 2026-12-17（Asia/Shanghai）。下列历史验证结果按原日期和代码版本解读。

## 当前实现

- 已有版本化契约、内容寻址制品、SQLite 实验 Store、Memory 快照和 Knowledge revision。
- 已有逐路线研究、共享进展与指标历史、按需证据、同源 CPU 检查、Runtime 差量复核、Publication/Intake、预算调度与连续 CandidateRun。
- 研究与下一轮启动仍由宿主推进；Controller 消费现有队列，不自主生成下一轮计划。
- 原 Colab 硬件验收覆盖 MLA Decode contiguous BF16 / TPU v6e。新增的 [Method1 工具](tpu-method1.md)可以离线打包、增量上传、恢复和验证回执。在线运行需另行准备授权、客户端和冻结材料。

系统理解见[整体梳理](repository-overview-2026-12-07.md)和[详细架构](rsi-kernel-agent-current-architecture-2026-11-23.md)。安装与验证见[开发指南](development.md)。

## 2026-12-07 最小工程整理

本轮新增包配置、`rsi-workflow` CLI 安装入口、复用现有 MCP 声明的开发依赖，以及 `tools/verify.py` 统一本地验证入口。原模块 CLI、现有目录、实验协议、历史报告与制品身份不变。

已确认：

- 隔离 Python 3.12.13 环境可安装本地包及 `mcp==1.30.0`，wheel 可在独立临时环境安装并加载 CLI。
- 核心包最低版本明确为 Python 3.12：旧 3.10 smoke 实测出现 SQLite 锁处理错误与 Windows junction 防护断言失败。没有改动原核心来兼容旧版本；独立网站的 Python 3.10 要求不变。
- 安装后的 CLI 能在仓库外加载 `--help`，不产生实验文件。
- 新验证脚本 9 项行为测试先红后绿，覆盖缺依赖、缺目录/模块、测试失败、带空格路径、解释器与工作目录选择，以及根目录同名文件遮蔽。独立审查发现的遮蔽问题已复现并用安全路径选项修复。
- 首次无第三方依赖环境 smoke 为 87 项（86 通过、1 项跳过）；新增遮蔽回归后最终 smoke 为 88 项（87 通过、1 项 Windows 符号链接权限跳过），均 exit 0。
- 首次完整回归已结束，整体 exit 1：core 682 项（679 通过、3 跳过），site 83 项（82 通过、1 跳过），auxiliary 383 项（382 通过、1 错误）。唯一错误为 `test_p35_single_tile_diagnostic.SingleTileDiagnosticTests.test_archived_original_job_and_configs_transform_without_store_access`：当前副本缺少 `.artifacts/phase3-2026-11-12/baseline-repair-runtime2-job.json`，该路径也未受 Git 跟踪；单独重跑已复现 FileNotFoundError。没有伪造原文件或把测试改为跳过。
- 上述全量启动早于安全路径修复和第 9 项入口测试，因此不是最终入口版本的冻结全量验证。最终入口源码哈希与冻结记录一致，回归结束后另跑 smoke 为 88 项（87 通过、1 跳过），exit 0。缺失历史输入仍阻止全量通过，未再启动已知会缺证的全量重跑。证据保存在忽略目录 `.artifacts/minimal-organization-2026-12-07/`。
- 独立实现审查已结束，无剩余阻塞发现；这不覆盖上述数据缺失，也不等于全量验收通过。

此前同日整体梳理仅运行代表性核心 224 项（222 通过、2 跳过）和非 MCP 网站 73 项（72 通过、1 跳过），另检查 331 个 Python 文件语法；这些是当时的有限范围验证，详见日期化梳理报告。

**本轮没有执行真实 CPU 候选数值检查、TPU 优化、NPZ/XPlane 原始审计或浏览器交互验收。** 本地测试中的 synthetic/fake 对象不构成硬件证据。

## 2026-12-09 接口与四kernel执行前检查

- 离线研究原六项审查缺陷及随后发现的暖缓存深度问题已完成限定独立复核；38项研究测试通过，深度16可重放、17拒绝且零写入。最终all已完成：core891通过/101跳过、site98通过/1跳过、auxiliary383通过；全部exit0，182个受检Python文件运行前后及结束后身份一致。
- 显式装有LLOscope0.3.1并加载本地KM源码的接口/检索联合验收：288项，286通过、2跳过；无失败，所测源码前后身份一致。PK只完成元数据select/freeze，KM只完成完整快照写读，均不是通用设备执行闭环。
- 历史auxiliary缺失job/config已从两份既存静态测试副本按2026-11-29/30存档SHA/size恢复，原测试模块8项通过。原失败报告保留；恢复不认证旧job的硬件真实性。
- 四个目标的当前默认配置已select/freeze并进行CPU符号shape/trace/lowering核对，Pallas call数为GQA fwd=1、MLA fwd=1、MLA decode=2、Flex=1。默认MLA decode两call不能冒充用户要求的单call资格。
- 实际核对发现Flex registry遗漏causal/scale参考绑定及trace输入结构不匹配，已先红后绿修复最小绑定；相同输入的CPU lowering完整HLO字节不变。Flex和相关registry/device binding回归最终177项通过；限定独立复核关闭。12 月 9 日启动的旧全 CPU 测试已停止，更新源码后重新执行的完整结果见下方 12 月 11 日记录。
- 用户现指定method1、四kernel、多轮“设备测试→停止排队→离线分析→再申请”。分析skill已读取，工具smoke3项通过；WSL SkyPilot0.14.3安装及接口自检通过，交互登录已打开但成功尚未确认。没有TPU Job ID或真实测量。
- 通用四kernel runner、显式method1协议和Memory到下轮研究输入仍待接通；旧真实执行仍只覆盖MLA Decode/Colab。具体边界见[合同核对](four-kernel-contract-audit-2026-12-09.md)和[离线研究指南](offline-research.md)。

## 2026-12-11 仓库同步与 CPU 复验

- 已实际 fetch 五个活动源码仓库并与 `origin/main` 对齐：根仓库 `f69c23bc`、PallasKernels `9a32d215`、LLOscope `f9ffd605`、kernel-memory `6071505b`、cycle-tool `00a2e97a`。其中 PK 快进 4 个提交、LLOscope 快进 5 个提交至 0.3.4；同步前后原有 20 个受跟踪修改文件哈希一致，未跟踪工作保留。LLOscope viewer 子模块按父仓库锁定提交检出。
- Claude/Codex 的 8 个共享开发技能文件 SHA256 一致；项目 `audit-optimize-kernels` 与本机 `tpu-request` 的流程文本可沿用。技能文本不携带工具、登录态或服务权限。
- LLOscope 默认完整测试 798 通过、110 跳过；RSI 已增加 adapter revision 3 支持 0.3.4，兼容专项 39 通过、2 跳过，保留 revision 1/2 原始请求身份和归档重放。默认测试不包含需显式开启的浏览器、AOT 和硬件验证。
- kernel-memory Linux 完整测试 2196 通过、1 跳过；唯一跳过项在补齐其要求的固定解释器路径后独立补测通过。Windows 原完整测试的 41 个平台相关失败保留记录，不把补测伪记为一次全绿完整运行。
- cycle-tool 修复隔离客户端测试夹具的 Markdown 依赖准备后，完整 CPU 测试 1333 通过。产品代码未改；本次更新和验证不恢复已排除的 RSI cycle-tools 集成范围。
- RSI 原完整回归：core 986 通过、2 失败、5 跳过；site 98 通过、1 跳过；auxiliary 383 通过，整体 exit 1。两 core 失败来自测试将当前 Python 当作缺少 JAX/NumPy 的环境；已仅修夹具，原两项 2/2、五个相关模块 61/61 通过。完整回归中生产源码和辅助源码身份不变，之后的修改仅测试夹具；未重跑一次全绿完整回归，详见 `software/RSI-RESULT.md`。
- PK 配置校验通过 152/152。原完整单元测试 4036 通过、28 失败、45 跳过；补齐 pip 与固定来源的 `jax_proton` 后重新完整运行，4069 通过、40 跳过、exit 0。独立 8 逻辑 CPU 补测 52/52 通过，覆盖其中 27 个设备数 skip；剩余 13 项为 TPU 设备 5、libtpu AOT 显式开关 5、可选 boto3 3。674 个源码/config 哈希前后一致，未修改 PK 源码；原失败与各次成功运行分别保留在 `pk/RESULT.md` 及对应日志。
- 已用更新后 PK 源码为四默认目标重新 select/freeze，每目标归档并核实 265 个源码/config 文件。输入与 trace 的 shape/dtype、公共调用与 reference 的抽象输出匹配，公共调用和 registry 的 CPU 宿主 TPU IR lowering 均通过；Pallas call 数仍为 1/1/2/1。这是源码/config 冻结与符号检查，尚未生成实际输入或参考数值，未编译执行 TPU；证据在 `.artifacts/four-kernel-readiness-20261211/`。

**接续位置：** 用户后续指定 Flex Attention 使用 `perf/flex`，已 fetch 并建立独立工作树，固定于 `fcf923b093e86cd34511715894ace02742b79085`。该分支要求 Python >=3.12 / JAX 0.11.2，默认 Flex 为 B1/H96/S8192/D128；原 main 的 CPU 结果不覆盖它，Flex 尚需独立 CPU 验证、输入/分 head reference 冻结及性能基线。GQA/MLA 保持原已验证源码与 JAX 0.8.1。实际 method1 YAML/上传包、登录和资源仍需核实；首轮结束后由宿主代理依据真机证据生成新候选并推进下一轮，现有 Controller 不自主生成新方案。完整 RSI 执行与反馈闭环继续作为后续开发，不是首次直接 PK 真机验证的必要前提。本轮未提交 TPU 作业。

本轮证据在 `.artifacts/cpu-validation-20261211/`，同步备份在 `.artifacts/repo-sync-20261211-110915/`。12 月 9 日所述旧 PK 全量测试已停止，不能继续视作运行中或通过；本轮为更新后重新执行。

## 历史硬件结论（不随软件整理改变）

| 时点 | 已保存的结论 | 边界 |
|---|---|---|
| 2026-11-16 P3.5 最终验收 | System Workflow：**PASS_WITH_LIMITATIONS** | 第一轮 4 Plan/5 Candidate，第二轮 4 Plan/4 Candidate；声明范围内的真实闭环 |
| 同次性能验收 | Stable End-to-End Improvement：**NOT_CONFIRMED** | 单 Run 改善与 ABBA program 变化不足以消除 host 漂移；正式性能范围仅 decode-small |
| 2026-11-20 冻结实现记录 | 根 666 项、辅助 383 项，A/B/D CPU 9/9 | 对应当时源码与工件身份；不是本次重新执行的硬件或软件结果 |
| 2026-11-23 架构/核查记录 | 新三轮 TPU 优化尚无完成证据；旧准备/检查及辅助入口有集成缺口 | 当前副本不包含完整原实验库和该次独立核查目录，不能据此实时判断原环境 |

详细证据见[P3.5 最终验收](phase3/phase3-final-acceptance-report.md)、[ABBA 结果](phase3/phase3-p35-abba-results.md)及[后续时间线](phase3/next-stage-completion-2026-11-16.md)。后续时间线中旧 Runtime 的存活、余额和授权记录只代表当时状态，不是对新执行的自动授权。

## 发布包与运行边界

- 个人 `knowledge-site/content/`、认证状态、完整实验 SQLite、原始 NPZ/XPlane 和外部 PallasKernels 工程不随源码发布。
- 原 `progress-review-20261123`、部分 six-step helper/验证目录只在原工作区；本副本以已发布架构和续作记录为阅读入口，不承诺所有历史本地链接可下载。
- 历史运行仍有旧检查格式与新门禁、父版本绑定等兼容性事项；本次工程整理没有修复这些业务集成问题。
- 历史授权仅适用于当时的环境。新实验仍需核对设备、任务 YAML、文件白名单和适用的上传检查。
- 不能从旧预算数字、新 CLI 安装成功或某组测试通过，推导出可以立即继续硬件实验。
