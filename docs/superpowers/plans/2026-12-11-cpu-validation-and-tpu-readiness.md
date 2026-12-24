# 2026-12-11 代码同步、CPU 验收与后续真机计划

**目标：** 核对并更新项目所有现有 Git 仓库，完成 CPU 验证，以实际结果决定首次四 kernel 真机验证与后续 RSI 闭环开发。

**执行范围：** 本轮更新代码、处理更新引起的兼容问题、运行本地 CPU 测试。下文 TPU 步骤为后续计划，本轮没有提交 TPU 作业。保留原有未提交工作，不创建提交或推送。

## 1. 本轮代码与技能状态

2026-12-11 已实际 fetch 各仓库 origin，按当前 main 快进；原有 20 个受 Git 跟踪的修改文件在同步后逐字节保持不变。未跟踪文件保留。同步前备份与前后记录位于 `.artifacts/repo-sync-20261211-110915/`。

| 仓库 | 当前 HEAD | 同步结果 |
| --- | --- | --- |
| rsi-kernel-agent | `f69c23bc9ffbe6e2d4c886fc8723c35d83c4afaf` | 与远端相同，保留本地开发代码 |
| PallasKernels | `9a32d2159823e14036dffae1a6d9ada5187dea68` | 快进 4 个提交，保留 Flex Attention 本地修复 |
| lloscope | `f9ffd605acc347503b241c1408395cbfd48ebb1c` | 快进 5 个提交，版本 0.3.4 |
| kernel-memory | `6071505b4387b5cfc2c778595edfabde7dc5f8f2` | 与远端相同 |
| cycle-tool | `00a2e97ab952f94de809a35fad51ffc323dca24e` | 与远端相同 |

lloscope 的 `third_party/tpu-llo-viewer` 已按父仓库锁定的 `c654a49251a76661df4f45697679dab35af2aa22` 检出。历史 `.artifacts` 源码快照保留其原版本，不把旧实验材料改成新源码。

随后用户指定 Flex Attention 使用 `perf/flex`。已重新 fetch 并建立独立工作树 `C:/Users/fengluo/.codex/worktrees/rsi-flex-perf-20261211/PallasKernels`，本地 `perf/flex` 跟踪 `origin/perf/flex`，固定于 `fcf923b093e86cd34511715894ace02742b79085`，已附加到当前对话。原 main 工作区四个本地 Flex 修改文件的 SHA256 前后一致；未将这些补丁自动应用到新分支。下表中的历史 CPU 结果仍只代表当时 main 工作区，`perf/flex` 尚未运行 CPU/TPU 验证。

Claude 与 Codex 的 8 个共享开发技能文件 SHA256 完全一致，现有内容可以沿用。项目的 `audit-optimize-kernels/SKILL.md` 是可移植版本；`tpu-request` 原文在 `C:/Users/fengluo/Desktop/dingding-robot/.claude/skills/tpu-request/SKILL.md`。这两个流程可按需读取使用，但当前未注册为 Codex 技能入口。技能文本不携带工具能力、登录态或服务授权。

## 2. 本轮 CPU 验收

证据目录：`.artifacts/cpu-validation-20261211/`。本轮所有测试均已取得最终退出码；原始失败、环境修复后的全量与限定补测分开记录。

| 范围 | 状态与证据 |
| --- | --- |
| lloscope 0.3.4 默认完整测试 | 798 通过、110 跳过；跳过含 66 浏览器、22 安装 wheel 工作负载、18 Linux TPU AOT、3 Flex dump、1 空 registry 矩阵；`software/lloscope-full.log`、`.json`、`.xml` |
| RSI 0.3.4 兼容专项 | 41 项，39 通过、2 跳过；保留红灯与绿灯日志；独立只读审查未发现阻塞问题 |
| RSI 完整 core/site/auxiliary 回归及夹具补测 | 原完整回归：core 986 通过、2 失败、5 跳过；site 98 通过、1 跳过；auxiliary 383 通过，整体 exit 1。两失败来自缺依赖夹具假设，修复后原两项 2/2、五个相关模块 61/61 通过。未重跑一次全绿完整回归；见 `software/RSI-RESULT.md` |
| kernel-memory Windows 完整测试 | 2149 通过、41 失败、7 跳过；33 个长路径、7 个分隔符断言、1 个 symlink 权限失败；原失败保留 |
| kernel-memory Linux 完整测试 | 2196 通过、1 跳过；Windows 失败项在 Linux 通过；唯一 skip 因项目固定解释器路径缺失，在确认该路径原本不存在后链接至隔离环境，独立补测 1 项通过 |
| PallasKernels Linux CPU 单元测试与配置校验 | Python 3.11 / JAX 0.8.1；152/152 配置有效。补齐 pip 与声明的 integration 依赖后重新完整运行：4069 通过、40 跳过、exit 0；独立 8 逻辑 CPU 补测 52/52 通过，覆盖其中 27 个设备数 skip；见 `pk/RESULT.md` |
| cycle-tool Linux 完整测试 | Python 3.11 / JAX 0.10.2；修复隔离客户端测试夹具后 1333 通过、无失败；原红灯保留 |
| 四目标更新后 CPU 符号检查 | 当前 PK 源码重新 select/freeze；每目标归档并核实 265 个源码/config 文件，输入/trace 与公共调用/reference 的抽象输出匹配，公共调用和 registry 的 CPU 宿主 TPU IR lowering 均通过；证据另在 `.artifacts/four-kernel-readiness-20261211/` |

本轮产品代码修复仅涉及 RSI 的 LLOscope 版本边界：增加 adapter revision 3 接纳 0.3.4，保留 revision 1/2 原请求 digest 与重放语义；实际测试导入、diff、HTML、CLI、冷导出和篡改拒绝，不因精确旧版本门控跳过新版测试。

另有两处测试夹具修复：cycle 的嵌套 venv 不继承父 venv 的依赖，改为离线复制已安装的 Markdown 渲染依赖到隔离客户端，保留所有来源、生成结果与不导入 OpenAI 的断言；RSI 的两项缺依赖测试改用真实空 venv，保留 unavailable、日志归档和 scratch 清理断言，并确认真实探针报告缺 JAX/NumPy。两处均不改变产品错误处理，独立审查未发现阻塞问题。RSI 完整回归期间生产源码及辅助源码身份不变，之后只修改测试夹具并完成上述补测。

PK 原完整结果为 4036 通过、28 失败、45 跳过，原日志保留。3 项失败因缺 pip，25 项因缺 `jax_proton`；补齐后原 28 项失败和 5 项依赖 skip 在新的完整运行中均通过。ProtonFramework 固定于 `83ac778824a8a42e5f98a7804040b3cdb2c1d58c`，原 96 项依赖版本保持一致，只新增 pip 与 jax-proton；674 个源码/config 文件前后哈希一致，未修改 PK 源码。单 CPU 全量的 40 个 skip 中，27 项已在独立 8 CPU 补测通过，其余 13 项为 TPU 设备 5、libtpu AOT 显式开关 5、可选 boto3 3。CPU 结果不证明真机正确性或性能。

## 3. 后续推进顺序

### 阶段 A：关闭 CPU 问题并冻结真机输入

- [x] 每个 suite 有最终退出码；失败按平台、依赖、代码分别说明，明确跳过范围。原始失败与成功补测分别保存，不合并为虚构的完整运行统计。
- [x] 用更新后的 PK 源码重新 select/freeze 四个默认配置；新证据在 `.artifacts/four-kernel-readiness-20261211/`，不复用 12 月 9 日旧选择快照。此项只冻结源码/config 元数据，尚未冻结实际输入字节与参考数值。
- [ ] 按后续指定的 `perf/flex@fcf923b0` 重新验证 Flex：独立 Python 3.12 / JAX 0.11.2 环境、Flex 单元及相关 registry/trace/dump 检查、新配置冻结、实际输入及分 head reference、public/registry lowering。旧 main 的 Flex 验证不覆盖此项。
- [ ] 保存实际输入字节、独立参考输出、shape/dtype、完整输出语义、源码/config/输入哈希；检查 MLA fwd 的 A09 输入域假设。
- [ ] 准备一个薄采集脚本：读取冻结输入，调用原公共 runner，独立校验完整输出，再计时。候选不能修改输入、参考或容差。

默认目标为 `gqa_fwd`、`mla_fwd`、`mla_decode`、`flex_attention`，使用各自已选源码的默认 BF16/单设备配置、atol=rtol=0.01。前三个继续使用 main 冻结来源与 JAX 0.8.1；Flex 改用 `perf/flex@fcf923b0`，Python >=3.12 / JAX 0.11.2，默认 B1/H96/S8192/D128。Flex 必须独立生成输入、reference 与性能基线。MLA decode 保留原 prepare + attention 两 call 及完整 cache 输出；先测其完整语义基线，不把它标记为已取得单 call 优化资格。

**完成门槛：** 输入和参考可独立重放，四目标合同清晰；所有与本次目标有关的 CPU 阻塞已处理。无关平台失败保留记录，不用改小目标或放宽数值门槛消除失败。

### 阶段 B：准备 method1 实际提交包

- [ ] 固定 Tools 的 `feat/tpu-job-submission` 分支具体提交。若更新客户端，写入新目录并验证，不覆盖历史固定快照。
- [ ] 核实当前登录可用，明确单 v6e 资源规格、运行预算与实际 task YAML。
- [ ] 白名单打包两个明确源码来源及各自依赖：main 冻结副本供 GQA/MLA，perf/flex 副本供 Flex；各含冻结输入/参考、验证/采集脚本、文件哈希清单与结果清单协议。一个有限 method1 Job 内按独立虚拟环境/进程串行运行，避免模块或依赖混用。
- [ ] 输出写入本任务 `$TPU_OUTPUT_DIR`；记录真实 Job ID。状态未知时查询原作业，不能直接重复提交。

**完成门槛：** 实际 YAML、上传清单和任务包可审阅且无缺件。首次直接运行 PK 不以完整 RSI method1 backend 开发完成为前置条件。

### 阶段 C：四目标真机正确性、编译材料与基线

在实际 TPU 环境串行运行；以下是后续入口示例，本轮未执行：

```bash
JAX_PLATFORMS=tpu,cpu \
PALLAS_KERNELS_TEST_BACKEND=tpu \
PALLAS_KERNELS_TEST_CONFIG=gqa_fwd \
python -m pytest tests/kernels/test_gqa_fwd.py -q -m tpu --tb=short

JAX_PLATFORMS=tpu,cpu \
PALLAS_KERNELS_TEST_BACKEND=tpu \
PALLAS_KERNELS_TEST_CONFIG=gqa_fwd \
python scripts/test_all.py \
  -i tests/kernels/test_gqa_fwd.py \
  -c test_gqa_fwd_correctness_bfloat16 \
  -o "$TPU_OUTPUT_DIR/gqa_fwd/correctness" \
  --snapshot --mosaic-dump --hlo-dump --jf-dump
```

其余目标按同名配置、文件与 `test_<name>_correctness_bfloat16` 逐个替换运行。

`scripts/test_all.py` 当前没有按失败数设置最终非零退出码，因此必须验证指定 `*_test_report.json` 非空且目标 case 的 `case_result == "ok"`，同时检查真实设备身份和非空编译材料。不能只看 shell exit 0。

正确性通过后，薄采集脚本按同一冻结输入跑 3 个窗口，每窗口 5 次预热、20 个正式样本。主机同步时间、设备程序时间、custom-call 时间分别保存；没有真实 counter 的 cycles 留空。`tools/get_tpu_duration_info.py` 排除 public wrapper、重新生成输入且不独立校验数值，只作额外 registry profile，不能替代完整公共调用的固定输入基线。

**完成门槛：** 四目标各有实际 TPU 数值结果、源码/配置/输入/设备/构建身份、原始时间样本、对应编译材料；CPU interpret、AOT 或静态 cycles 不算真机结果。

### 阶段 D：由宿主推进候选迭代，并接通 RSI 闭环

- [ ] 首轮基线结束后，由宿主代理读取实际结果、LLOscope 和失败记录，生成有证据依据的新候选；候选实现并通过 CPU 检查后才进入下一次有限 TPU 作业。此流程不等待通用 RSI backend 全部实现；现有 Controller 不负责自主调用模型或生成新方案。
- [ ] 实现 `method1.v1`、四 kernel 执行合同与 runner、结果导入、LLOscope 分析和 Memory 历史冻结，复用已有 Store/Controller/Evaluator。
- [ ] 测试失败、中断与未知状态：不重复提交、不遗漏失败、不修改旧归档，不把不同输入/设备/call 范围混合排名。
- [ ] 先闭合 baseline → 分析 → 一个候选 → CPU → TPU → 评估/history；再证明第二轮实际读取第一轮反馈。
- [ ] 用 `audit-optimize-kernels` 生成分析、候选清单与 ZIP。候选保持问题合同，至少 5 轮交替配对复测后再判断收益；没有收益也保存结果。

**完成门槛：** 一轮与续轮可重放，所有候选与证据可追溯；能完成闭环不等于已经取得性能提升。

## 4. 范围与已知缺口

- 既有历史路线图已被“只接 LLOscope，不接 cycle-tools”的范围替代。本次更新和测试 cycle 仓库不自动恢复其 RSI 接入任务。
- `cycle-tool/tpu_v6e_measurement_guide_20261209.md` 的“明天”是 2026-12-10。文中 preflight → quick 41 → extended 274 所对应的采集包、inventory 和 runner 当前尚未定位，不能列成已可运行入口。先取得实际包，再决定该独立微基准工作；微基准不能代替四 kernel 验收。
- 当前 RSI real backend 仍是 `colab.v1`；method1 通用执行桥及下一轮历史接入仍属后续开发。
- 本次检查未发现 `knowledge-site/content/待办清单/`，本地 note API 也不可达，暂不能同步周记录。不得创建猜测的周清单或将待办写成已完成。

## 5. 指定对话复核后的 method1 首轮计划

用户于 2026-12-11 要求先说明计划，并指定只遵循 `tpu-request` method1。本次仅核对资料和编写计划，未登录、申请资源或提交作业。

已读取「查看 PallasKernels 代码-tpuguide」的相关消息及本地执行材料。该对话 12 月 8 日的 MoE/DSA golden 任务使用独立集群及 `sky.exec`，其保存实际输入/输出、reference、HLO 和哈希校验的经验可复用；该对话后续常驻机器的申请、保留及释放策略不构成本轮 method1 配置。旧结果也不作为本项目四目标的验收结果。

### 本轮范围

以单颗 `tpu-v6e-1` 为计划规格，资源设置明确写入 YAML，使用 `Tools/feat/tpu-job-submission/launch_tpu` 的 `skypilot-job run` 提交一个有限任务。按已核对客户端，该规格由服务端验证并路由到单卡共享池；本轮管理自己的托管 Job，资源生命周期由平台管理。按各目标选定来源运行默认 BF16/单设备配置；顺序改为 GQA fwd → MLA decode → MLA fwd → Flex。Flex 分支默认已是 H96/S8192，不能继续视为小规模环境烟测。首次直接 PK 验证不等待 RSI 通用 method1 backend 开发。

### 执行步骤与交付物

1. **准备本次输入与任务包。** 按各目标的明确源码身份构建白名单副本，固定实际输入、独立 CPU reference、配置、源文件哈希和依赖。GQA/MLA 保留 JAX/jaxlib 0.8.1；Flex 使用 perf/flex 与 JAX/jaxlib 0.11.2，独立环境和进程，分别解析并记录匹配的 libtpu。Flex 参考复用该分支测试的分 head 等价计算以限制内存，保存完整默认规模结果；public 三输入与 registry 三数组加四个 None 的适配按实际签名检查，不直接移植旧 main trace 补丁。先检查 MLA fwd 的 A09 输入域；MLA decode 保留两个 call 和完整 cache 语义。产出本次 YAML、上传清单及输入/参考文件；不上传整个工作区或凭证。
2. **核对 method1 客户端及资源。** 使用功能分支并记录具体提交；已有 `a81fcf67052d12b299fa5bb1131c8e396e1781ca` 的客户端快照可作核对依据，不能无检查地复制更旧客户端的调用方式。进入 `launch_tpu/`，首次环境准备按 README 执行 `uv sync`，激活虚拟环境并设置 PATH。服务地址按用户图片与客户端配置核对；已有有效登录则沿用，失效时由用户在可信终端交互登录。检查实际 YAML 的资源、setup、run、workdir、file_mounts 和上传范围。
3. **正式执行时提交一次并跟踪。** 显式运行 `skypilot-job run "/absolute/path/to/four-kernel-baseline.yaml"`，保留 CLI 确认与日志跟随，不额外添加 `--yes` 或 `--detach-run`。记录 Job ID；连接中断或状态未知时先查原作业 queue/logs，不重投。
4. **串行完成四目标正确性与编译材料。** 远端验证真实 TPU 型号、设备数、默认后端及依赖版本，然后逐个运行精确 BF16 正确性用例并收集实际编译材料。显式保存冻结输入、CPU reference 和 TPU 实际输出，不能仅因传了 `--snapshot` 就假定实际数据已保存。数值失败保留全部诊断数据，并跳过该目标性能评价；其他独立目标可继续。用例报告必须非空且目标齐全，正确性必须为 `case_result == "ok"`；skip 或 shell exit 0 不能代替通过。
5. **测量正确目标的公共调用基线。** 使用同一冻结输入，3 个窗口，每窗口 5 次预热、20 次采样，分别保存同步主机耗时、设备程序耗时和 call 范围。MLA decode 每次从相同原始 cache 准备独立设备输入，明确将输入传输/恢复与 kernel 计时分开；不能复用已 donate 的 buffer。无实际 counter 的 cycles 留空。
6. **回收并离线分析。** 结果全部写入本任务 `TPU_OUTPUT_DIR`，从作业结果页 `/dashboard/jobs/<ID>/files` 下载文件或目录包；当前客户端没有 `download` 子命令。核对文件清单和 SHA256，形成包含实际输入、reference、TPU 输出、配置/源码身份、编译材料、原始计时及报告的 ZIP。作业终止后停止提交，核实平台记录的任务状态；共享池机器不执行旧独立集群的 `sky.down`，不套用 method2 的 30 分钟释放策略。随后用 LLOscope 分析，再决定下一轮候选。

精确正确性目标（路径相对于各目标自己的 `PallasKernels/` 源码副本；Flex 来自 perf/flex，另外三个来自 main 冻结副本）：

| 配置 | pytest 节点 |
| --- | --- |
| `flex_attention` | `tests/kernels/test_flex_attention.py::TestFlexAttentionCorrectness::test_flex_attention_correctness_bfloat16` |
| `gqa_fwd` | `tests/kernels/test_gqa_fwd.py::TestGqaFwdCorrectness::test_gqa_fwd_correctness_bfloat16` |
| `mla_decode` | `tests/kernels/test_mla_decode.py::TestMlaDecodeCorrectness::test_mla_decode_correctness_bfloat16` |
| `mla_fwd` | `tests/kernels/test_mla_fwd.py::TestMlaFwdCorrectness::test_mla_fwd_correctness_bfloat16` |

使用前文 `scripts/test_all.py -i <文件> -c <方法名>` 的带报告入口时，方法名与上表保持一致，不因默认发现而运行整份文件的额外变体。验收交付为四目标逐项的正确性结论、原始数据、可核验编译材料及通过目标的真实性能基线；不承诺首轮必然全部通过或已有性能提升。

## 6. 按 method 组织探索，每轮生成候选

当前执行方式是宿主代理推进：我负责读取归档、分析瓶颈、提出方法假设、生成候选及落实获授权的后续步骤；现有 RSI Controller 消费已有队列，`workflow/research.py` 接收并冻结外部研究结果，不自行调用模型生成新的优化源码。每轮新 Candidate 不等于每轮新 Method；后续报告和探索选择以 method 为主线，在各方法的任务路线内记录 Plan、参数/实现候选及 Run。

复用项目已经实现的层次：`knowledge.py` 的 MethodRecord 表示可复用优化机制；`contracts.py` 的 Strategy 表示当前任务的探索路线，随后是 Plan → Candidate（固定 parent/source/config/build）→ Run（固定 Context）。Method 与 Strategy 通过知识关联连接，可为多对多关系，不把两种 ID 混为一谈。Kernel/问题合同与工具链 Context 约束比较范围；分支或 commit 只标识源码来源。

- **第 0 轮：** 为每个目标建立其选定分支、配置、输入、工具链下的真实基线。Flex 的新分支基线与旧 main 小规模数据分开保存。
- **第 N 轮结束：** 回收并校验正确性、原始计时、编译材料、LLOscope 输出以及成功/失败记录；本轮结果不完整时先补证据。
- **离线生成第 N+1 轮方案：** 按 `audit-optimize-kernels` 分析已证实的瓶颈，先选择继续探索现有 method，还是审查一个新 method / 已有 method 的新任务应用，再提出具体源码/tiling/布局/算法改动。排除已执行或已否定的同一实验。每个候选必须记录所属方法/路线、ID、parent 与源码哈希、证据、修改位置、控制变量、预期 IR/动态变化、数值/内存风险、通过条件与停止条件；未运行项标为 `planned_not_run`。
- **实现与筛选：** 在独立候选副本实现，保持输入、参考、容差及输出语义；通过 CPU/编译/数值门槛后进入下一次 method1 有限任务。候选与其直接 parent 使用相同工具链和输入；设备测量穿插同卡基线。只有完整验证并经配对复测的收益才更新 best，失败/无收益仍入档。
- **每轮交付：** 分析报告、候选 JSON/CSV、所选下一轮实验及理由、实际补丁/配置、验证证据、停止条件。无新证据支持有效方向时，明确报告需补测或停止，不为了每轮有“新方案”而机械生成无意义改动。生成候选不保证产生性能提升。

这样后续每轮会消费上一轮的实际反馈；“自动生成方案的后台服务”仍是独立实现事项，不能把宿主推进的流程描述成已实现的自主 Controller。

### 6.1 复用现有 method 判新规则

`src/rsi_kernel_agent/discovery.py::validate_method_review` 已实现机制审查入口，`workflow/exploration.py::admit_strategy` 负责后续新路线准入。这里不另造第二套 method 数据库，也不把 Plan 文本判重当作机制审查。

| 判定维度 | 已有字段 | 含义 |
| --- | --- | --- |
| 相对冻结方法库的机制关系 | `global_relation = same / new / unknown` | 方法库内是否已有同机制；不是对全世界原创性的证明 |
| 当前任务中的历史 | `task_relation = already_implemented / tried / new_to_task / unknown` | 已实现、试过、首次用于本任务，或证据不足 |
| 探索路线动作 | `route_action = reuse / retry / fork / none / unknown` | 复用、重试、创建有依据的新路线、无动作或待核实 |

审查必须给出最近已有方法 `closest_method_id`、机制差异、实际源码/Plan 引用、已审阅方法与路线覆盖、必要的 parent lineage。只有计算分解、归约结构、数据复用、布局/生命周期、搬运/等待或融合边界的实质变化，才可能登记为 `new`；纯参数变化、改名或换分支不满足条件。语义判断由代理/审阅者依据代码与证据提出，程序检查记录、引用与门槛，不能自动证明任意文字描述的创新性。

方法索引、历史源码、来源阅读或跨路线对照不完整时，现有验证器会将相应 `new/new_to_task/fork` 降为 `unknown`。同一机制复用原 method ID；新资料来源不自动成为新方法。机制判定通过后正确性和性能仍为 unknown，须分别实现验证及实测；速度变快本身也不能证明是新方法。

以 Flex 为例：`perf/flex` 的 DMA tile 与 compute tile 分开配置已经属于当前实现；继续改变这些 tile 数值通常是同方法的参数候选。只有实际计算/搬运/复用等结构发生变化，并与已有方法对照后确认差异，才进入新方法准入。若参数触发不同实现分支，要按实际 dispatch 与结构判定，不能仅按改了 YAML 来分类。升级 JAX 或改默认 shape 需要记录新 Context/问题合同，不自动登记新 Method。

### 6.2 新 method 的来源与实际流程

1. 从当前源码、真实 profile/LLO、历史成功与失败中提出瓶颈假设；先核实机制是否已经存在。
2. 使用现有 `search_sources()` 对知识库及必要公开来源做有界检索，读取原文与实现。已知方法迁移到当前 kernel 可记为 `new_to_task`；没有检索结果不能证明原创。
3. 代理提出可检验的结构方案，写清“现有结构 → 新结构”、适用前提、数值等价性要求、预期编译/动态信号和最小对照实验。组合已有方法时保留所有来源，审查组合是否产生实质新结构。
4. 与最近方法、所有相关任务路线及已有准入比较，经过 `validate_method_review` 分类；按判定复用原 method 或登记有依据的新 method，再走相应 route admission。
5. 为已选 method 制定 Plan 和具体候选，执行 CPU → TPU 正确性 → 同卡性能对照，回写该方法/路线的成功与失败。新方法探索与现有方法调参分别汇报，不通过虚增 method 数量表现进展。

首轮前的准备因此增加“按当前实际实现盘点每个 kernel 的已有 method 与对应源码”的步骤。`perf/flex` 是 Flex 的源码基线，不直接充当 method 名称；先完成方法盘点，再给每种机制建立稳定身份及与已有记录的关联。
