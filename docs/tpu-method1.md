# 单轮 TPU method1 执行

[执行入口](../tools/tpu_method1.py) · [单轮启动器](../tools/tpu_method1_launcher.py)

## 输入与 CPU 验证

在 WSL 的 SkyPilot 环境运行。在线操作使用已登录的团队服务和经核验的 `launch_tpu/job_client.py`，执行入口固定了客户端文件的哈希。首次在线运行前，将独立确认的服务地址按 `host:port` 格式写入本地 `tools/.env.skypilot-endpoint`，只写一行，不含协议、路径或凭证。该文件由 Git 忽略。离线打包无需配置地址。

在 Tools 的 `launch_tpu` 目录激活对应虚拟环境，用 `./skypilot-job login` 交互登录一次。已有登录可直接复用。可用 `./skypilot-job --help` 确认客户端提供 `upload` 和 `run`。不要打印 SkyPilot 的完整连接地址，Tools 可能在其中保存密码。

Method1 将 `skypilot-job` 的登录信息与连接地址分开，核对本机固定的主机和端口。作业状态与下载请求单独携带认证，禁用重定向。调用 Tools 上传、排队查询和提交时，WSL 使用 `/dev/shm` 的匿名临时文件，仅供该命令及其子进程使用，命令退出即关闭。已有的无凭据地址继续使用 SkyPilot 原有认证。此处理不改变服务的传输协议，使用 HTTP 的团队服务仍依赖可信网络。

- 每个实验使用独立目录。`source/launch_round.py` 使用项目中的 `tools/tpu_method1_launcher.py`。`source/payload/` 放置冻结的 `round.json`、`run_batch.py`、`input_archive.py`、当前 `tpu_round_runner.py`、环境锁、工具、源码和 fixture。`payload-manifest.json` 列出除该清单自身以外的相对路径及 SHA-256。
- 在 CPU 环境对计划中的每个候选执行完整输入的 interpret 和 TPU lowering。首轮实现见本机 `.artifacts/tpu-campaign-20261214/preflight.py` 的 `run_one`。保留 `preflight/<id>/report.json`。执行入口验证已生成的 CPU 报告，不代替预检程序构造通过记录。输入或候选有变化时必须重新预检。
- 冻结 `plan.json`。`name` 为唯一的 `rsi-` 前缀名称，`round_id` 为 `round-NN`。`files` 用 ZIP 成员名作键，包含 `launch_round.py`、`payload/payload-manifest.json` 和全部带 `payload/` 前缀的白名单文件，值为各自 SHA-256。`checks` 是候选 ID 列表，`preflight_sha256` 是 ID 到 CPU 报告哈希的映射。`execution_sequence` 是顺序展开的调用列表，基线在每个变体前后各出现一次。首轮离线回放示例见 `.artifacts/tpu-campaign-20261214/verify-1074/replay.py`。

## 运行和恢复

每轮实验按[项目提示](../AGENTS.md)使用可用的技能。提交和恢复均无需技能记录。

在仓库根目录运行以下命令。省略 `--submit --wait` 可进行离线校验和打包，省略 `--wait` 可在取到作业回执之后返回。`$round` 和 `$client` 分别指向已准备的轮次目录和上面的客户端文件。

```bash
python -B tools/tpu_method1.py \
  --plan "$round/plan.json" --source "$round/source" \
  --reports "$round/preflight" --state "$round/state" \
  --client "$client" --submit --wait
```

先检查 CPU 报告、候选和输入，再按白名单生成 ZIP，逐成员回读并计算摘要。客户端上传成功后才将返回的共享路径和原始摘要写入 YAML，提交到 `shared-v6e` 单卡非 Spot 池。客户端上传只返回路径，远端文件内容由启动器在解压前校验。任务本地盘用于运行与归档，进度和结果回执另存到共享盘。

保留同一 `state/`。重复运行相同命令时已确认的上传会复用。确认提交前记录任务名称，已有意图时仅按已知 ID 或任务名查询。缺少确认时保留现场，避免另建目录重复申请。`--wait` 在终态核实回执、下载、检查 ZIP 哈希、CRC 和清单摘要。性能结论仍需独立检查原始图、数值和设备事件。一次命令只处理一轮。

本次在 Job 1097 实际验证了自动上传、单卡提交和复核任务运行。首轮 17 个候选的 CPU 报告和 2,541 个 ZIP 成员也通过离线回放。更新后的测量启动器已通过 Job 1126 的实际测量、归档和发布验收。


## 按 YAML 固定输入和分片复核

第二轮按 `gqa_fwd_seq_len_1024.yaml`、`mla_fwd_lastest.yaml`、`mla_decode.yaml` 建立独立基线。本机实验脚本（本地 `.artifacts/tpu-campaign-20261214/round-02/build.py`） 调用固定版本的 `load_kernel_config`，分别加载工作区和快照中的指定文件。将 `yaml_locks` 放进计划，按 kernel 保存 `path`、`sha256`、`config`、`fixture_sha256` 和 `tiling_keys`。可用 `expected_deltas` 将每个候选 ID 映射到允许的具体分块改动，基线和仅改源码的候选填空字典。`check_round` 在准入时核对配置、输入和 CPU 结果，原始 round 清单和计划哈希固定所有变体。

在 `--submit --wait` 后加入 `--compact` 可优先回收复核包。启动器保留完整远端 ZIP，额外发布按 SHA-256 去重的输出、原始 XPlane、公开 HLO、运行器 JSON 及原始清单。分片最大 8 MiB，断线后沿用同一 `state/` 核验并复用已完成的分片。`audit_transport_verified` 只代表传输验证。独立验收还需要成功的作业和发布状态、输入归档复算、逐次图与数值检查、原始 XPlane 回放以及相邻基线校验。Job 1126 的本地验证入口（本地 `.artifacts/tpu-campaign-20261214/round-02/verify.py`） 已固定该作业的身份和输入哈希。

## 复用已上传的大文件

同一组输入在多轮实验中保持不变时，可以加上 `--reuse-state`。传入一个**完整上传**的状态目录，其中包含 `plan.json`、`seal.json`、`upload.json` 和当时的 ZIP。基包应仍在共享盘上。第三轮复用第二轮的完整包，传输 3,855,803 字节，在目标机恢复出 279,884,615 字节的第三轮完整 ZIP。

```bash
# 在上面的命令中添加该参数。省略 --submit 和 --wait 可先离线验证增量还原。
--reuse-state .artifacts/tpu-campaign-20261214/round-02/state
```

[增量传输实现](../tools/tpu_method1_delta.py) 按 ZIP 中每条原始压缩记录的长度和 SHA-256 选择可复用的字节范围，差异包只包含范围索引和新增字节。提交前在本地重建一次，核对大小及完整 ZIP 的 SHA-256。上传仍使用 Tools 的 `upload` 命令。共享基包只读，运行端在临时目录中分别验证基包和差异包，再校验还原包、清单、成员与输入。即使远端文件有改动，也不会执行未通过哈希校验的代码。

`delta-upload.json` 单独记录差异包路径、大小和三个包的摘要。`intent.json`、`submission.json` 和发布回执中的输入 SHA-256 均对应完整目标 ZIP。重新运行时保留本轮状态目录和同一个基包。增量模式依赖原始完整上传，下次仍可直接引用第二轮的状态目录。需要独立迁移时使用本地完整 ZIP。
