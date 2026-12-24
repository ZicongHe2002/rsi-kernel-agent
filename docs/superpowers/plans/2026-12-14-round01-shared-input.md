# Job 1039 首轮重试实施计划

目标为修复共享结果盘不支持硬链接导致的启动失败。用上传页的一份 ZIP 重试冻结首轮，保留 17 个方案、30 次串行调用及原验收门槛。用户发回共享路径后才能提交单卡 method1 任务。

1. 在 `.artifacts/tpu-campaign-20261214/round-01-shared/test_shared.py` 注入针对模拟共享盘的 `ENOSYS`，对照原归档脚本与新的本地执行入口。旧路径应能复现 1039 的首个故障。测试普通失败归档、已存在目标、ZIP 路径校验、错误摘要和回读损坏。
2. `launch_round.py` 将冻结的 `run_batch.py` 放在私有 Linux 磁盘上运行。共享盘只接收状态、已关闭的 ZIP 和最后写入的校验回执。保留原始退出码和失败材料。`bootstrap.py` 是 YAML 内嵌的标准库入口，先验证整包再提取。`build.py` 从原始清单读取输入，核对哈希，从白名单生成新包及单任务模板，禁止提交。
3. `rehearse.py` 使用最终 ZIP、原始输入及隔离的进程替身走过失败点，验证未更改的 tar 和清单可恢复。用 `restore.py` 通过已有的 SHA-256 回收程序读取输出。执行 WSL `python3 -B -m unittest -v test_shared`，对任务执行 `bash -n`、SkyPilot 本地解析、完整 ZIP 读回和破坏性反例检查。交付 ZIP、哈希及使用说明。
