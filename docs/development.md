# 本地开发与验证

本文是源码副本的安装和检查入口。项目仍以完整 checkout 开发；Python 包只包含 `src/rsi_kernel_agent`，不捆绑知识库网站、个人笔记、测试数据、外部 Kernel 工程或实验数据库。

## 环境与依赖边界

| 使用范围 | 所需环境 | 是否随本地安装就绪 |
|---|---|---|
| 核心契约、Store、CLI 帮助、smoke | Python 3.12+；本次使用 3.12.13 | 是；无第三方运行依赖 |
| 知识库网页本身 | Python 3.10+；原生静态前端 | 从 checkout 启动，不需要 Node.js |
| 全部本地 unittest / MCP | 上述环境及 `requirements-dev.txt` | 安装开发依赖后可运行 |
| 真实 CPU 候选数值检查 | 匹配协议的 JAX/NumPy、完整源码包和固定 Oracle | 否，不能由 fixture 测试替代 |
| Colab TPU 执行 | 指定 Colab CLI、pinned Runtime、可信工具与运行制品 | 否，需要独立配置和执行授权 |

`requirements-dev.txt` 复用 `knowledge-site/requirements-mcp.txt` 的 `mcp==1.30.0`，并安装测试所需的 pytest、NumPy、ml_dtypes 和 PyYAML。需要外部源码、JAX 或历史设备数据的检查另行准备相应环境。核心包可以单独安装。

核心统一采用 Python 3.12 起步：原 Store 的 SQLite 锁处理需要较新接口，Windows 工件路径防护依赖 3.12 提供的 `Path.is_junction()`。3.10 的实际 smoke 已暴露这两个边界，因此不声明其支持，也没有为此改写原核心；独立网站仍按自己的 Python 3.10+ 要求运行。

## 推荐安装方式（Windows PowerShell）

从仓库根目录执行。使用已有的 Python 3.12 创建隔离环境；`uv` 在缺少该版本时可能下载解释器。若已有 `.venv`，先确认它是本项目的环境，不要覆盖他人的环境。

```powershell
uv venv --python 3.12 .venv
```

```powershell
uv pip install --python .venv/Scripts/python.exe -e . -r requirements-dev.txt
```

不需要激活环境，也无需修改系统 Python。若没有 uv，可用实际安装的 Python 执行 `python -m venv .venv`，再运行：

```powershell
.\.venv\Scripts\python.exe -m pip install -e . -r requirements-dev.txt
```

Windows 上如果 `python` 打开商店或无法执行，应改用已安装解释器的完整路径，不要把 WindowsApps 别名当作有效 Python。

安装后检查 CLI：

```powershell
.\.venv\Scripts\rsi-workflow.exe --help
```

原模块入口仍可用：

```powershell
.\.venv\Scripts\python.exe -m rsi_kernel_agent.workflow --help
```

帮助命令不会创建实验数据库。其他业务命令可能写入数据库，或在明确配置后执行远端操作；不要把 `run`、`recover`、`colab-bootstrap` 当作环境检查命令。

## 统一验证入口

[tools/verify.py](../tools/verify.py) 只组织已有 `unittest`，不安装依赖、不连接真实 TPU，也不自动修复失败。它以自己的文件位置定位仓库，子进程复用当前解释器，固定 UTF-8 并禁用字节码写入；使用安全路径选项，防止仓库根目录的同名文件遮蔽选定测试。

| 参数 | 范围 |
|---|---|
| `smoke`（默认） | 明确选取的核心契约、存储、知识、分析模型、Profile、调度、CLI 和入口测试；无需 MCP |
| `core` | `tests/` 全量 discovery |
| `site` | `knowledge-site/` 全量 discovery，含 MCP |
| `auxiliary` | `.artifacts/phase3-2026-11-12/` 已发布的辅助测试 |
| `all` | 依次运行 core、site、auxiliary；某组失败后仍运行其余组，并汇总非零退出码 |

快速检查：

```powershell
.\.venv\Scripts\python.exe -B tools/verify.py smoke
```

完整本地检查可能需要数十分钟：

```powershell
.\.venv\Scripts\python.exe -B tools/verify.py all
```

只检查网站：

```powershell
.\.venv\Scripts\python.exe -B tools/verify.py site
```

**退出码：** `0` 为所选测试命令均成功，`1` 为有测试子进程失败，`2` 为参数、依赖或测试目录缺失。保留 unittest 原始输出，包括 skipped、failures 和 errors；缺依赖或缺少辅助测试目录不会被算作成功。

完整套件需要 MCP；未安装时会在运行前提示。smoke 是有限子集，不能据其成功声称完整回归通过。测试使用临时文件、SQLite 和本地 HTTP/子进程，因此不是纯只读；网站分享测试使用 mock，不发布网站。

原有命令仍然有效，例如：

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

网站使用与登录方式见[知识库 README](../knowledge-site/README.md)。不要为了验证而创建或覆盖个人 `content/`、认证状态或原实验 Store。

## 代码、工具与产物约定

- `src/`：稳定的实验系统实现；本次不调整模块或协议。
- `tools/`：本地测试、知识检索评估、TPU 打包、回收和历史实验分析脚本。参见 [Method1 指南](tpu-method1.md)。
- `tests/` 和网站测试：固定断言与临时 fixture，不用真实实验记录补充测试状态。
- `.artifacts/`：默认忽略本地运行输出；已有选中脚本和证据继续保持跟踪及原路径。新增可复用工具放在 `tools/`，不要依赖强制添加来长期维护代码。
- `docs/status.md`：当前状态入口；日期化报告和验收原文是历史证据，不能因本次测试通过就改写旧结论。
- `.venv/`、`build/`、`dist/`、`*.egg-info/`：本机环境与打包产物，均不提交。

本轮没有批量迁移 `.artifacts`，没有增加 CI、锁定硬件依赖或改变历史执行入口。完整硬件恢复仍需原数据与[恢复指南](phase3/phase3-worker-recovery.md)。
