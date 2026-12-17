# RSI Kernel Agent

An experimental workflow for iterative kernel optimization. It combines an experiment Store, Knowledge/Memory, Profiler/Analyzer, and a deterministic execution Controller. The original Colab validation covered **MLA Decode contiguous BF16 on TPU v6e**. The separate [Method1 guide](docs/tpu-method1.md) describes how to package and submit a frozen TPU round.

## Start here

- [Kernel experiment guidance](AGENTS.md). Codex uses whichever planning, research and numerical verification skills are available each round. Submissions require no skill files or reviews.
- [Current status and validation boundaries](docs/status.md): the current implementation, local checks, historical results, and missing local data.
- [Development and verification](docs/development.md): installation, dependency boundaries, and one local test entrypoint.
- [System and repository overview](docs/repository-overview-2026-12-07.md): responsibilities, directory map, and engineering gaps.
- [Detailed architecture](docs/rsi-kernel-agent-current-architecture-2026-11-23.md): the six-step workflow, identities, scheduling, and recovery.
- [Documentation index](docs/README.md): implementation guides and historical reports.

## Status in brief

The code includes frozen route progress and metric history, on-demand evidence, same-source CPU checks, Runtime-binding delta review, and continuous candidate execution with per-stage receipts. The host still drives research and subsequent rounds; the Controller schedules existing jobs rather than autonomously inventing experiments.

The **2026-11-16 P3.5** hardware conclusion remains **System Workflow: PASS_WITH_LIMITATIONS** and **Stable End-to-End Improvement: NOT_CONFIRMED**. See [status](docs/status.md) and the [final acceptance report](docs/phase3/phase3-final-acceptance-report.md) for the scope of those results. Later campaign scripts need separately provisioned inputs, external repositories and device access.

## Local setup

Python **3.12+** for the core package and unified local checks. The core package has no third-party runtime dependencies. Install `requirements-dev.txt` for local tests, including the pinned MCP SDK.

From the repository root in PowerShell, using `uv` and an available Python 3.12:

```powershell
uv venv --python 3.12 .venv
```

```powershell
uv pip install --python .venv/Scripts/python.exe -e . -r requirements-dev.txt
```

```powershell
.\.venv\Scripts\rsi-workflow.exe --help
```

For a standard `venv`/pip setup, other dependency groups, and the separate knowledge application, read the [development guide](docs/development.md). Installing this package does not configure JAX, an Oracle, a TPU, or Colab credentials.

## Local verification

Quick, dependency-free subset using the chosen Python interpreter:

```powershell
.\.venv\Scripts\python.exe -B tools/verify.py smoke
```

Full local core, website/MCP, and historical auxiliary suites:

```powershell
.\.venv\Scripts\python.exe -B tools/verify.py all
```

The script also accepts `core`, `site`, and `auxiliary`. It preserves unittest diagnostics and skip reasons, fails when required dependencies or suites are missing, and runs all selected suites even if one fails. Tests use temporary files and local fixture services; they do not establish real TPU correctness or performance. Current results live in [status](docs/status.md), not as undated badges.

## Repository layout

| Path | Responsibility |
|---|---|
| `src/rsi_kernel_agent/` | Reusable contracts, Store, Memory/Knowledge, analysis and workflow |
| `tests/` | Core CPU/synthetic regression tests |
| `tools/` | Local verification, retrieval evaluation, TPU packaging, recovery and campaign analysis |
| `knowledge-site/` | Independent Markdown application, its tests and historical manifests |
| `docs/` | Current guides, architecture and dated historical reports |
| `.artifacts/phase3-2026-11-12/` | Selected tracked host helpers, auxiliary tests, candidate sources and compact evidence |
| `.artifacts/p35-final-acceptance-2026-11-16/` | Selected audit evidence; see the [evidence guide](.artifacts/p35-final-acceptance-2026-11-16/README.md) |
| `rsi-codex-knowledge-site-bootstrap/` | Reusable initialization prompts and templates |

`.artifacts/` is ignored by default; existing tracked evidence stays in place. Put new reusable maintenance tools in `tools/`, not among disposable outputs. This cleanup does not migrate historical files or change their identities.

## Evidence and execution boundaries

The live experiment SQLite Store, large content-addressed artifacts, raw NPZ/XPlane, downloaded dependencies, credentials, access state, and personal knowledge notes are **not included**. Some historical references resolve only in the original workspace. Selected host scripts need the preserved Store and original Colab CLI installation; they are not standalone hardware benchmarks.

Real continuation requires separate authorization and current environment checks. Existing constraints include the designated Colab CLI, one TPU v6e, and an available corporate file-security checker returning `allow` before source upload. The [recovery guide](docs/phase3/phase3-worker-recovery.md) governs original-operation recovery; do not silently resubmit unknown work or merge performance comparisons across Runtime Contexts.
