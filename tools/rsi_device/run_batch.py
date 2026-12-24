"""Method1 task entrypoint for one paired Flex and MLA Decode round."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
PAYLOAD = BASE / "payload"
if not (PAYLOAD / "round.json").is_file() and (BASE / "round.json").is_file():
    PAYLOAD = BASE
ROUND_ID = os.environ["ROUND_ID"]
OUTPUT = Path(os.environ["TPU_OUTPUT_DIR"]) / ROUND_ID
WORK = Path(os.environ["TPU_INPUT_ARCHIVE_WORK_DIR"])
sys.path.insert(0, str(PAYLOAD))
from input_archive import build_download_manifest, persist_input


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def atomic(path, value):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def clean_runtime_env():
    env = dict(os.environ)
    env.update(JAX_PLATFORMS="tpu,cpu", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(key, None)
    return env


def python_path(venv):
    path = venv / "bin" / "python"
    require(path.is_file(), "Python environment is not ready: " + str(path))
    return path


def install_environment(label, uv, venv, version, lockfile, run, env):
    require(run(label + "-venv", [str(uv), "venv", "--allow-existing", "--python", version, str(venv)], env), label + " venv setup failed")
    require(run(label + "-install", [str(uv), "pip", "install", "--python", str(python_path(venv)),
                               "--require-hashes", "--index-url", "https://pypi.org/simple", "-r", str(lockfile)], env), label + " dependency install failed")
    return python_path(venv)


def main():
    descriptor = load(PAYLOAD / "round.json")
    require(descriptor.get("schema_version") == "rsi.paired.v1", "wrong paired descriptor")
    require(descriptor.get("round_id") == ROUND_ID, "round id mismatch")
    manifest = descriptor["manifest"]
    sequence = [row["id"] for row in manifest["windows"]]
    status = {
        "schema_version": "rsi.paired.round-status.v1",
        "round_id": ROUND_ID,
        "status": "starting",
        "input_sha256": os.environ.get("RSI_INPUT_SHA256"),
        "execution_sequence": sequence,
        "completed_windows": [],
        "failed_windows": [],
        "budget": manifest["budget"],
        "started_at_unix": time.time(),
    }

    def save_status(**changes):
        status.update(changes)
        atomic(OUTPUT / "round_status.json", status)

    persist_input(PAYLOAD, OUTPUT, ROUND_ID, WORK)
    runs = OUTPUT / "runs"
    logs = runs / "logs"
    runs.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    save_status(status="running", input_persistence="ready")
    env = clean_runtime_env()
    status["failures"] = []

    def run(label, command, command_env=env, windows=()):
        ids = [row["id"] for row in windows]
        previous = list(status["completed_windows"])
        progress_path = logs / (label + ".json")
        log_path = logs / (label + ".log")
        save_status(stage=label, device_progress=None)

        def checkpoint():
            if not progress_path.is_file():
                return {}
            current = load(progress_path)
            done, pending = current["completed"], current["reserved"]
            require(ids[:len(done) + len(pending)] == done + pending, "Unexpected window order")
            require(current["reserved_events"] == 20 * len(pending), "Invalid event reservation")
            save_status(device_progress=current, completed_windows=previous + done)
            return current

        child_env = dict(command_env, RSI_DEVICE_PROGRESS=str(progress_path))
        with log_path.open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, cwd=PAYLOAD, env=child_env, stdout=log,
                                  stderr=subprocess.STDOUT) as child:
                deadline = time.monotonic() + 7200
                try:
                    while child.poll() is None and time.monotonic() < deadline:
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            checkpoint()
                    timed_out = child.poll() is None
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait()
        current = checkpoint()
        if child.returncode == 0 and current.get("completed", []) == ids:
            return True
        reason = "timeout" if timed_out else ("nonzero_exit" if child.returncode else "incomplete_windows")
        # Mirror the failure class only. Logs can contain private URLs and environment details.
        with log_path.open("rb") as stream:
            stream.seek(max(0, log_path.stat().st_size - 16384))
            tail = stream.read().decode(errors="replace")
        diagnostic = next((name for name in ("MosaicError", "XlaRuntimeError", "MemoryError", "ModuleNotFoundError",
                           "ValueError", "AssertionError", "RuntimeError", "ImportError", "TypeError")
                           if name + ":" in tail), reason)
        status["failures"].append(dict(stage=label, error=reason, diagnostic=diagnostic,
                                       exit_code=child.returncode, progress=current))
        status["failed_windows"].extend(current.get("reserved", []))
        save_status(failed_stage=status["failures"][0]["stage"], error=reason, exit_code=child.returncode)
        return False

    uv = PAYLOAD / "tooling" / "uv"
    require(uv.is_file(), "bundled uv is missing")
    flex_windows = [w for w in manifest["windows"] if w["family"] == "flex_packed"]
    flex_python = install_environment("flex", uv, WORK / "venv-flex", "3.12.3",
                                      PAYLOAD / "requirements.lock", run, env)
    run("flex", [str(flex_python), "-B", "-u", "measure.py", "device", "flex", str(runs / "flex")],
        windows=flex_windows)
    # The Decode arm has independent inputs, environment, and measurement budget.
    decode_windows = [w for w in manifest["windows"] if w["family"] == "mla_decode"]
    if decode_windows:
        main_python = install_environment("main", uv, WORK / "venv-main", "3.11.15",
                                          PAYLOAD / "main-requirements.lock", run, env)
    for row in decode_windows:
        arm, direction = row["arm"], row["direction"]
        label = row["id"].replace(":", "_")
        dest = runs / "mla_decode" / arm / direction
        run(label, [str(main_python), "-B", "-u", "measure.py", "device", arm, str(dest), direction],
            windows=[row])
    if status["failures"]:
        save_status(status="failed", exit_code=1, completed_at_unix=time.time())
        build_download_manifest(OUTPUT, ROUND_ID)
        return 1
    require(status["completed_windows"] == sequence, "execution sequence incomplete")
    save_status(status="completed", completed_at_unix=time.time(), exit_code=0)
    build_download_manifest(OUTPUT, ROUND_ID)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        if OUTPUT.exists():
            path = OUTPUT / "round_status.json"
            status = load(path) if path.is_file() else {"schema_version": "rsi.paired.round-status.v1", "round_id": ROUND_ID}
            reason = str(error) if isinstance(error, ValueError) and str(error).endswith("setup failed") else type(error).__name__
            if status.get("stage", "").endswith("-install"):
                reason = "dependency install failed"
            atomic(path, dict(status, status="failed", error_type=type(error).__name__, error=reason, exit_code=1))
        raise
