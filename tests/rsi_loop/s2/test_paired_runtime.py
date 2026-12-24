import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_window_grammar(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from tpu_method1 import valid_execution_window_id
    for good in ("flex_packed:M00:Q:forward", "mla_decode:decode:MLA-X:reverse"):
        assert valid_execution_window_id(good)
    for bad in (None, "a:b:c:forward:more", "a::b:reverse", "a:../b:c:forward", "a:b:c:Reverse"):
        assert not valid_execution_window_id(bad)


@pytest.mark.parametrize("nested_runner", [False, True])
@pytest.mark.parametrize("fail", [None, "install", "flex"])
def test_paired_entrypoint(tmp_path, fail, nested_runner):
    source = tmp_path / "source"
    payload = source / "payload"
    (payload / "tooling").mkdir(parents=True)
    runner = payload / "run_batch.py" if nested_runner else source / "run_batch.py"
    runner.write_bytes((ROOT / "tools/rsi_device/run_batch.py").read_bytes())
    (payload / "input_archive.py").write_text("""
write_json = None
def persist_input(root, out, rid, work):
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir()

def build_download_manifest(out, rid):
    (out / "sealed").write_bytes((out / "round_status.json").read_bytes())
""")
    windows = [dict(id="flex_packed:XA:P:forward", family="flex_packed", arm="P", direction="forward"),
               dict(id="mla_decode:decode:MLA-X:reverse", family="mla_decode", arm="MLA-X", direction="reverse")]
    spec = dict(schema_version="rsi.paired.v1", round_id="round-11", manifest=dict(windows=windows, budget={}),
                execution_sequence=[w["id"] for w in windows])
    (payload / "round.json").write_text(json.dumps(spec))
    uv = payload / "tooling/uv"
    uv.write_text("""#!/usr/bin/env python3
from pathlib import Path
import os, sys
args = sys.argv[1:]
if args[0] == "venv":
    env = Path(args[-1])
    assert args[args.index("--python") + 1] == {"venv-flex":"3.12.3", "venv-main":"3.11.15"}[env.name]
    (env / "bin").mkdir(parents=True)
    (env / "bin/python").symlink_to(sys.executable)
else:
    assert "--require-hashes" in args
    assert Path(args[-1]).name == ("requirements.lock" if "venv-flex" in str(args) else "main-requirements.lock")
    sys.exit(int(os.environ["FAIL_INSTALL"]))
""")
    uv.chmod(0o755)
    (payload / "measure.py").write_text("""
import sys, json, os
from pathlib import Path
assert sys.argv[2] == "flex" or sys.argv[4] == "reverse"
Path(sys.argv[3]).mkdir(parents=True)
flex = sys.argv[2] == "flex"
wid = "flex_packed:XA:P:forward" if flex else "mla_decode:decode:MLA-X:reverse"
failed = flex and os.environ["FAIL_FLEX"] == "1"
if "RSI_DEVICE_PROGRESS" in os.environ:
    Path(os.environ["RSI_DEVICE_PROGRESS"]).write_text(json.dumps(dict(
        phase="tracing" if failed else "measured", completed=[] if failed else [wid],
        reserved=[wid] if failed else [], reserved_events=20 if failed else 0)))
if failed:
    print("MosaicError: failed to legalize operation with credential=FAKE_SECRET")
    raise SystemExit(9)
""")
    env = dict(os.environ, ROUND_ID="round-11", TPU_OUTPUT_DIR=str(tmp_path / "out"),
               TPU_INPUT_ARCHIVE_WORK_DIR=str(tmp_path / "work"), FAIL_INSTALL=str(int(fail=="install")),
               FAIL_FLEX=str(int(fail=="flex")))
    proc = subprocess.run([sys.executable, "-B", str(runner)], env=env)
    out = tmp_path / "out/round-11"
    status = json.loads((out / "round_status.json").read_bytes())
    assert (out / "sealed").is_file() is (fail != "install")
    assert proc.returncode == int(bool(fail))
    assert status["status"] == ("failed" if fail else "completed")
    if not fail:
        assert status["completed_windows"] == spec["execution_sequence"]
    elif fail == "install":
        assert "dependency install failed" in status["error"]
        assert status["failed_stage"] == "flex-install"
    else:
        assert status["failed_stage"] == "flex"
        assert status["failures"][0]["diagnostic"] == "MosaicError"
        assert status["failures"][0]["progress"]["reserved_events"] == 20
        assert status["completed_windows"] == [windows[1]["id"]]
        assert status["failed_windows"] == [windows[0]["id"]]
        assert "FAKE_SECRET" not in json.dumps(status)


def test_no_credit_for_unchecked_layouts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools/rsi_device"))
    import measure
    reports = {}
    cases = ["first", "last"]
    evidence = {"passed": True, "n": 100663296, "max_abs": 0.0001}
    one = measure.flex_checkpoint(reports, cases, "first", evidence, "ref1")
    assert one["status"] == "running" and one["layouts_checked"] == cases[:1]
    with pytest.raises(ValueError):
        measure.flex_checkpoint(reports, cases, "first", evidence, "ref1")
    two = measure.flex_checkpoint(reports, cases, "last", evidence, "ref2")
    assert two["status"] == "passed" and two["layouts_checked"] == cases
    assert two["layout_results"]["first"]["reference_sha256"] == "ref1"


def test_flex_only_scoped_vmem_contract(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools/rsi_device"))
    import measure
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--existing=1")
    measure.configure_flex_tpu()
    measure.configure_flex_tpu()
    assert os.environ["LIBTPU_INIT_ARGS"].split() == ["--existing=1", "--xla_tpu_scoped_vmem_limit_kib=98304"]
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_scoped_vmem_limit_kib=16384")
    with pytest.raises(ValueError, match="VMEM"):
        measure.configure_flex_tpu()


def test_flex_trace_reservation_survives_parser_failure(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools/rsi_device"))
    import measure
    dst = tmp_path / "progress.json"
    monkeypatch.setenv("RSI_DEVICE_PROGRESS", str(dst))
    rows = [dict(id="first", events=20), dict(id="second", events=20)]
    measure.progress("tracing", rows, [])
    progress = json.loads(dst.read_text())
    assert progress["reserved"] == ["first", "second"] and progress["completed"] == []
    assert progress["reserved_events"] == 40
    measure.progress("measured", [], rows)
    assert json.loads(dst.read_text())["completed"] == ["first", "second"]
