"""Offline rehearsal on a sealed paired ZIP. Replace only uv and device subprocesses."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import tpu_method1 as method1
from tpu_method1_bootstrap import unpack
from tpu_method1_launcher import run


def emulate(commands):
    class Process:
        def __init__(self, argv, *, env, **kwargs):
            self.returncode = 0
            if argv[1] == "venv":
                python = Path(argv[-1]) / "bin/python"
                python.parent.mkdir(parents=True)
                python.symlink_to(sys.executable)
            elif argv[1] == "pip":
                assert "--require-hashes" in argv
            else:
                assert argv[3:5] == ["measure.py", "device"]
                label = argv[5]
                ids = [w["id"] for w in commands if (w["family"] == "flex_packed" if label == "flex"
                       else w["arm"] == label and w["direction"] == argv[7])]
                record = dict(phase="offline_rehearsal", completed=ids, reserved=[], reserved_events=0)
                Path(env["RSI_DEVICE_PROGRESS"]).write_text(json.dumps(record))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def poll(self):
            return self.returncode

    return Process


def worker(entry):
    spec = method1.read(entry.parent / "round.json")
    sys.path.insert(0, str(entry.parent))
    with patch.object(subprocess, "Popen", emulate(spec["manifest"]["windows"])):
        runpy.run_path(str(entry), run_name="__main__")


def rehearse(archive, seal, report):
    with tempfile.TemporaryDirectory(prefix="rsi-transport-") as tmp:
        work, shared = Path(tmp) / "work", Path(tmp) / "shared"
        shared.mkdir()
        unpack(archive, work, seal["sha256"], seal["members"], seal["uncompressed"])
        payload = work / "payload"
        # Never execute an unreviewed archive entry.
        for path, expected in [(work / "launch_round.py", ROOT / "tools/tpu_method1_launcher.py"),
                               (payload / "run_batch.py", ROOT / "tools/rsi_device/run_batch.py")]:
            assert path.read_bytes() == expected.read_bytes()
        assert method1.sha(payload / "input_archive.py") == "e02dbf3a0bba18b9103b3fb9e438081f7e9d0f274fa8928b85ce909a894bf3f3"
        spec = method1.read(payload / "round.json")
        rid = spec["round_id"]
        spawn = subprocess.Popen

        def launch(argv, **kwargs):
            assert argv[-1] == str(payload / "run_batch.py")
            return spawn([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", argv[-1]], **kwargs)

        with patch.dict(os.environ, ROUND_ID=rid, RSI_INPUT_SHA256=seal["sha256"]), patch.object(subprocess, "Popen", launch):
            code = run(work, shared)
        receipt = method1.read(shared / rid / "publication_manifest.json")
        method1.require_success({"status": "SUCCEEDED"}, receipt)
        assert code == 0 and receipt["input_zip_sha256"] == method1.sha(archive)
        assert receipt["archive"]["sha256"] == method1.sha(shared / rid / "results.zip")
        with zipfile.ZipFile(shared / rid / "results.zip") as z:
            assert z.testzip() is None
            status = json.loads(z.read("round_status.json"))
            assert status["completed_windows"] == spec["execution_sequence"]
            assert "input.tar" in z.namelist()
        method1.write(report, dict(evidence_kind="offline_rehearsal", device_events=0,
                                   replaced=["uv", "device subprocesses"], archive=seal["sha256"],
                                   transport_complete=receipt["publication_complete"],
                                   inventory_windows=len(status["completed_windows"]),
                                   results=receipt["archive"], performance_verified=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]))
    else:
        archive, seal, report = map(Path, sys.argv[1:])
        rehearse(archive, method1.read(seal), report)
