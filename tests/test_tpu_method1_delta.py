"""Offline transfer and identity tests for reusing an already uploaded ZIP."""

import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import tpu_method1 as m
import tpu_method1_delta as d


def pack(path, change):
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        z.writestr("launch_round.py", change)
        z.writestr("payload/input", bytes(range(256)) * 4096)
        if change:
            z.writestr("payload/other", b"extra")


@pytest.fixture
def pair(tmp_path):
    base, target, patch, out = [
        tmp_path / (s + ".zip") for s in ("base", "target", "delta", "out")
    ]
    pack(base, "")
    pack(target, "changed")
    d.make_delta(base, target, patch)

    def restore():
        d.restore_delta(base, patch, out, *hashes, target.stat().st_size)

    hashes = [m.sha(p) for p in (base, patch, target)]
    return SimpleNamespace(**locals())


def test_roundtrip(pair):
    pair.restore()
    assert pair.out.read_bytes() == pair.target.read_bytes()
    assert pair.patch.stat().st_size < pair.target.stat().st_size


@pytest.mark.parametrize("index", [0, 1, 2])
def test_mismatch(pair, index):
    pair.hashes[index] = "0" * 64
    with pytest.raises(ValueError):
        pair.restore()


def test_delta_transfer_and_no_duplicate_submission(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "launch_round.py").write_text("raise SystemExit(0)")
    (src / "payload").mkdir()
    (src / "payload/data").write_bytes(bytes(range(256)) * 4096)
    files = {
        p.relative_to(src).as_posix(): m.sha(p) for p in src.rglob("*") if p.is_file()
    }
    plan = {
        "name": "rsi-reuse",
        "round_id": "round-03",
        "checks": ["cpu"],
        "files": files,
    }
    base = tmp_path / "base.zip"
    m.package(plan, src, base)
    (src / "launch_round.py").write_text("pass")
    files["launch_round.py"] = m.sha(src / "launch_round.py")
    root = "/models/skypilot-inputs/" + "a" * 32 + "/"
    reuse = d.SharedBase(base, {"path": root + base.name, "sha256": m.sha(base)})
    state = tmp_path / "state"
    events = []

    def upload(path):
        events.append("upload")
        assert path.name.endswith("-delta.zip")
        return root + path.name

    def submit(path, confirm):
        events.append("submit")
        yaml = path.read_text()
        assert root + base.name in yaml and "restore_delta(" in yaml
        confirm("tester-" + path.stem + "-00112233")

    api = SimpleNamespace(submit=submit, upload=upload, queue=list)
    for i in range(2):
        with pytest.raises(RuntimeError, match="unconfirmed"):
            m.execute(plan, src, state, lambda *_: {"cpu": True}, api, reuse=reuse)
    assert events == ["upload", "submit"]
    assert m.read(state / "intent.json")["zip_sha256"] == m.sha(state / "rsi-reuse.zip")
    assert m.read(state / "delta-upload.json")["sha256"] == m.sha(
        state / "rsi-reuse-delta.zip"
    )
    assert not (state / "upload.json").exists()


def test_offline_reuse_roundtrip_and_changed_receipts(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    launch = src / "launch_round.py"
    launch.write_text("print(1)")
    base = tmp_path / "old"
    state = tmp_path / "new"
    plan = {
        "name": "rsi-parent",
        "round_id": "round-02",
        "checks": ["cpu"],
        "files": {launch.name: m.sha(launch)},
    }

    def gate(*args):
        return {"cpu": True}

    seal = m.execute(plan, src, base, gate)
    remote = "/models/skypilot-inputs/" + "1" * 32 + "/rsi-parent.zip"
    m.write(base / "upload.json", {"path": remote, "sha256": seal["sha256"]})
    reuse = d.SharedBase.from_state(base)
    launch.write_text("print(2)")
    child = dict(
        plan, name="rsi-new", round_id="round-03", files={launch.name: m.sha(launch)}
    )
    m.execute(child, src, state, gate, reuse=reuse)
    assert (state / "rsi-new-delta.zip").exists()
    assert not (state / "intent.json").exists()
    m.write(base / "upload.json", {"path": remote, "sha256": "a" * 64})
    with pytest.raises(ValueError):
        d.SharedBase.from_state(base)
    m.write(
        base / "upload.json", {"path": remote + "/../bad.zip", "sha256": seal["sha256"]}
    )
    with pytest.raises(ValueError):
        d.SharedBase.from_state(base)


def test_bad_delta_range_cannot_read_outside_archive(pair):
    path = pair.patch.with_name("broken.zip")
    with ZipFile(path, "w") as z:
        z.writestr("literal.bin", b"")
        z.writestr("ranges.json", "[[-1, 32]]")
    with pytest.raises(ValueError):
        d.restore_delta(
            pair.base,
            path,
            pair.out,
            pair.hashes[0],
            m.sha(path),
            pair.hashes[2],
            pair.target.stat().st_size,
        )
    assert not pair.out.exists() or pair.out.stat().st_size == 0
