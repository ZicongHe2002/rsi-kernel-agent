"""Read-only replay of the packed Flex snapshot and its multi-control contrasts."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from ..contracts import ArtifactRef, Decision, EvaluationBundle, Evidence, Run
from ..memory_projection import freeze_memory_source, open_memory_source
from .memory import MemoryProjection


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def reconstruct_effect(relation, rows, snapshot):
    """Use the CSV solely for pairing and cross-check against unrounded run events."""
    _require(relation["scope"] == "flex_attention_fwd" and relation["job"] == "1451", "wrong origin")
    layout = relation["case_id"]
    inputs, refs, stats = {}, {}, {}
    for side in ("control", "trial"):
        by_sweep = {}
        for rid in relation[side + "_runs"].split("|"):
            row = rows[rid]
            sweep = row["sweep"]
            _require(sweep not in by_sweep and row["case"] == layout and row["arm"] == relation[side]
                     and row["role"] == relation[side + "_stage"], "pair mismatch")
            samples = row["samples_ps"]
            _require(len(samples) == 20 and all(type(t) is int and t > 0 for t in samples), "invalid window")
            by_sweep[sweep] = row
        _require(set(by_sweep) == {0, 1}, "incomplete pair")
        refs[side] = [by_sweep[i]["run"] for i in (0, 1)]
        inputs[side] = [by_sweep[i]["samples_ps"] for i in (0, 1)]
        stats[side] = median(inputs[side][0] + inputs[side][1])
        _require(abs(stats[side] / 1e9 - float(relation[side + "_ms"])) < 1e-9, "summary disagrees with raw samples")
    pairs = [dict(layout=layout, direction=d, control=refs["control"][i], trial=refs["trial"][i])
             for i, d in enumerate(("forward", "reverse"))]
    return dict(schema_version="rsi.effect.v2", effect_id=_digest([snapshot, relation["method"], pairs]),
                method_ids=[relation["method"]], scope="main_kernel", workload_digest=_digest([snapshot, layout]),
                previous_context=dict(stage=relation["control_stage"], arm=relation["control"]),
                control_run_refs=refs["control"], trial_run_refs=refs["trial"], pairs=pairs,
                raw_stats_digest=_digest([pairs, inputs]), protocol_version="job1451.main_kernel.ps.v1",
                delta=stats, status="observed", provenance="imported_unverified", snapshot=snapshot)


def _verify_public(root):
    base = root / "flex-kmem-1451/memory"
    doc = json.loads((base / "manifest.json").read_bytes())
    _require(doc["counts"]["runs"] == 320 and doc["counts"]["shapes"] == 16 and doc["files"], "KM counts")
    for name, expected in doc["files"].items():
        path = base / name
        _require(path.resolve().is_relative_to(base.resolve()) and not path.is_symlink(), "unsafe KM reference")
        _require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == expected, "KM file digest")
    return len(doc["files"])


def read_flex_snapshot(root: Path, receipt: dict, *, check_public=False):
    artifacts = root / ".artifacts"
    store = artifacts / "flex-packed16-e74c691/memory"
    source = open_memory_source(store / "store.sqlite3", store / "artifacts")
    meta = receipt["snapshot"]
    frozen = freeze_memory_source(source, (meta["id"],), source_namespace="packed16")
    snapshot, = frozen.snapshots
    snapshot.pop("records")
    _require(snapshot == meta, "snapshot receipt mismatch")
    records = {obj.id: obj for obj in frozen.history()}
    _require(len(records) == meta["record_count"], "snapshot inventory mismatch")
    runs = {obj.id for obj in records.values() if isinstance(obj, Run)}
    bundles = {obj.id for obj in records.values() if isinstance(obj, EvaluationBundle)}
    bindings = receipt["bindings"]
    _require(runs == {b["run"] for b in bindings} and bundles == {b["evaluation"] for b in bindings}
             and len(runs) == len(bundles) == len(bindings) == 320, "non-bijective bindings")
    refs = {name: ArtifactRef(**row) for name, row in receipt["refs"].items()}
    read = frozen.artifacts.read
    report = json.loads(read(refs["report.json"]))
    _require(report["zip_sha256"] == json.loads(read(refs["state/seal.json"]))["sha256"] and
             report["fixture_sha256"] == refs["fixture.json"].digest and report["complete"] is True,
             "archived input binding")
    report_rows = {row["run_id"]: row for row in report["rows"]}
    _require(len(report_rows) == len(report["rows"]) == len(runs), "invalid device inventory")
    rows, traces, events = {}, {}, set()
    with ZipFile(io.BytesIO(read(refs["xplanes.zip"]))) as archive:
        for b in bindings:
            run, ev = records[b["run"]], records[b["evaluation"]]
            _require(run.candidate_id == b["candidate"] and run.context_id == b["context"] and ev.run_id == run.id
                     and ev.correctness == "passed" and ev.timing_validity == "valid" and not ev.confirmed
                     and list(ev.evidence_ids) == b["evidence"], "run/evaluation mismatch")
            evidence = [records[k] for k in ev.evidence_ids]
            _require(all(isinstance(e, Evidence) and e.run_id == run.id for e in evidence), "foreign evidence")
            timing, = [e for e in evidence if e.evidence_kind == "measured_timing"]
            src = timing.source
            rid = src["run_id"]
            _require(rid not in rows and src["job_id"] == 1451 and src["sha256"] == report["zip_sha256"]
                     and src["workload"] == b["case"] and src["sweep"] == b["sweep"], "timing origin")
            raw = json.loads(read(timing.artifacts[0]))
            item = json.loads(read(timing.artifacts[1]))
            _require(raw == report_rows[rid] and raw["qualified"] is True and raw["numbers"]["passed"] is True
                     and raw["numbers"]["n"] == 100663296 and all(raw[k] == b[k] for k in ("case", "sweep", "role", "arm")),
                     "raw row mismatch")
            _require(records[run.candidate_id].identity.source_digest == report["compiled"][b["arm"]]["arm"]["kernel_sha256"],
                     "candidate source mismatch")
            window, = raw["windows"]
            path = window["path"]
            if path not in traces:
                traces[path] = hashlib.sha256(archive.read(path)).hexdigest()
            times = window["samples_ps"]
            _require(traces[path] == window["sha256"] and len(times) == 20 and times == item["device_ps"]
                     and all(type(t) is int and t > 0 for t in times) and timing.unit == "ms"
                     and median(times) / 1e9 == timing.value == ev.latency_ms, "trace or sample mismatch")
            for i in range(len(times)):
                key = (window["sha256"], window["first_step"] + i)
                _require(key not in events, "duplicate device event")
                events.add(key)
            rows[rid] = dict(b, samples_ps=times)
    projection = MemoryProjection()
    with (artifacts / "flex-method-effects-1451/method-effects.csv").open(encoding="utf-8-sig", newline="") as data:
        for relation in csv.DictReader(data):
            effect = reconstruct_effect(relation, rows, meta["digest"])
            _require(projection.import_record(effect)["status"] == "imported", "invalid or duplicate relation")
    markers = sum(isinstance(obj, Decision) and obj.details.get("type") == "workflow_result.v1" for obj in records.values())
    stats = dict(snapshot_digest=meta["digest"], device_samples=len(events), layouts=len({r["case"] for r in rows.values()}),
                 configuration_attempts=len({(r["case"],r["arm"]) for r in rows.values()}), traces=len(traces),
                 method_effects=len(projection.rows), workflow_result_v1=markers, trust="imported_unverified")
    _require((stats["layouts"], len(events), len(projection.rows), markers) == (16,6400,112,0), "incomplete replay")
    if check_public:
        stats["public_files_checked"] = _verify_public(artifacts)
    return stats, list(projection.rows.values())
