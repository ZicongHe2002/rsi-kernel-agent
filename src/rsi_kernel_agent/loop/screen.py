"""Project audited, bidirectional screens into scope-limited observations."""
from __future__ import annotations

import hashlib
import json
from math import log
from statistics import median, quantiles
from typing import Any, Mapping, Sequence

from .effects import MethodEffectV2

DIRECTIONS = ("forward", "reverse")
CONTRACTS = {
    "flex_packed": ("main_kernel", "P", tuple("PQABCD")),
    "mla_decode": ("public_call", "MLA-P", ("MLA-P", "MLA-0", "MLA-X")),
}


def digest(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _p50_ms(samples: Sequence[int]) -> float:
    return median(samples) / 1_000_000_000


def _p90(samples: Sequence[int]) -> float:
    return quantiles(samples, n=10, method="inclusive")[8]


def compare_windows(rows: Sequence[Mapping[str, Any]], control: str, trial: str, rule: Mapping[str, float]) -> dict[str, Any]:
    if len({(r["layout"], r["scope"]) for r in rows}) != 1:
        raise ValueError("mixed block")
    data = {(r["arm"], r["direction"]): r["samples_ps"] for r in rows}
    if len(data) != len(rows):
        raise ValueError("duplicate window")
    p, x = [[median(data[a, d]) for d in DIRECTIONS] for a in (control, trial)]
    drift = abs(p[1] - p[0]) / p[0]
    gains = [(before - after) / before for before, after in zip(p, x)]
    stable = drift <= rule["max_drift"]
    pooled = {arm: median(data[arm, "forward"] + data[arm, "reverse"]) for arm in (control, trial)}
    return {"control": control, "trial": trial, "drift": drift, "stable": stable,
            "gain_by_sweep": gains, "passed": stable and min(gains) > rule["min_gain_exclusive"],
            "pooled_gain": 1 - pooled[trial] / pooled[control]}


def _paired(rows: Sequence[Mapping[str, Any]], control: str) -> tuple[dict[tuple[str, str], Mapping[str, Any]], tuple[str, ...]]:
    if not rows or rows[0].get("family") not in CONTRACTS:
        raise ValueError("unknown screen family")
    family, layout = rows[0]["family"], rows[0]["layout"]
    scope, parent, arms = CONTRACTS[family]
    if control != parent or len(rows) != 2 * len(arms):
        raise ValueError("incomplete comparison")
    data, programs = {}, {}
    for row in rows:
        arm, direction = row.get("arm"), row.get("direction")
        if (arm not in arms or direction not in DIRECTIONS or (arm, direction) in data
                or row.get("family") != family or row.get("layout") != layout
                or row.get("scope") != scope
                or row.get("id") != f"{family}:{layout}:{arm}:{direction}"):
            raise ValueError("window binding")
        samples = row.get("samples_ps", [])
        if row.get("events") != 20 or len(samples) != 20 or any(type(t) is not int or t <= 0 for t in samples):
            raise ValueError("invalid samples")
        identity = (row.get("program_id"), row.get("executable"))
        if (type(identity[0]) not in (int, str) or identity[0] == "" or not identity[1]
                or not row.get("trace_sha256") or programs.setdefault(arm, identity) != identity):
            raise ValueError("program binding")
        data[arm, direction] = row
    return data, arms


def project_layout(rows: Sequence[Mapping[str, Any]], control: str, *, job: int, descriptor: str,
                   prediction: Mapping[str, Any], rule: Mapping[str, float]) -> dict[str, Any]:
    data, arms = _paired(rows, control)
    family, layout, scope = (rows[0][key] for key in ("family", "layout", "scope"))
    if not descriptor or not job or rule.get("allow_promotion", False) is not False:
        raise ValueError("wrong screen binding")
    if prediction.get("layout", layout) != layout:
        raise ValueError("prediction layout")
    times = {arm: median(data[arm, "forward"]["samples_ps"] + data[arm, "reverse"]["samples_ps"]) for arm in arms}
    pids = {arm: data[arm, "forward"]["program_id"] for arm in arms}
    comparisons = {arm: compare_windows(rows, control, arm, rule) for arm in arms if arm != control}
    stable = all(item["stable"] for item in comparisons.values())
    passed = sorted(arm for arm, item in comparisons.items() if item["passed"])
    misses, interaction, ratios = [], None, {}
    label_arm = "Q" if family == "flex_packed" else "MLA-X"
    if family == "flex_packed":
        names, bits = prediction.get("hypotheses"), prediction.get("bits", "")
        if names != list("RFNU") or len(bits) != len(names) or set(bits) - set("01"):
            raise ValueError("prediction width or order")
        if stable:
            misses = [name for name, bit in zip(names, bits) if (bit == "1") != ("Q" in passed)]
            ratios = {a + "/" + b: times[a] / times[b] for a, b in (("B", "A"), ("C", "B"), ("D", "A"), ("D", "C"), ("A", "P"), ("C", "Q"))}
            if len({pids[arm] for arm in "ABCD"}) == 4:
                interaction = log(ratios["D/A"]) - log(ratios["C/B"])
    elif stable and label_arm not in passed:
        misses = [prediction.get("claim", "probe_vs_parent")]
    effects = []
    if stable:
        for arm, comparison in comparisons.items():
            pairs = [dict(layout=layout, direction=d, control=data[control, d]["id"], trial=data[arm, d]["id"])
                     for d in DIRECTIONS]
            raw = [data[name, d] for d in DIRECTIONS for name in (control, arm)]
            key = f"job:{job}:{family}:{layout}:{arm}"
            effect = MethodEffectV2(
                effect_id=key, method_ids=[family + ":" + arm], scope=scope,
                workload_digest=digest([descriptor, family, layout]),
                previous_context={"parent": control, "layout": layout, "descriptor": descriptor,
                                  "program": pids[arm], "control_program": pids[control], "trial": arm, "job": job},
                control_run_refs=[pair["control"] for pair in pairs], trial_run_refs=[pair["trial"] for pair in pairs],
                pairs=pairs, raw_stats_digest=digest(raw), protocol_version="rsi.paired.v1",
                delta={"control": times[control], "trial": times[arm]}, status="observed",
                provenance=f"live:method1:{job}:screen_only").to_dict()
            effect.update(confirmation=False, workload=family, evidence_id=key, created=job,
                          screen=comparison, units="ps", prediction_status="contradicted" if arm == label_arm and misses else "observed",
                          counterexamples=misses if arm == label_arm else [],
                          program_aliases=sorted(other for other in arms if other != arm and pids[other] == pids[arm]))
            effects.append(effect)
    return {"layout": layout, "p50_ms": {key: value / 1_000_000_000 for key, value in times.items()},
            "control_drift": comparisons[label_arm]["drift"], "passed": passed, "misses": misses,
            "effects": effects, "ratios": ratios, "interaction_log": interaction, "program_ids": pids,
            "independent_programs_passed": len({pids[arm] for arm in passed} - {pids[control]}),
            "comparisons": comparisons, "observed_label": label_arm in passed if stable else None}


def project_screen(manifest: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], report: Mapping[str, Any], *, descriptor: str, archive: str) -> dict[str, Any]:
    if (report.get("decision") != "retain" or report.get("confirmation") is not False
            or report.get("scope") != "screen_only" or manifest.get("predictions_frozen") is not True):
        raise ValueError("screen report contract")
    expected = manifest.get("windows", [])
    expected_ids = [row["id"] for row in expected]
    actual_ids = [row.get("id") for row in rows]
    report_rows = report.get("windows", [])
    report_ids = [row.get("id") for row in report_rows]
    if actual_ids != expected_ids or len(set(actual_ids)) != len(actual_ids) or report_ids != expected_ids or len(set(report_ids)) != len(report_ids):
        raise ValueError("screen window inventory")
    if report.get("n_windows") != len(rows) or report.get("device_samples") != sum(len(row.get("samples_ps", [])) for row in rows):
        raise ValueError("screen count")
    actual, saved_rows = {row["id"]: row for row in rows}, {row["id"]: row for row in report_rows}
    for spec in expected:
        row, saved = actual[spec["id"]], saved_rows[spec["id"]]
        if any(row.get(key) != spec.get(key) for key in ("id", "family", "layout", "scope", "arm", "direction", "events")):
            raise ValueError("screen manifest mismatch")
        if (saved.get("scope") != row.get("scope") or saved.get("executable") != row.get("executable")
                or saved.get("trace_sha256") != row.get("trace_sha256")
                or saved.get("stats", {}).get("p50_ps") != median(row["samples_ps"])
                or saved.get("stats", {}).get("p90_ps") != _p90(row["samples_ps"])):
            raise ValueError("screen statistic or identity mismatch")
    predictions = {row.get("layout"): row for row in manifest.get("predictions", []) if row.get("layout")}
    ordered_keys, seen = [], set()
    for spec in expected:
        key = (spec["family"], spec["layout"])
        if key not in seen:
            seen.add(key)
            ordered_keys.append(key)
    effects, errors, layouts = [], {}, []
    for family, layout in ordered_keys:
        block = [actual[spec["id"]] for spec in expected if spec["family"] == family and spec["layout"] == layout]
        prediction = dict(predictions.get(layout, {"claim": "probe_vs_parent"}), layout=layout)
        projected = project_layout(block, "P" if family == "flex_packed" else "MLA-P", job=report["job"], descriptor=descriptor, prediction=prediction, rule=manifest["screen"])
        saved_comparison = report.get("comparisons", {}).get(layout if family == "flex_packed" else "decode")
        if saved_comparison != projected["comparisons"]:
            raise ValueError("screen comparison mismatch")
        layouts.append(projected)
        for name in projected["misses"]:
            errors.setdefault(name, []).append(layout)
        effects.extend(projected["effects"])
    return {"schema_version": "rsi.screen-projection.v1", "job": report["job"], "descriptor": descriptor,
            "archive": archive, "scope": "screen_only", "confirmation": False, "layouts": layouts,
            "effects": effects, "prediction_errors": errors,
            "independent_programs": sum(item["independent_programs_passed"] for item in layouts)}


def persist_screen(result: Mapping[str, Any], root) -> str:
    from pathlib import Path
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path = root / "screen-projection.v1.json"
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise ValueError("screen projection conflict")
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(payload, encoding="utf-8")
        temp.replace(path)
    digest_path = root / "screen-projection.sha256"
    digest = hashlib.sha256(payload.encode()).hexdigest()
    if digest_path.exists() and digest_path.read_text(encoding="utf-8").strip() != digest:
        raise ValueError("screen digest conflict")
    if not digest_path.exists():
        digest_path.write_text(digest + "\n", encoding="utf-8")
    return digest
