"""Independent Flex geometry and experiment-plan helpers.

The geometry implementation uses interval intersections. It does not reuse the
row-by-row oracle in the test fixture, so production calculations and oracle
checks remain independent.
"""
from __future__ import annotations

import random
from itertools import combinations, product
from typing import Any, Iterable, Mapping


def _validate_lengths(lengths: Iterable[int], total: int) -> tuple[int, ...]:
    values = tuple(lengths)
    if not values or any(type(n) is not int or n <= 0 for n in values) or sum(values) != total:
        raise ValueError("invalid packed input")
    return values


def _causal_pairs_in_ranges(qlo: int, qhi: int, klo: int, khi: int) -> int:
    """Count (q, k) with q in [qlo,qhi), k in [klo,khi), k <= q."""
    first = max(qlo, klo)
    if first >= qhi or klo >= khi:
        return 0
    end = min(qhi, khi)
    n = max(0, end - first)
    tail = max(0, qhi - max(first, khi))
    return n * (first - klo + 1) + n * (n - 1) // 2 + tail * (khi - klo)


def geometry_for_lengths(lengths: Iterable[int], *, total: int = 8192, block: int = 512) -> dict[str, Any]:
    values = _validate_lengths(lengths, total)
    if type(block) is not int or block <= 0:
        raise ValueError("invalid block")
    intervals: list[tuple[int, int]] = []
    start = 0
    for length in values:
        intervals.append((start, start + length))
        start += length
    counts: dict[tuple[int, int], int] = {}
    row_valid_counts: list[int] = []
    for seg_start, seg_end in intervals:
        q_first = seg_start // block
        q_last = (seg_end - 1) // block
        k_first = q_first
        for q_block in range(q_first, q_last + 1):
            qlo = max(seg_start, q_block * block)
            qhi = min(seg_end, (q_block + 1) * block)
            for k_block in range(k_first, q_block + 1):
                klo = max(seg_start, k_block * block)
                khi = min(seg_end, (k_block + 1) * block)
                if q_block == k_block:
                    value = _causal_pairs_in_ranges(qlo, qhi, klo, khi)
                else:
                    value = max(0, qhi - qlo) * max(0, khi - klo)
                if value:
                    counts[(q_block, k_block)] = counts.get((q_block, k_block), 0) + value
        row_valid_counts.extend(range(1, seg_end - seg_start + 1))
    active = sorted(counts)
    full = sorted(key for key, value in counts.items() if value == block * block)
    full_set = set(full)
    partial = sorted(key for key in counts if key not in full_set)
    useful_pairs = sum(n * (n + 1) // 2 for n in values)
    if sum(counts.values()) != useful_pairs:
        raise AssertionError("interval geometry pair count mismatch")
    return {"lengths": list(values), "total_tokens": total, "block": block,
            "intervals": intervals, "active": active, "full": full, "partial": partial,
            "nonempty_blocks": len(active), "full_blocks": len(full),
            "useful_pairs": useful_pairs, "block_counts": counts,
            "row_valid_counts": row_valid_counts}


def classify_packed_layout(lengths: Iterable[int], *, total: int = 8192, block: int = 512,
                           heads: int = 96, dim: int = 128) -> dict[str, Any]:
    result = geometry_for_lengths(lengths, total=total, block=block)
    useful = 4 * heads * dim * result["useful_pairs"]
    scheduled = result["nonempty_blocks"] * block * block * 4 * heads * dim
    bits = "".join(str(int(x)) for x in (
        8 * result["full_blocks"] < result["nonempty_blocks"],
        result["full_blocks"] <= 4,
        result["nonempty_blocks"] <= 40,
        useful < 235_000_000_000,
    ))
    result.update(useful_flops=useful, scheduled_flops=scheduled, prediction_bits=bits)
    return result


def select_probes(pool: Mapping[str, tuple[Any, ...]], *, budget: int,
                  cost: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Select a deterministic minimum-cost set separating all hypotheses."""
    if budget < 1 or not pool:
        return {"status": "blocked", "selected": [], "uncovered": []}
    items = sorted(pool)
    width = len(next(iter(pool.values())))
    if any(len(vector) != width for vector in pool.values()):
        raise ValueError("prediction vectors must have equal width")
    hypothesis_pairs = list(combinations(range(width), 2))
    cost = cost or {key: 1.0 for key in items}
    best = None
    for size in range(1, min(budget, len(items)) + 1):
        for combo in combinations(items, size):
            covered = [pair for pair in hypothesis_pairs
                       if any(pool[key][pair[0]] != pool[key][pair[1]] for key in combo)]
            score = (len(covered), -sum(cost.get(key, 1.0) for key in combo), tuple(combo))
            if best is None or score > best[0]:
                best = (score, combo, covered)
        if best and len(best[2]) == len(hypothesis_pairs):
            break
    if best is None:
        return {"status": "blocked", "selected": [], "uncovered": hypothesis_pairs}
    selected, covered = list(best[1]), best[2]
    return {"status": "passed" if len(covered) == len(hypothesis_pairs) else "inconclusive",
            "selected": selected, "covered_pairs": len(covered),
            "uncovered": [pair for pair in hypothesis_pairs if pair not in covered], "budget": budget}


_HISTORICAL_LAYOUTS = {
    "H01": (257,383,509,641,769,421,557,559,263,389,521,647,773,431,563,509),
    "H02": (321,353,622,401,494,30,644,515,636,1576,194,1260,220,388,453,85),
    "H03": (110,82,1315,283,1004,1501,693,282,967,1065,815,75),
    "H04": (613,393,351,1601,627,829,1091,1458,539,690),
    "H05": (2501,1140,473,95,273,2772,938),
    "H06": (3162,883,902,1918,1024,303),
    "H07": (6206,1150,504,332),
    "H08": (2277,5915),
    "H09": (624,1004,845,130,245,451,55,717,895,161,3065),
    "H10": (1365,174,288,377,403,266,123,28,456,428,110,607,637,620,537,130,1643),
    "H11": (342,2945,3904,1001), "H12": (8192,),
    "H13": (770,780,435,222,863,515,737,277,2823,104,666),
    "H14": (239,730,2404,727,1398,331,194,250,608,385,402,524),
    "H15": (137,1084,395,482,1919,683,1508,580,137,834,113,320),
    "H16": (184,8008),
}
_STRUCTURAL_LAYOUTS = {
    **{f"M{index:02d}": tuple(n for bit in flags for n in ((1792,128,128) if bit else (128,1792,128)))
       for index, flags in enumerate(product((0,1), repeat=4))},
    "XA": (640,1664,2176,128,128,384,128,384,768,256,128,1408),
    "XB": (384,128,768,640,2176,1664,1408,128,256,128,128,384),
    "XC": (384,1408,2176,384,256,128,640,128,768,128,1664,128),
    "XD": (384,2176,1664,128,128,1408,128,768,128,640,384,256),
    "T1": (384,1024,256,896,128,384,896,256,1664,1792,384,128),
    "T2": (128,1280,256,896,128,384,896,256,1664,1792,384,128),
    "T3": (128,1280,384,896,128,384,896,256,1664,1792,256,128),
    "T4": (128,256,384,896,128,384,896,1280,1664,1792,256,128),
    "T5": (128,256,384,896,128,384,896,1664,1280,1792,256,128),
}


def _layout_catalog() -> list[dict[str, Any]]:
    rows = []
    for source, group in (("historical_job1451", _HISTORICAL_LAYOUTS), ("structural_probe", _STRUCTURAL_LAYOUTS)):
        for key, lengths in group.items():
            rows.append({"id": key, "segment_lengths": list(lengths), "forward": list(lengths),
                         "reverse": list(reversed(lengths)), "source": source})
    return rows


def _arm(family: str, name: str, parent: str, *, events: int, scope: str = "main_kernel",
         locator: str | None = None) -> dict[str, Any]:
    return {"family": family, "name": name, "parent": parent, "events": events,
            "scope": scope, "locator": locator or ("flex_attention_fwd" if family == "flex_packed" else "mla_decode"),
            "submit_via": "method1", "status": "unbound"}


def build_flex_plan(*, profile: str = "flex-full", include_mla_decode: bool = False) -> dict[str, Any]:
    limits = {"flex-smoke": (5, 2, 20), "flex-five": (5, 6, 20),
              "flex-twenty": (20, 6, 20), "flex-full": (25, 6, 20)}
    if profile not in limits:
        raise ValueError("unknown Flex profile")
    layout_count, arm_count, events = limits[profile]
    flex_events = layout_count * arm_count * 2 * events
    ablation_grid = [
        {"name": "A", "full_fast_path": True, "fused_final_store": False},
        {"name": "B", "full_fast_path": False, "fused_final_store": False},
        {"name": "C", "full_fast_path": False, "fused_final_store": True},
        {"name": "D", "full_fast_path": True, "fused_final_store": True},
    ]
    names = ("P", "Q", "A", "B", "C", "D")[:arm_count]
    arms = []
    for name in names:
        row = _arm("flex_packed", name, "M512", events=events)
        flags = next((x for x in ablation_grid if x["name"] == name),
                     {"full_fast_path": False, "fused_final_store": False})
        arms.append({**row, "layout_count": layout_count, "prediction_mode": "pre_frozen",
                     "static_flags": {} if name in "PQ" else {key: flags[key] for key in ("full_fast_path", "fused_final_store")},
                     "outputs": ["O"], "layout_major": 512, "kv_inner": 512})
    mla_arms = []
    if include_mla_decode:
        for name, role in (("MLA-0", "baseline"), ("MLA-P", "parent"), ("MLA-X", "probe")):
            mla_arms.append({**_arm("mla_decode", name, "mla_decode_parent", events=20,
                                    scope="public_call", locator="mla_decode"),
                             "role": role, "call_boundaries": ["prepare", "attention"],
                             "outputs": ["O", "updated_cache"], "cache_alias": True,
                             "input_contract": "q/new_kv/cache/lengths", "prediction_mode": "pre_frozen"})
        arms += mla_arms
    layouts = _layout_catalog()
    selected_layouts = [row for row in layouts if row["source"] == "structural_probe"
                        and (layout_count == 25 or row["id"].startswith("T") == (layout_count == 5))]
    windows, predictions = [], []
    seed = 20261221
    rng = random.Random(seed)
    for layout in selected_layouts:
        predictions.append({"layout": layout["id"], "claim": "Q_vs_P_screen",
                            "hypotheses": ["R", "F", "N", "U"],
                            "bits": classify_packed_layout(layout["segment_lengths"])["prediction_bits"]})
    cases = [(row["id"], "flex_packed", list(names), "main_kernel") for row in selected_layouts]
    if include_mla_decode:
        cases.append(("decode", "mla_decode", [a["name"] for a in mla_arms], "public_call"))
        predictions.append({"layout": "decode", "claim": "probe_vs_parent", "direction": "lower_p50",
                            "falsifier": "either sweep fails 2% reduction or cache mismatch"})
    for key, family, order, scope in cases:
        rng.shuffle(order)
        for direction, sequence in (("forward", order), ("reverse", order[::-1])):
            for arm in sequence:
                windows.append({"id": f"{family}:{key}:{arm}:{direction}", "family": family,
                                "layout": key, "arm": arm, "direction": direction,
                                "events": events, "scope": scope})
    decode_events = 2 * events * len(mla_arms)
    plan = {"schema_version": "rsi.loop.plan.v2", "profile": profile, "ready": False,
            "predictions_frozen": True, "predictions": predictions, "seed": seed,
            "screen": {"max_drift": 0.02, "min_gain_exclusive": 0.02, "allow_promotion": False}, "contract": {"device": "tpu-v6e", "dtype": "bf16",
            "flex_scope": "main_kernel", "flex_locator": "flex_attention_fwd",
            "mla_decode_scope": "public_call", "mla_decode_locator": "mla_decode"},
            "arms": arms, "ablation_grid": ablation_grid, "layout_catalog": layouts,
            "selected_layouts": [row['id'] for row in selected_layouts], "windows": windows,
            "budget": {"flex_events": flex_events, "mla_decode_events": decode_events,
                       "total_events": flex_events + decode_events,
                       "main_kernel_events": flex_events,
                       "layout_count": layout_count, "windows_per_direction": arm_count,
                       "events_per_window": events},
            "missing_dependencies": ["runtime", "method1_client", "device_receipt"],
            "next_action": "bind runtime and run method1 preflight"}
    plan["source_identity"] = {"designer": "src/rsi_kernel_agent/loop/flex.py",
                                "schema": plan["schema_version"], "layout_order_frozen": True}
    return plan
