"""Equal-budget pilot expansion, accounting and leakage checks."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from math import isfinite
from pathlib import Path
import random
from typing import Any, Iterable, Mapping
import hashlib
import json

@dataclass(frozen=True)
class PilotConfig:
    schema_version: str
    profile: str
    families: list[str]
    tasks_per_family: int
    search_seeds: list[int]
    variants: dict[str, dict[str, str]]
    rounds: int
    proposals_per_round: int
    search_windows: list[str]
    private_inputs_per_task: int
    private_sweeps: int
    private_windows: list[str]
    events_per_window: int
    max_search_events: int
    max_private_events: int
    max_total_events: int
    allow_cross_task_write: bool
    primary_contrast: str
    search_windows_by_round: list[list[str]] | None = None

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]):
        required = {'schema_version','profile','families','tasks_per_family','search_seeds','variants','rounds','proposals_per_round','search_windows','private_inputs_per_task','private_sweeps','private_windows','events_per_window','max_search_events','max_private_events','max_total_events','allow_cross_task_write','primary_contrast'}
        missing = required - set(row)
        if missing: raise ValueError('missing pilot fields: ' + ','.join(sorted(missing)))
        if row['schema_version'] != 'rsi.pilot.v1' or row['profile'] != 'pilot-3arm': raise ValueError('unsupported pilot')
        values = {key: row[key] for key in required}
        values['search_windows_by_round'] = row.get('search_windows_by_round')
        return cls(**values)


def expand_pilot(config: PilotConfig) -> dict[str, Any]:
    expected = {"A": {"policy": "R0", "memory": "M0"}, "B": {"policy": "R0", "memory": "M1"},
                "C": {"policy": "R1", "memory": "M1"}}
    if config.variants != expected or config.primary_contrast != "C_vs_B":
        raise ValueError("changed pilot controls")
    return _expand(config, ["A", "B", "C"], config.tasks_per_family, "pilot-3arm")


def expand_selection(config: PilotConfig) -> dict[str, Any]:
    return _expand(config, ["parent", "trial"], 1, "selection")


def _expand(config, variants, task_count, suite):
    if config.allow_cross_task_write is not False or config.private_sweeps != 2:
        raise ValueError("private comparison requires isolated forward and reverse sweeps")
    if len(set(config.search_seeds)) != len(config.search_seeds) or len(set(config.families)) != len(config.families):
        raise ValueError("duplicate tasks or search seeds")
    dimensions = [task_count, config.rounds, config.proposals_per_round, config.private_inputs_per_task,
                  config.events_per_window, len(config.families), len(config.search_seeds)]
    if any(type(n) is not int or n <= 0 for n in dimensions):
        raise ValueError("invalid pilot dimensions")
    tasks = [f"{family}:{index + 1}" for family in config.families for index in range(task_count)]
    if suite == "selection":
        tasks = ["selection/" + task for task in tasks]
    windows = [["P", *[f"X{i*config.proposals_per_round+j+1}" for j in range(config.proposals_per_round)], "P"]
               for i in range(config.rounds)]
    if config.search_windows != windows[0] or config.search_windows_by_round not in (None, windows):
        raise ValueError("search windows do not match proposal slots")
    if suite != "selection" and config.private_windows != ["P", "A", "P", "B", "P", "C", "P"]:
        raise ValueError("invalid private windows")
    searches = [dict(task=task, seed=seed, variant=variant,
                     rounds=[dict(round=i, proposals=config.proposals_per_round, windows=list(row))
                             for i, row in enumerate(windows)])
                for task, seed, variant in product(tasks, config.search_seeds, variants)]
    private = []
    for index, (task, seed, input_id) in enumerate(product(tasks, config.search_seeds, range(config.private_inputs_per_task))):
        offset = index % len(variants)
        rotation = variants[offset:] + variants[:offset]
        order = ["P"]
        for arm in rotation:
            order.extend([arm, "P"])
        for sweep in (0, 1):
            private.append(dict(task=task, seed=seed, input=input_id, sweep=sweep, variants=list(variants),
                                windows=order[::-1] if sweep else order, order="reverse" if sweep else "forward"))
    search_windows = sum(len(row["windows"]) for s in searches for row in s["rounds"])
    private_windows = sum(len(row["windows"]) for row in private)
    counts = dict(searches=len(searches), proposals=len(searches)*config.rounds*config.proposals_per_round,
                  search_windows=search_windows, private_windows=private_windows,
                  search_events=search_windows*config.events_per_window,
                  private_events=private_windows*config.events_per_window,
                  total_events=(search_windows+private_windows)*config.events_per_window)
    limits = ((2560,3200,5760) if suite == "selection" else (7680,8960,16640))
    for metric, limit in zip(("search_events", "private_events", "total_events"), limits):
        if counts[metric] > min(limit, getattr(config, "max_" + metric)):
            raise ValueError("pilot budget overflow")
    manifest = dict(schema_version="rsi.pilot-manifest.v1", profile=suite, tasks=tasks, searches=searches,
                    private=private, counts=counts, events_per_window=config.events_per_window,
                    config_digest=hashlib.sha256(json.dumps(config.__dict__, sort_keys=True).encode()).hexdigest())
    manifest["protocol_digest"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return manifest


class BudgetLedger:
    def __init__(self, limits: Mapping[str, int]):
        if not limits or any(not isinstance(k, str) or not k.strip() or type(v) is not int or v < 0
                             for k, v in limits.items()):
            raise ValueError("invalid budget limit")
        self.limits = dict(limits)
        self._revision = None
        self.used = {key: 0 for key in self.limits}
        self.reserved: dict[tuple[str, str], dict[str, Any]] = {}
        self._sequence = 0

    def reserve(self, key: str, amount: int, *, reservation_id: str | None = None) -> dict[str, Any]:
        if key not in self.limits:
            return {'status': 'rejected', 'reason': 'unknown_budget'}
        if type(amount) is not int or amount <= 0:
            return {'status': 'rejected', 'reason': 'invalid_amount'}
        if reservation_id is None:
            while True:
                self._sequence += 1
                reservation_id = f"{key}:{self._sequence}"
                if (key, reservation_id) not in self.reserved:
                    break
        elif not isinstance(reservation_id, str) or not reservation_id.strip():
            return dict(status="rejected", reason="invalid_reservation_id")
        existing = self.reserved.get((key, reservation_id))
        if existing is not None:
            if existing["original_amount"] != amount:
                return {"status": "rejected", "reason": "reservation_conflict"}
            return {"status": "duplicate", "key": key, "amount": amount, "reservation_id": reservation_id}
        if self.used[key] + amount > self.limits[key]:
            return {'status': 'rejected', 'reason': 'budget_exceeded'}
        self.used[key] += amount
        self.reserved[(key, reservation_id)] = dict(amount=amount, original_amount=amount, active=True)
        return {'status': 'reserved', 'key': key, 'amount': amount, 'reservation_id': reservation_id}

    def refund(self, key: str, amount: int, *, reservation_id: str | None = None) -> dict[str, Any]:
        if key not in self.limits or type(amount) is not int or amount <= 0:
            return {'status': 'rejected', 'reason': 'invalid_amount'}
        rows = []
        if reservation_id is not None:
            row = self.reserved.get((key, reservation_id))
            if row is not None and row['active']:
                rows = [((key, reservation_id), row)]
        else:
            rows = [(identity, row) for identity, row in self.reserved.items()
                    if identity[0] == key and row['active']]
        if sum(row["amount"] for _, row in rows) < amount:
            return {"status": "rejected", "reason": "over_refund"}
        remaining = amount
        for identity, row in rows:
            take = min(remaining, row['amount'])
            row['amount'] -= take
            if row['amount'] == 0:
                row['active'] = False
            self.used[key] -= take
            remaining -= take
            if remaining == 0:
                break
        return {'status': 'refunded', 'key': key, 'amount': amount, 'reservation_id': reservation_id}

    def snapshot(self):
        return dict(schema="rsi.budget.v1", limits=dict(self.limits), used=dict(self.used), sequence=self._sequence,
                    reserved=[dict(key=k, reservation_id=rid, **row) for (k, rid), row in self.reserved.items()])

    @classmethod
    def from_snapshot(cls, data, *, limits):
        obj = cls(limits)
        if (data.get("schema") != "rsi.budget.v1" or data.get("limits") != obj.limits
                or type(data.get("sequence")) is not int or data["sequence"] < 0
                or not isinstance(data.get("reserved"), list) or not isinstance(data.get("used"), dict)):
            raise ValueError("invalid budget snapshot")
        obj._sequence = data["sequence"]
        for row in data["reserved"]:
            key, rid = row.get("key"), row.get("reservation_id")
            original, current = row.get("original_amount"), row.get("amount")
            if (key not in limits or not isinstance(rid, str) or not rid.strip() or (key, rid) in obj.reserved
                    or type(original) is not int or type(current) is not int or not 0 < original <= limits[key]
                    or not 0 <= current <= original or row.get("active") is not (current > 0)):
                raise ValueError("invalid reservation snapshot")
            obj.reserved[key, rid] = dict(original_amount=original, amount=current, active=current > 0)
            obj.used[key] += current
        if (obj.used != data["used"] or any(obj.used[k] > limits[k] or type(data["used"][k]) is not int
                                           for k in limits)):
            raise ValueError("budget reconciliation failed")
        return obj

    def save(self, path):
        from ..loop.checkpoint import commit_json
        data = self.snapshot()
        self.from_snapshot(data, limits=self.limits)
        self._revision = commit_json(Path(path), data, self._revision, label="budget")

    @classmethod
    def load(cls, path, *, limits):
        raw = Path(path).read_bytes()
        obj = cls.from_snapshot(json.loads(raw), limits=limits)
        obj._revision = hashlib.sha256(raw).digest()
        return obj


def check_leakage(groups: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    seen = {}
    leaks = []
    flags = ("future_run", "shared_cache", "revealed", "revealed_data",
             "handwritten_as_autonomous", "handwritten_template")
    for row in groups:
        signature, group = row.get("signature"), row.get("group")
        if not all(isinstance(v, str) and v.strip() for v in (signature, group)):
            leaks.append({"reason": "missing_signature_or_group"})
            continue
        if seen.setdefault(signature, group) != group:
            leaks.append({"signature": signature, "groups": [seen[signature], group]})
        for flag in flags:
            if row.get(flag, False) is not False:
                leaks.append({"signature": signature, "reason": flag})
    return {"status": "passed" if not leaks else "rejected", "leaks": leaks}


def paired_score(parent: Iterable[float], candidate: Iterable[float]) -> dict[str, Any]:
    parent = list(parent); candidate = list(candidate)
    if len(parent) != len(candidate) or not parent or any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in parent + candidate): raise ValueError('invalid paired data')
    parent_total = sum(parent)
    candidate_total = sum(candidate)
    speedup = parent_total / candidate_total
    return {'speedup': speedup, 'reduction': 1 - candidate_total / parent_total, 'n': len(parent),
            'slow_inputs': sum(c > p for p, c in zip(parent, candidate)),
            'parent_total': parent_total, 'candidate_total': candidate_total}


def bootstrap_ci(values: Iterable[float], *, iterations: int = 1000, seed: int = 17) -> tuple[float, float]:
    values = [float(value) for value in values]
    if not values:
        return (float('nan'), float('nan'))
    if any(not (value > 0) for value in values):
        raise ValueError('bootstrap values must be positive')
    if len(values) == 1:
        return (values[0], values[0])
    if iterations < 100:
        raise ValueError('bootstrap iterations too small')
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sample = [values[rng.randrange(len(values))] for _ in values]
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    lo = estimates[max(0, int(0.025 * (iterations - 1)))]
    hi = estimates[min(iterations - 1, int(0.975 * (iterations - 1)))]
    return (lo, hi)


def continual_check(generations: Iterable[Mapping[str, Any]], *, min_retention: float = 0.95) -> dict[str, Any]:
    if type(min_retention) not in (int, float) or not 0 < min_retention <= 1:
        raise ValueError("invalid retention threshold")
    regressions = []
    for row in generations:
        old, new = row.get("old_score"), row.get("new_score")
        if any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in (old, new)):
            return dict(status="rejected", reason="invalid_generation_score", regressions=regressions)
        if new < old * min_retention:
            regressions.append(row)
    return dict(status="rejected" if regressions else "passed", regressions=regressions)
