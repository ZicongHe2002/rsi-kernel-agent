"""Compare verified re-parses while keeping the originally imported report immutable."""

import json
from copy import deepcopy
from hashlib import sha256

from ..contracts import canonical_json
from .tpu_history import check


def same_measurements(first, replay):
    """Only the report clock and path-dependent hashes of derived JSON can change."""

    def projection(data):
        result = deepcopy(data)
        del result["created_utc"]
        for row in result["rows"]:
            for window in row["profile"]["windows"]:
                del window["derived_parse"]["sha256"]
        return canonical_json(result)

    return projection(first) == projection(replay)


def import_report(path):
    """Keep the original source digest on replay. Validate every current derived file."""
    frozen = path.with_name("first-import.json")
    if not frozen.exists():
        return path
    current = json.loads(path.read_bytes())
    check(
        same_measurements(json.loads(frozen.read_bytes()), current), "measurement drift since first import"
    )
    for row in current["rows"]:
        for window in row["profile"]["windows"]:
            ref = window["derived_parse"]
            source = (path.parent / ref["path"]).resolve()
            check(source.is_relative_to(path.parent.resolve()), "unexpected parser output path")
            check(sha256(source.read_bytes()).hexdigest() == ref["sha256"], "derived file mismatch")
    return frozen


def verify_reparse(existing, regenerated):
    """A replay must match all derived event data except its temporary absolute input prefix."""
    original = json.loads((existing / "report.json").read_bytes())
    fresh = json.loads((regenerated / "report.json").read_bytes())
    check(same_measurements(original, fresh), "re-parsed measurements differ")
    for name in ("decode-abi.json", "download-manifest.json", "subset-receipt.json"):
        check((existing / name).read_bytes() == (regenerated / name).read_bytes(), "audit receipt changed")

    def events(folder, window):
        ref = window["derived_parse"]
        path = (folder / ref["path"]).resolve()
        check(path.is_relative_to(folder.resolve()), "foreign parse path")
        raw = path.read_bytes()
        check(sha256(raw).hexdigest() == ref["sha256"], "changed parser output")
        info = json.loads(raw)
        check(info.pop("profile").endswith("/" + window["raw_xplane"]["path"]), "profile mismatch")
        return canonical_json(info)

    def windows(report):
        return (w for r in report["rows"] for w in r["profile"]["windows"])

    for a, b in zip(windows(original), windows(fresh), strict=True):
        check(events(existing, a) == events(regenerated, b), "changed event data")
