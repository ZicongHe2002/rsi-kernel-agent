import pytest
from tools.rsi_device.verify import compare_windows, verify_windows


def test_window_binding_and_strict_paired_threshold():
    plan = [dict(id=f"flex_packed:M:{arm}:{direction}", family="flex_packed", layout="M", scope="main_kernel",
                 arm=arm, direction=direction, events=20) for direction, order in [("forward","PQ"),("reverse","QP")] for arm in order]
    rows = [dict(w, samples_ps=[100 if w["arm"]=="P" else 98]*20) for w in plan]
    verify_windows(plan, rows)
    rule = dict(max_drift=.02, min_gain_exclusive=.02)
    assert not compare_windows(rows, "P", "Q", rule)["passed"]
    rows[1]["samples_ps"] = rows[2]["samples_ps"] = [97]*20
    assert compare_windows(rows,"P","Q",rule)["passed"]
    rows[3]["samples_ps"] = [103]*20
    assert not compare_windows(rows,"P","Q",rule)["stable"]
    for broken in (rows[::-1],rows[1:],rows+rows[:1],[dict(rows[0],scope="host"), *rows[1:]],
                   [dict(rows[0],samples_ps=[1]*19), *rows[1:]]):
        with pytest.raises(ValueError):
            verify_windows(plan, broken)
