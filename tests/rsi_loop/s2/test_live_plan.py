from copy import deepcopy
import pytest
from rsi_kernel_agent.loop.flex import build_flex_plan
from tools.rsi_loop import _validate_manifest


@pytest.mark.parametrize("profile,count", [("flex-smoke",5),("flex-five",5),("flex-twenty",20),("flex-full",25)])
def test_actual_experiment_order(profile, count):
    plan = build_flex_plan(profile=profile, include_mla_decode=True)
    layouts = plan["selected_layouts"]
    assert len(layouts) == count and all(not k.startswith("H") for k in layouts)
    if count == 5:
        assert layouts == [f"T{i}" for i in range(1,6)]
    for layout in layouts + ["decode"]:
        rows = [w for w in plan["windows"] if w["layout"] == layout]
        f, r = [[w["arm"] for w in rows if w["direction"] == d] for d in ("forward", "reverse")]
        assert f and f == r[::-1] and len(set(f)) == len(f)
        assert [w["arm"] for w in rows] == f + r
    assert _validate_manifest(plan) == []
    for field in ("windows", "arms", "selected_layouts"):
        bad = deepcopy(plan)
        bad[field].pop()
        assert _validate_manifest(bad)
    bad = deepcopy(plan)
    bad["budget"]["total_events"] += 1
    assert _validate_manifest(bad)
