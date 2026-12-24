from copy import deepcopy
import pytest


def example():
    expected = {"P":"p", "B":"b", "C":"c"}
    def window(a,t):
        return dict(arm=a, program=expected[a], samples_ps=[t]*20, scope="public_call", device="one")
    # Nonidentical controls with 2% maximum spread
    rows = [window("P",100),window("B",90),window("P",101),window("C",110),window("P",100)]
    return [rows, deepcopy(rows[::-1])], expected


def test_bracketed_measurement_keeps_slow_submissions():
    from rsi_kernel_agent.evaluation.scoring import paired_block
    rows, programs=example()
    result=paired_block(rows, ["B","C"], programs=programs, scope="public_call", drift_limit=.02)
    assert result["status"]=="measured"
    assert result["equivalent_ps"]["C"] == pytest.approx((301/3)*110/100.5)
    assert result["equivalent_ps"]["B"] / result["equivalent_ps"]["C"] == pytest.approx(90/110)


@pytest.mark.parametrize("fault", ["order","scope","program","missing","drift","length","device"])
def test_invalid_block_never_scores_a_subset(fault):
    from rsi_kernel_agent.evaluation.scoring import paired_block
    rows, programs=example()
    if fault=="order": rows[1]=rows[0]
    if fault=="scope": rows[0][1]["scope"]="host"
    if fault=="device": rows[1][1]["device"]="two"
    if fault=="program": rows[0][1]["program"]="c"
    if fault=="missing": rows[1].pop()
    if fault=="drift": rows[1][2]["samples_ps"]=[125]*20
    if fault=="length": rows[1][1]["samples_ps"].pop()
    result=paired_block(rows, ["B","C"], programs=programs, scope="public_call", drift_limit=.02)
    assert result["status"]=="inconclusive" and "equivalent_ps" not in result
