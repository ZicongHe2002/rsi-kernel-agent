import pytest
from rsi_kernel_agent.evaluation.pilot import PilotConfig, expand_pilot, BudgetLedger, check_leakage, paired_score, continual_check
from rsi_kernel_agent.evaluation.judge import judge
import json
from pathlib import Path


def config():
    return PilotConfig.from_dict(json.loads(Path('configs/rsi_loop/pilot.json').read_text()))


def test_pilot_counts_match_plan():
    counts = expand_pilot(config())['counts']
    assert counts == {'searches': 48, 'proposals': 192, 'search_windows': 384,
                      'private_windows': 448, 'search_events': 7680, 'private_events': 8960,
                      'total_events': 16640}


def test_budget_ledger_rejects_833rd_window_and_no_double_charge():
    ledger = BudgetLedger({'windows': 832})
    assert ledger.reserve('windows', 832)['status'] == 'reserved'
    assert ledger.reserve('windows', 1)['status'] == 'rejected'
    assert ledger.refund('windows', 1)['status'] == 'refunded'
    assert ledger.used['windows'] == 831


def test_leakage_checks_future_run_and_cross_group_cache():
    result = check_leakage([{'signature': 'x', 'group': 'A'}, {'signature': 'x', 'group': 'B'},
                            {'signature': 'y', 'group': 'C', 'future_run': True}])
    assert result['status'] == 'rejected'


def test_score_uses_common_scale_and_does_not_average_percentages():
    result = paired_score([1, 9], [.5, 10])
    assert result['speedup'] == pytest.approx(10 / 10.5)
    assert result['reduction'] < 0


def test_hard_gates_and_forgetting():
    assert judge({'parent': [10, 10], 'candidate': [9, 9], 'generations': []})['decision'] == 'retain'
    assert judge({'parent': [10, 10], 'candidate': [9, 9], 'correctness_failures': 1})['decision'] == 'retain'
    assert continual_check([{'old_score': 1, 'new_score': .8}])['status'] == 'rejected'






def test_balanced_rotation_and_actual_budget():
    c = config()
    plan = expand_pilot(c)
    private = plan["private"]
    assert {r["windows"][1] for r in private if r["sweep"] == 0} == {"A", "B", "C"}
    for a, b in zip(private[::2], private[1::2]):
        assert a["windows"] == b["windows"][::-1]
    c.search_windows_by_round[1].append("P")
    with pytest.raises(ValueError):
        expand_pilot(c)


def test_selection_is_two_groups_with_no_r1_requirement():
    from rsi_kernel_agent.evaluation.pilot import expand_selection
    selection = expand_selection(config())
    assert selection["counts"] == dict(searches=16, proposals=64, search_windows=128, private_windows=160,
                                        search_events=2560, private_events=3200, total_events=5760)
    assert {row["variant"] for row in selection["searches"]} == {"parent", "trial"}
    assert all(row["windows"][::2] == ["P"] * 3 for row in selection["private"])


@pytest.mark.parametrize("value", [float("nan"),float("inf"),True])
def test_nonfinite_or_boolean_time_rejected(value):
    with pytest.raises(ValueError):
        paired_score([value],[1])
