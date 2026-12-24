from decimal import Decimal
from rsi_kernel_agent.loop.costs import packed_cost, compare_packed_costs


def test_packed_cost_matches_frozen_values():
    r = packed_cost((257, 383, 509, 641, 769, 421, 557, 559, 263, 389, 521, 647, 773, 431, 563, 509))
    assert r['useful_flops'] == 111872507904
    assert r['logical_bytes'] == 805306368
    assert Decimal(str(r['bound_ms'])).quantize(Decimal('0.000001')) == Decimal('0.491640')
    assert r['estimate_kind'] == 'model_predicted'


def test_packed_cost_rejects_bad_lengths_and_preserves_regular_path():
    for bad in [(), (0, 8192), (-1, 8193), (True, 8191), (8191,)]:
        try:
            packed_cost(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    regular = packed_cost((8192,), packed=False)
    assert regular['mode'] == 'regular'
    assert packed_cost((8192,), packed=True)['mode'] == 'packed'


def test_compare_does_not_add_non_overlapping_bounds():
    out = compare_packed_costs((100, 200), (110, 190))
    assert out['winner'] == 'candidate'
    assert out['delta'] < 0

