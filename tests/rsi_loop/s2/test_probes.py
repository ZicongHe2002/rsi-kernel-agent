import runpy
from pathlib import Path
from itertools import combinations
import pytest
from rsi_kernel_agent.loop.flex import build_flex_plan, classify_packed_layout, select_probes


def test_all_ordered_layouts_and_minimum_covers():
    oracle = runpy.run_path(str(Path(__file__).parents[1] / 'fixtures/flex_oracle.py'))
    probes = oracle['probes']()
    layouts = {k:r['lengths'] for k,r in oracle['history']().items()} | probes
    assert len(set(layouts.values())) == 41
    for key, lengths in layouts.items():
        actual = classify_packed_layout(lengths)
        expected = oracle['oracle'](lengths)
        assert actual['active'] == sorted(expected['active'])
        assert actual['full'] == sorted(expected['full'])
        assert actual['useful_flops'] == expected['useful']
        assert actual['scheduled_flops'] == expected['scheduled']
        assert actual['prediction_bits'] == expected['bits']
        assert sum(actual['row_valid_counts']) == actual['useful_pairs']
    table = {k:oracle['oracle'](v)['bits'] for k,v in probes.items() if not k.startswith('T')}
    assert [sum(oracle['separates'](z) for z in combinations(table.values(),n)) for n in (1,2,3)] == [0,0,17]
    assert select_probes(table, budget=3)['covered_pairs'] == 6
    assert select_probes(table, budget=2)['status'] == 'inconclusive'
    plan = build_flex_plan(profile='flex-full', include_mla_decode=True)
    assert len(plan['layout_catalog']) == 41
    assert {r['id'] for r in plan['layout_catalog']} == set(layouts)
    assert [(r['full_fast_path'],r['fused_final_store']) for r in plan['ablation_grid']] == [(True,False),(False,False),(False,True),(True,True)]
    assert plan['budget']['main_kernel_events'] == 6000
    for case in plan['layout_catalog']:
        assert case['reverse'] == case['forward'][::-1]
    assert sum(w['events'] for w in plan['windows']) == plan['budget']['total_events']
    assert {r['scope'] for r in plan['arms'] if r['family'] == 'mla_decode'} == {'public_call'}
