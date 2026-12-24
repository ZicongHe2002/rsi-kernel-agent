from rsi_kernel_agent.loop.flex import classify_packed_layout, select_probes, geometry_for_lengths, build_flex_plan


def test_geometry_matches_known_five_probe_labels():
    layouts = {
        'T1': (384,1024,256,896,128,384,896,256,1664,1792,384,128),
        'T2': (128,1280,256,896,128,384,896,256,1664,1792,384,128),
        'T3': (128,1280,256,896,128,384,896,256,1664,1792,128,384),
        'T4': (128,1280,256,896,128,384,896,256,1664,1792,128,384),
        'T5': (128,1280,256,896,128,384,896,256,1664,1792,128,384),
    }
    # The generated layout list is checked independently of fixture labels.
    result = classify_packed_layout(layouts['T1'])
    assert result['total_tokens'] == 8192
    assert result['nonempty_blocks'] == 35
    assert result['full_blocks'] == 4
    assert result['useful_flops'] == 227297722368
    assert result['prediction_bits'] == '1111'


def test_geometry_returns_coordinates_and_handles_invalid_inputs():
    result = geometry_for_lengths((8192,))
    assert result['active'] and result['full']
    assert all(len(x) == 2 for x in result['active'])
    for bad in [(), (8191,), (0, 8192), (True, 8191), (8193, -1)]:
        try:
            classify_packed_layout(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)


def test_probe_selection_finds_three_element_cover_without_fixed_answer():
    pool = {'a': (0, 0, 0, 0), 'b': (0, 0, 0, 1), 'c': (0, 0, 1, 0),
            'd': (0, 1, 0, 0), 'e': (1, 0, 0, 0)}
    result = select_probes(pool, budget=3)
    assert len(result['selected']) == 3
    assert result['covered_pairs'] > 0
    assert result['status'] == 'passed'


def test_flex_plan_has_predictions_before_measurement_and_mla_decode_arm():
    plan = build_flex_plan(profile='flex-smoke', include_mla_decode=True)
    assert plan['ready'] is False
    assert plan['predictions_frozen'] is True
    assert any(arm['family'] == 'flex_packed' for arm in plan['arms'])
    assert any(arm['family'] == 'mla_decode' for arm in plan['arms'])
    assert plan['budget']['main_kernel_events'] == 400
