from rsi_kernel_agent.loop.llo import TargetLLO, bind_llo_metrics


def test_llo_binding_rejects_wrong_module_and_unknowns_are_null():
    target = TargetLLO(region='main', expected={'mask_select': 9728}, invariants={'mxu': 8192},
                       max_resources={'spill': 100}, falsifier='mask_select grows')
    bad = bind_llo_metrics(target, {'module_id': 'other', 'region': 'main', 'metrics': {'mask_select': 1}})
    assert bad['status'] == 'rejected'
    unknown = bind_llo_metrics(target, {'module_id': 'main', 'region': 'main', 'metrics': {}, 'dynamic_grid': False})
    assert unknown['status'] == 'passed'
    assert unknown['metrics']['cycles'] is None
    assert unknown['missing_reason']['cycles']


def test_llo_binding_separates_static_and_dynamic_scope():
    target = TargetLLO(region='main', expected={}, invariants={}, max_resources={}, falsifier='')
    result = bind_llo_metrics(target, {'module_id': 'main', 'region': 'main',
                                      'metrics': {'mask_select': 9728}, 'dynamic_grid': True,
                                      'dynamic': {'cycles': 100}})
    assert result['status'] == 'passed'
    assert result['metrics']['mask_select']['scope'] == 'static'
    assert result['metrics']['cycles']['scope'] == 'dynamic'
