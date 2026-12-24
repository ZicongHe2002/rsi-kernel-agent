from rsi_kernel_agent.loop.effects import MethodEffectV2, validate_effect, effect_delta


def effect(control, trial, *, scope='main_kernel'):
    return MethodEffectV2(effect_id='e1', method_ids=['m1'], scope=scope, workload_digest='w1',
                          previous_context={'parent': 'p'}, control_run_refs=['p1'], trial_run_refs=['t1'],
                          pairs=[{'layout': 'L1', 'direction': 'forward', 'control': 'p1', 'trial': 't1'}],
                          raw_stats_digest='raw', protocol_version='rsi.effect.v2',
                          delta={'control': control, 'trial': trial}, status='observed', provenance='live')


def test_effects_keep_explicit_pairing_and_v1_compatibility():
    row = effect(481.848, 456.462).to_dict()
    assert validate_effect(row)['status'] == 'passed'
    assert effect_delta(row) == 5.27
    assert validate_effect({'schema_version': 1, 'baseline': 10, 'trial': 9})['status'] == 'legacy'


def test_effects_do_not_add_two_comparisons():
    one = effect(481.848, 456.462).to_dict()
    two = effect(307.258, 274.056).to_dict()
    assert effect_delta(one) == 5.27
    assert effect_delta(two) == 10.81
    assert effect_delta({'schema_version': 'rsi.effect.v2', 'delta': {'control': 1, 'trial': 2}}) == -100.0


def test_effects_reject_swapped_or_missing_pairs():
    row = effect(1, 2).to_dict(); row['pairs'] = [{'layout': 'L1', 'direction': 'forward', 'control': 'wrong', 'trial': 't1'}]
    assert validate_effect(row)['status'] == 'rejected'
    row = effect(1, 2).to_dict(); row['scope'] = 'host'
    assert validate_effect(row)['status'] == 'rejected'
