import difflib
from dataclasses import replace

from rsi_kernel_agent.loop.synthesis import (
    ImplementationSpec,
    apply_patch_to_isolated,
    source_digest,
    validate_candidate_source,
    validate_patch,
)


def spec():
    return ImplementationSpec(method_id='method:new', source_kind='agent_discovered', formula='O=softmax(QK)V',
                             preconditions=['bf16', 'causal'], allowed_paths=['PallasKernels/x.py'],
                             allowed_symbols=['kernel'], inputs=['q', 'k', 'v'], outputs=['o'], risks=['rounding'],
                             expected_resources={'spill': 'no increase'}, target_llo={'region': 'main'},
                             tests=['cpu', 'compile', 'device'], parent_digest='parent')


def make_patch(old, new):
    return ''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        'a/PallasKernels/x.py', 'b/PallasKernels/x.py'))


def test_patch_rejects_protected_paths_and_empty_diff():
    s = spec()
    valid = '--- a/PallasKernels/x.py\n+++ b/PallasKernels/x.py\n@@ -1,1 +1,2 @@\n def kernel():\n+    return 1\n'
    assert validate_patch(s, valid)['status'] == 'passed'
    assert validate_patch(s, '')['reason'] == 'empty_diff'
    bad = validate_patch(s, '--- a/tests/test.py\n+++ b/tests/test.py\n@@ -1,1 +1,2 @@\n+pass\n')
    assert bad['reason'] == 'protected_path'


def test_provider_generation_is_capped_and_records_blocked_when_absent():
    from rsi_kernel_agent.loop.synthesis import synthesize_from_provider
    result = synthesize_from_provider(spec(), None, max_attempts=3)
    assert result['status'] == 'blocked'
    assert result['attempts'] == 0
    calls = []
    def provider(_spec, _feedback):
        calls.append(1)
        return '' if len(calls) == 1 else '--- a/PallasKernels/x.py\n+++ b/PallasKernels/x.py\n@@ -1,1 +1,2 @@\n def kernel():\n+    return 1\n'
    result = synthesize_from_provider(spec(), provider, max_attempts=3)
    assert result['status'] == 'generated'
    assert len(calls) == 2
    assert [row['charged'] for row in result['attempt_ledger']] == [True, True]


def test_patch_is_applied_only_to_an_isolated_tree_and_checks_parent_and_symbol(tmp_path):
    parent = tmp_path / 'parent'
    target = parent / 'PallasKernels' / 'x.py'
    target.parent.mkdir(parents=True)
    target.write_text('def kernel():\n    return 1\n', encoding='utf-8')
    s = spec()
    digest = source_digest(parent, s.allowed_paths)
    patch = make_patch(target.read_text(), 'def kernel():\n    value = 2\n    return 1\n')
    candidate = tmp_path / 'candidate'
    result = apply_patch_to_isolated(s, parent, candidate, patch, expected_parent_digest=digest)
    assert result['status'] == 'applied'
    assert target.read_text(encoding='utf-8') == 'def kernel():\n    return 1\n'
    assert 'value = 2' in (candidate / 'PallasKernels' / 'x.py').read_text(encoding='utf-8')
    assert validate_candidate_source(s, candidate)['status'] == 'passed'


def test_patch_application_rejects_parent_drift_and_missing_symbol(tmp_path):
    parent = tmp_path / 'parent'
    (parent / 'PallasKernels').mkdir(parents=True)
    (parent / 'PallasKernels' / 'x.py').write_text('def other():\n    return 1\n', encoding='utf-8')
    s = spec()
    patch = make_patch('def other():\n    return 1\n', 'def other():\n    return 2\n')
    result = apply_patch_to_isolated(s, parent, tmp_path / 'candidate', patch, expected_parent_digest='stale')
    assert result['reason'] == 'parent_digest_mismatch'
    digest = source_digest(parent, s.allowed_paths)
    result = apply_patch_to_isolated(s, parent, tmp_path / 'candidate2', patch, expected_parent_digest=digest)
    assert result['reason'] == 'symbol_missing'


def test_source_gate_rejects_changes_outside_allowed_symbol_and_signature_changes(tmp_path):
    parent = tmp_path / 'parent'
    target = parent / 'PallasKernels' / 'x.py'
    target.parent.mkdir(parents=True)
    original = 'def kernel():\n    return 1\n\ndef reference():\n    return 1\n'
    target.write_text(original, encoding='utf-8')
    s = replace(spec(), parent_digest=source_digest(parent, spec().allowed_paths))
    outside = make_patch(original, original.replace('return 1', 'return 2', 2))
    result = apply_patch_to_isolated(s, parent, tmp_path / 'outside', outside)
    assert result['reason'] == 'protected_symbol'
    signature = make_patch(original, original.replace('kernel()', 'kernel(x)', 1))
    result = apply_patch_to_isolated(s, parent, tmp_path / 'signature', signature)
    assert result['reason'] == 'protected_signature'


def test_repeated_invalid_generation_stops_and_is_charged():
    from rsi_kernel_agent.loop.synthesis import synthesize_from_provider
    result = synthesize_from_provider(spec(), lambda *_: '', max_attempts=99)
    assert result['status'] == 'failed' and result['attempts'] == 2
    assert result['reason'] == 'repeated_failure'
    assert all(attempt['charged'] for attempt in result['history'])
