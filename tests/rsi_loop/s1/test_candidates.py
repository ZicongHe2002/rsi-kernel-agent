from rsi_kernel_agent.loop.candidates import (
    CandidateProposal, classify_attempt, select_batch, candidate_keys, decide_promotion,
    candidate_summary_from_model,
)
from rsi_kernel_agent.profiler.models import calculate


def proposal(i, *, template=True, measured=False, parent='P', method='m'):
    return CandidateProposal(
        candidate_id=f'c{i}', method_id=method, recipe=(method,), parent_id=parent,
        task_id='task', template_available=template, measured=measured,
        status='eligible', metadata={'i': i}, source=f'source-{i}', config={'tile': 128},
    )


def test_candidate_summary_preserves_fold_source_and_aligned_costs():
    result = calculate('attention', {
        'config': {'kernel': 'gqa_fwd', 'shape': {'batch': 2, 'head_dim': 256, 'num_kv_heads': 8,
                   'num_q_heads': 32, 'seq_len': 1024}, 'tiling': {'kv_compute_tile': 256,
                   'kv_compute_merge_tile': 4, 'q_compute_tile': 256}, 'dtype': 'bfloat16'},
        'ops': ['fold'], 'copy_inputs': [1, 2], 'cache_width': 256,
    })
    summary = candidate_summary_from_model(result)
    assert summary['aligned_extra_flops'] == summary['source_extra_flops'] * 128
    assert summary['padding_extra_flops'] == summary['aligned_extra_flops'] - summary['source_extra_flops']
    assert summary['hardware_flops'] is None
    assert summary['alignment_includes_padding'] is True


def test_candidate_keys_ignore_comments_job_ids_and_runtime():
    a = candidate_keys(parent={'id': 'P'}, contract={'id': 'T'}, config={'tile': 128},
                       methods=['m'], device='tpu-v6e', compilation_env={'jax': '0.8'},
                       protocol={'scope': 'main_kernel'}, source='x # comment',
                       static_branches={'full': True}, executable_id='exe-a', runtime_ms=1, job_id='j1')
    b = candidate_keys(parent={'id': 'P'}, contract={'id': 'T'}, config={'tile': 128},
                       methods=['m'], device='tpu-v6e', compilation_env={'jax': '0.8'},
                       protocol={'scope': 'main_kernel'}, source='x # changed comment',
                       static_branches={'full': True}, executable_id='exe-a', runtime_ms=999, job_id='j2')
    assert a['context_key'] == b['context_key']
    assert a['realization_key'] == b['realization_key']


def test_batch_r10_missing_templates_are_queued_without_silent_drop():
    items = [proposal(i, template=i < 5, measured=i < 5) for i in range(10)]
    result = select_batch(items, parent='P', mode='batch', budget=10)
    assert len(result['implementation_queue']) == 5
    assert len(result['scheduled']) == 0
    assert len(result['all_items']) == 10
    assert len({x['candidate_id'] for bucket in result.values() if isinstance(bucket, list) for x in bucket}) >= 10


def test_batch_budget_resume_and_parent_conflict():
    items = [proposal(i) for i in range(4)]
    first = select_batch(items, parent='P', mode='batch', budget=2)
    assert [x['candidate_id'] for x in first['scheduled']] == ['c0', 'c1']
    assert len(first['deferred']) == 2
    resumed = select_batch(items, parent='P', mode='batch', budget=4, already_scheduled={'c0', 'c1'})
    assert [x['candidate_id'] for x in resumed['scheduled']] == ['c2', 'c3']
    conflict = select_batch(items, parent='Q', mode='batch', budget=2, pinned_parent='P')
    assert conflict['status'] == 'blocked'


def test_retry_is_allowed_only_after_context_change():
    item = proposal(1, measured=True, parent='old')
    same = classify_attempt(item, [{'candidate_id': 'c1', 'parent_id': 'old', 'status': 'failed'}], {'parent_id': 'old'})
    changed = classify_attempt(item, [{'candidate_id': 'c1', 'parent_id': 'old', 'status': 'failed'}], {'parent_id': 'new'})
    assert same['reason_code'] == 'blocked_same_context'
    assert changed['reason_code'] == 'retry_eligible'


def test_identity_detects_noop_program_and_allows_confirmation():
    items = [proposal(1, measured=True)]
    items[0].metadata['realization_key'] = 'same'
    result = select_batch(items, parent='P', mode='batch', budget=1, seen_realizations={'same'})
    assert result['deferred'][0]['reason_codes'] == ['compiled_equivalent']
    confirmation = select_batch(items, parent='P', mode='batch', budget=1, seen_realizations={'same'},
                                confirmations={'c1'})
    assert confirmation['scheduled'][0]['candidate_id'] == 'c1'


def test_promotion_requires_pairing_correctness_scope_and_threshold():
    good = [{'parent': {'run_id': 'p', 'scope': 'main_kernel', 'latency': 100, 'correctness': 'passed'},
             'candidate': {'run_id': 'c', 'scope': 'main_kernel', 'latency': 98, 'correctness': 'passed', 'program_id': 'new'}, 'independent_confirmation': True, 'program_changed': True}]

    assert decide_promotion(good, threshold=.01, max_regression=.05)['decision'] == 'promote'
    bad = [{'parent': {'run_id': 'p', 'scope': 'main_kernel', 'latency': 100, 'correctness': 'passed', 'program_id': 'p'},
            'candidate': {'run_id': 'c', 'scope': 'host', 'latency': 50, 'correctness': 'passed', 'program_id': 'c'}, 'independent_confirmation': True, 'program_changed': True}]
    assert decide_promotion(bad, threshold=.01, max_regression=.05)['decision'] == 'inconclusive'

