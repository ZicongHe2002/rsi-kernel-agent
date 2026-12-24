import json
from rsi_kernel_agent.loop.contracts import (
    TaskContract, MeasurementProtocol, AgentSnapshot, AttemptContext, EvidenceBinding,
    validate_binding,
)


def contract():
    return TaskContract(
        task_id='task:mla-decode', family='mla_decode',
        input_digest='in-1', input_summary={'shape': [1, 1, 1024, 128], 'dtype': 'bf16'},
        layout_order=['B', 'H', 'S', 'D'], dtype='bf16', causal=True,
        mask='causal', outputs=['O', 'LSE'], cache_policy={'writes': ['K', 'V'], 'alias': True},
        reference_digest='ref-1', validator_digest='val-1', tolerance={'atol': .001, 'rtol': .001},
        allowed_paths=['PallasKernels/pallas_kernels/kernels/mla_decode.py'], calls=1,
        preprocessing_boundary='inside_public_call',
    )


def evidence(**overrides):
    row = dict(
        task_id='task:mla-decode', candidate_id='candidate:a', run_id='run:a',
        context_id='ctx:a', executable_id='exe:a', scope='public_call', locator='mla_decode',
        event_ids=['event:1', 'event:2', 'event:3'], correctness='passed', timing_unit='us', samples=[10, 11, 10],
        source='live', source_digest='src-1', input_digest='in-1', reference_digest='ref-1', validator_digest='val-1', lse_present=True, cache_unchanged_outside_region=True,
    )
    row.update(overrides)
    return row


def run(**overrides):
    row = dict(task_id='task:mla-decode', candidate_id='candidate:a', run_id='run:a', context_id='ctx:a')
    row.update(overrides)
    return row


def test_contract_round_trip_is_versioned_and_ordered():
    c = contract()
    payload = c.to_dict()
    assert payload['schema_version'] == 'rsi.contract.v1'
    assert payload['input_summary']['shape'] == [1, 1, 1024, 128]
    assert json.loads(canonical(c.to_dict()))['layout_order'] == ['B', 'H', 'S', 'D']


def canonical(value):
    from rsi_kernel_agent.contracts import canonical_json
    return canonical_json(value)


def test_binding_rejects_scope_substitution_and_keeps_reason_codes():
    result = validate_binding(run(), evidence(scope='host', locator='host_timer'), contract())
    assert result['status'] == 'rejected'
    assert 'scope_mismatch' in result['reason_codes']
    assert 'host_time_for_device_scope' in result['reason_codes']


def test_binding_rejects_forged_success_missing_lse_and_duplicate_events():
    result = validate_binding(
        run(candidate_id='candidate:other'),
        evidence(candidate_id='candidate:a', event_ids=['event:1', 'event:1'], lse_present=False,
                 correctness='passed'), contract())
    assert result['status'] == 'rejected'
    assert {'candidate_mismatch', 'duplicate_event_id', 'missing_lse'} <= set(result['reason_codes'])


def test_binding_rejects_protected_mutation_and_nonfinite_sample():
    result = validate_binding(
        run(protected_changes=['tests/hidden_inputs.json']),
        evidence(samples=[10, float('nan')]), contract())
    assert result['status'] == 'rejected'
    assert {'protected_path_mutation', 'non_finite_sample'} <= set(result['reason_codes'])


def test_binding_accepts_complete_main_kernel_evidence():
    result = validate_binding(run(), evidence(), contract())
    assert result['status'] == 'passed'
    assert result['reason_codes'] == []


def test_dataclass_types_are_available_for_resume_contexts():
    protocol = MeasurementProtocol(scope='public_call', locator='mla_decode', device='tpu-v6e',
                                   topology='1x1', toolchain={'jax': 'pinned'},
                                   statistics={'unit': 'us', 'warmup': 2, 'events': 3},
                                   drift_limit=0.02, promotion_threshold=0.01,
                                   max_regression=0.05, input_weights={'default': 1.0})
    snap = AgentSnapshot(model='fixture', revision='r0', prompt_digest='p', tool_digest='t',
                         corpus_digest='c', strategy_digest='s', template_digest='t0',
                         memory_cutoff='m0', generation={'temperature': 0}, budget={'events': 1})
    ctx = AttemptContext(attempt_id='attempt:a', parent_id='parent:a', task_id='task:mla-decode',
                         contract_digest='contract:a', protocol=protocol.to_dict(),
                         agent_snapshot=snap.to_dict(), method_sequence=['method:a'],
                         effective_config={'block_size': 128}, device='tpu-v6e',
                         compilation_env={'jax': 'pinned'}, status='planned')
    binding = EvidenceBinding(campaign='camp:a', job='job:a', round='round:01', run='run:a',
                              candidate='candidate:a', source_digest='source:a',
                              effective_config={'block_size': 128}, fixture_digest='fixture:a',
                              executable_digest='exe:a', scope='main_kernel', locator='mla_decode',
                              windows=['w0'], samples=['event:1'])
    assert ctx.to_dict()['status'] == 'planned'
    assert binding.to_dict()['scope'] == 'main_kernel'


