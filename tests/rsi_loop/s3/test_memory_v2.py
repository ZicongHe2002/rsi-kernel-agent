from rsi_kernel_agent.loop.memory import MemoryProjection, retrieve_before


def test_memory_v1_reads_unchanged_and_v2_is_idempotent():
    memory = MemoryProjection()
    legacy = {'schema_version': 1, 'method_id': 'm', 'status': 'observed', 'scope': 'main_kernel'}
    assert memory.import_record(legacy)['status'] == 'legacy'
    v2 = {'schema_version': 'rsi.effect.v2', 'effect_id': 'e', 'method_ids': ['m'],
           'scope': 'main_kernel', 'workload_digest': 'w', 'status': 'observed',
           'provenance': 'live', 'raw_stats_digest': 'stats', 'protocol_version': 'rsi.measurement.v1', 'delta': {'control': 10, 'trial': 9}, 'pairs': [{'layout': 'L', 'direction': 'forward', 'control': 'p', 'trial': 't'}]}
    assert memory.import_record(v2)['status'] == 'imported'
    assert memory.import_record(v2)['status'] == 'duplicate'


def test_memory_retrieval_is_time_bounded_and_returns_counterexamples():
    rows = [{'evidence_id': 'e1', 'created': 1, 'scope': 'main_kernel', 'workload': 'w', 'status': 'observed', 'delta': 5},
            {'evidence_id': 'e2', 'created': 2, 'scope': 'main_kernel', 'workload': 'w', 'status': 'contradicted', 'delta': -3},
            {'evidence_id': 'e3', 'created': 3, 'scope': 'main_kernel', 'workload': 'w2', 'status': 'observed', 'delta': 1}]
    result = retrieve_before(rows, cutoff=3, workload='w', scope='main_kernel')
    assert [x['evidence_id'] for x in result['matches']] == ['e1', 'e2']
    assert result['counterexamples'][0]['evidence_id'] == 'e2'


def test_projection_conflict_and_cutoff_fail_closed():
    memory = MemoryProjection()
    row = {"schema_version": 1, "method_id": "m", "scope": "main_kernel", "workload":"w"}
    assert memory.import_record(row)["status"] == "legacy"
    assert memory.import_record(dict(row, status="confirmed"))["status"] == "rejected"
    assert retrieve_before([row], cutoff=9, workload="w", scope="main_kernel")["matches"] == []


def test_archive_pairs_are_selected_by_sweep_not_list_position():
    import pytest
    from rsi_kernel_agent.loop.memory_archive import reconstruct_effect
    relation = dict(job="1451", case_id="c", method="tile", control="A", trial="B",
                    control_stage="R1", trial_stage="R2", control_runs="a1|a0", trial_runs="b0|b1",
                    scope="flex_attention_fwd", control_ms="2.0", trial_ms="1.0")
    rows = {name+str(i): dict(case="c", arm=arm, role=role, sweep=i, run=name+str(i),
            samples_ps=[t]*20) for name,arm,role,t in [("a","A","R1",2000000000),
                                                       ("b","B","R2",1000000000)] for i in (0,1)}
    row = reconstruct_effect(relation, rows, "snapshot")
    assert row["pairs"][0] == dict(layout="c", direction="forward", control="a0", trial="b0")
    assert row["delta"] == dict(control=2000000000, trial=1000000000)
    assert row["status"] == "observed"
    for change in (dict(trial_runs="b0|b0"),dict(trial_runs="a0|a1"),dict(scope="public_call")):
        with pytest.raises(ValueError):
            reconstruct_effect({**relation, **change}, rows, "snapshot")
    rows["a0"]["samples_ps"].pop()
    with pytest.raises(ValueError):
        reconstruct_effect(relation, rows, "snapshot")
