"""Attach offline LLO diagnostics to an existing result without changing its verdict."""
from pathlib import Path

from ..contracts import Decision, EvaluationBundle, Run, canonical_json, record_to_dict
from ..profiler.diagnostic_contracts import artifact, digest, fields, require, text
from .diagnostics import (_binding, _existing, _get, _marker, _publish,
                          import_compile_attempt, read_compile_attempt)
from .execution import stable_id


def _result(store, result_id, binding):
    bound, context, _ = _binding(store, binding)
    require(bound['run_id'] is not None, 'Result LLO requires a specific Run')
    marker = _get(store, result_id, Decision)
    require(marker.details.get('type') == 'workflow_result.v1' and marker.kind == 'note'
            and marker.task_id == bound['task_id'] and marker.target_id == bound['run_id'],
            'LLO binding does not match the saved result')
    value = marker.details['result']
    require(value['run_id'] == bound['run_id'] and value['candidate_id'] == bound['candidate_id']
            and value['provenance'] == context.provenance, 'Result identity differs from LLO binding')
    run = _get(store, value['run_id'], Run)
    require(run.context_id == bound['context_id'], 'Result Context differs')
    evaluation = _get(store, value['evaluation_id'], EvaluationBundle)
    require(evaluation.run_id == run.id, 'Result evaluation belongs to another Run')
    return digest(record_to_dict(marker))


def import_result_llo(store, result_id: str, spec: dict, dump_dir, *, key: str) -> Decision:
    """Host post-processing hook; the supplied dump remains declared, not attested."""
    text(key, 'idempotency key')
    result_digest = _result(store, result_id, spec['binding'])
    attempt = import_compile_attempt(store, spec, dump_dir, key=key)
    payload = dict(result_id=result_id, result_digest=result_digest, binding=spec['binding'],
                   compile_attempt_id=attempt.id, compile_payload_ref=attempt.details['payload_ref'])
    request = digest(payload)
    rid = stable_id('result-llo', spec['binding']['task_id'], key)
    old = _existing(store, rid, request)
    if old is not None:
        read_result_llo(store, old.id)
        return old
    return _publish(store, rid, 'result_llo.v1', spec['binding'], payload, request)


def read_result_llo(store, link_id: str) -> dict:
    marker, payload = _marker(store, link_id, 'result_llo.v1')
    fields(payload, 'result_id result_digest binding compile_attempt_id compile_payload_ref', 'result LLO link')
    require(marker.details['request_digest'] == digest(payload), 'Result LLO request differs')
    require(marker.task_id == payload['binding']['task_id'] and marker.target_id == payload['binding']['parent_id'],
            'Result LLO marker binding differs')
    require(_result(store, payload['result_id'], payload['binding']) == payload['result_digest'],
            'Saved result changed')
    attempt = read_compile_attempt(store, payload['compile_attempt_id'])
    require(attempt['binding'] == payload['binding'] and
            store.get(payload['compile_attempt_id']).details['payload_ref'] == payload['compile_payload_ref'],
            'Result LLO compile identity differs')
    return payload


def export_compile_attempt(store, attempt_id: str, directory) -> dict:
    """Export immutable analysis bytes, including HTML, without loading the SDK."""
    payload = read_compile_attempt(store, attempt_id)
    files = {'import.json': canonical_json(payload).encode('utf-8')}
    analysis = payload['analysis']
    for name, ref in (('evidence.json', analysis['raw_report_ref']), ('summary.json', analysis['summary_ref']),
                      ('report.html', analysis.get('html', {}).get('artifact_ref'))):
        if ref is not None:
            files[name] = store.artifacts.read(artifact(ref))
    target = Path(directory).absolute()
    for parent in target.parents:
        require(not parent.is_symlink() and not (hasattr(parent, 'is_junction') and parent.is_junction()),
                'Report directory cannot be under a link')
    target.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (target / name).open('xb') as stream:
            stream.write(data)
    return {name: str(target / name) for name in files}
