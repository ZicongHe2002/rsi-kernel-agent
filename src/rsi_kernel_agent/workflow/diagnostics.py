"""Append-only offline diagnostics over the original Store. Never executes a kernel."""
from dataclasses import asdict
from hashlib import sha256
import json

from ..contracts import (Candidate, Decision, EvaluationBundle, EvaluationContext, Evidence,
                         ParentCandidate, Plan, ProfileBundle, Run, RunEvent, Strategy, Task, Workload,
                         canonical_json, record_to_dict)
from ..store import ConflictError, StoreError
from ..profiler.diagnostic_contracts import (artifact, detached, digest, fields, identifier, input_descriptors, parse_diagnostic_json,
    require, strings, text, validate_binding_payload, validate_compile_context, validate_compile_payload,
    validate_comparison_payload, validate_bundle_payload)
from ..profiler.costs import build_cost_report
from ..profiler import lloscope_adapter as llo
from .execution import stable_id, make_request, verify_receipt
from .evaluation import _parent_latency
from .real_protocol import load_bundle, validate_bundle_identity, validate_stage


class _Artifacts:
    def __init__(self, artifacts, capture=None):
        self.base, self.capture = artifacts, capture
        self.seen = {}
        self.allowed = None

    def read(self, ref):
        require(self.allowed is None or ref.digest in self.allowed, 'Artifact unavailable in frozen diagnostic')
        raw = self.capture.read(ref) if self.capture else self.base.read(ref)
        self.seen[ref.digest] = asdict(ref)
        return raw

    def verify(self, ref):
        self.read(ref)


class _View:
    """Only snapshot records can satisfy a verifier, including Run state and receipts."""
    def __init__(self, store, snapshot_id=None, *, capture=None, allowed=None):
        self.base, self.capture = store, capture
        self.artifacts = _Artifacts(store.artifacts, capture)
        self.digests = {}
        self.snapshot = None
        if snapshot_id is not None:
            page = store.snapshot_page(snapshot_id, limit=2**31 - 1)
            require(page['complete'] and len(page['records']) == page['total'], 'Incomplete diagnostic snapshot')
            self.snapshot = page['snapshot']
            self.records = {r.id: r for r in page['records']}
        else:
            self.records = allowed
        self.allowed = allowed

    def get(self, rid):
        if self.records is None:
            record = self.base.get(rid)
        else:
            require(rid in self.records, 'Diagnostic reference is outside frozen snapshot: ' + str(rid))
            record = self.records[rid]
            if type(record) is dict:  # Existing _Capture's allowed record catalog.
                from ..contracts import record_from_dict
                record = record_from_dict(record['kind'], record['payload'])
        if self.capture:
            self.capture.record(rid, type(record), self.allowed)
        self.digests[rid] = digest(record_to_dict(record))
        return record

    def history(self, task_id):
        require(self.records is not None, 'History requires a fixed snapshot')
        return list(self.records.values())

    def run_state(self, run_id):
        self.get(run_id)
        require(self.records is not None, 'State requires a fixed snapshot')
        events = [r for r in self.records.values() if type(r) is RunEvent and r.run_id == run_id]
        if not events:
            return dict(execution_status='not_run', scheduling_status='ready', event_id=None)
        event = self.get(events[-1].id)
        return dict(execution_status=event.execution_status, scheduling_status=event.scheduling_status, event_id=event.id)


def _get(store, rid, kind):
    result = store.get(rid)
    require(type(result) is kind, 'Expected ' + kind.__name__ + ': ' + str(rid))
    return result


def _json(store, ref):
    raw = store.artifacts.read(artifact(ref))
    value = parse_diagnostic_json(raw)
    require(raw == canonical_json(value).encode('utf-8'), 'Diagnostic artifact is not canonical JSON')
    return value


def _put(store, value, *, write=True):
    raw = canonical_json(value).encode('utf-8')
    ref = dict(digest=sha256(raw).hexdigest(), size=len(raw))
    if write:
        require(asdict(store.artifacts.put(raw)) == ref, 'Artifact write differs')
    else:
        store.artifacts.read(artifact(ref))
    return ref


def _marker(store, rid, kind):
    record = _get(store, rid, Decision)
    fields(record.details, 'type schema_version request_digest payload_ref', 'diagnostic marker')
    require(record.kind == 'note' and record.details['type'] == kind and type(record.details['schema_version']) is int
            and record.details['schema_version'] == 1, 'Wrong diagnostic marker type/version')
    return record, _json(store, record.details['payload_ref'])


def _existing(store, rid, request_digest):
    try:
        old = store.get(rid)
    except StoreError as error:
        if str(error) != 'Missing record: ' + rid: raise
        return None
    require(type(old) is Decision, 'Diagnostic ID reused for another record')
    if old.details.get('request_digest') != request_digest:
        raise ConflictError('Diagnostic key reused with changed inputs')
    return old


def _publish(store, rid, kind, binding, payload, request_digest):
    ref = _put(store, payload)
    marker = Decision(rid, binding['task_id'], 'note', binding['parent_id'],
                      'Offline diagnostic; no execution or performance approval',
                      dict(type=kind, schema_version=1, request_digest=request_digest, payload_ref=ref))
    store.append(marker, rid)
    return marker


def _binding(store, raw):
    bound = validate_binding_payload(raw)
    task = _get(store, bound['task_id'], Task)
    workload = _get(store, bound['workload_id'], Workload)
    context = _get(store, bound['context_id'], EvaluationContext)
    parent = _get(store, bound['parent_id'], ParentCandidate)
    require(task.id == workload.task_id == context.task_id == parent.task_id and context.workload_id == workload.id,
            'Diagnostic Task/Workload/Context/parent differs')
    require(bound['candidate_id'] == parent.candidate_id and bound['candidate_identity'] == asdict(parent.identity)
            and bound['provenance'] == context.provenance, 'Exact diagnostic parent identity differs')
    if parent.candidate_id is not None:
        candidate = _get(store, parent.candidate_id, Candidate)
        plan = _get(store, candidate.plan_id, Plan)
        strategy = _get(store, plan.strategy_id, Strategy)
        require(candidate.identity == parent.identity and strategy.task_id == task.id, 'Candidate lineage differs')
    if bound['run_id'] is not None:
        run = _get(store, bound['run_id'], Run)
        require(run.candidate_id == parent.candidate_id and run.context_id == context.id, 'Run does not measure exact parent/Context')
    cases = workload.spec.get('cases')
    require(bound['case_id'] in {c['id'] for c in cases} if type(cases) is list else bound['case_id'] == 'workload',
            'Unknown diagnostic case')
    for name in ('source_ref', 'config_ref', 'build_ref', 'source_bundle_ref', 'specialization_ref', 'input_manifest_ref'):
        if bound[name] is not None: store.artifacts.verify(artifact(bound[name]))
    if context.provenance == 'real':
        require(bound['source_bundle_ref'] is not None, 'Real diagnostic needs full source bundle')
        validate_bundle_identity(store, {k: bound[k] for k in ('source_ref', 'config_ref', 'build_ref', 'source_bundle_ref')},
                                 context.protocol)
    elif bound['source_bundle_ref'] is not None:
        build = _json(store, bound['build_ref'])
        require(build.get('source_bundle_digest') == bound['source_bundle_ref']['digest'], 'Build/source bundle differs')
        bundle = load_bundle(store, bound['source_bundle_ref'])
        require(any(r['path'] == bundle['entry']['path'] and r['artifact_ref'] == bound['source_ref'] for r in bundle['files']),
                'Source bundle entry differs')
    config_bytes = store.artifacts.read(artifact(bound['config_ref']))
    try:
        config = parse_diagnostic_json(config_bytes)
    except ValueError:
        config = {}
    fixed_case = next((c for c in cases if c['id'] == bound['case_id']), {}) if type(cases) is list else workload.spec
    specialization = None
    input_case = None
    for name in ('specialization_ref', 'input_manifest_ref'):
        if bound[name] is None: continue
        value = _json(store, bound[name])
        if name == 'specialization_ref':
            require(value.get('case_id') == bound['case_id'], 'Specialization case differs')
            specialization = value
            fixed = dict(fixed_case.get('overrides', {}))
            for key in ('shape', 'dtype', 'lengths', 'layout', 'seed', 'params', 'tiling'):
                if key in fixed_case: fixed[key] = fixed_case[key]
                if key in config and key not in fixed: fixed[key] = config[key]
            for group, overrides in config.get('case_overrides', {}).get(bound['case_id'], {}).items():
                fixed[group] = {**fixed.get(group, {}), **overrides}
            for key, expected in fixed.items():
                if key not in value: continue  # Absence is not a declaration of another value.
                actual = value[key]
                require(type(actual) is type(expected), 'Specialization differs from fixed configuration: ' + key)
                if type(expected) is dict:
                    require(all(k in actual and canonical_json(actual[k]) == canonical_json(v) for k, v in expected.items()),
                            'Specialization differs from fixed configuration: ' + key)
                else:
                    require(canonical_json(actual) == canonical_json(expected), 'Specialization differs from fixed configuration: ' + key)
            if 'entry' in value and bound['source_bundle_ref'] is not None:
                bundle = load_bundle(store, bound['source_bundle_ref'])
                require(value['entry'] == bundle['entry'], 'Specialization source entry differs')
        else:
            require(type(value.get('schema_version')) is int and value['schema_version'] == 1
                    and type(value.get('cases')) is list, 'Invalid input manifest')
            ids = [row.get('case_id') for row in value['cases']]
            require(len(ids) == len(set(ids)) and bound['case_id'] in ids, 'Input manifest case differs')
            input_case = next(row for row in value['cases'] if row['case_id'] == bound['case_id'])
            fields(input_case, 'case_id arrays npz_digest', 'input manifest case')
            require(type(input_case['npz_digest']) is str and len(input_case['npz_digest']) == 64
                    and all(c in '0123456789abcdef' for c in input_case['npz_digest']), 'Invalid input NPZ digest')
            require(type(input_case['arrays']) is list and bool(input_case['arrays']), 'Input array descriptors missing')
    input_descriptors(config, fixed_case, fixed_case.get('overrides', {}), specialization or {}, input_case or {})
    if bound['run_id'] is not None and (specialization is not None or input_case is not None):
        # Explicit associations cannot overrule a durable correctness receipt.
        receipt_id = stable_id('execution-receipt', stable_id('operation', bound['run_id'], 'correctness'))
        try:
            note = store.get(receipt_id)
        except (StoreError, ValueError):
            note = None
        if note is not None:
            require(type(note) is Decision and note.details.get('type') == 'execution_receipt.v1', 'Invalid input receipt marker')
            receipt = _json(store, note.details['artifact_ref'])
            require(receipt['run_id'] == bound['run_id'] and receipt['candidate_id'] == bound['candidate_id']
                    and receipt['context_id'] == context.id, 'Input receipt binding differs')
            output = receipt['outputs']
            if input_case is not None:
                require(bound['input_manifest_ref']['digest'] == output.get('input_digest')
                        and bound['input_manifest_ref'] in output.get('raw_artifact_refs', []),
                        'Input manifest is not the saved correctness input')
                require(input_case['npz_digest'] in {r['digest'] for r in output.get('raw_artifact_refs', [])},
                        'Input NPZ is not in saved correctness artifacts')
            if specialization is not None:
                require(bound['specialization_ref'] in output.get('raw_artifact_refs', []),
                        'Specialization is not in saved correctness artifacts')
    return bound, context, workload


def _compile_basis(store, context):
    for group in ('compiler', 'target', 'flags'):
        for key, value in context[group].items():
            if key == 'backend' or value is None: continue
            basis = context['basis'][group + '.' + key]
            actual = parse_diagnostic_json(store.artifacts.read(artifact(basis['artifact_ref'])))
            try:
                for part in basis['path']:
                    if type(actual) is list:
                        require(type(part) is int and 0 <= part < len(actual), 'Invalid compile evidence index')
                    actual = actual[part]
            except (KeyError, TypeError, IndexError) as error:
                raise ValueError('Missing compile evidence path') from error
            require(canonical_json(actual) == canonical_json(value), 'Compile observation differs from its evidence')


def _links(store, binding, context, compile_context, inventory):
    observed = {}
    if inventory['manifest_ref'] is not None:
        observed = parse_diagnostic_json(store.artifacts.read(artifact(inventory['manifest_ref'])))
    targets = []
    for row in inventory['files']:
        if row['path'].rsplit('/', 1)[-1] == 'lloscope-aot-target.txt':
            target = store.artifacts.read(artifact(row['artifact_ref'])).decode('utf-8').strip()
            require(target and ':' in target, 'Invalid AOT target marker')
            targets.append(target)
    if targets:
        require(len(set(targets)) == 1 and observed.get('topology', targets[0]) == targets[0],
                'Dump target marker conflicts with manifest or sibling marker')
        observed['topology'] = targets[0]
    comparisons, mismatches = {}, []
    for key in ('jax', 'jaxlib', 'libtpu'):
        declared = compile_context['compiler'][key]
        manifest_value = observed.get('compiler', {}).get(key)
        require(declared is None or manifest_value is None or declared == manifest_value,
                'Declared compiler differs from dump manifest: ' + key)
        actual = manifest_value if manifest_value is not None else declared
        runtime = context.environment.get(key)
        comparisons[key] = dict(compile=actual, runtime=runtime)
        if actual is not None and runtime is not None and actual != runtime: mismatches.append(key)
    actual, runtime = compile_context['target']['device_kind'], context.environment.get('tpu_model')
    comparisons['device_kind'] = dict(compile=actual, runtime=runtime)
    if actual is not None and runtime is not None and actual != runtime: mismatches.append('device_kind')
    for key in ('topology', 'mesh'):
        declared, manifest_value = compile_context['target'][key], observed.get(key)
        require(declared is None or manifest_value is None or canonical_json(declared) == canonical_json(manifest_value),
                'Declared target differs from dump manifest: ' + key)
        actual = manifest_value if manifest_value is not None else declared
        runtime = context.environment.get(key)
        comparisons[key] = dict(compile=actual, runtime=runtime)
        if actual is not None and runtime is not None and canonical_json(actual) != canonical_json(runtime): mismatches.append(key)
    for key in ('XLA_FLAGS', 'LIBTPU_INIT_ARGS', 'JAX_ENABLE_X64', 'JAX_DEFAULT_MATMUL_PRECISION'):
        actual, runtime = compile_context['flags'][key], context.environment.get(key)
        comparisons[key] = dict(compile=actual, runtime=runtime)
        if actual is not None and runtime is not None and canonical_json(actual) != canonical_json(runtime): mismatches.append(key)
    return dict(status='declared_unverified', basis_refs=[binding['source_ref'], binding['config_ref'], binding['build_ref']],
                reason='External dump does not attest which source bytes the compiler loaded'), dict(
                    status='separate_compilation' if mismatches or compile_context['mode'] == 'offline_aot' else 'unverified',
                    reason='No producer attestation binds this LLO inventory to the measured executable',
                    compared_fields=comparisons, mismatches=mismatches)


def _compile_request_digest(spec, inventory, revision):
    require(revision in ('1', '2', '3'), 'Unsupported LLO adapter revision')
    # Version 1 request identities used the literal SDK pin, even without an SDK.
    # Keep earlier policies literal so archived retries retain their request identity.
    policy = {'1': '0.2.0', '2': ['0.2.0', '0.3.1'], '3': ['0.2.0', '0.3.1', '0.3.4']}[revision]
    return digest([spec, inventory, policy, 3, revision])


def import_compile_attempt(store, spec: dict, dump_dir, *, key: str) -> Decision:
    fields(spec, 'schema_version binding compile_context hardware_profile', 'compile import')
    require(type(spec['schema_version']) is int and spec['schema_version'] == 1, 'Unknown compile import version')
    text(key, 'idempotency key')
    binding, context, _ = _binding(store, spec['binding'])
    compiled = validate_compile_context(spec['compile_context'])
    _compile_basis(store, compiled)
    rid = stable_id('llo-import', binding['task_id'], key)
    try:
        prior = store.get(rid)
    except StoreError as error:
        if str(error) != 'Missing record: ' + rid: raise
        prior = None
    saved = read_compile_attempt(store, rid) if prior is not None else None
    revision = saved['producer']['adapter_revision'] if saved is not None else llo.ADAPTER_REVISION
    inventory = llo.snapshot_dump(store.artifacts, dump_dir, revision=revision)
    request = _compile_request_digest(spec, inventory, revision)
    if prior is not None:
        return _existing(store, rid, request)
    analysis = llo.analyze_dump(store.artifacts, inventory, hardware_profile=spec['hardware_profile'])
    source_link, runtime_link = _links(store, binding, context, compiled, inventory)
    payload = validate_compile_payload(dict(schema_version=1, binding=binding, dump_inventory=inventory,
        compile_context=compiled, **analysis, source_link=source_link, runtime_link=runtime_link,
        issues=[] if analysis['analysis']['status'] == 'parsed' else [dict(code='llo_unavailable', reference=rid,
                                                                         reason=analysis['analysis']['reason'])]))
    return _publish(store, rid, 'llo_compile_attempt.v1', binding, payload, request)


def read_compile_attempt(store, attempt_id: str) -> dict:
    marker, payload = _marker(store, attempt_id, 'llo_compile_attempt.v1')
    validate_compile_payload(payload)
    spec = dict(schema_version=1, binding=payload['binding'], compile_context=payload['compile_context'],
                hardware_profile=payload['producer']['hardware_profile'])
    revision = payload['producer']['adapter_revision']
    require(marker.details['request_digest'] == _compile_request_digest(spec, payload['dump_inventory'], revision),
            'Compile import request identity differs')
    binding, context, _ = _binding(store, payload['binding'])
    require(marker.task_id == binding['task_id'] and marker.target_id == binding['parent_id'], 'Compile marker binding differs')
    _compile_basis(store, payload['compile_context'])
    llo.validate_inventory(store.artifacts, payload['dump_inventory'], revision=revision)
    source, runtime = _links(store, binding, context, payload['compile_context'], payload['dump_inventory'])
    require(canonical_json([source, runtime]) == canonical_json([payload['source_link'], payload['runtime_link']]),
            'Compile linkage classification differs')
    analysis = payload['analysis']
    fields(analysis, 'status raw_report_ref summary_ref cache_key reason' + (' html' if revision in ('2', '3') else ''), 'LLO analysis')
    if revision in ('2', '3'):
        html = analysis['html']
        fields(html, 'status artifact_ref reason viewer', 'HTML report')
        require(html['status'] in ('available', 'partial', 'failed', 'unavailable'), 'Invalid HTML report status')
        require(html['viewer'] in ('available', 'unavailable', 'unsupported'), 'Invalid Viewer status')
        if html['status'] in ('available', 'partial'):
            require(analysis['status'] == 'parsed', 'HTML report needs parsed LLO')
            store.artifacts.verify(artifact(html['artifact_ref']))
        else:
            require(html['artifact_ref'] is None, 'Unavailable HTML cannot carry a report')
        if html['status'] != 'available': text(html['reason'])
    require(analysis['status'] in ('parsed', 'unavailable', 'unsupported', 'failed'), 'Invalid LLO analysis status')
    if analysis['status'] == 'parsed':
        raw = _json(store, analysis['raw_report_ref'])
        cycles = (llo.validate_cycle_provenance(raw, store.artifacts, payload['dump_inventory'],
                                               sdk_version=payload['producer']['sdk_version'])
                  if revision in ('2', '3') else None)
        summary = _json(store, analysis['summary_ref'])
        require(canonical_json(summary) == canonical_json(llo.normalize_sdk_report(
            raw, inventory=payload['dump_inventory'], revision=revision, cycle_records=cycles)),
                'LLO summary differs from archived SDK output')
        require(analysis['cache_key'] == digest([payload['dump_inventory']['inventory_digest'], payload['producer']]),
                'LLO analysis cache identity differs')
    else:
        require(analysis['raw_report_ref'] is None and analysis['summary_ref'] is None and analysis['cache_key'] is None,
                'Unavailable analysis cannot carry results')
        text(analysis['reason'])
    profile = payload['producer']['hardware_profile']
    if profile is not None: store.artifacts.verify(artifact(profile['basis_ref']))
    return payload


def _input_scope(store, binding):
    """Resolve only explicitly archived effective inputs, never SDK/default guesses."""
    workload = _get(store, binding['workload_id'], Workload).spec
    case = next((row for row in workload.get('cases', []) if row['id'] == binding['case_id']), workload)
    try:
        config = parse_diagnostic_json(store.artifacts.read(artifact(binding['config_ref'])))
    except ValueError:
        config = {}
    specialization = _json(store, binding['specialization_ref']) if binding['specialization_ref'] else {}
    inputs = _json(store, binding['input_manifest_ref']) if binding['input_manifest_ref'] else {}
    selected = next((row for row in inputs.get('cases', []) if row['case_id'] == binding['case_id']), {})
    effective = {**config, **case.get('overrides', {}), **case, **specialization}
    signature = input_descriptors(config, case, case.get('overrides', {}), specialization, selected)
    lengths = effective.get('lengths')
    require(lengths is None or type(lengths) is list and bool(lengths)
            and all(type(n) is int and n >= 0 for n in lengths), 'Invalid effective lengths')
    return dict(case_id=binding['case_id'], shape=effective.get('shape'), dtype=effective.get('dtype'),
                params=effective.get('params'), seed=effective.get('seed'), input_signature=signature, effective_lengths=lengths,
                input_digest=selected.get('npz_digest'), complete=bool(signature)
                and all(r['layout'] is not None for r in signature)
                and (lengths is not None or selected.get('npz_digest') is not None))


def compare_compile_attempts(store, before_id: str, after_id: str, *, key: str) -> Decision:
    before, after = read_compile_attempt(store, before_id), read_compile_attempt(store, after_id)
    for name in ('task_id', 'workload_id', 'case_id'):
        require(before['binding'][name] == after['binding'][name], 'Comparison scope differs')
    refs = [store.get(rid).details['payload_ref'] for rid in (before_id, after_id)]
    request = digest([before_id, after_id, refs, llo.DIFF_OPTIONS])
    rid = stable_id('llo-diff', before['binding']['task_id'], key)
    old = _existing(store, rid, request)
    if old is not None:
        read_comparison(store, old.id)
        return old
    require(all(p['analysis']['status'] == 'parsed' for p in (before, after)), 'Comparison needs two parsed attempts')
    before, after = [{**p, 'input_scope': _input_scope(store, p['binding'])} for p in (before, after)]
    value = llo.compare_dumps(store.artifacts, before, after)
    payload = validate_comparison_payload(dict(schema_version=1, task_id=before['binding']['task_id'],
        before_attempt_id=before_id, after_attempt_id=after_id, before_payload_ref=refs[0], after_payload_ref=refs[1],
        options=dict(llo.DIFF_OPTIONS), **value))
    return _publish(store, rid, 'llo_comparison.v1', before['binding'], payload, request)


def read_comparison(store, comparison_id):
    marker, payload = _marker(store, comparison_id, 'llo_comparison.v1')
    validate_comparison_payload(payload)
    before, after = [read_compile_attempt(store, payload[k + '_attempt_id']) for k in ('before', 'after')]
    require(marker.task_id == payload['task_id'] == before['binding']['task_id'] == after['binding']['task_id']
            and marker.target_id == before['binding']['parent_id'] and payload['options'] == llo.DIFF_OPTIONS,
            'Comparison marker binding/options differ')
    for side in ('before', 'after'):
        require(store.get(payload[side + '_attempt_id']).details['payload_ref'] == payload[side + '_payload_ref'],
                'Comparison input changed')
    require(marker.details['request_digest'] == digest([payload['before_attempt_id'], payload['after_attempt_id'],
            [payload['before_payload_ref'], payload['after_payload_ref']], llo.DIFF_OPTIONS]), 'Comparison request identity differs')
    for name in ('workload_id', 'case_id'):
        require(before['binding'][name] == after['binding'][name], 'Comparison scope differs')
    before = {**before, 'report': _json(store, before['analysis']['raw_report_ref']),
              'input_scope': _input_scope(store, before['binding'])}
    after = {**after, 'report': _json(store, after['analysis']['raw_report_ref']),
             'input_scope': _input_scope(store, after['binding'])}
    normalized = llo.normalize_sdk_comparison(_json(store, payload['raw_comparison_ref']), before=before, after=after)
    require(canonical_json(normalized) == canonical_json({k: payload[k] for k in normalized}), 'Comparison summary differs')
    return payload


def _ancestors(view, parent_id, anchor_id):
    seen, current = set(), parent_id
    while current not in seen:
        seen.add(current)
        parent = _get(view, current, ParentCandidate)
        if current == anchor_id: return
        require(parent.candidate_id is not None, 'Anchor is not a parent ancestor')
        current = _get(view, parent.candidate_id, Candidate).parent_id
    raise ValueError('Cyclic parent ancestry')


def _evidence(view, eid, run_id, seen=None):
    seen = set() if seen is None else seen
    require(eid not in seen, 'Cyclic diagnostic evidence')
    seen.add(eid)
    evidence = _get(view, eid, Evidence)
    require(evidence.run_id == run_id, 'Diagnostic Evidence belongs to another Run')
    for upstream in evidence.input_ids: _evidence(view, upstream, run_id, seen)
    seen.remove(eid)
    return evidence


def _runtime(view, binding, context, spec, saved=None):
    run_id = binding['run_id']
    workload = _get(view, context.workload_id, Workload)
    benchmark_case = context.protocol.get('benchmark_case_id')
    if benchmark_case is None:
        cases = workload.spec.get('cases', [])
        benchmark_case = cases[0]['id'] if cases else 'workload'
    result = dict(run_id=run_id, evaluation_id=spec['evaluation_id'], profile_ids=spec['profile_ids'],
                  result_marker_id=spec['result_marker_id'], receipt_refs={}, correctness='unknown',
                  benchmark=dict(latency_ms=None, unit='ms', scope=context.protocol.get('benchmark', {}).get('scope'),
                                 case_id=benchmark_case, samples_ref=None, sample_count=None,
                                 warmup=None, statistic=None), profiles=[], availability='unavailable', reasons=[], verified_artifacts=[])
    require(run_id is not None or not spec['profile_ids'] and spec['evaluation_id'] is None
            and spec['result_marker_id'] is None, 'Runless bundle cannot claim measured evidence')
    if run_id is None:
        result['reasons'] = ['No Run measures the imported parent']
        return result
    state = view.run_state(run_id)
    evaluation = None
    if spec['evaluation_id'] is not None:
        evaluation = _get(view, spec['evaluation_id'], EvaluationBundle)
        require(evaluation.run_id == run_id, 'Evaluation is not of the diagnostic Run')
        for eid in evaluation.evidence_ids: _evidence(view, eid, run_id)
        result['correctness'] = evaluation.correctness
    for pid in spec['profile_ids']:
        profile = _get(view, pid, ProfileBundle)
        require(profile.run_id == run_id, 'Profile is not of the diagnostic Run')
        for eid in profile.evidence_ids: _evidence(view, eid, run_id)
        result['profiles'].append(record_to_dict(profile))
    start = set(view.artifacts.seen)
    previous_limit = view.artifacts.allowed
    if saved is not None:
        view.artifacts.allowed = start | {r['digest'] for r in saved['verified_artifacts']}
        for ref in saved['verified_artifacts']:
            view.artifacts.verify(artifact(ref))
    try:
        if evaluation is not None:
            try:
                result['benchmark']['latency_ms'] = _parent_latency(view, dict(parent_id=binding['parent_id'],
                    context_id=binding['context_id'], parent_evaluation_id=evaluation.id))
            except (ValueError, OSError):
                result['reasons'].append('Existing timing evidence is incomplete or unsupported')
        if spec['result_marker_id'] is None:
            result['reasons'].append('Complete existing execution receipts are unavailable')
        else:
            marker = _get(view, spec['result_marker_id'], Decision)
            require(marker.target_id == run_id and marker.task_id == binding['task_id']
                    and marker.details.get('type') == 'workflow_result.v1', 'Wrong baseline result marker')
            detail = marker.details['result']
            require(detail['run_id'] == run_id and detail['candidate_id'] == binding['candidate_id']
                    and detail['evaluation_id'] == spec['evaluation_id'], 'Baseline result identity differs')
            result['receipt_refs'] = detail['receipt_refs']
            if context.provenance == 'real' and (detail.get('profile_id') not in spec['profile_ids'] or
                    any(not row['evidence_ids'] for row in result['profiles'])):
                result['reasons'].append('Selected Profile does not bind the verified nonempty result profile')
            try:
                stages = ('generate', 'compile', 'correctness', 'benchmark', 'profile') if context.provenance == 'real' else ('generate', 'correctness', 'benchmark')
                require(set(detail['receipt_refs']) == set(stages), 'Incomplete existing receipt set')
                intent = _get(view, stable_id('workflow-evaluation-intent', run_id), Decision)
                require(intent.target_id == run_id and intent.task_id == binding['task_id']
                        and intent.details.get('type') == 'workflow_evaluation_intent.v1'
                        and intent.details['receipt_refs'] == detail['receipt_refs']
                        and intent.details['job_id'] == marker.details['job_id']
                        and intent.details['cancelled'] is False and marker.details.get('cancelled') is False,
                        'Baseline evaluation intent differs or was cancelled')
                process_id, workspace = None, None
                verified = {}
                for stage in stages:
                    operation = stable_id('operation', run_id, stage)
                    request_note = _get(view, stable_id('execution-request', operation), Decision)
                    require(request_note.target_id == run_id and request_note.task_id == binding['task_id']
                            and request_note.details.get('type') == ('colab_execution_request.v1' if context.provenance == 'real'
                                                                    else 'execution_request.v1'), 'Wrong execution request marker')
                    request = request_note.details['request']
                    expected = make_request(view, request['job'], stage)
                    require(request['job']['run_id'] == run_id and request['job']['context_id'] == binding['context_id']
                            and request['job']['candidate_id'] == binding['candidate_id'], 'Receipt request measures another parent')
                    require(canonical_json(expected) == canonical_json(request), 'Execution request changed')
                    if stage == 'generate':
                        require(request['request_digest'] == intent.details['request_digest'], 'Evaluation intent request differs')
                    ref = detail['receipt_refs'][stage]
                    receipt = {**_json(view, ref), 'artifact_ref': ref}
                    verify_receipt(view, request, receipt)
                    if context.provenance == 'real':
                        validate_stage(view, request, receipt)
                        output = receipt['outputs']
                        if stage == 'generate':
                            workspace = output['workspace']
                        else:
                            require(output['identity']['workspace'] == workspace, 'Receipt materialization workspace differs')
                            if context.protocol.get('execution_mode') == 'candidate.v1':
                                current = output['identity']['process_id']
                                require(process_id is None or current == process_id, 'Candidate receipts mix processes')
                                process_id = current
                    require(receipt['status'] == 'succeeded', 'Existing receipt did not succeed')
                    verified[stage] = receipt
                    if stage == 'benchmark':
                        output = receipt['outputs']
                        protocol = context.protocol.get('benchmark', {})
                        result['benchmark'].update(samples_ref=ref if 'samples_ms' in output else None,
                            sample_count=len(output['samples_ms']) if 'samples_ms' in output else None,
                            warmup=output.get('warmup_count'), statistic=protocol.get('statistic'))
                require(result['benchmark']['samples_ref'] is not None, 'Raw repeated samples unavailable')
                require(verified['benchmark']['outputs']['latency_ms'] == result['benchmark']['latency_ms'],
                        'Evaluation timing differs from verified benchmark samples')
                if context.provenance == 'real':
                    from ..profiler.profiles import normalize_duration_report
                    output = verified['profile']['outputs']
                    report = _json(view, output['report_ref'])
                    request = _get(view, stable_id('execution-request', stable_id('operation', run_id, 'profile')), Decision).details['request']
                    profile_binding = {k: request['job'][k] for k in ('strategy_id', 'parent_id', 'candidate_id', 'run_id', 'context_id')}
                    profile_binding.update(provenance=context.provenance, declared_identity=binding['candidate_identity'])
                    normalized = normalize_duration_report(report, binding=profile_binding, artifact_refs=[output['report_ref']])
                    require(normalized['quality']['availability'] == 'available', 'Saved Profile is incomplete')
                    for profile in result['profiles']:
                        require(profile['evidence_ids'] and profile['availability'] == 'available', 'Selected profile is empty or unavailable')
                        supported_report = False
                        pending, seen = list(profile['evidence_ids']), set()
                        while pending:
                            eid = pending.pop()
                            if eid in seen: continue
                            seen.add(eid)
                            evidence = _get(view, eid, Evidence)
                            require(evidence.run_id == run_id and evidence.source.get('provenance') == context.provenance
                                    and evidence.evidence_kind in ('trace_derived', 'derived_measurement', 'measured_timing', 'measured_counter')
                                    and evidence.availability == 'available' and evidence.claim_status == 'supported'
                                    and evidence.request_status == 'completed' and evidence.artifacts, 'Unsupported selected Profile evidence')
                            for ref in evidence.artifacts:
                                view.artifacts.verify(ref)
                                if asdict(ref) == output['report_ref']: supported_report = True
                            pending.extend(evidence.input_ids)
                        require(supported_report, 'Selected Profile does not cite the verified profile report')
                    require(verified['benchmark']['outputs']['lease']['finished_ns'] <= output['lease']['started_ns'],
                            'Profile overlaps benchmark')
            except (ValueError, OSError, KeyError):
                result['reasons'].append('Complete existing execution receipts or raw samples cannot be verified')
    finally:
        view.artifacts.allowed = previous_limit
    result['verified_artifacts'] = sorted([v for k, v in view.artifacts.seen.items() if k not in start],
                                          key=lambda ref: ref['digest'])
    if state['execution_status'] == 'failed' or result['correctness'] == 'failed':
        result['availability'] = 'failed'
    elif not result['reasons'] and state['execution_status'] == 'succeeded' and result['correctness'] == 'passed':
        result['availability'] = 'verified_existing_measurement'
    else:
        result['availability'] = 'incomplete'
    return result


def _costs(view, spec, binding, workload, *, write):
    cost_spec = spec['cost_spec']
    if cost_spec is None:
        return dict(spec=None, report_ref=None, availability='unavailable', reason='No evidence-bound cost specification')
    resolved = {}
    for key, name in (('config', 'config_ref'), ('specialization', 'specialization_ref'), ('inputs', 'input_manifest_ref')):
        if binding[name] is not None:
            try: value = parse_diagnostic_json(view.artifacts.read(artifact(binding[name])))
            except ValueError: continue
            resolved[key] = dict(value=value, artifact_ref=binding[name])
    ref = _put(view.base, workload.spec, write=write)
    view.artifacts.verify(artifact(ref))
    resolved['workload'] = dict(value=workload.spec, artifact_ref=ref)
    report = build_cost_report(cost_spec, binding=binding, resolved_refs=resolved)
    ref = _put(view.base, report, write=write)
    view.artifacts.verify(artifact(ref))
    return dict(spec=cost_spec, report_ref=ref, availability='available', reason=None)


def _assemble(store, spec, *, write=False, capture=None, allowed=None, saved=None):
    fields(spec, 'schema_version binding anchor_parent_id control_run_ids snapshot_id evaluation_id profile_ids '
           'result_marker_id compile_attempt_ids comparison_ids cost_spec', 'diagnostic capture')
    require(type(spec['schema_version']) is int and spec['schema_version'] == 1, 'Unknown diagnostic capture version')
    for name in ('control_run_ids', 'profile_ids', 'compile_attempt_ids', 'comparison_ids'): strings(spec[name])
    view = _View(store, spec['snapshot_id'], capture=capture, allowed=allowed)
    binding, context, workload = _binding(view, spec['binding'])
    require(view.snapshot['task_id'] == binding['task_id'], 'Diagnostic snapshot Task differs')
    _ancestors(view, binding['parent_id'], spec['anchor_parent_id'])
    controls = []
    for rid in spec['control_run_ids']:
        run = _get(view, rid, Run)
        require(run.candidate_id == binding['candidate_id'] and run.context_id == context.id, 'Control does not measure exact parent')
        controls.append(dict(run_id=rid, state=view.run_state(rid), comparison_claim='none'))
    runtime = _runtime(view, binding, context, spec, saved['runtime'] if saved else None)
    if context.provenance == 'real' and (not runtime['profiles'] or
            any(row['availability'] != 'available' for row in runtime['profiles'])):
        runtime['reasons'].append('Required same-Run Profile bundle is missing or unavailable')
        if runtime['availability'] == 'verified_existing_measurement': runtime['availability'] = 'incomplete'
    attempts, comparisons = {}, {}
    for rid in spec['compile_attempt_ids']:
        value = read_compile_attempt(view, rid)
        require(canonical_json(value['binding']) == canonical_json(binding), 'LLO attempt does not bind exact diagnostic parent')
        attempts[rid] = dict(payload_ref=view.get(rid).details['payload_ref'], analysis=value['analysis'],
                             source_link=value['source_link'], runtime_link=value['runtime_link'])
    for rid in spec['comparison_ids']:
        value = read_comparison(view, rid)
        require(value['before_attempt_id'] in attempts, 'Comparison before is not a pinned parent attempt')
        comparisons[rid] = dict(payload_ref=view.get(rid).details['payload_ref'], coverage=value['coverage'])
    costs = _costs(view, spec, binding, workload, write=write)
    payload = dict(schema_version=1, binding=binding, anchor_parent_id=spec['anchor_parent_id'], control_runs=controls,
                   snapshot={k: view.snapshot[k] for k in ('id', 'digest', 'high_watermark')}, record_digests=view.digests,
                   runtime=runtime, costs=costs,
                   llo=dict(compile_attempt_ids=spec['compile_attempt_ids'], comparison_ids=spec['comparison_ids'],
                            attempts=attempts, comparisons=comparisons),
                   coverage=dict(baseline=runtime['availability'], cost_scope=costs['availability'],
                                 static_dump='partial' if attempts else 'unavailable', runtime_link='unverified'), issues=[])
    return validate_bundle_payload(payload)


def _spec(payload):
    return dict(schema_version=1, binding=payload['binding'], anchor_parent_id=payload['anchor_parent_id'],
                control_run_ids=[row['run_id'] for row in payload['control_runs']], snapshot_id=payload['snapshot']['id'],
                evaluation_id=payload['runtime']['evaluation_id'], profile_ids=payload['runtime']['profile_ids'],
                result_marker_id=payload['runtime']['result_marker_id'], compile_attempt_ids=payload['llo']['compile_attempt_ids'],
                comparison_ids=payload['llo']['comparison_ids'], cost_spec=payload['costs']['spec'])


def capture_baseline_diagnostic(store, spec: dict, *, key: str) -> Decision:
    text(key, 'idempotency key')
    request = digest(spec)
    rid = stable_id('baseline-diagnostic', spec['binding']['task_id'], key)
    old = _existing(store, rid, request)
    if old is not None:
        read_diagnostic(store, rid)
        return old
    payload = _assemble(store, spec, write=True)
    return _publish(store, rid, 'baseline_diagnostic.v1', payload['binding'], payload, request)


def read_diagnostic(store, bundle_id: str, *, snapshot_id=None, capture=None, allowed=None) -> dict:
    outer = _View(store, snapshot_id, capture=capture, allowed=allowed)
    marker, payload = _marker(outer, bundle_id, 'baseline_diagnostic.v1')
    validate_bundle_payload(payload)
    require(marker.task_id == payload['binding']['task_id'] and marker.target_id == payload['binding']['parent_id'],
            'Diagnostic marker binding differs')
    spec = _spec(payload)
    require(marker.details['request_digest'] == digest(spec), 'Diagnostic request identity differs')
    if outer.snapshot:
        require(outer.snapshot['task_id'] == marker.task_id and outer.snapshot['high_watermark'] >= payload['snapshot']['high_watermark'],
                'Design snapshot predates diagnostic input')
    expected = _assemble(store, spec, capture=capture, allowed=allowed, saved=payload)
    require(canonical_json(payload) == canonical_json(expected), 'Diagnostic payload differs from frozen evidence')
    return payload


def capture_diagnostic_inputs(capture, raw: dict, strategy: dict, allowed: dict) -> dict:
    sid = strategy['strategy_id']
    item = raw['strategies'][0]
    bundle_id = raw['environment']['baseline_diagnostic']['bundle_id']
    before = set(capture.artifacts)
    payload = read_diagnostic(capture.store, bundle_id, snapshot_id=item['snapshot_id'], capture=capture, allowed=allowed)
    bound = payload['binding']
    require(bound['task_id'] == raw['task_id'] and bound['workload_id'] == raw['workload_id']
            and bound['parent_id'] == item['parent_id'] and bound['context_id'] == item['context_id']
            and bound['run_id'] == item['run_id'] and bound['candidate_identity'] == strategy['parent']['identity'],
            'Diagnostic does not match exact analysis binding')
    require(payload['runtime']['profile_ids'] == item['profile_ids'] and
            ([payload['runtime']['evaluation_id']] if payload['runtime']['evaluation_id'] else []) == item['benchmark_ids'],
            'Diagnostic and analysis measured bundle pins differ')
    view = _View(capture.store, item['snapshot_id'], capture=capture, allowed=allowed)
    binding = dict(strategy_id=sid, parent_id=bound['parent_id'], context_id=bound['context_id'],
                   candidate_id=bound['candidate_id'], run_id=bound['run_id'], provenance=bound['provenance'])
    for rid in payload['llo']['compile_attempt_ids']:
        attempt = read_compile_attempt(view, rid)
        analysis = attempt['analysis']
        summary = _json(view, analysis['summary_ref']) if analysis['summary_ref'] else None
        capture.reference('llo:' + sid + ':' + rid, 'StaticLLO',
                          dict(summary=summary, analysis=analysis, compile_context=attempt['compile_context'],
                               source_link=attempt['source_link'], runtime_link=attempt['runtime_link'], evidence_kind='compiler_estimated'),
                          'available' if summary else 'unavailable', **binding)
    for rid in payload['llo']['comparison_ids']:
        comparison = read_comparison(view, rid)
        capture.reference('llo-diff:' + sid + ':' + rid, 'StaticLLOComparison',
                          {**comparison, 'evidence_kind': 'compiler_estimated'},
                          'available' if comparison['coverage'] == 'available' else 'partial', **binding)
    if payload['costs']['report_ref']:
        report = _json(view, payload['costs']['report_ref'])
        for term in report['terms']:
            capture.reference('cost:' + sid + ':' + term['id'], 'DiagnosticCost',
                              {**term, 'evidence_kind': 'model_predicted'}, **binding)
    summary = {key: value for key, value in payload.items() if key != 'record_digests'}
    summary['bundle_id'] = bundle_id
    capture.reference('diagnostic:' + sid, 'BaselineDiagnostic', summary, **binding,
                      artifacts=[ref for key, ref in capture.artifacts.items() if key not in before])
    return summary
