"""Opt-in, frozen research inputs. No model, shell, compiler or kernel execution."""
from dataclasses import asdict
from functools import wraps
import json

from ..contracts import ArtifactRef, Decision, canonical_json
from ..discovery import _MAX_READS
from ..store import ConflictError, StoreError
from ..profiler.inputs import AnalysisRequest, capture_inputs, load_manifest
from ..profiler.research import digest, fields, require, validate_problem, validate_problem_binding, validate_retrieval, validate_review
from ..retrieval_scope import validate_catalog, validate_requests
from ..scoped_discovery import search_scoped_sources
from .execution import stable_id


_MAX_REVIEW_LINKS = 16


def _scoped_validation(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        from ..profiler.inputs import _validation_scope
        with _validation_scope():
            return function(*args, **kwargs)
    return wrapped


def _capture_dependencies(store, capture, records, artifacts):
    if capture is None:
        return
    for rid, expected in records.items():
        record = capture.record(rid, type(store.get(rid)))
        require(type(record).__name__ == expected['kind'] and digest(asdict(record)) == expected['digest'],
                'Research dependency record changed')
    for ref in artifacts.values():
        # Memoized dependencies still obey each enclosing manifest's allow-list.
        require(capture.replay_artifacts is None or ref['digest'] in capture.replay_artifacts,
                'Artifact was unavailable in the frozen capture')
        if ref['digest'] in capture.artifacts:
            require(canonical_json(capture.artifacts[ref['digest']]) == canonical_json(ref),
                    'Research dependency artifact size changed')
        else:
            capture.read(ArtifactRef(**ref))


def _input_depth(store, input_id):
    """Actual link count of an input already validated in this synchronous scope."""
    from ..profiler.inputs import _RESEARCH_VALIDATIONS
    return _RESEARCH_VALIDATIONS.get()['done'][(id(store), 'read_research_input', input_id)][3]


def _validated_record(function):
    """Memoize replay with its complete dependency closure, for one call only."""
    is_input = function.__name__ == 'read_research_input'
    @wraps(function)
    @_scoped_validation
    def wrapped(store, record_id, *, capture=None):
        from ..profiler.inputs import _Capture, _RESEARCH_VALIDATIONS
        state = _RESEARCH_VALIDATIONS.get()
        key = (id(store), function.__name__, record_id)
        require(key not in state['active'], 'Cyclic research review dependencies')
        depth = sum(k[0] == id(store) and k[1] == 'read_research_input' for k in state['active'])
        if is_input:
            require(depth <= _MAX_REVIEW_LINKS, 'Excessive research review chain')
        if key not in state['done']:
            state['active'].add(key)
            local = _Capture(store, format_revision=8)
            try:
                value = function(store, record_id, capture=local)
                history_depth = None
                if is_input:
                    previous = value[0]['request']['previous_input_id']
                    history_depth = 0 if previous is None else 1 + _input_depth(store, previous)
                    require(depth + history_depth <= _MAX_REVIEW_LINKS, 'Excessive research review chain')
                state['done'][key] = value, local.records, local.artifacts, history_depth
            finally:
                state['active'].remove(key)
        value, records, artifacts, history_depth = state['done'][key]
        if is_input:
            require(depth + history_depth <= _MAX_REVIEW_LINKS, 'Excessive research review chain')
        _capture_dependencies(store, capture, records, artifacts)
        # Callers may not mutate the cached result within a validation scope.
        return json.loads(canonical_json(value))
    return wrapped


def _research_base(store, ref):
    from ..profiler.inputs import _RESEARCH_VALIDATIONS, _validation_scope
    with _validation_scope():
        state = _RESEARCH_VALIDATIONS.get()
        key = (id(store), 'base_manifest', canonical_json(ref))
        if key not in state['done']:
            manifest = load_manifest(store, ArtifactRef(**ref))
            require(manifest.to_dict()['request']['tool_versions'].get('offline_research') != '1',
                    'Research base cannot be another research manifest')
            state['done'][key] = manifest
        return state['done'][key]


def _put(store, value):
    return asdict(store.artifacts.put(canonical_json(value).encode('utf-8')))


def _read_json(store, ref, capture=None):
    artifact = ArtifactRef(**ref)
    raw = capture.read(artifact) if capture else store.artifacts.read(artifact)
    value = json.loads(raw)
    require(raw == canonical_json(value).encode('utf-8'), 'Research payload must be canonical JSON')
    return value


def _existing(store, rid, request, *, web_enabled=None):
    try:
        marker = store.get(rid)
    except StoreError as error:
        if str(error) != 'Missing record: ' + rid:
            raise
        return None
    require(type(marker) is Decision and marker.details.get('type') == 'research_input.v1', 'Research key reused')
    if marker.details['request_digest'] != digest(request):
        raise ConflictError('Research key reused with changed inputs')
    _, retrieval = read_research_input(store, marker.id)
    if web_enabled is not None and web_enabled != ('external' in retrieval['availability']):
        raise ConflictError('Research key reused with a different retrieval mode')
    return marker


def _publish(store, rid, task_id, parent_id, request, payload):
    ref = _put(store, payload)
    marker = Decision(rid, task_id, 'note', parent_id, 'Offline research input; not execution authorization',
                      dict(type='research_input.v1', schema_version=1, request_digest=digest(request), payload_ref=ref))
    store.append(marker, rid)
    return marker


def _spec(spec):
    fields(spec, 'schema_version analysis_request case_id problem search_requests catalog max_reads' +
           (' web_queries' if 'web_queries' in spec else ''))
    require(type(spec['schema_version']) is int and spec['schema_version'] == 1, 'Unknown research input version')
    raw = AnalysisRequest.from_dict(spec['analysis_request']).to_dict()
    require(raw['schema_version'] == 2 and raw['tool_versions'].get('baseline_diagnostic') == '1',
            'Research needs a single diagnostic-bound route')
    require(not any(k in raw['environment'] for k in ('offline_research', 'offline_route_id', 'preparation_id'))
            and raw['environment'].get('analysis_phase') is None
            and 'offline_research' not in raw['tool_versions'], 'Research cannot reinterpret another analysis phase')
    require(type(spec['max_reads']) is int and 1 <= spec['max_reads'] <= _MAX_READS, "Invalid research read budget, expected 1..100")
    require(type(spec['case_id']) is str and bool(spec['case_id']), 'Explicit research case required')
    public = {}
    if 'web_queries' in spec:
        queries = spec['web_queries']
        eligible = {r['request_id'] for r in validate_requests(spec['search_requests']) if r['purpose'] == 'mechanism'}
        require(type(queries) is dict and queries.keys() <= eligible and all(
            type(q) is str and q.strip() and len(q) <= 1000 for q in queries.values()), 'Invalid public queries')
        public['web_queries'] = dict(queries)
    return dict(**public, schema_version=1, analysis_request=raw, case_id=spec['case_id'],
                problem=validate_problem(spec['problem']), search_requests=validate_requests(spec['search_requests']),
                catalog=validate_catalog(spec['catalog']), max_reads=spec['max_reads'])


def _baseline(store, data, spec):
    from .diagnostics import _input_scope
    sid = spec['analysis_request']['strategies'][0]['strategy_id']
    bound = data['references']['diagnostic:' + sid]['value']['binding']
    require(bound['case_id'] == spec['case_id'], 'Research case differs from diagnostic')
    validate_problem_binding(spec['problem'], data['workload'], spec['case_id'],
                             input_signature=_input_scope(store, bound)['input_signature'])
    return sid, bound


async def prepare_research(store, knowledge, spec: dict, *, key: str, external=None) -> Decision:
    """Trusted host performs bounded retrieval once; retries replay the first capture."""
    require(type(key) is str and bool(key.strip()), 'Research idempotency key required')
    spec = _spec(spec)
    request = dict(spec=spec, previous_input_id=None, previous_draft_id=None, reviews=[])
    rid = stable_id('research-input', spec['analysis_request']['task_id'], key)
    old = _existing(store, rid, request, web_enabled=external is not None)
    if old is not None:
        return old
    base = await capture_inputs(store, knowledge, AnalysisRequest.from_dict(spec['analysis_request']))
    _, bound = _baseline(store, base.to_dict(), spec)  # Reject wrong bindings before discovery.
    result = await search_scoped_sources(knowledge, spec['search_requests'], catalog=spec['catalog'],
                                         max_reads=spec['max_reads'], external=external, web_queries=spec.get('web_queries'))
    validate_retrieval(result, spec)
    payload = dict(schema_version=1, request=request, base_manifest=asdict(base.artifact_ref), retrieval_ref=_put(store, result))
    return _publish(store, rid, bound['task_id'], bound['parent_id'], request, payload)


@_validated_record
def read_research_input(store, input_id: str, *, capture=None):
    marker = capture.record(input_id, Decision) if capture else store.get(input_id)
    require(type(marker) is Decision and marker.kind == 'note', 'Unknown research input')
    fields(marker.details, 'type schema_version request_digest payload_ref')
    require(marker.details['type'] == 'research_input.v1' and type(marker.details['schema_version']) is int
            and marker.details['schema_version'] == 1, 'Wrong research marker')
    payload = _read_json(store, marker.details['payload_ref'], capture)
    fields(payload, 'schema_version request base_manifest retrieval_ref')
    require(type(payload['schema_version']) is int and payload['schema_version'] == 1, 'Invalid research payload')
    request = payload['request']
    fields(request, 'spec previous_input_id previous_draft_id reviews')
    require(marker.details['request_digest'] == digest(request), 'Research request differs')
    spec = _spec(request['spec'])
    require(spec == request['spec'], 'Research spec is not normalized')
    base = _research_base(store, payload['base_manifest'])
    data = base.to_dict()
    require(data['request'] == spec['analysis_request'], 'Research base manifest differs')
    _, bound = _baseline(store, data, spec)
    require(marker.task_id == bound['task_id'] and marker.target_id == bound['parent_id'], 'Research marker binding differs')
    if capture:
        capture.read(ArtifactRef(**payload['base_manifest']))
        for rid in data['record_refs']:
            record = store.get(rid)
            capture.record(rid, type(record))
        for ref in data['verified_artifacts']:
            capture.read(ArtifactRef(**ref))
    retrieval = _read_json(store, payload['retrieval_ref'], capture)
    validate_retrieval(retrieval, spec)
    require(type(request['reviews']) is list, 'Research reviews must be an array')
    if request['previous_input_id'] is None:
        require(request['previous_draft_id'] is None and not request['reviews'], 'Initial input cannot contain reviews')
    else:
        previous, _ = read_research_input(store, request['previous_input_id'], capture=capture)
        require(previous['request']['spec'] == spec and previous['base_manifest'] == payload['base_manifest']
                and previous['retrieval_ref'] == payload['retrieval_ref'], 'Review round changed frozen research inputs')
        draft = read_research_draft(store, request['previous_draft_id'], capture=capture)
        require(draft['input_id'] == request['previous_input_id'], 'Review draft belongs to another input')
        _validate_reviews(store, request['reviews'], draft, capture=capture)
    return payload, retrieval


def _analysis_request(payload, input_id):
    raw = json.loads(canonical_json(payload['request']['spec']['analysis_request']))
    raw['environment'].update(analysis_phase='offline_research', offline_research=dict(schema_version=1, input_id=input_id))
    raw['tool_versions']['offline_research'] = '1'
    return AnalysisRequest.from_dict(raw)


@_scoped_validation
def research_manifest(store, input_id: str):
    """Reconstruct a deterministic revision-8 manifest without live Knowledge."""
    payload, _ = read_research_input(store, input_id)
    from ..profiler.research import capture_research_manifest
    return capture_research_manifest(store, _analysis_request(payload, input_id))


@_scoped_validation
def seal_research(store, input_id: str, result: dict, *, key: str) -> Decision:
    """Archive only an Analyzer draft. Never create Plans, Runs or publications."""
    from ..profiler.outputs import _validate_pinned_result
    require(type(key) is str and bool(key.strip()), 'Research draft key required')
    manifest = research_manifest(store, input_id)
    data, _ = _validate_pinned_result(store, manifest, result)
    payload = dict(schema_version=1, input_id=input_id, manifest_ref=asdict(manifest.artifact_ref),
                   result=result, executable=False)
    rid = stable_id('research-draft', data['task']['id'], key)
    marker = Decision(rid,data['task']['id'],'note',data['strategies'][next(iter(data['strategies']))]['parent_id'],
        'Immutable offline research draft; not an executable Plan',
        dict(type='research_draft.v1', schema_version=1, payload_ref=_put(store,payload), result_digest=digest(result)))
    store.append(marker,rid)
    return marker


@_validated_record
def read_research_draft(store, draft_id: str, *, capture=None):
    from ..profiler.outputs import _validate_pinned_result
    marker = capture.record(draft_id,Decision) if capture else store.get(draft_id)
    require(type(marker) is Decision and marker.kind == 'note', 'Unknown research draft')
    fields(marker.details,'type schema_version payload_ref result_digest')
    require(marker.details['type'] == 'research_draft.v1' and type(marker.details['schema_version']) is int
            and marker.details['schema_version'] == 1, 'Wrong draft marker')
    payload = _read_json(store,marker.details['payload_ref'],capture)
    fields(payload,'schema_version input_id manifest_ref result executable')
    require(type(payload['schema_version']) is int and payload['schema_version'] == 1
            and payload['executable'] is False, 'Draft is not offline')
    manifest = load_manifest(store,ArtifactRef(**payload['manifest_ref']))
    data = manifest.to_dict()
    require(data['request']['tool_versions'].get('offline_research') == '1'
            and data['request']['environment']['offline_research']['input_id'] == payload['input_id']
            and marker.details['result_digest'] == digest(payload['result']), 'Draft input or result differs')
    sid = next(iter(data['strategies']))
    require(marker.task_id == data['task']['id'] and marker.target_id == data['strategies'][sid]['parent_id'],
            'Draft task/parent differs')
    _validate_pinned_result(store,manifest,payload['result'])
    if capture:
        capture.read(ArtifactRef(**payload['manifest_ref']))
        for rid in data['record_refs']:
            capture.record(rid,type(store.get(rid)))
        for ref in data['verified_artifacts']:
            capture.read(ArtifactRef(**ref))
    return payload


def effective_reviews(store, payload):
    """Latest explicitly supplied review per hypothesis; omission never clears history."""
    chain, seen = [], set()
    while True:
        chain.append(payload['request']['reviews'])
        previous = payload['request']['previous_input_id']
        if previous is None: break
        require(previous not in seen and len(seen) < _MAX_REVIEW_LINKS, 'Cyclic or excessive research review chain')
        seen.add(previous)
        payload, _ = read_research_input(store, previous)
    result = {}
    for rows in reversed(chain):
        for row in rows:
            result[row['hypothesis_digest']] = row
    return [result[key] for key in sorted(result)]


def _validate_reviews(store, reviews, draft, *, capture=None):
    require(type(reviews) is list and len(reviews) <= 32, 'At most 32 explicit research reviews')
    plans = {p['research']['hypothesis_digest']:p for p in draft['result']['plan_set']['plans']}
    seen = set()
    for review in reviews:
        h = review.get('hypothesis_digest') if type(review) is dict else None
        require(h in plans and h not in seen, 'Review must bind a distinct hypothesis in the sealed draft')
        seen.add(h)
        validate_review(store,review,plans[h],capture=capture)


@_scoped_validation
def revise_research(store, input_id: str, draft_id: str, reviews: list[dict], *, key: str) -> Decision:
    """Host supplies bounded review evidence. A new immutable input never repairs old ones."""
    require(type(key) is str and bool(key.strip()), 'Research revision key required')
    previous, _ = read_research_input(store,input_id)
    require(_input_depth(store, input_id) < _MAX_REVIEW_LINKS, 'Excessive research review chain')
    draft = read_research_draft(store,draft_id)
    require(draft['input_id'] == input_id, 'Draft belongs to another input')
    _validate_reviews(store,reviews,draft)
    request = dict(spec=previous['request']['spec'],previous_input_id=input_id,previous_draft_id=draft_id,reviews=reviews)
    spec = request['spec']; raw = spec['analysis_request']
    rid = stable_id('research-input',raw['task_id'],key)
    old = _existing(store,rid,request)
    if old is not None:
        return old
    payload = {**previous,'request':request}
    return _publish(store,rid,raw['task_id'],raw['strategies'][0]['parent_id'],request,payload)
