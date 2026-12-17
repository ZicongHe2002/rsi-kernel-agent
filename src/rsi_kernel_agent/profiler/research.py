"""Frozen research data and conservative review contracts, never a proof engine."""
from dataclasses import asdict
from hashlib import sha256
import json
import re

from ..contracts import ArtifactRef, canonical_json
from ..knowledge import SourceDocument
from ..discovery import _public_url
from ..retrieval_scope import catalog_digest, validate_annotation_evidence
from .outputs import detached, fields, require, texts


_PLAN_FIELDS = ('id strategy_id parent_id mechanism modification refs observation_ids calculation_ids '
                'tradeoffs risks unknowns variants validation').split()
_RESEARCH_FIELDS = 'route_kind origin original transformed domain assumptions derivation source_refs review_id'


def hypothesis_digest(plan, study, manifest, observations, calculations):
    sid = plan['strategy_id']
    summary = manifest['references']['research:' + sid]['value']
    route = manifest['strategies'][sid]
    cited = {row['id']: row for row in observations if row['id'] in plan['observation_ids']}
    pending = list(plan['calculation_ids'])
    refs = plan['refs'] + [ref for row in cited.values() for ref in row['refs']]
    pending.extend(ref.removeprefix('calculation:') for ref in refs if ref.startswith('calculation:'))
    models = {}
    while pending:
        cid = pending.pop()
        if cid in models:
            continue
        require(cid in calculations, 'Unknown research calculation dependency')
        models[cid] = calculations[cid]
        pending.extend(ref.removeprefix('calculation:') for ref in calculations[cid]['evidence_refs']
                       if ref.startswith('calculation:'))
    return digest(dict(plan={k:plan[k] for k in _PLAN_FIELDS}, observations=cited, calculations=models,
        study={k:v for k,v in study.items() if k != 'review_id'}, problem=summary['problem'],
        binding=dict(task_id=manifest['task']['id'], workload_id=manifest['workload']['id'],
                     strategy_id=sid, parent_id=route['parent_id'], identity=route['parent']['identity'],
                     context_id=route['context']['id'], case_id=summary['case_id'],
                     diagnostic_id=summary['diagnostic_id'])))


def review_studies(proposal, manifest, calculations):
    studies = proposal['research']
    require(type(studies) is dict and set(studies) == {p['id'] for p in proposal['plans']},
            'Research metadata must cover exactly the proposed plans')
    for plan in proposal['plans']:
        study = studies[plan['id']]
        fields(study, _RESEARCH_FIELDS)
        require(study['route_kind'] in ('implementation', 'algorithm') and
                study['origin'] in ('source_derived', 'self_derived', 'mixed'), 'Unknown research route or origin')
        for key in ('original','transformed','derivation'):
            require(type(study[key]) is str and bool(study[key].strip()), 'Research expressions and derivation required')
        texts(study['domain']); texts(study['assumptions'], nonempty=False)
        texts(study['source_refs'], nonempty=study['origin'] != 'self_derived')
        require(len(study['source_refs']) == len(set(study['source_refs'])), 'Duplicate source refs')
        for ref in study['source_refs']:
            row = manifest['references'].get(ref)
            require(ref in plan['refs'] and row is not None and row['kind'] == 'ResearchSource'
                    and row['availability'] == 'available' and row['strategy_id'] == plan['strategy_id'],
                    'Research source must be a successfully read source of this route')
        summary = manifest['references']['research:' + plan['strategy_id']]['value']
        require(study['original'] == summary['problem']['expression'], 'Original expression differs from fixed problem')
        h = hypothesis_digest(plan, study, manifest, proposal['observations'], calculations)
        reviews = {digest(r): r for r in summary['reviews']}
        matching = [key for key,row in reviews.items() if row['hypothesis_digest'] == h]
        selected = study['review_id']
        require(selected is None or type(selected) is str and selected in reviews, 'Unknown pinned review')
        require(not matching or selected in matching, 'Existing review cannot be silently omitted')
        validation = dict(derivation='pending',numerics='not_run',finite_precision='not_checked',cost='unknown')
        if selected is not None:
            review = reviews[selected]
            require(review['hypothesis_digest'] == h, 'Review belongs to a different hypothesis or parent')
            validation = {k:review[k]['status'] for k in validation}
        failed = validation['derivation'] == 'refuted' or 'failed' in validation.values()
        reviewed = (validation['derivation'] == 'reviewed_under_assumptions' and validation['numerics'] == 'passed'
                    and validation['cost'] != 'unknown')
        plan['status'] = ('research_refuted' if failed else 'research_design_reviewed' if reviewed else 'research_draft')
        plan['research'] = {**detached(study), 'hypothesis_digest': h, 'validation': validation,
                            'executable': False, 'mathematical_proof': False,
                            'candidate_correctness': 'not_checked', 'performance': 'not_measured'}
    return proposal


def validate_review(store, review, plan, *, capture=None):
    """Validate trusted-host evidence and exact binding; never execute supplied code."""
    import math
    from .models import calculate
    fields(review, 'schema_version hypothesis_digest derivation numerics finite_precision cost')
    require(type(review['schema_version']) is int and review['schema_version'] == 1 and
            review['hypothesis_digest'] == plan['research']['hypothesis_digest'], 'Review hypothesis differs')
    h = review['hypothesis_digest']
    refs = {}

    def read(ref, *, json_value=False):
        fields(ref, 'digest size')
        raw = capture.read(ArtifactRef(**ref)) if capture else store.artifacts.read(ArtifactRef(**ref))
        require(bool(raw) and len(raw) <= 4*1024*1024, 'Review evidence must be nonempty and bounded')
        refs[ref['digest']] = detached(ref)
        if not json_value:
            return raw
        value = json.loads(raw)
        require(raw == canonical_json(value).encode('utf-8'), 'Review evidence must be canonical JSON')
        return value

    states = dict(derivation=('pending','reviewed_under_assumptions','refuted'),
                  numerics=('not_run','passed','failed'),
                  finite_precision=('not_checked','checked_in_declared_domain','failed'),
                  cost=('unknown','partial','modeled'))
    reports = {}
    for kind, choices in states.items():
        item = review[kind]
        fields(item,'status report_ref')
        require(item['status'] in choices, 'Unknown review status')
        if item['status'] == choices[0]:
            require(item['report_ref'] is None, 'Unperformed review cannot contain a result')
            continue
        report = read(item['report_ref'], json_value=True)
        require(report.get('hypothesis_digest') == h, 'Review report is not bound to hypothesis')
        reports[kind] = report
    if 'derivation' in reports:
        row = reports['derivation']
        fields(row, 'hypothesis_digest reviewer status domain assumptions reasoning counterexamples')
        require(row['status'] == review['derivation']['status'] and row['domain'] == plan['research']['domain']
                and row['assumptions'] == plan['research']['assumptions'], 'Derivation status or domain differs')
        for key in ('reviewer','reasoning'):
            require(type(row[key]) is str and bool(row[key].strip()), 'Derivation review attribution and reasoning required')
        texts(row['counterexamples'])
    if 'numerics' in reports:
        row = reports['numerics']
        fields(row, 'schema_version hypothesis_digest domain precision seed cases failures max_abs_error atol rtol exit_code '
                    'status reference_ref transformed_ref harness_ref inputs_ref log_ref independence')
        require(type(row['schema_version']) is int and row['schema_version'] == 1 and row['domain'] == plan['research']['domain']
                and row['status'] == review['numerics']['status'], 'Numeric report version or domain differs')
        for key in ('cases','failures','seed','exit_code'):
            require(type(row[key]) is int and row[key] >= 0, 'Numeric receipt integer invalid')
        require(row['cases'] > 0 and row['failures'] <= row['cases'], 'Numeric case counts invalid')
        for key in ('max_abs_error','atol','rtol'):
            require(type(row[key]) in (int,float) and math.isfinite(row[key]) and row[key] >= 0, 'Numeric metric invalid')
        require((row['status'] == 'passed') == (row['failures'] == 0 and row['exit_code'] == 0), 'Numeric outcome differs')
        require(row['status'] != 'passed' or row['rtol'] != 0 or row['max_abs_error'] <= row['atol'],
                'Passed numeric receipt contradicts its absolute tolerance')
        require(type(row['precision']) is str and bool(row['precision'].strip())
                and type(row['independence']) is str and bool(row['independence'].strip()), 'Numeric precision/independence missing')
        for key in ('reference_ref','transformed_ref','harness_ref','inputs_ref','log_ref'):
            read(row[key])
        require(row['reference_ref']['digest'] != row['transformed_ref']['digest'], 'Reference and transform cannot share source bytes')
    if 'finite_precision' in reports:
        row = reports['finite_precision']
        fields(row, 'hypothesis_digest status reviewer precision domain risks result_ref')
        require(row['status'] == review['finite_precision']['status'] and row['domain'] == plan['research']['domain'],
                'Finite precision domain or status differs')
        require(type(row['reviewer']) is str and row['reviewer'].strip()
                and type(row['precision']) is str and row['precision'].strip(), 'Precision review attribution missing')
        texts(row['risks']); read(row['result_ref'])
    if 'cost' in reports:
        row = reports['cost']
        fields(row, 'hypothesis_digest scope original transformed')
        require(type(row['scope']) is str and bool(row['scope'].strip()), 'Cost scope required')
        for key in ('original','transformed'):
            model = row[key]
            expected = calculate(model['model'], model['inputs'], evidence_refs=model['evidence_refs'], assumptions=model['assumptions'])
            require(canonical_json(expected) == canonical_json(model), 'Cost report differs from deterministic model')
    return list(refs.values())


def digest(value):
    return sha256(canonical_json(value).encode('utf-8')).hexdigest()


def validate_problem(value):
    value = detached(value)
    fields(value, 'expression domain assumptions inputs outputs')
    require(type(value['expression']) is str and bool(value['expression'].strip()), 'Original mathematical problem required')
    texts(value['domain']); texts(value['assumptions'], nonempty=False)
    for key in ('inputs', 'outputs'):
        require(type(value[key]) is list and bool(value[key]), 'Problem requires inputs and outputs')
        seen = set()
        for item in value[key]:
            fields(item, 'name shape dtype')
            require(type(item['name']) is str and item['name'].strip() and item['name'] not in seen, 'Distinct tensor names required')
            seen.add(item['name'])
            require(type(item['shape']) is list and all(type(n) is int and n >= 0 for n in item['shape']), 'Explicit tensor shapes required')
            require(type(item['dtype']) is str and bool(item['dtype'].strip()), 'Explicit dtype required')
    return value


def validate_problem_binding(problem, workload, case_id, *, input_signature=()):
    """Check every known descriptor, including diagnostic-pinned effective inputs."""
    spec = workload['spec']
    case = next((c for c in spec.get('cases', []) if c.get('id') == case_id), spec)
    complete = True
    for key in ('inputs', 'outputs'):
        supplied = {row['name']: row for row in problem[key]}
        declarations = [case.get(key)]
        if key == 'inputs':
            declarations.append(input_signature)
        checked = set()
        for expected in declarations:
            if not expected:
                continue
            require(type(expected) in (list, tuple), 'Invalid archived tensor descriptors')
            require({row.get('name') for row in expected} == set(supplied), 'Problem tensor names differ from archived inputs')
            for row in expected:
                for field in ('shape','dtype'):
                    if field in row:
                        require(canonical_json(supplied[row['name']][field]) == canonical_json(row[field]),
                                'Problem tensor descriptor differs from archived inputs: ' + row['name'])
                        checked.add((row['name'], field))
        complete = complete and len(checked) == 2 * len(supplied)
    return 'descriptors_checked_expression_declared' if complete else 'declared_with_missing_descriptors'


def validate_retrieval(result, spec):
    """Check the host-produced capture and successful source identities, not its prose."""
    fields(result, 'requests catalog_digest policy_version candidates deferred request_log availability unknowns limits '
                   'schema_version contract read_plan documents reading_status applicability '
                   'knowledge_corpus_snapshot_consistent combined_atomic_snapshot')
    require(type(result['schema_version']) is int and result['schema_version'] == 2
            and result['contract'] == result['policy_version'] == 'scoped_reading.v1', 'Unsupported scoped capture')
    require(result['requests'] == spec['search_requests'] and result['catalog_digest'] == catalog_digest(spec['catalog']),
            'Retrieval request or catalog digest differs')
    require(result['limits']['max_reads'] == spec['max_reads'] and result['applicability'] == 'unknown'
            and result['knowledge_corpus_snapshot_consistent'] is False and result['combined_atomic_snapshot'] is False,
            'Unjustified research coverage or applicability')
    require(len(result['read_plan']) == len(result['reading_status']) <= spec['max_reads'], 'Read attempts exceed budget')
    candidates = {r['source_key']: r for r in result['candidates']}
    require(len(candidates) == len(result['candidates']), 'Duplicate scoped candidate')
    annotations = {a['document_id']: a for a in spec['catalog']['entries']}
    mechanisms = {r['request_id']: r['query'] for r in spec['search_requests'] if r['purpose'] == 'mechanism'}
    web_queries = spec.get('web_queries', mechanisms)
    web_log = [e for e in result['request_log'] if e['channel'] == 'external' and e['status'] == 'available']
    successes = {}
    for index, (plan, status) in enumerate(zip(result['read_plan'], result['reading_status']), 1):
        require(plan['source_key'] in candidates and plan['attempt'] == status['attempt'] == index
                and all(status[k] == plan[k] for k in ('source_key', 'id', 'revision')), 'Read plan identity differs')
        row = candidates[plan['source_key']]
        require(row['source_key'] == row['id'] + '@' + row['revision']
                and row['id'] == plan['id'] and row['revision'] == plan['revision'], 'Candidate/read identity differs')
        require(plan['source_key'] not in successes, 'Repeated source attempt')
        if row['origin'] == 'external_search':
            members = row['per_request']
            require(bool(members) and set(members) <= mechanisms.keys() & web_queries.keys()
                    and all(m['lane'] == m['declared_relation'] == 'unknown' and not m['parents']
                            and m['source_kind'] is None and m['annotation_status'] == 'missing' for m in members.values())
                    and plan['served'] == status['served'] == [dict(request_id=rid, lane='unknown', parent_source_keys=[])
                                                               for rid in sorted(members)], 'Untrusted web lane')
            require(all(any(e['operation'] == 'search' and e['request']['query'] == web_queries[rid]
                            and any(hit['url'] == row['id'] for hit in e['response']['results']) for e in web_log)
                        for rid in members), 'Missing web search identity')
        if status['outcome'] == 'read':
            require(row['status'] == 'read', 'Successful capture missing read status')
            successes[plan['source_key']] = row
        else:
            require(status['outcome'] == 'unavailable' and row['status'] == 'unavailable', 'Unknown read outcome')
    seen = set()
    for doc in result['documents']:
        fields(doc, 'id title category revision content url channel upstream_revision locator coverage content_sha256 read_at')
        source = SourceDocument(**{k: doc[k] for k in ('id', 'title', 'category', 'revision', 'content')})
        require(all(type(getattr(source,k)) is str for k in ('id','title','category','revision','content')),
                'Invalid source document')
        key = source.id + '@' + source.revision
        require(key in successes and key not in seen and re.fullmatch(r'[0-9a-f]{64}', source.revision),
                'Source is unread, duplicated or has invalid revision')
        seen.add(key)
        require(doc['locator'] == f'chars:0:{len(source.content)}'
                and doc['content_sha256'] == sha256(source.content.encode('utf-8')).hexdigest(), 'Source content identity differs')
        web = successes[key]['origin'] == 'external_search'
        scope = doc['coverage']['scope'] if web else 'document'
        coverage = dict(scope=scope, expected_chars=len(source.content), read_chars=len(source.content), complete=True)
        require(canonical_json(doc['coverage']) == canonical_json(coverage), 'Source is not a complete document capture')
        if web:
            require(doc['channel'] == source.category == 'external' and _public_url(doc['url']) == source.id
                    and source.revision == doc['content_sha256'] and 0 < len(source.content) <= 240000
                    and scope in ('document', 'extracted_text', 'returned_content', 'abstract')
                    and any(e['operation'] == 'read' and e['request']['url'] == source.id
                            and e['response'] == {k: doc[k] for k in ('url', 'content_sha256', 'upstream_revision',
                                                                    'locator', 'coverage')} for e in web_log),
                    'Web source identity differs')
            continue
        require(doc['channel'] == 'knowledge' and doc['url'] is None and doc['upstream_revision'] == source.revision,
                'Source content identity differs')
        tagged = annotations.get(source.id)
        if tagged and tagged['revision'] == source.revision:
            validate_annotation_evidence(source, tagged)
    require(seen == set(successes), 'Successful reads and documents differ')
    return result


def capture_research_inputs(capture, raw, strategy):
    from ..workflow.research import read_research_input, read_research_draft, effective_reviews, _analysis_request
    sid = strategy['strategy_id']
    input_id = raw['environment']['offline_research']['input_id']
    before = set(capture.artifacts)
    payload, retrieval = read_research_input(capture.store, input_id, capture=capture)
    require(raw == _analysis_request(payload, input_id).to_dict(), 'Research input differs from exact captured binding')
    spec = payload['request']['spec']
    reviews = effective_reviews(capture.store, payload)
    prior_id = payload['request']['previous_draft_id']
    previous_plans = (read_research_draft(capture.store, prior_id, capture=capture)['result']['plan_set']['plans']
                      if prior_id else [])
    from ..workflow.diagnostics import _input_scope
    bound = capture.references['diagnostic:' + sid]['value']['binding']
    problem_binding = validate_problem_binding(spec['problem'], capture.store.get(raw['workload_id']).__dict__,
        spec['case_id'], input_signature=_input_scope(capture.store, bound)['input_signature'])
    summary = dict(input_id=input_id, case_id=spec['case_id'], problem=spec['problem'], problem_binding=problem_binding,
                   diagnostic_id=raw['environment']['baseline_diagnostic']['bundle_id'],
                   catalog_digest=retrieval['catalog_digest'], previous_draft_id=prior_id, previous_plans=previous_plans,
                   reviews=reviews, executable=False, mathematical_proof=False,
                   candidate_correctness='not_checked', performance='not_measured')
    capture.reference('research:' + sid, 'ResearchInput', summary, strategy_id=sid,
                      artifacts=[ref for key,ref in capture.artifacts.items() if key not in before])
    capture.reference('research-retrieval:' + sid, 'ResearchRetrieval', retrieval, strategy_id=sid)
    for review in reviews:
        reports, evidence = {}, {}
        def expose(ref):
            raw_bytes = capture.read(ArtifactRef(**ref))
            try:
                content, encoding = raw_bytes.decode('utf-8-sig'), 'utf-8'
            except UnicodeError:
                content, encoding = None, 'binary'
            evidence[ref['digest']] = dict(artifact_ref=ref, content=content, encoding=encoding)
            return raw_bytes
        for kind in ('derivation','numerics','finite_precision','cost'):
            ref = review[kind]['report_ref']
            if ref is None: continue
            report = json.loads(expose(ref)); reports[kind] = report
            for name,value in report.items():
                if name.endswith('_ref') and type(value) is dict:
                    expose(value)
        capture.reference('research-review:' + sid + ':' + digest(review), 'ResearchReview',
                          dict(review=review, reports=reports, evidence=evidence), strategy_id=sid)
    for doc in retrieval['documents']:
        key = 'research-source:' + sid + ':' + digest(dict(id=doc['id'], revision=doc['revision']))
        row = next(r for r in retrieval['candidates'] if r['source_key'] == doc['id'] + '@' + doc['revision'])
        capture.reference(key, 'ResearchSource', dict(document=doc, per_request=row['per_request'],
                          applicability='unknown', evidence_kind='source_claim'), strategy_id=sid)
    return summary


def capture_research_local(capture, raw):
    """Extend the validated base bytes, never recapture their availability."""
    from ..workflow.research import read_research_input, _research_base
    payload, _ = read_research_input(capture.store, raw['environment']['offline_research']['input_id'])
    base = _research_base(capture.store, payload['base_manifest']).to_dict()
    capture.records.update(base['record_refs'])
    capture.references.update(base['references'])
    capture.issues.extend(base['issues'])
    capture.route_context = base['route_context']
    for ref in base['verified_artifacts']:
        capture.read(ArtifactRef(**ref))
    for strategy in base['strategies'].values():
        capture_research_inputs(capture, raw, strategy)
    return base['task'], base['workload'], base['strategies']


def capture_research_manifest(store, request):
    from .inputs import _Capture, _capture_local, _validation_scope, AnalysisInputManifest
    from ..workflow.research import read_research_input, _research_base
    raw = request.to_dict()
    with _validation_scope():
        payload, _ = read_research_input(store, raw['environment']['offline_research']['input_id'])
        base = _research_base(store, payload['base_manifest']).to_dict()
        capture = _Capture(store, format_revision=8)
        task, workload, strategies = _capture_local(store, raw, capture)
    data = dict(schema_version=2, format_revision=8, request=raw, task=task, workload=workload,
                strategies=strategies, knowledge=base['knowledge'], references=capture.references,
                record_refs=capture.records, verified_artifacts=list(capture.artifacts.values()),
                issues=capture.issues, consistency=base['consistency'], route_context=capture.route_context)
    body = canonical_json(data)
    return AnalysisInputManifest(body, store.artifacts.put(body.encode('utf-8')))
