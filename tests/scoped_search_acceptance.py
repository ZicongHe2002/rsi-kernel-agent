"""Frozen, synthetic scoped-reading acceptance through the actual stdio MCP.

The catalog is a distinct host input, never derived from qrels. This file is
also an executable acceptance harness and contains its own guardrail tests.
"""
import argparse
import asyncio
import base64
import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
from rsi_kernel_agent.contracts import canonical_json
from rsi_kernel_agent.knowledge import KnowledgeClient, KnowledgeError, SourceDocument
from rsi_kernel_agent.discovery import search_sources
from rsi_kernel_agent.scoped_discovery import search_scoped_sources
from rsi_kernel_agent.retrieval_scope import validate_catalog, validate_annotation_evidence
from phase2b_fixtures import TemporaryKnowledgeSite


def digest(value):
    return sha256(canonical_json(value).encode('utf-8')).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def require(value, message):
    if not value:
        raise ValueError(message)


def load_inputs(fixture_path, catalog_path):
    # Pin exactly one read of each file, before any service is started.
    raw = (fixture_path.read_bytes(), catalog_path.read_bytes())
    fixture, declarations = (json.loads(data.decode('utf-8')) for data in raw)
    require(fixture['schema_version'] == 2 and fixture['name'] == 'scoped-routing-v2', 'Unknown fixture')
    require(digest({k: v for k, v in fixture.items() if k != 'manifest_sha256'}) == fixture['manifest_sha256'],
            'Fixture seal changed')
    require(sha256(raw[1]).hexdigest() == fixture['catalog_file_sha256'], 'Catalog bytes changed after freeze')
    declarations = validate_catalog(declarations)
    sources = {}
    for note in fixture['notes']:
        raw_note = base64.b64decode(note['bytes_b64'], validate=True)
        require(sha256(raw_note).hexdigest() == note['sha256'], 'Frozen note bytes changed')
        require(note['id'] not in sources, 'Duplicate frozen note ID')
        parts = note['id'].split('/')
        require(all(p and not p.startswith('.') and not any(c in p for c in '\\:') for p in parts)
                and note['id'].endswith('.md'), 'Unsafe fixture note path')
        sources[note['id']] = SourceDocument(note['id'], '', '', note['sha256'], raw_note.decode('utf-8-sig'))
    for entry in declarations['entries']:
        require(entry['document_id'] in sources, 'Catalog source absent from frozen corpus')
        validate_annotation_evidence(sources[entry['document_id']], entry)
    require(len({c['id'] for c in fixture['cases']}) == len(fixture['cases']), 'Duplicate scenario ID')
    return fixture, declarations, raw


def load_attribution(path, fixture, raw):
    frozen = path.read_bytes()
    value = json.loads(frozen.decode('utf-8'))
    require(value['schema_version'] == 1 and value['name'] == 'scoped-routing-attribution-v1', 'Unknown attribution oracle')
    require(digest({k: v for k, v in value.items() if k != 'manifest_sha256'}) == value['manifest_sha256'],
            'Attribution seal changed')
    require(value['fixture_sha256'] == sha256(raw[0]).hexdigest()
            and value['catalog_sha256'] == sha256(raw[1]).hexdigest(), 'Attribution bound to other inputs')
    require(set(value['cases']) == {s['id'] for s in fixture['cases']}, 'Attribution must cover every scenario')
    for case in fixture['cases']:
        require(set(value['cases'][case['id']]['per_request']) == {r['request_id'] for r in case['requests']},
                'Attribution must cover every request')
    return value, frozen


def check_attribution(result, spec):
    """Independent per-request oracle plus cross-object integrity; no classifier reuse."""
    checks = {'per_request_lanes': False, 'ordered_services': False,
              'source_correspondence': False, 'condition_parent_status': False}
    try:
        rows = result['candidates']
        by_key = {row['source_key']: row for row in rows}
        require(len(by_key) == len(rows), 'Duplicate candidate key')
        for row in rows:
            require(row['source_key'] == row['id'] + '@' + row['revision'], 'Candidate key mismatch')
            require(set(row['per_request']) <= set(spec['per_request']), 'Unknown request membership')
        per_request_ok = True
        for rid, expected in spec['per_request'].items():
            lanes = {lane: {row['id'] for row in rows if row['per_request'].get(rid, {}).get('lane') == lane}
                     for lane in ('target_candidate', 'condition', 'reference', 'unknown')}
            per_request_ok &= (lanes['target_candidate'] == set(expected['target_candidate'])
                               and lanes['condition'] == set(expected['condition'])
                               and set(expected['reference_required']) <= lanes['reference']
                               and set(expected['unknown_required']) <= lanes['unknown'])
        checks['per_request_lanes'] = per_request_ok
        plans = result['read_plan']
        statuses = result['reading_status']
        plan_keys = {row['source_key'] for row in plans}
        require(len(plan_keys) == len(plans) and len(statuses) == len(plans), 'Invalid attempt correspondence')
        successes = {row['source_key'] for row in statuses if row['outcome'] == 'read'}
        captures = {row['id'] + '@' + row['revision'] for row in result['documents']}
        require(captures == successes and len(captures) == len(result['documents']), 'Capture/status mismatch')
        normalized = []
        parents_ok = True
        for index, (plan, status) in enumerate(zip(plans, statuses), 1):
            key = plan['source_key']
            row = by_key[key]
            require(plan['attempt'] == status['attempt'] == index, 'Attempt order mismatch')
            require(all(plan[field] == status[field] == row[field] for field in ('source_key', 'id', 'revision')),
                    'Plan/status/candidate identity mismatch')
            require(status['outcome'] in ('read', 'unavailable') and row['status'] == status['outcome'], 'Candidate status mismatch')
            require(len(plan['served']) == len({s['request_id'] for s in plan['served']}), 'Duplicate service credit')
            require([{k: s[k] for k in ('request_id', 'lane', 'parent_source_keys')} for s in status['served']]
                    == plan['served'], 'Status service differs from plan')
            services = []
            for service, status_service in zip(plan['served'], status['served']):
                rid, lane = service['request_id'], service['lane']
                member = row['per_request'][rid]
                require(member['lane'] == lane, 'Plan lane differs from candidate membership')
                parents = service['parent_source_keys']
                require(len(parents) == len(set(parents)), 'Duplicate parent credit')
                if lane == 'condition':
                    require(parents and set(parents) <= plan_keys, 'Condition needs selected parent')
                    require(set(parents) <= {p['source_key'] for p in member['parents']}, 'Undeclared condition parent')
                    require(all(by_key[p]['per_request'][rid]['lane'] == 'target_candidate' for p in parents),
                            'Condition parent must be this request target')
                    parent_read = bool(set(parents) & successes)
                    parents_ok &= (status_service['parent_target_read'] is parent_read
                        and status_service['orphan_condition'] is (status['outcome'] == 'read' and not parent_read)
                        and status_service['condition_status'] == ('read' if status['outcome'] == 'read' else 'condition_unavailable'))
                else:
                    require(not parents, 'Only conditions carry parents')
                services.append({'request_id': rid, 'lane': lane, 'parent_ids': sorted(by_key[p]['id'] for p in parents)})
            normalized.append({'id': row['id'], 'served': sorted(services, key=lambda s: s['request_id'])})
        require(all(row['status'] == 'not_selected' for key, row in by_key.items() if key not in plan_keys),
                'Unplanned candidate claims reading')
        checks['ordered_services'] = normalized == spec['plan']
        checks['source_correspondence'] = True
        checks['condition_parent_status'] = parents_ok
    except (KeyError, TypeError, ValueError):
        pass
    return checks


def check_result(result, spec, notes):
    expected = spec['expected']
    plans = result['read_plan']
    statuses = result['reading_status']
    documents = result['documents']
    reads = [d.get('id') for d in documents]
    keys = [p.get('source_key') for p in plans]
    lanes = {lane: {c['id'] for c in result['candidates']
                    if any(m['lane'] == lane for m in c['per_request'].values())}
             for lane in ('target_candidate', 'reference', 'unknown')}
    checks = {
        'v2_only': result['schema_version'] == 2 and result['contract'] == 'scoped_reading.v1',
        'no_applicability_or_snapshot_claim': result['applicability'] == 'unknown'
            and result['knowledge_corpus_snapshot_consistent'] is False and result['combined_atomic_snapshot'] is False,
        'expected_read_set': set(reads) == set(expected['read_ids']) and len(reads) == len(set(reads)),
        'target_lane_exact': lanes['target_candidate'] == set(expected['target_ids']),
        'reference_visible': set(expected['reference_ids']) <= lanes['reference'],
        'unknown_visible': set(expected['unknown_ids']) <= lanes['unknown'],
        'attempts_bounded': len(plans) == expected['attempts'] and len(plans) <= spec['budget']
            and len(keys) == len(set(keys)) and len(statuses) == len(plans),
        'deferred_explicit': set(expected.get('deferred_reasons', [])) <= {d['reason'] for d in result['deferred']},
        'availability_honest': result['availability']['knowledge'] == ('partial' if expected.get('partial') else 'available'),
        'read_only': all(row['operation'] in ('search', 'fetch') for row in result['request_log']),
    }
    complete = True
    for doc in documents:
        source = notes.get(doc.get('id'))
        if source is None:
            complete = False
            continue
        content = base64.b64decode(source['bytes_b64']).decode('utf-8-sig')
        complete = complete and (doc.get('content') == content and doc.get('revision') == source['sha256']
            and doc.get('content_sha256') == sha256(content.encode('utf-8')).hexdigest()
            and doc.get('coverage') == {'scope': 'document', 'expected_chars': len(content), 'read_chars': len(content), 'complete': True}
            and any(s.get('id') == doc['id'] and s.get('outcome') == 'read' for s in statuses))
    checks['complete_captures_only'] = complete
    checks['failed_attempts_have_no_capture'] = not any(s.get('outcome') != 'read' and s.get('id') in reads for s in statuses)
    if 'attribution' in spec:
        checks.update(check_attribution(result, spec['attribution']))
    return checks


def materialize(site, notes):
    for note in notes:
        path = site.root / note['id']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(note['bytes_b64']))
        os.utime(path, (note['mtime'], note['mtime']))


def controlled_catalog(declarations, control):
    result = copy.deepcopy(declarations)
    if control == 'empty_catalog':
        result['entries'] = []
    for entry in result['entries']:
        if entry['document_id'] != 'pipeline/tpu-decode.md':
            continue
        if control == 'stale_target':
            entry['revision'] = '0' * 64
        if control == 'forged_quote':
            entry['evidence'][0]['quote'] = 'X' * len(entry['evidence'][0]['quote'])
        if control == 'missing_link':
            entry['declaration']['condition_refs'] = []
    return result


def controlled_client(real, site, control):
    changed = False
    async def call(name, args):
        nonlocal changed
        if name == 'fetch' and not changed:
            changed = True
            if control in ('remove_target', 'change_target'):
                path = site.root / 'pipeline/tpu-decode.md'
                if control == 'remove_target':
                    path.unlink()
                else:
                    path.write_bytes(path.read_bytes() + b'\nchanged during acceptance\n')
            if control in ('remove_condition', 'oversize_condition'):
                path = site.root / 'pipeline/conditional.md'
                if control == 'remove_condition':
                    path.unlink()
                else:
                    path.write_bytes(b'x' * 240001)
        return await real._call(name, args)
    return KnowledgeClient(call)


async def integration_checks(real, site, fixture):
    checks, evidence, log = {}, {}, []
    async def call(name, args):
        log.append({'operation': name, 'request': dict(args)})
        return await real._call(name, args)
    client = KnowledgeClient(call)
    first = await client.search('', page_size=1)
    second = await client.search('', page_size=50)
    checks['search_pages_1_and_50'] = first['results'] == second['results'] and len(first['results']) == len(fixture['notes'])
    unicode_note = next(n for n in fixture['notes'] if n['id'] == 'encodings/unicode.md')
    document = await client.fetch_document(unicode_note['id'], expected_revision=unicode_note['sha256'], page_size=31)
    content = base64.b64decode(unicode_note['bytes_b64']).decode('utf-8-sig')
    checks['bom_crlf_unicode_full_fetch_31'] = document.content == content and document.revision == unicode_note['sha256']
    checks['revision_not_decoded_hash'] = document.revision != sha256(document.content.encode()).hexdigest()
    try:
        await client.fetch_document(unicode_note['id'], expected_revision='f' * 64, page_size=31)
    except KnowledgeError:
        checks['wrong_revision_rejected'] = True
    else:
        checks['wrong_revision_rejected'] = False
    for note_id in ('../outside.md', '.hidden.md', 'private/.secret.md'):
        try:
            await client.fetch_document(note_id)
        except KnowledgeError:
            checks['blocked_path:' + note_id] = True
        else:
            checks['blocked_path:' + note_id] = False
    # A real revision edit between two MCP fetch pages must never assemble.
    path = site.root / unicode_note['id']
    async def mutate_between_pages(name, args):
        if name == 'fetch' and args['offset']:
            path.write_bytes(path.read_bytes() + b'changed')
        return await real._call(name, args)
    try:
        await KnowledgeClient(mutate_between_pages).fetch_document(unicode_note['id'], page_size=31)
    except KnowledgeError:
        checks['mid_fetch_revision_rejected'] = True
    else:
        checks['mid_fetch_revision_rejected'] = False
    materialize(site, fixture['notes'])
    evidence['request_log'] = log
    evidence['unicode_capture'] = document.__dict__
    return checks, evidence


SOURCE_FILES = [
    'src/rsi_kernel_agent/retrieval_scope.py', 'src/rsi_kernel_agent/scoped_discovery.py',
    'src/rsi_kernel_agent/knowledge.py', 'src/rsi_kernel_agent/knowledge_mcp.py',
    'src/rsi_kernel_agent/discovery.py', 'knowledge-site/search_policy.py',
    'knowledge-site/server.py', 'knowledge-site/mcp_server.py',
    'tests/scoped_search_acceptance.py', 'tests/phase2b_fixtures.py',
    'tests/test_retrieval_scope.py', 'tests/test_scoped_discovery.py',
    'tests/fixtures/knowledge_search/diagnostic-v1.json',
    'tests/fixtures/knowledge_search/representative-v1.json',
    'tests/fixtures/knowledge_search/technical-confounders-v1.json',
]


def fingerprints():
    return {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in SOURCE_FILES}


async def evaluate(fixture, declarations, output, attribution):
    notes = {n['id']: n for n in fixture['notes']}
    rows = []
    with TemporaryKnowledgeSite() as site:
        materialize(site, fixture['notes'])
        (site.root / '.hidden.md').write_text('private sentinel', encoding='utf-8')
        (site.root / 'private').mkdir()
        (site.root / 'private/.secret.md').write_text('secret sentinel', encoding='utf-8')
        before = {str(p.relative_to(site.root)): sha256(p.read_bytes()).hexdigest() for p in site.root.rglob('*') if p.is_file()}
        async with site.connect() as real:
            for spec in fixture['cases']:
                materialize(site, fixture['notes'])
                queries = [r['query'] for r in spec['requests']]
                # Three distinct views of the same corpus, queries and B.
                legacy = await search_sources(real, queries, max_reads=spec['budget'])
                mechanism_requests = [{**r, 'purpose': 'mechanism', 'target': None} for r in spec['requests']]
                mechanism = await search_scoped_sources(real, mechanism_requests, catalog=declarations, max_reads=spec['budget'])
                captures = []
                for requests in (spec['requests'], list(reversed(spec['requests']))):
                    materialize(site, fixture['notes'])
                    client = controlled_client(real, site, spec['control'])
                    captures.append(await search_scoped_sources(client, requests,
                        catalog=controlled_catalog(declarations, spec['control']), max_reads=spec['budget']))
                checks = [check_result(capture, {**spec, 'attribution': attribution['cases'][spec['id']]}, notes)
                          for capture in captures]
                extra = {'order_invariant': captures[0]['read_plan'] == captures[1]['read_plan'],
                         'old_schema_unchanged': legacy['schema_version'] == 1 and 'contract' not in legacy,
                         'mechanism_readable': set(fixture['mechanism_required_reads'].get(spec['id'], []))
                            <= {doc['id'] for doc in mechanism['documents']}}
                if spec['control'] in ('remove_target', 'change_target', 'forged_quote'):
                    extra['orphan_condition_honest'] = all(any(s.get('orphan_condition') for status in capture['reading_status']
                        for s in status['served']) for capture in captures)
                if spec['control'] in ('remove_condition', 'oversize_condition'):
                    extra['condition_unavailable_honest'] = all(any(s.get('condition_status') == 'condition_unavailable'
                        for status in capture['reading_status'] for s in status['served']) for capture in captures)
                row = {'id': spec['id'], 'checks': checks, 'extra_checks': extra,
                       'passed': all(all(c.values()) for c in checks) and all(extra.values()),
                       'legacy': legacy, 'targeted': captures, 'mechanism': mechanism}
                write_json(output / (spec['id'] + '.json'), row)
                rows.append({'id': spec['id'], 'passed': row['passed'], 'checks': checks, 'extra_checks': extra,
                             'legacy_read_ids': [d['id'] for d in legacy['documents']],
                             'targeted_read_ids': [d['id'] for d in captures[0]['documents']],
                             'mechanism_read_ids': [d['id'] for d in mechanism['documents']]})
            materialize(site, fixture['notes'])
            checks, evidence = await integration_checks(real, site, fixture)
            write_json(output / 'integration.json', evidence)
        async with site.connect(authorized=False) as denied:
            # stdio reads are deliberately local-file operations, not HTTP login.
            local_reads = await denied.search('')
            checks['local_stdio_read_contract_unchanged'] = local_reads['total'] == len(fixture['notes'])
            try:
                await denied._call('create_note', {'title': 'denied-auth-probe', 'category': 'Probe', 'content': 'must not persist'})
            except KnowledgeError:
                checks['mcp_write_authentication_enforced'] = True
            else:
                checks['mcp_write_authentication_enforced'] = False
            try:
                with urlopen(f'http://127.0.0.1:{site.port}/api/notes', timeout=5):
                    checks['http_authentication_enforced'] = False
            except HTTPError as error:
                checks['http_authentication_enforced'] = error.code == 401
        materialize(site, fixture['notes'])
        after = {str(p.relative_to(site.root)): sha256(p.read_bytes()).hexdigest() for p in site.root.rglob('*') if p.is_file()}
        checks['read_only_final_bytes'] = before == after
        checks['no_auth_state_created'] = not (site.workspace / '.auth').exists()
    return rows, checks


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources_before = fingerprints()
    report = {'schema_version': 2, 'infrastructure_ok': False, 'objectives_passed': False,
              'source_sha256': sources_before, 'command': [sys.executable, '-I', '-B', '-X', 'utf8', *sys.argv],
              'limitation': 'Known-failure synthetic contract tests; not human holdout, real-library acceptance, applicability proof, or old empty-candidate success.'}
    try:
        fixture, declarations, raw = load_inputs(args.fixture, args.catalog)
        attribution_path = getattr(args, 'attribution', None) or args.fixture.with_name('scoped-routing-attribution-v1.json')
        attribution, attribution_raw = load_attribution(attribution_path, fixture, raw)
        (output / 'fixture.json').write_bytes(raw[0])
        (output / 'catalog.json').write_bytes(raw[1])
        (output / 'attribution.json').write_bytes(attribution_raw)
        report.update(fixture_sha256=sha256(raw[0]).hexdigest(), catalog_sha256=sha256(raw[1]).hexdigest(),
                      manifest_sha256=fixture['manifest_sha256'], attribution_sha256=sha256(attribution_raw).hexdigest(),
                      attribution_manifest_sha256=attribution['manifest_sha256'])
        rows, checks = asyncio.run(evaluate(fixture, declarations, output, attribution))
        checks['source_files_unchanged_during_run'] = sources_before == fingerprints()
        checks['frozen_inputs_unchanged'] = (args.fixture.read_bytes() == raw[0] and args.catalog.read_bytes() == raw[1]
                                            and attribution_path.read_bytes() == attribution_raw)
        report.update(infrastructure_ok=True, objectives_passed=all(r['passed'] for r in rows) and all(checks.values()),
                      cases=rows, integration_checks=checks)
    except Exception as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
    write_json(output / 'report.json', report)
    return report


class AcceptanceGuardTests(unittest.TestCase):
    def test_frozen_bytes_and_separate_catalog_are_checked(self):
        self.assertTrue(callable(globals().get('load_inputs')), 'Frozen scoped input validation is missing')
        fixture, declarations, raw = load_inputs(
            ROOT / 'tests/fixtures/knowledge_search/scoped-routing-v2.json',
            ROOT / 'tests/fixtures/knowledge_search/scoped-routing-catalog-v1.json')
        self.assertEqual(fixture['catalog_file_sha256'], sha256(raw[1]).hexdigest())
        self.assertTrue(declarations['entries'])
        attribution, _ = load_attribution(ROOT / 'tests/fixtures/knowledge_search/scoped-routing-attribution-v1.json', fixture, raw)
        self.assertEqual(set(attribution['cases']), {spec['id'] for spec in fixture['cases']})

    def test_per_request_gate_rejects_swapped_lanes_and_fabricated_credit(self):
        self.assertTrue(callable(globals().get('check_attribution')), 'Per-request acceptance validation is missing')
        condition_key = 'condition.md@' + 'c' * 64
        tpu_key, cuda_key = 'tpu.md@' + 'a' * 64, 'cuda.md@' + 'b' * 64
        def member(lane, parents=None):
            return {'lane': lane, 'parents': parents or []}
        result = {'candidates': [
            {'id': 'tpu.md', 'revision': 'a' * 64, 'source_key': tpu_key, 'status': 'read',
             'per_request': {'a': member('target_candidate'), 'b': member('reference')}},
            {'id': 'cuda.md', 'revision': 'b' * 64, 'source_key': cuda_key, 'status': 'read',
             'per_request': {'a': member('reference'), 'b': member('target_candidate')}},
            {'id': 'condition.md', 'revision': 'c' * 64, 'source_key': condition_key, 'status': 'read',
             'per_request': {'a': member('condition', [{'source_key': tpu_key}])}}],
            'read_plan': [
                {'id': 'tpu.md', 'revision': 'a' * 64, 'source_key': tpu_key, 'attempt': 1,
                 'served': [{'request_id': 'a', 'lane': 'target_candidate', 'parent_source_keys': []}]},
                {'id': 'cuda.md', 'revision': 'b' * 64, 'source_key': cuda_key, 'attempt': 2,
                 'served': [{'request_id': 'b', 'lane': 'target_candidate', 'parent_source_keys': []}]},
                {'id': 'condition.md', 'revision': 'c' * 64, 'source_key': condition_key, 'attempt': 3,
                 'served': [{'request_id': 'a', 'lane': 'condition', 'parent_source_keys': [tpu_key]}]}],
            'documents': [{'id': n, 'revision': rev * 64} for n, rev in [('tpu.md', 'a'), ('cuda.md', 'b'), ('condition.md', 'c')]]}
        result['reading_status'] = [{**copy.deepcopy(row), 'outcome': 'read'} for row in result['read_plan']]
        result['reading_status'][2]['served'][0].update(parent_target_read=True, orphan_condition=False, condition_status='read')
        spec = {'per_request': {
            'a': {'target_candidate': ['tpu.md'], 'condition': ['condition.md'], 'reference_required': ['cuda.md'], 'unknown_required': []},
            'b': {'target_candidate': ['cuda.md'], 'condition': [], 'reference_required': ['tpu.md'], 'unknown_required': []}},
            'plan': [{'id': row['id'], 'served': [{'request_id': s['request_id'], 'lane': s['lane'],
                    'parent_ids': ['tpu.md'] if s['lane'] == 'condition' else []} for s in row['served']]}
                     for row in result['read_plan']]}
        self.assertTrue(all(check_attribution(result, spec).values()))
        mutations = []
        swapped = copy.deepcopy(result)
        for row in swapped['candidates'][:2]:
            row['per_request']['a'], row['per_request']['b'] = row['per_request']['b'], row['per_request']['a']
        mutations.append(swapped)
        credited = copy.deepcopy(result)
        for row in credited['read_plan'][:2] + credited['reading_status'][:2]:
            row['served'] = [{'request_id': rid, 'lane': 'target_candidate', 'parent_source_keys': []} for rid in ('a', 'b')]
        mutations.append(credited)
        wrong_parent = copy.deepcopy(result)
        wrong_parent['read_plan'][2]['served'][0]['parent_source_keys'] = [cuda_key]
        mutations.append(wrong_parent)
        wrong_key = copy.deepcopy(result)
        wrong_key['reading_status'][0]['source_key'] = cuda_key
        mutations.append(wrong_key)
        orphan = copy.deepcopy(result)
        orphan['reading_status'][2]['served'][0]['parent_target_read'] = False
        mutations.append(orphan)
        reordered = copy.deepcopy(result)
        reordered['read_plan'][0], reordered['read_plan'][1] = reordered['read_plan'][1], reordered['read_plan'][0]
        mutations.append(reordered)
        for index, mutated in enumerate(mutations):
            with self.subTest(index=index):
                self.assertFalse(all(check_attribution(mutated, spec).values()))

    def test_assessor_rejects_false_captures_and_fake_target_coverage(self):
        self.assertTrue(callable(globals().get('check_result')), 'Scoped result acceptance checks are missing')
        result = {'schema_version': 2, 'contract': 'scoped_reading.v1', 'applicability': 'unknown',
                  'knowledge_corpus_snapshot_consistent': False, 'combined_atomic_snapshot': False,
                  'documents': [], 'read_plan': [], 'reading_status': [], 'candidates': [],
                  'request_log': [], 'availability': {'knowledge': 'available'}, 'deferred': []}
        expected = {'read_ids': [], 'target_ids': [], 'reference_ids': [], 'unknown_ids': [], 'attempts': 0}
        spec = {'requests': [{'request_id': 'q'}], 'budget': 1, 'expected': expected}
        self.assertTrue(all(check_result(result, spec, {}) .values()))
        bad = copy.deepcopy(result)
        bad['documents'] = [{'id': 'fabricated.md'}]
        self.assertFalse(all(check_result(bad, spec, {}).values()))
        bad = copy.deepcopy(result)
        bad['applicability'] = 'verified'
        self.assertFalse(all(check_result(bad, spec, {}).values()))
        bad = copy.deepcopy(result)
        bad['read_plan'] = [{'source_key': 'x'}, {'source_key': 'x'}]
        self.assertFalse(all(check_result(bad, spec, {}).values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--attribution', type=Path, help='Frozen per-request oracle; defaults to sibling scoped-routing-attribution-v1.json')
    parser.add_argument('--output', type=Path, required=True)
    report = run(parser.parse_args())
    print(json.dumps({key: report[key] for key in ('infrastructure_ok', 'objectives_passed', 'error') if key in report}, indent=2))
    for row in report.get('cases', []):
        print(row['id'], 'PASS' if row['passed'] else 'FAIL', row['targeted_read_ids'])
        if not row['passed']:
            print(json.dumps({'checks': row['checks'], 'extra': row['extra_checks']}, indent=2))
    print('integration', json.dumps(report.get('integration_checks', {}), ensure_ascii=False))
    return 0 if report['infrastructure_ok'] and report['objectives_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
