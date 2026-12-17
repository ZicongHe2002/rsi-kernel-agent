"""Offline, real-stdio old/new search evaluation on sealed synthetic fixtures.

No personal library, HTTP website, authentication state or network search is used.
Run from a checkout with Python -I -B; each version runs in a fresh process.
"""
import argparse
import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BUDGET = 8
CANDIDATES = 32


def _json_digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _section(content, heading):
    headings, fence, position = [], None, 0
    list_indents, list_depth = [], 0
    for raw in content.splitlines(keepends=True):
        original = raw.rstrip('\r\n')
        line, quotes = original.expandtabs(4), 0
        while (fence is None or quotes < fence[1]) and (prefix := re.match(r'^ {0,3}> ?', line)):
            quotes += 1
            line = line[prefix.end():]
        in_code = False
        if fence is not None:
            token, depth, indent = fence
            if quotes != depth or line.strip() and len(line) - len(line.lstrip()) < indent:
                fence = None
            else:
                close = re.fullmatch(r' {' + str(indent) + ',' + str(indent + 3) + r'}(`{3,}|~{3,}) *', line)
                if close and close[1][0] == token[0] and len(close[1]) >= len(token):
                    fence = None
                in_code = True
        if not in_code:
            if quotes != list_depth:
                list_indents.clear()
                list_depth = quotes
            leading = len(line) - len(line.lstrip())
            if line.strip():
                while list_indents and leading < list_indents[-1]:
                    list_indents.pop()
            indent = list_indents[-1] if list_indents else 0
            rest = line[indent:]
            while prefix := re.match(r'^ {0,3}(?:[-+*]|[0-9]{1,9}[.)]) +', rest):
                indent += prefix.end()
                list_indents.append(indent)
                rest = rest[prefix.end():]
            marker = re.match(r'^ {0,3}(`{3,}|~{3,})(.*)$', rest)
            if marker and (marker[1][0] != '`' or '`' not in marker[2]):
                fence = (marker[1], quotes, indent)
            else:
                match = re.match(r'^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$', original)
                if match:
                    headings.append((len(match[1]), match[2], position))
        position += len(raw)
    indices = [i for i, (_, title, _) in enumerate(headings) if title == heading]
    _require(len(indices) == 1, 'Unknown or ambiguous qrel heading')
    index = indices[0]
    level, _, start = headings[index]
    end = next((offset for depth, _, offset in headings[index + 1:] if depth <= level), len(content))
    return content[start:end]


def load_fixture(path: Path) -> dict:
    return _validate_fixture(json.loads(path.read_bytes().decode('utf-8')))


def snapshot_fixture(path: Path, snapshot: Path):
    raw = path.read_bytes()
    data = _validate_fixture(json.loads(raw.decode('utf-8')))
    with snapshot.open('xb') as target:
        target.write(raw)
    return data, sha256(raw).hexdigest()


def _validate_fixture(data):
    _require(type(data) is dict and type(data.get('schema_version')) is int
             and data['schema_version'] == 1, 'Invalid fixture version')
    _require(data.get('manifest_sha256') == _json_digest({k: v for k, v in data.items()
                                                       if k != 'manifest_sha256'}), 'Fixture seal differs')
    _require(isinstance(data.get('name'), str) and isinstance(data.get('scope'), str)
             and isinstance(data.get('annotation'), str), 'Fixture provenance required')
    _require(type(data.get('notes')) is list and bool(data['notes'])
             and type(data.get('queries')) is list and bool(data['queries']), 'Empty fixture')
    notes, families, ids, portable_ids = {}, {}, set(), set()
    for row in data['notes']:
        note_id = row['id']
        parts = PurePosixPath(note_id).parts
        _require(parts and '/'.join(parts) == note_id and not note_id.startswith('/')
                 and all(part not in ('.', '..') and not part.startswith('.')
                         and not re.search(r'[<>:"\\|?*\x00-\x1f]', part) for part in parts)
                 and note_id.endswith('.md') and note_id.casefold() not in portable_ids,
                 'Unsafe or duplicate fixture note ID')
        portable_ids.add(note_id.casefold())
        _require(type(row['mtime']) is int and 0 <= row['mtime'] <= 2_000_000_000, 'Invalid fixture mtime')
        raw = base64.b64decode(row['bytes_b64'], validate=True)
        _require(sha256(raw).hexdigest() == row['sha256'], 'Note bytes differ from hash')
        content = raw.decode('utf-8-sig')
        _require(len(content) <= 240000, 'Fixture exceeds source read limit')
        notes[note_id] = (row, content)
    for row in [*data['notes'], *data['queries']]:
        _require(row.get('split') in ('dev', 'holdout', 'diagnostic') and
                 isinstance(row.get('family'), str) and bool(row['family']), 'Family/split required')
        _require(families.setdefault(row['family'], row['split']) == row['split'],
                 'Source or query family crosses splits')
    for row in data['queries']:
        _require(isinstance(row['id'], str) and row['id'] not in ids, 'Duplicate query ID')
        ids.add(row['id'])
        _require(isinstance(row['query'], str) and 0 < len(row['query']) <= 1000
                 and row['kind'] in ('literal', 'intent', 'negative')
                 and isinstance(row['language'], str) and isinstance(row['route'], str), 'Invalid query')
        _require(type(row['qrels']) is list and bool(row['qrels']) == (row['kind'] != 'negative'),
                 'Positive/negative labels differ from qrels')
        relevant_ids = set()
        for ref in row['qrels']:
            _require(ref['id'] in notes and ref['id'] not in relevant_ids, 'Unknown or duplicate qrel ID')
            relevant_ids.add(ref['id'])
            document, content = notes[ref['id']]
            _require(document['split'] == row['split'] and document['family'] == row['family'],
                     'Relevant source crosses query family/split')
            _require(isinstance(ref.get('reason'), str) and bool(ref['reason'])
                     and isinstance(ref.get('excerpt'), str) and bool(ref['excerpt'])
                     and ref['excerpt'] in content, 'Missing or invented qrel support')
            _require(isinstance(ref.get('locator'), str) and ref['locator'].startswith('heading:'),
                     'Qrel heading locator required')
            _require(ref['excerpt'] in _section(content, ref['locator'][8:]),
                     'Qrel support is outside the named section')
    _require(type(data.get('batches')) is list, 'Batches required')
    batch_ids = set()
    for batch in data['batches']:
        _require(isinstance(batch['id'], str) and batch['id'] not in batch_ids, 'Duplicate batch ID')
        batch_ids.add(batch['id'])
        _require(type(batch['queries']) is list and 1 <= len(batch['queries']) <= 8
                 and all(isinstance(q, str) and len(q) <= 1000 for q in batch['queries'])
                 and type(batch['max_reads']) is int and 1 <= batch['max_reads'] <= 32,
                 'Invalid batch limits')
        _require(type(batch['relevant_ids']) is list and set(batch['relevant_ids']) <= set(notes),
                 'Unknown batch qrel')
    return data


def validate_capture(capture, documents, budget):
    """Hard failures cannot be offset by good average retrieval metrics."""
    _require(capture['availability']['knowledge'] == 'available', 'Local retrieval was incomplete/unavailable')
    attempts = [entry['request']['id'] for entry in capture['request_log']
                if entry['operation'] == 'fetch' and entry['request']['offset'] == 0]
    _require(len(attempts) <= budget and len(attempts) == len(set(attempts)), 'Read bound or dedup failed')
    read_ids = []
    for doc in capture['documents']:
        _require(doc['id'] in documents, 'Source is outside frozen corpus')
        original, content = documents[doc['id']]
        coverage = doc['coverage']
        _require(doc['revision'] == original['sha256'] and doc['content'] == content
                 and coverage['complete'] and coverage['scope'] == 'document'
                 and coverage['expected_chars'] == coverage['read_chars'] == len(content),
                 'Capture differs from complete frozen source')
        read_ids.append(doc['id'])
    _require(len(read_ids) == len(set(read_ids)) and set(read_ids) == set(attempts),
             'Missing/duplicate capture for attempted source')
    return read_ids


def retrieval_metrics(ranked, relevant, read):
    relevant = set(relevant)
    rank = next((i for i, key in enumerate(ranked, 1) if key in relevant), None)
    return {**{f'recall@{k}': len(set(ranked[:k]) & relevant) / len(relevant) if relevant else None
               for k in (1, 3, 8)},
            'mrr@8': (1 / rank if rank is not None and rank <= 8 else 0) if relevant else None,
            'first_relevant_rank': rank,
            'candidate_recall': len(set(ranked) & relevant) / len(relevant) if relevant else None,
            'read_hit': int(bool(set(read) & relevant)) if relevant else None,
            'read_recall': len(set(read) & relevant) / len(relevant) if relevant else None,
            'negative_false_hit': int(bool(ranked)) if not relevant else None}


def batch_metrics(batch, capture, fixture):
    read = {doc['id'] for doc in capture['documents']}
    relevant = set(batch['relevant_ids'])
    per_query = []
    for query in batch['queries']:
        matches = [q for q in fixture['queries'] if q['query'] == query]
        refs = {ref['id'] for q in matches for ref in q['qrels']}
        per_query.append({'query': query, 'label_scope': 'query' if matches else 'batch_only',
                          'read_hit': int(bool(read & refs)) if refs else None,
                          'read_recall': len(read & refs) / len(refs) if refs else None})
    return {'read_hit': int(bool(read & relevant)) if relevant else None,
            'read_recall': len(read & relevant) / len(relevant) if relevant else None,
            'per_query': per_query}


def _mean(rows, key):
    values = [row['metrics'][key] for row in rows if row['metrics'][key] is not None]
    return sum(values) / len(values) if values else None


def quality_gates(fixture, old, new):
    labels = {q['id']: q for q in fixture['queries']}
    def select(rows, **filters):
        return [r for r in rows if all(labels[r['id']][k] == v for k, v in filters.items())]
    def mean(rows, key, **filters):
        return _mean(select(rows, **filters), key)
    if fixture['name'] == 'diagnostic-v1':
        return {'literal_all_found': mean(new, 'recall@8', kind='literal') == 1,
                'intent_at_least_five_sixths': (mean(new, 'recall@8', kind='intent') or 0) >= 5 / 6,
                'negative_empty': mean(new, 'negative_false_hit', kind='negative') == 0}
    old, new = select(old, split='holdout'), select(new, split='holdout')
    old_recall, new_recall = _mean(old, 'recall@8'), _mean(new, 'recall@8')
    return {'holdout_recall': new_recall is not None and new_recall >= .8 and new_recall >= old_recall,
            'intent_improved': mean(new, 'recall@8', kind='intent') > mean(old, 'recall@8', kind='intent'),
            'literal_nonregression': mean(new, 'recall@8', kind='literal') >= mean(old, 'recall@8', kind='literal'),
            'mrr_nonregression': _mean(new, 'mrr@8') >= _mean(old, 'mrr@8'),
            'read_hit': _mean(new, 'read_hit') >= .8 and _mean(new, 'read_hit') >= _mean(old, 'read_hit'),
            'negative_empty': mean(new, 'negative_false_hit', kind='negative') == 0}


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _without_times(value):
    if isinstance(value, dict):
        return {k: _without_times(v) for k, v in value.items() if k not in ('at', 'read_at')}
    if isinstance(value, list):
        return [_without_times(v) for v in value]
    return value


def _fingerprints(root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for prefix in ('knowledge-site', 'src/rsi_kernel_agent')
            for p in sorted((root / prefix).rglob('*.py'))}


def _baseline(root, reference, target):
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', '--verify',
                                      reference + '^{commit}'], text=True).strip()
    archive = subprocess.check_output(['git', '-C', str(root), 'archive', '--format=tar', commit,
                                      'src/rsi_kernel_agent', 'knowledge-site'])
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:') as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith('.py'):
                continue
            path = (target / member.name).resolve()
            _require(path.is_relative_to(target.resolve()), 'Unsafe archive member')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tar.extractfile(member).read())
    return commit


def _candidate(root, target):
    before = _fingerprints(root)
    for relative, digest in before.items():
        raw = (root / relative).read_bytes()
        _require(sha256(raw).hexdigest() == digest, 'Candidate source changed while capturing')
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    _require(before == _fingerprints(root), 'Candidate source changed while capturing')


@asynccontextmanager
async def _connect(source, corpus, scripts):
    # SDK boundary only; KnowledgeClient and search_sources are from the pinned version.
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from rsi_kernel_agent.knowledge import KnowledgeClient, KnowledgeError
    scripts.mkdir()
    entry = scripts / 'serve.py'
    entry.write_text('import sys\nimport logging\nlogging.disable(logging.INFO)\n'
                     f'sys.path.insert(0, {str(source / "knowledge-site")!r})\n'
                     'from mcp_server import build_server\n'
                     f'build_server({str(corpus)!r}, site_port=1).run(transport="stdio")\n', encoding='utf-8')
    parameters = StdioServerParameters(command=sys.executable,
        args=['-I', '-B', '-u', str(entry)], cwd=str(scripts),
        env={'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1'})
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30)) as session:
            initialized = await session.initialize()
            _require(initialized.serverInfo.name == 'Zhixu Knowledge', 'Wrong MCP server')
            calls = []
            async def call(name, args):
                _require(name in ('search', 'fetch'), 'Evaluation may only search/fetch')
                result = await session.call_tool(name, args)
                text = '\n'.join(x.text for x in result.content if getattr(x, 'type', '') == 'text')
                if result.isError:
                    raise KnowledgeError(text)
                payload = result.structuredContent if isinstance(result.structuredContent, dict) else json.loads(text)
                calls.append({'operation': name, 'request': args,
                              'response': {k: v for k, v in payload.items() if k != 'content'}})
                return payload
            yield KnowledgeClient(call), calls


async def _worker(source, fixture_path, output):
    sys.path[:0] = [str(source / 'src'), str(source / 'knowledge-site')]
    from rsi_kernel_agent.discovery import search_sources
    fixture = load_fixture(fixture_path)
    policy = None
    if (source / 'knowledge-site/search_policy.py').is_file():
        import search_policy
        policy = search_policy
    with tempfile.TemporaryDirectory(prefix='knowledge-eval-') as tmp:
        workspace = Path(tmp)
        corpus = workspace / 'corpus'
        corpus.mkdir()
        documents = {}
        for row in fixture['notes']:
            raw = base64.b64decode(row['bytes_b64'])
            path = corpus / row['id']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            os.utime(path, (row['mtime'], row['mtime']))
            documents[row['id']] = (row, raw.decode('utf-8-sig'))
        before = {p.relative_to(corpus).as_posix(): (sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                  for p in corpus.rglob('*.md')}
        rows, batches = [], []
        async with _connect(source, corpus, workspace / 'scripts') as (client, calls):
            for query in fixture['queries']:
                start = len(calls)
                found = await client.search(query['query'], page_size=50, max_results=CANDIDATES)
                ranking_calls = calls[start:]
                capture = await search_sources(client, [query['query']], max_reads=BUDGET)
                read_ids = validate_capture(capture, documents, BUDGET)
                ranked = [r['id'] for r in found['results']]
                relevant = [r['id'] for r in query['qrels']]
                trace = {'id': query['id'], 'query': query['query'], 'ranked_ids': ranked,
                         'search_total': found['total'], 'search_complete': found['complete'],
                         'ranking_calls': ranking_calls, 'read_ids': read_ids,
                         'metrics': retrieval_metrics(ranked, relevant, read_ids),
                         'discovery': {k: v for k, v in capture.items() if k != 'documents'},
                         'source_support': [{'id': ref['id'], 'locator': ref['locator'],
                                             'excerpt': ref['excerpt'], 'read': ref['id'] in read_ids}
                                            for ref in query['qrels']]}
                if policy:
                    plan = policy.plan_query(query['query'])
                    trace['query_plan'] = asdict(plan)
                    trace['scores'] = {r['id']: policy.score_note({**r, 'content': documents[r['id']][1]}, plan)
                                       for r in found['results']}
                rows.append(trace)
            for batch in fixture['batches']:
                captures = []
                for queries in (batch['queries'], list(reversed(batch['queries']))):
                    capture = await search_sources(client, queries, max_reads=batch['max_reads'])
                    validate_capture(capture, documents, batch['max_reads'])
                    captures.append(capture)
                sets = [sorted((d['id'], d['revision']) for d in c['documents']) for c in captures]
                metrics = [batch_metrics(batch, capture, fixture) for capture in captures]
                batches.append({'id': batch['id'], 'max_reads': batch['max_reads'],
                                'order_invariant': sets[0] == sets[1],
                                'read_recall': [m['read_recall'] for m in metrics],
                                'metrics': metrics, 'captures': captures})
        after = {p.relative_to(corpus).as_posix(): (sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                 for p in corpus.rglob('*.md')}
        _require(before == after and not (workspace / '.auth').exists(), 'Evaluation changed corpus/auth state')
        groups = {}
        for field in ('kind', 'language', 'route', 'split'):
            groups[field] = {}
            for value in sorted({q[field] for q in fixture['queries']}):
                selected = [row for row, label in zip(rows, fixture['queries']) if label[field] == value]
                groups[field][value] = {'queries': len(selected), **{key: _mean(selected, key) for key in
                    ('recall@1', 'recall@3', 'recall@8', 'mrr@8', 'candidate_recall', 'read_hit', 'read_recall', 'negative_false_hit')}}
        _write_json(output, {'rows': rows, 'groups': groups, 'batches': batches, 'corpus_unchanged': True,
                            'glossary_version': policy.GLOSSARY_VERSION if policy else 'legacy-substring',
                            'glossary_sha256': sha256((source / 'knowledge-site/search_policy.py').read_bytes()).hexdigest() if policy else None,
                            'calls': {'search': sum(c['operation'] == 'search' for c in calls),
                                      'fetch_pages': sum(c['operation'] == 'fetch' for c in calls)}})


def evaluate(args) -> dict:
    fixture_path, output = Path(args.corpus).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture, fixture_hash = snapshot_fixture(fixture_path, output / 'fixture.json')
    fixture_path = output / 'fixture.json'
    report = {'schema_version': 1, 'scope': fixture['scope'], 'annotation': fixture['annotation'],
              'fixture_sha256': fixture_hash,
              'manifest_sha256': fixture['manifest_sha256'], 'baseline_only': args.baseline_only,
              'environment': {'python': sys.version, 'mcp': version('mcp'), 'pydantic': version('pydantic')},
              'limits': {'max_reads': BUDGET, 'ranking_candidates_each_version': CANDIDATES},
              'commands': [], 'passed': False}
    try:
        with tempfile.TemporaryDirectory(prefix='knowledge-versions-') as tmp:
            temp = Path(tmp)
            baseline, candidate = temp / 'baseline', temp / 'candidate'
            report['baseline_commit'] = _baseline(ROOT, args.baseline_ref, baseline)
            if args.baseline_only:
                candidate = baseline
            else:
                _candidate(ROOT, candidate)
            report['source_sha256'] = {'baseline': _fingerprints(baseline), 'candidate': _fingerprints(candidate)}
            for name, source in (('baseline', baseline), ('candidate', candidate)):
                command = [sys.executable, '-I', '-B', '-X', 'utf8', str(Path(__file__).resolve()),
                           '--worker', '--source-root', str(source), '--corpus', str(fixture_path),
                           '--output', str(output / (name + '.json'))]
                report['commands'].append(command)
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                        encoding='utf-8', timeout=300)
                (output / (name + '.log')).write_text(result.stdout + result.stderr, encoding='utf-8')
                _require(result.returncode == 0, name + ' worker failed; inspect its log')
            _require(sha256(fixture_path.read_bytes()).hexdigest() == fixture_hash,
                     'Pinned fixture changed during evaluation')
            old = json.loads((output / 'baseline.json').read_text(encoding='utf-8'))
            new = json.loads((output / 'candidate.json').read_text(encoding='utf-8'))
            if args.baseline_only:
                gates = {'old_vs_old_reproducible': _without_times(old) == _without_times(new)}
            else:
                gates = quality_gates(fixture, old['rows'], new['rows'])
                gates['batch_order_invariant'] = all(b['order_invariant'] for b in new['batches'])
                if fixture['name'] == 'diagnostic-v1':
                    gates['dma_and_softmax_read'] = all(all(v == 1 for v in b['read_recall']) for b in new['batches'])
            report.update(gates=gates, passed=all(gates.values()),
                          groups={'baseline': old['groups'], 'candidate': new['groups']})
    except Exception as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
    _write_json(output / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-ref')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--source-root', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.source_root is None:
            parser.error('--worker needs --source-root')
        asyncio.run(_worker(args.source_root, args.corpus, args.output))
        return 0
    if not args.baseline_ref:
        parser.error('--baseline-ref is required')
    report = evaluate(args)
    print(json.dumps({k: report[k] for k in ('passed', 'gates', 'error') if k in report}, indent=2))
    print('Report:', args.output / 'report.json')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
