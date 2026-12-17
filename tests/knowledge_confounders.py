"""Supplement-only real MCP acceptance; does not change production search.

Reuses the frozen evaluator's isolated source snapshots and real stdio worker.
An exit 1 means a predeclared retrieval objective failed, not an applicability
claim; raw results and all unmet objectives remain in the output report.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import eval_knowledge_search as core


def check_ranking(ranked, expected):
    positions = {key: i for i, key in enumerate(ranked)}
    return {'required_top1': not expected['required_top1'] or
            bool(ranked) and ranked[0] in expected['required_top1'],
            'rank_before': all(a in positions and (b not in positions or positions[a] < positions[b])
                               for a, b in expected['rank_before']),
            'empty_candidates': not expected['empty_candidates'] or not ranked}


def check_read(read_ids, expected):
    read = set(read_ids)
    result = {'required_read': set(expected['required']) <= read,
              'excluded_not_read': not set(expected['excluded']) & read}
    if expected.get('require_empty'):
        result['empty_read'] = not read
    return result


def assess(fixture, data):
    queries = {q['id']: q for q in fixture['queries']}
    batches = {b['id']: b for b in fixture['batches']}
    cases, reads = [], []
    for row in data['rows']:
        query = queries[row['id']]
        checks = check_ranking(row['ranked_ids'], query['expectation'])
        cases.append({'id': row['id'], 'query': query['query'], 'target': query['target'],
                      'expectation_reason': query['expectation_reason'],
                      'ranked_ids': row['ranked_ids'], 'checks': checks,
                      'passed': all(checks.values()), 'single_query_b8_metrics': row['metrics'],
                      'distractor_ranks': {d['id']: row['ranked_ids'].index(d['id']) + 1
                                           if d['id'] in row['ranked_ids'] else None
                                          for d in query['distractors']}})
    for row in data['batches']:
        spec = batches[row['id']]
        for orientation, capture in zip(('original', 'reversed'), row['captures']):
            ids = [d['id'] for d in capture['documents']]
            checks = check_read(ids, spec['expectation'])
            checks['order_invariant'] = row['order_invariant']
            reads.append({'id': row['id'], 'orientation': orientation, 'queries': capture['queries'],
                          'budget': row['max_reads'], 'read_ids': ids, 'checks': checks,
                          'passed': all(checks.values()), 'reason': spec['reason'],
                          'deferred': capture['deferred'], 'unknowns': capture['unknowns']})
    failures = [{'kind': 'ranking', 'id': row['id'], 'failed': [k for k, v in row['checks'].items() if not v]}
                for row in cases if not row['passed']]
    failures += [{'kind': 'read', 'id': row['id'], 'orientation': row['orientation'],
                  'failed': [k for k, v in row['checks'].items() if not v]}
                 for row in reads if not row['passed']]
    return {'ranking': cases, 'reads': reads, 'failures': failures, 'passed': not failures,
            'ranking_objectives_passed': sum(row['passed'] for row in cases),
            'ranking_objectives_total': len(cases),
            'read_objectives_passed': sum(row['passed'] for row in reads),
            'read_objectives_total': len(reads),
            'retrieval_proves_applicability': False}


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture, identity = core.snapshot_fixture(args.corpus.resolve(), output / 'fixture.json')
    core._require(fixture['name'] == 'technical-confounders-v1', 'Expected technical supplement')
    result = {'schema_version': 1, 'fixture_sha256': identity,
              'manifest_sha256': fixture['manifest_sha256'], 'scope': fixture['scope'],
              'annotation': fixture['annotation'], 'infrastructure_ok': False,
              'objectives_passed': False, 'commands': [], 'interpretation':
              'Failed objectives diagnose candidate ranking/read choices, not false applicability certification. No product or benchmark tuning.'}
    try:
        with tempfile.TemporaryDirectory(prefix='technical-search-versions-') as tmp:
            temp = Path(tmp)
            old, new = temp / 'baseline', temp / 'candidate'
            result['baseline_commit'] = core._baseline(ROOT, args.baseline_ref, old)
            core._candidate(ROOT, new)
            result['source_sha256'] = {'baseline': core._fingerprints(old), 'candidate': core._fingerprints(new)}
            result['evaluator_sha256'] = sha256(Path(core.__file__).read_bytes()).hexdigest()
            result['supplement_runner_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
            for name, source in (('baseline', old), ('candidate', new)):
                command = [sys.executable, '-I', '-B', '-X', 'utf8', str(Path(core.__file__).resolve()),
                           '--worker', '--source-root', str(source), '--corpus', str(output / 'fixture.json'),
                           '--output', str(output / (name + '.json'))]
                result['commands'].append(command)
                finished = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                          encoding='utf-8', timeout=300)
                (output / (name + '.log')).write_text(finished.stdout + finished.stderr, encoding='utf-8')
                core._require(finished.returncode == 0, name + ' real-MCP worker failed')
                data = json.loads((output / (name + '.json')).read_text(encoding='utf-8'))
                result[name] = assess(fixture, data)
            core._require(sha256((output / 'fixture.json').read_bytes()).hexdigest() == identity,
                          'Fixture changed during supplemental acceptance')
            result['infrastructure_ok'] = True
            result['objectives_passed'] = result['candidate']['passed']
    except Exception as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
    core._write_json(output / 'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', required=True, type=Path)
    parser.add_argument('--baseline-ref', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({k: result[k] for k in ('infrastructure_ok', 'objectives_passed', 'error') if k in result}, indent=2))
    for name in ('baseline', 'candidate'):
        if name in result:
            data = result[name]
            print(name, 'ranking', data['ranking_objectives_passed'], '/', data['ranking_objectives_total'],
                  'reads', data['read_objectives_passed'], '/', data['read_objectives_total'])
            print(json.dumps(data['failures'], ensure_ascii=False, indent=2))
    print('Report:', args.output / 'report.json')
    return 0 if result['infrastructure_ok'] and result['objectives_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
