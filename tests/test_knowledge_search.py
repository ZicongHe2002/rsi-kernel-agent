"""Search quality and budgeting; synthetic fixtures, never personal notes."""
import base64
import copy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests'), str(ROOT / 'tools')]


def fixture_digest(data):
    return sha256(json.dumps({k: v for k, v in data.items() if k != 'manifest_sha256'},
                             sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def small_fixture():
    raw = b'# Independent stages\nOverlap transfer with computation.\n'
    data = {'schema_version': 1, 'name': 'test', 'scope': 'synthetic proxy',
            'annotation': 'agent-authored, not human-reviewed',
            'notes': [{'id': 'notes/a.md', 'family': 'pipeline', 'split': 'dev',
                       'mtime': 1700000000, 'bytes_b64': base64.b64encode(raw).decode(),
                       'sha256': sha256(raw).hexdigest()}],
            'queries': [{'id': 'q1', 'query': 'overlap', 'kind': 'literal', 'language': 'en',
                         'route': 'implementation', 'family': 'pipeline', 'split': 'dev',
                         'qrels': [{'id': 'notes/a.md', 'locator': 'heading:Independent stages',
                                    'excerpt': 'Overlap transfer with computation.',
                                    'reason': 'Discusses overlapping independent stages.'}]}],
            'batches': []}
    data['manifest_sha256'] = fixture_digest(data)
    return data


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / 'tools/eval_knowledge_search.py').is_file(),
                        'Frozen-fixture evaluator is not implemented')
        import eval_knowledge_search
        self.api = eval_knowledge_search

    def load(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            return self.api.load_fixture(path)

    def test_fixture_hash_qrels_and_split_validation(self):
        original = small_fixture()
        self.assertEqual(self.load(original)['name'], 'test')
        mutations = [
            lambda d: d['notes'][0].update(sha256='0' * 64),
            lambda d: d['queries'][0]['qrels'][0].update(id='missing.md'),
            lambda d: d['queries'][0].update(split='holdout'),
            lambda d: d['queries'][0]['qrels'][0].update(excerpt='Invented support'),
            lambda d: d['notes'][0].update(id='../escape.md'),
            lambda d: d['notes'][0].update(mtime=True),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                data = copy.deepcopy(original)
                mutate(data)
                data['manifest_sha256'] = fixture_digest(data)
                with self.assertRaises(ValueError):
                    self.load(data)
        original['queries'][0]['query'] = 'unsealed edit'
        with self.assertRaises(ValueError):
            self.load(original)

    def test_batch_metrics_do_not_invent_per_query_relevance_labels(self):
        self.assertTrue(hasattr(self.api, 'batch_metrics'), 'Per-query batch metrics are missing')
        fixture = {'queries': [{'query': 'known', 'qrels': [{'id': 'a'}, {'id': 'b'}]}]}
        batch = {'queries': ['known', 'unlabeled'], 'relevant_ids': ['a', 'b']}
        capture = {'documents': [{'id': 'a'}]}
        metrics = self.api.batch_metrics(batch, capture, fixture)
        self.assertEqual(metrics['read_recall'], 0.5)
        self.assertEqual(metrics['read_hit'], 1)
        self.assertEqual(metrics['per_query'][0]['read_recall'], 0.5)
        self.assertIsNone(metrics['per_query'][1]['read_hit'])
        self.assertEqual(metrics['per_query'][1]['label_scope'], 'batch_only')

    def test_unknown_literal_identifier_does_not_require_semantic_expansion(self):
        # Existing marker searches must remain usable in frozen replay inputs.
        data = small_fixture()
        data['queries'][0]['query'] = 'opaque_marker_v3'
        data['manifest_sha256'] = fixture_digest(data)
        self.assertEqual(self.load(data)['queries'][0]['query'], 'opaque_marker_v3')

    def test_snapshot_fixture_pins_bytes_before_worker_runs(self):
        self.assertTrue(hasattr(self.api, 'snapshot_fixture'), 'Frozen input snapshot helper is missing')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'original.json'
            snapshot = Path(tmp) / 'snapshot.json'
            original = small_fixture()
            raw = json.dumps(original, ensure_ascii=False).encode()
            path.write_bytes(raw)
            data, digest = self.api.snapshot_fixture(path, snapshot)
            path.write_bytes(b'changed input after capture')
            self.assertEqual(snapshot.read_bytes(), raw)
            self.assertEqual(data, original)
            self.assertEqual(digest, sha256(raw).hexdigest())
            with self.assertRaises(FileExistsError):
                self.api.snapshot_fixture(snapshot, snapshot)

    def test_qrel_excerpt_must_belong_to_the_named_section(self):
        data = small_fixture()
        raw = b'# Independent stages\nNo support here.\n# Other\nOverlap transfer with computation.\n'
        data['notes'][0].update(bytes_b64=base64.b64encode(raw).decode(), sha256=sha256(raw).hexdigest())
        data['manifest_sha256'] = fixture_digest(data)
        with self.assertRaises(ValueError):
            self.load(data)

    def test_qrel_locator_rejects_headings_inside_container_fences(self):
        for code in ('- ```python\n  # DMA\n  payload\n  ```\n',
                     '10. ~~~python\n    # DMA\n    payload\n    ~~~\n',
                     '> - ```python\n>   # DMA\n>   payload\n>   ```\n',
                     '```markdown\n> Quoted example\n# DMA\n```\n',
                     '> ```markdown\n> > Nested quote\n> # DMA\n> ```\n'):
            with self.subTest(code=code):
                with self.assertRaises(ValueError):
                    self.api._section(code, 'DMA')
                text = code + '\n## Actual\nSupported passage.\n'
                self.assertEqual(self.api._section(text, 'Actual'), '## Actual\nSupported passage.\n')

    def test_qrel_fence_closure_distinguishes_list_and_root_indentation(self):
        content = '- item\n\n  ```python\n  code\n     ```\n\n# DMA\nActual support.\n'
        self.assertEqual(self.api._section(content, 'DMA'), '# DMA\nActual support.\n')
        root = '  ```python\ncode\n     ```\n# DMA\n'
        with self.assertRaises(ValueError):
            self.api._section(root, 'DMA')

    def test_partial_capture_is_a_hard_failure_even_with_relevant_reads(self):
        raw = '# A\nsource\n'
        documents = {'a.md': ({'sha256': sha256(raw.encode()).hexdigest()}, raw)}
        capture = {'availability': {'knowledge': 'partial', 'external': 'unavailable'},
                   'documents': [{'id': 'a.md', 'revision': sha256(raw.encode()).hexdigest(),
                                  'content': raw, 'coverage': {'scope': 'document', 'complete': True,
                                                              'expected_chars': len(raw), 'read_chars': len(raw)}}],
                   'request_log': [{'operation': 'fetch', 'request': {'offset': 0, 'id': 'a.md'}}]}
        self.assertTrue(hasattr(self.api, 'validate_capture'), 'Hard capture validator is missing')
        with self.assertRaises(ValueError):
            self.api.validate_capture(capture, documents, 8)
        capture['availability']['knowledge'] = 'available'
        self.assertEqual(self.api.validate_capture(capture, documents, 8), ['a.md'])
        capture['request_log'] *= 2
        with self.assertRaises(ValueError):
            self.api.validate_capture(capture, documents, 8)

    def test_recall_uses_all_relevant_documents(self):
        metrics = self.api.retrieval_metrics(['a', 'x'], ['a', 'b'], ['b'])
        self.assertEqual(metrics['recall@1'], 0.5)
        self.assertEqual(metrics['recall@8'], 0.5)
        self.assertEqual(metrics['mrr@8'], 1.0)
        self.assertEqual(metrics['candidate_recall'], 0.5)
        self.assertEqual(metrics['read_hit'], 1)
        self.assertEqual(metrics['read_recall'], 0.5)
        empty = self.api.retrieval_metrics(['x'], [], [])
        self.assertIsNone(empty['recall@8'])
        self.assertEqual(empty['negative_false_hit'], 1)
        self.assertIsNone(empty['read_recall'])

    def test_diagnostic_gate_requires_actual_read_hits_and_negative_empty(self):
        fixture = {'name': 'diagnostic-v1', 'queries': [
            {'id': 'literal', 'kind': 'literal', 'split': 'diagnostic'},
            {'id': 'intent', 'kind': 'intent', 'split': 'diagnostic'},
            {'id': 'negative', 'kind': 'negative', 'split': 'diagnostic'}]}
        metrics = self.api.retrieval_metrics(['a'], ['a'], ['a'])
        rows = [{'id': 'literal', 'metrics': metrics}, {'id': 'intent', 'metrics': metrics},
                {'id': 'negative', 'metrics': self.api.retrieval_metrics([], [], [])}]
        self.assertTrue(all(self.api.quality_gates(fixture, rows, rows).values()))
        bad = copy.deepcopy(rows)
        bad[2]['metrics'] = self.api.retrieval_metrics(['wrong'], [], [])
        self.assertFalse(all(self.api.quality_gates(fixture, rows, bad).values()))

    def test_holdout_gate_does_not_allow_literal_loss_to_hide_in_average(self):
        fixture = {'name': 'representative-v1', 'queries': [
            {'id': 'l', 'kind': 'literal', 'split': 'holdout'},
            {'id': 'i', 'kind': 'intent', 'split': 'holdout'},
            {'id': 'n', 'kind': 'negative', 'split': 'holdout'}]}
        good = self.api.retrieval_metrics(['a'], ['a'], ['a'])
        missed = self.api.retrieval_metrics([], ['a'], [])
        negative = self.api.retrieval_metrics([], [], [])
        old = [{'id': 'l', 'metrics': good}, {'id': 'i', 'metrics': missed}, {'id': 'n', 'metrics': negative}]
        new = [{'id': 'l', 'metrics': good}, {'id': 'i', 'metrics': good}, {'id': 'n', 'metrics': negative}]
        self.assertTrue(all(self.api.quality_gates(fixture, old, new).values()))
        new[0]['metrics'] = missed
        self.assertFalse(self.api.quality_gates(fixture, old, new)['literal_nonregression'])


class FairBudgetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from test_knowledge import Notes
        from rsi_kernel_agent.knowledge import KnowledgeClient
        from rsi_kernel_agent.discovery import search_sources
        self.notes = Notes()
        self.calls = []
        self.search = search_sources
        async def call(tool, args):
            self.calls.append((tool, dict(args)))
            return await self.notes.call(tool, args)
        self.client = KnowledgeClient(call)
        for i in range(40):
            self.notes.put(f'notes/a{i:02}.md', '# Broad\nalpha mechanism\n')
        self.notes.put('notes/b.md', '# Specific\nbeta mechanism\n')
        self.notes.put('notes/c.md', '# Third\ngamma mechanism\n')

    async def test_queries_are_order_invariant(self):
        import itertools
        observed = []
        for queries in itertools.permutations(['alpha', 'beta', 'gamma']):
            result = await self.search(self.client, list(queries), max_reads=3)
            observed.append({d['id'] for d in result['documents']})
        self.assertTrue(all(ids == observed[0] for ids in observed))
        self.assertEqual(observed[0], {'notes/a00.md', 'notes/b.md', 'notes/c.md'})

    async def test_read_budget_covers_nonempty_queries(self):
        result = await self.search(self.client, ['alpha', 'beta'], max_reads=2)
        self.assertEqual({d['id'] for d in result['documents']}, {'notes/a00.md', 'notes/b.md'})
        self.assertEqual(len([c for c in self.calls if c[0] == 'fetch' and c[1]['offset'] == 0]), 2)
        last_search = max(i for i, c in enumerate(self.calls) if c[0] == 'search')
        first_fetch = min(i for i, c in enumerate(self.calls) if c[0] == 'fetch')
        self.assertLess(last_search, first_fetch)

    async def test_shared_source_and_duplicate_query_cost_once(self):
        self.notes.notes.clear()
        self.notes.put('shared.md', '# Shared\nalpha beta\n')
        result = await self.search(self.client, ['alpha', 'ALPHA', ' alpha ', 'beta'], max_reads=4)
        self.assertEqual([d['id'] for d in result['documents']], ['shared.md'])
        self.assertEqual(len([c for c in self.calls if c[0] == 'search']), 2)
        self.assertEqual(len([c for c in self.calls if c[0] == 'fetch']), 1)
        self.assertEqual(result['queries'], ['alpha', 'ALPHA', ' alpha ', 'beta'])

    async def test_conflicting_search_revisions_are_not_first_wins(self):
        from rsi_kernel_agent.knowledge import KnowledgeClient
        self.notes.notes.clear()
        self.notes.put('shared.md', 'alpha beta')
        async def conflict(tool, args):
            result = await self.notes.call(tool, args)
            if tool == 'search' and args['query'] == 'beta':
                result['results'][0]['revision'] = '0' * 64
            if tool == 'fetch':
                self.fail('Conflicting revision source must be excluded before fetch')
            return result
        result = await self.search(KnowledgeClient(conflict), ['alpha', 'beta'])
        self.assertEqual(result['documents'], [])
        self.assertEqual(result['availability']['knowledge'], 'partial')
        self.assertTrue(any('revision' in x.lower() for x in result['unknowns']))
        self.assertTrue(any(x.get('id') == 'shared.md' for x in result['deferred']))

    async def test_candidate_cap_is_distinct_from_read_budget(self):
        result = await self.search(self.client, ['alpha'], max_reads=8)
        self.assertEqual(self.calls[0], ('search', {'query': 'alpha', 'offset': 0, 'limit': 32}))
        self.assertEqual(len(result['documents']), 8)
        self.assertTrue(any(x.get('id') == 'notes/a08.md' for x in result['deferred']))
        limit = next(x for x in result['deferred'] if x['reason'] == 'Search result limit')
        self.assertEqual((limit['total'], limit['returned']), (40, 32))
        self.assertFalse(any(x.get('id') == 'notes/a32.md' for x in result['deferred']))
        self.assertEqual(self.notes.writes, 0)

    async def test_failed_fetch_consumes_attempt(self):
        from rsi_kernel_agent.knowledge import KnowledgeClient, KnowledgeError
        attempts = []
        async def failing(tool, args):
            if tool == 'fetch':
                attempts.append(args['id'])
                raise KnowledgeError('Fixture read outage')
            return await self.notes.call(tool, args)
        result = await self.search(KnowledgeClient(failing), ['alpha', 'beta'], max_reads=2)
        self.assertEqual(set(attempts), {'notes/a00.md', 'notes/b.md'})
        self.assertEqual(len(attempts), 2)
        self.assertEqual(result['documents'], [])
        self.assertEqual(result['availability']['knowledge'], 'partial')

    async def test_budget_smaller_than_query_count_is_explicit(self):
        result = await self.search(self.client, ['beta', 'alpha'], max_reads=1)
        self.assertEqual([d['id'] for d in result['documents']], ['notes/a00.md'])
        self.assertTrue(any(x.get('query') == 'beta' and 'limit' in x['reason'].lower()
                            for x in result['deferred']))

    async def test_zero_results_are_not_outage(self):
        result = await self.search(self.client, ['never-found'])
        self.assertEqual(result['documents'], [])
        self.assertEqual(result['availability']['knowledge'], 'available')
        self.assertTrue(any('never-found' in text for text in result['unknowns']))
        self.assertEqual(self.notes.writes, 0)

    async def test_single_query_retains_channel_fairness_and_external_limits(self):
        calls = []
        async def external(operation, args):
            calls.append((operation, args))
            if operation == 'search':
                return {'status': 'available', 'results': [
                    {'url': 'https://example.org/one', 'title': 'One'}]}
            return {'status': 'available', 'url': args['url'], 'title': 'One', 'content': 'A source.'}
        result = await self.search(self.client, ['alpha'], max_reads=2, external=external)
        self.assertEqual({d['channel'] for d in result['documents']}, {'knowledge', 'external'})
        self.assertEqual(calls[0], ('search', {'query': 'alpha', 'limit': 2}))
        self.assertEqual(len([c for c in calls if c[0] == 'read']), 1)

    async def test_uncovered_external_query_preserves_channel_values(self):
        async def external(operation, args):
            if operation == 'search':
                return {'status': 'available', 'results': [
                    {'url': 'https://example.org/' + args['query'], 'title': 'Source'}]}
            return {'status': 'available', 'url': args['url'], 'title': 'Source', 'content': 'Original text'}
        result = await self.search(None, ['alpha', 'beta'], max_reads=1, external=external)
        uncovered = [d for d in result['deferred'] if d.get('query') == 'beta']
        self.assertEqual(len(uncovered), 1)
        self.assertEqual(uncovered[0]['channel'], 'external')

    async def test_maximum_candidate_budget_stays_within_page_bound(self):
        self.notes.notes.clear()
        queries = [f'q{i}' for i in range(8)]
        for q in queries:
            for i in range(140):
                self.notes.put(f'{q}/{i:03}.md', q)
        result = await self.search(self.client, queries, max_reads=32)
        searches = [args for tool, args in self.calls if tool == 'search']
        attempts = [args for tool, args in self.calls if tool == 'fetch' and args['offset'] == 0]
        self.assertEqual(len(searches), 24)
        self.assertEqual(len(attempts), 32)
        self.assertEqual({a['offset'] for a in searches}, {0, 50, 100})
        self.assertEqual(len([d for d in result['deferred'] if d['reason'] == 'Search result limit']), 8)
        self.assertTrue(all(any(doc['id'].startswith(q + '/') for doc in result['documents']) for q in queries))

    async def test_eight_query_shuffle_has_stable_ids(self):
        import random
        self.notes.notes.clear()
        queries = [f'key{i}' for i in range(8)]
        for key in queries:
            for i in range(2):
                self.notes.put(f'{key}-{i}.md', key)
        before = await self.search(self.client, queries, max_reads=8)
        random.Random(731).shuffle(queries)
        after = await self.search(self.client, queries, max_reads=8)
        self.assertEqual([d['id'] for d in before['documents']], [d['id'] for d in after['documents']])
        self.assertEqual(len(after['documents']), 8)
        self.assertTrue(all(d['id'].endswith('-0.md') for d in after['documents']))


class RealSearchMCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from phase2b_fixtures import TemporaryKnowledgeSite
        self.site = TemporaryKnowledgeSite().__enter__()
        self.addCleanup(self.site.__exit__, None, None, None)

    async def test_actual_stdio_ranked_pages_and_read_budget(self):
        import os
        from rsi_kernel_agent.discovery import search_sources
        raw = b'\xef\xbb\xbf' + ('# DMA transfer\r\n## Double buffering\r\n' +
                               'Overlap DMA and compute with independent buffers. 中文 🧠\r\n' * 20).encode()
        (self.site.root / 'pipeline.md').write_bytes(raw)
        os.utime(self.site.root / 'pipeline.md', (1600000000, 1600000000))
        for i in range(55):
            path = self.site.root / f'admin-{i:02}.md'
            path.write_bytes(b'# Inventory\nDMA is a label.\n')
            os.utime(path, (1800000000 + i, 1800000000 + i))
        (self.site.root / 'normalizer.md').write_bytes(b'# Online softmax\nMerge partial states.\n')
        before = {p.name: p.read_bytes() for p in self.site.root.glob('*.md')}
        async with self.site.connect() as client:
            narrow = await client.search('DMA', page_size=1)
            wide = await client.search('DMA', page_size=50)
            ids = [r['id'] for r in narrow['results']]
            self.assertEqual(ids, [r['id'] for r in wide['results']])
            self.assertEqual(ids[0], 'pipeline.md')
            self.assertEqual(len(set(ids)), 56)
            self.assertTrue(narrow['complete'])
            self.assertFalse(narrow['snapshot_consistent'])
            document = await client.fetch_document('pipeline.md', expected_revision=sha256(raw).hexdigest(), page_size=31)
            self.assertEqual(document.content, raw.decode('utf-8-sig'))
            for queries in (['DMA', 'online softmax'], ['online softmax', 'DMA']):
                for budget in (2, 8):
                    result = await search_sources(client, queries, max_reads=budget)
                    self.assertTrue({'pipeline.md', 'normalizer.md'} <= {d['id'] for d in result['documents']})
                    self.assertLessEqual(len(result['documents']), budget)
            self.assertEqual((await client.search('不存在的内容'))['results'], [])
        self.assertEqual({p.name: p.read_bytes() for p in self.site.root.glob('*.md')}, before)

    async def test_actual_stdio_stale_revision_never_becomes_evidence(self):
        from rsi_kernel_agent.knowledge import KnowledgeClient, RevisionConflict
        from rsi_kernel_agent.discovery import search_sources
        path = self.site.root / 'source.md'
        raw = b'# Source\nDMA transfer buffers.\n' * 20
        path.write_bytes(raw)
        async with self.site.connect() as client:
            with self.assertRaises(RevisionConflict):
                await client.fetch_document('source.md', expected_revision='0' * 64, page_size=31)
            async def between_pages(tool, args):
                if tool == 'fetch' and args['offset']:
                    path.write_bytes(raw + b'changed')
                return await client._call(tool, args)
            with self.assertRaises(RevisionConflict):
                await KnowledgeClient(between_pages).fetch_document('source.md', page_size=31)
            path.write_bytes(raw)
            async def after_search(tool, args):
                result = await client._call(tool, args)
                if tool == 'search':
                    path.write_bytes(raw + b'changed after search')
                return result
            captured = await search_sources(KnowledgeClient(after_search), ['DMA'])
            self.assertEqual(captured['documents'], [])
            self.assertEqual(captured['availability']['knowledge'], 'partial')
            self.assertTrue(any('revision' in text.lower() for text in captured['unknowns']))


if __name__ == '__main__':
    unittest.main()
