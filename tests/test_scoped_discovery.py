"""Source-declaration routing and bounded reads, independent of lexical quality."""
import copy
import importlib
import importlib.util
from itertools import permutations
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rsi_kernel_agent.knowledge import KnowledgeClient, KnowledgeError
from test_knowledge import Notes
from test_retrieval_scope import annotation, catalog, request


class RankedNotes(Notes):
    """Explicit ranked transport to isolate scheduling, not a ranking benchmark."""
    def __init__(self):
        super().__init__()
        self.rankings, self.calls, self.fail, self.overrides = {}, [], set(), {}

    async def call(self, tool, args):
        self.calls.append((tool, dict(args)))
        if tool == 'search':
            rows = [dict(self.notes[note_id]) for note_id in self.rankings.get(args['query'], [])]
            for row in rows:
                row.pop('content')
                row.update(self.overrides.get((args['query'], row['id']), {}))
            start, end = args['offset'], min(args['offset'] + args['limit'], len(rows))
            return {'results': rows[start:end], 'total': len(rows), 'next_offset': end if end < len(rows) else None}
        if tool == 'fetch' and args['id'] in self.fail:
            raise KnowledgeError('Synthetic source failure')
        return await super().call(tool, args)

    def annotated(self, note_id, content=None, **scope):
        content = content or (note_id + ': declared source; requires buffer ownership.')
        self.put(note_id, content)
        return annotation(note_id, content, **scope)


def by_id(result):
    return {row['id']: row for row in result['candidates']}


def read_ids(result):
    return [row['id'] for row in result['documents']]


class ScopedDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('rsi_kernel_agent.scoped_discovery'),
                             'Scoped candidate collection and budget policy are not implemented')
        self.api = importlib.import_module('rsi_kernel_agent.scoped_discovery')
        self.notes = RankedNotes()
        self.client = KnowledgeClient(self.notes.call)
        self.condition = self.notes.annotated('condition.md', kind='condition', hardware=(), phase=())
        ref = {k: self.condition[k] for k in ('document_id', 'revision')}
        self.tpu = self.notes.annotated('tpu.md', refs=[ref])
        self.cuda = self.notes.annotated('cuda.md', hardware=('cuda_gpu',))
        self.other = self.notes.annotated('second.md')
        self.notes.rankings['DMA overlap'] = ['cuda.md', 'tpu.md', 'second.md']
        self.catalog = catalog(self.tpu, self.cuda, self.other, self.condition)

    async def search(self, requests=None, budget=2, declarations=None):
        return await self.api.search_scoped_sources(self.client, requests or [request()],
            catalog=self.catalog if declarations is None else declarations, max_reads=budget)

    async def test_collection_does_not_fetch_or_trust_fixture_labels(self):
        self.notes.overrides['DMA overlap', 'cuda.md'] = {'declared_hardware': 'tpu', 'qrels': ['tpu'],
                                                        'content': 'pretend full body'}
        result = await self.api.collect_candidates(self.client, [request('tpu'), request('cuda', hardware='cuda_gpu')],
                                                   self.catalog, max_reads=2)
        self.assertEqual([name for name, args in self.notes.calls], ['search'])
        rows = by_id(result)
        self.assertEqual(rows['tpu.md']['per_request']['tpu']['lane'], 'target_candidate')
        self.assertEqual(rows['tpu.md']['per_request']['cuda']['lane'], 'reference')
        self.assertEqual(rows['cuda.md']['per_request']['tpu']['lane'], 'reference')
        self.assertEqual(rows['condition.md']['origin'], 'condition_link')
        self.assertEqual(rows['condition.md']['per_request']['tpu']['lane'], 'condition')
        self.assertTrue(all(row['status'] == 'not_selected' for row in rows.values()))
        self.assertNotIn('content', rows['cuda.md'])
        self.assertNotIn('qrels', rows['cuda.md'])
        self.assertNotIn('declared_hardware', rows['cuda.md'])

    async def test_b1_target_and_b2_direct_condition_before_second_target(self):
        one = await self.search(budget=1)
        self.assertEqual(read_ids(one), ['tpu.md'])
        two = await self.search()
        self.assertEqual(read_ids(two), ['tpu.md', 'condition.md'])
        self.assertEqual(two['schema_version'], 2)
        self.assertEqual(two['contract'], 'scoped_reading.v1')
        self.assertEqual(two['applicability'], 'unknown')
        self.assertFalse(two['combined_atomic_snapshot'])
        self.assertFalse(two['knowledge_corpus_snapshot_consistent'])
        self.assertEqual([row['attempt'] for row in two['read_plan']], [1, 2])
        self.assertTrue(two['reading_status'][1]['served'][0]['parent_target_read'])
        self.assertEqual(self.notes.writes, 0)

    async def test_no_backfill_for_conflicts_stale_or_unknown(self):
        self.notes.rankings['DMA overlap'] = ['cuda.md']
        conflicting = await self.search(budget=1)
        self.assertEqual(read_ids(conflicting), [])
        self.assertEqual(by_id(conflicting)['cuda.md']['per_request']['q']['lane'], 'reference')
        self.assertIn('target_missing', [d['reason'] for d in conflicting['deferred']])
        self.assertFalse(any(name == 'fetch' for name, args in self.notes.calls))
        for declarations in (catalog(), catalog(dict(self.cuda, revision='0' * 64))):
            result = await self.search(declarations=declarations)
            self.assertEqual(result['read_plan'], [])
            self.assertEqual(by_id(result)['cuda.md']['per_request']['q']['lane'], 'unknown')
        exploratory = await self.search([request(purpose='mechanism')], budget=1, declarations=catalog())
        self.assertEqual(read_ids(exploratory), ['cuda.md'])
        self.assertEqual(by_id(exploratory)['cuda.md']['per_request']['q']['lane'], 'unknown')

    async def test_budget_shortage_and_permutations(self):
        self.notes.rankings['A'] = ['tpu.md']
        self.notes.rankings['B'] = ['cuda.md']
        requests = [request('A', 'A'), request('B', 'B', hardware='cuda_gpu')]
        plans = []
        for inputs in permutations(requests):
            result = await self.search(list(inputs), budget=1)
            self.assertEqual(read_ids(result), ['tpu.md'])
            self.assertTrue(any(d['request_id'] == 'B' and d['reason'] == 'budget_limit' for d in result['deferred']))
            plans.append(result['read_plan'])
        self.assertEqual(plans[0], plans[1])
        enough = await self.search(requests, budget=2)
        self.assertEqual(read_ids(enough), ['tpu.md', 'cuda.md'])
        self.assertNotIn('condition.md', read_ids(enough))

    async def test_shared_source_covers_only_matching_request_lanes_once(self):
        self.notes.rankings['other'] = ['tpu.md']
        result = await self.search([request('a'), request('b', 'other'), request('c', hardware='cuda_gpu')], budget=3)
        self.assertEqual(read_ids(result), ['tpu.md', 'cuda.md', 'condition.md'])
        plan = {row['id']: row for row in result['read_plan']}
        target_served = {s['request_id'] for s in plan['tpu.md']['served'] if s['lane'] == 'target_candidate'}
        self.assertEqual(target_served, {'a', 'b'})
        self.assertNotIn('c', {s['request_id'] for s in plan['tpu.md']['served']})
        self.assertEqual(len([a for n, a in self.notes.calls if n == 'fetch' and a['id'] == 'tpu.md']), 1)

    async def test_missing_condition_no_substitution_or_recursion(self):
        missing = copy.deepcopy(self.catalog)
        missing['entries'] = [item for item in missing['entries'] if item['document_id'] != 'condition.md']
        result = await self.search(declarations=missing)
        self.assertEqual(read_ids(result), ['tpu.md', 'second.md'])
        self.assertIn('condition_missing', [d['reason'] for d in result['deferred']])
        cyclic = copy.deepcopy(self.catalog)
        condition = next(a for a in cyclic['entries'] if a['document_id'] == 'condition.md')
        condition['declaration']['condition_refs'] = [{k: self.cuda[k] for k in ('document_id', 'revision')}]
        condition['evidence'].append(dict(condition['evidence'][0], field='condition_refs'))
        result = await self.search(declarations=cyclic, budget=8)
        self.assertNotIn('cuda.md', read_ids(result))
        self_link = copy.deepcopy(self.catalog)
        target = next(a for a in self_link['entries'] if a['document_id'] == 'tpu.md')
        target['declaration']['condition_refs'] = [{k: target[k] for k in ('document_id', 'revision')}]
        result = await self.search(declarations=self_link)
        self.assertEqual(read_ids(result), ['tpu.md', 'second.md'])
        self.assertIn('condition_missing', [d['reason'] for d in result['deferred']])

    async def test_conflicting_revisions_quarantine_before_fetch(self):
        self.notes.rankings['other'] = ['tpu.md']
        self.notes.overrides['other', 'tpu.md'] = {'revision': 'f' * 64}
        result = await self.search([request('a'), request('b', 'other')], budget=2)
        self.assertNotIn('tpu.md', read_ids(result))
        self.assertNotIn('condition.md', read_ids(result))
        self.assertTrue(any(d['reason'] == 'revision_conflict' and d['id'] == 'tpu.md' for d in result['deferred']))
        self.assertFalse(any(n == 'fetch' and a['id'] == 'tpu.md' for n, a in self.notes.calls))
        self.assertEqual(result['availability']['knowledge'], 'partial')

    async def test_failed_target_spends_slot_and_condition_is_orphan(self):
        self.notes.fail.add('tpu.md')
        result = await self.search()
        self.assertEqual(read_ids(result), ['condition.md'])
        self.assertEqual([a['id'] for n, a in self.notes.calls if n == 'fetch'], ['tpu.md', 'condition.md'])
        self.assertEqual(result['reading_status'][0]['outcome'], 'unavailable')
        served = result['reading_status'][1]['served'][0]
        self.assertTrue(served['orphan_condition'])
        self.assertFalse(served['parent_target_read'])
        self.assertEqual(result['availability']['knowledge'], 'partial')

    async def test_condition_failure_and_forged_quote_are_not_captures(self):
        self.notes.fail.add('condition.md')
        result = await self.search()
        self.assertEqual(read_ids(result), ['tpu.md'])
        self.assertEqual(result['reading_status'][1]['served'][0]['condition_status'], 'condition_unavailable')
        self.notes.fail.clear()
        forged = copy.deepcopy(self.catalog)
        target = next(a for a in forged['entries'] if a['document_id'] == 'tpu.md')
        target['evidence'][0]['quote'] = 'X' * len(target['evidence'][0]['quote'])
        result = await self.search(declarations=forged)
        self.assertEqual(read_ids(result), ['condition.md'])
        self.assertIn('invalid_declaration_evidence', [d['reason'] for d in result['deferred']])
        self.assertTrue(result['reading_status'][1]['served'][0]['orphan_condition'])

    async def test_changed_revision_and_oversize_spend_attempts(self):
        original = self.notes.call
        async def changing(tool, args):
            result = await original(tool, args)
            if tool == 'fetch' and args['id'] == 'tpu.md':
                result['revision'] = 'f' * 64
            return result
        self.client = KnowledgeClient(changing)
        result = await self.search()
        self.assertEqual(read_ids(result), ['condition.md'])
        self.assertEqual(len(result['reading_status']), 2)
        async def oversized(tool, args):
            result = await original(tool, args)
            if tool == 'fetch' and args['id'] == 'condition.md':
                result['total_chars'] = 240001
            return result
        self.client = KnowledgeClient(oversized)
        result = await self.search()
        self.assertEqual(read_ids(result), ['tpu.md'])
        self.assertEqual(len(result['reading_status']), 2)

    async def test_parameter_validation_precedes_transport(self):
        for budget in (True, 0, 101, 1.0):
            with self.subTest(budget=budget), self.assertRaises(KnowledgeError):
                await self.search(budget=budget)
        for declarations in ({}, catalog(dict(self.tpu, declared_hardware='tpu'))):
            with self.assertRaises(KnowledgeError):
                await self.search(declarations=declarations)
        with self.assertRaises(KnowledgeError):
            await self.search([request(hardware=None, phase=None)])
        self.assertEqual(self.notes.calls, [])

    async def test_search_bound_pagination_and_no_free_link_reads(self):
        for i in range(140):
            self.notes.put(f'n{i}.md', 'unannotated')
        ids = [f'n{i}.md' for i in range(140)]
        requests = [request(str(i), str(i)) for i in range(8)]
        self.notes.rankings.update({str(i): ids for i in range(8)})
        result = await self.api.collect_candidates(self.client, requests, catalog(), max_reads=32)
        self.assertEqual(len(self.notes.calls), 24)
        self.assertTrue(all(n == 'search' for n, a in self.notes.calls))
        self.assertEqual(len(result['candidates']), 128)
        self.assertEqual(len([d for d in result['deferred'] if d['reason'] == 'candidate_limit']), 8)
        self.assertTrue(all(a['limit'] <= 50 for n, a in self.notes.calls))

    async def test_link_limits_are_deterministic_and_not_recursive(self):
        entries = []
        requests = []
        for q in range(5):
            parents = []
            for p in range(3):
                refs = []
                for c in range(4):
                    item = self.notes.annotated(f'c{q}-{p}-{c}.md', kind='condition', hardware=(), phase=())
                    entries.append(item)
                    refs.append({k: item[k] for k in ('document_id', 'revision')})
                item = self.notes.annotated(f'p{q}-{p}.md', refs=refs)
                entries.append(item)
                parents.append(item['document_id'])
            self.notes.rankings[str(q)] = parents
            requests.append(request(str(q), str(q)))
        collected = await self.api.collect_candidates(self.client, requests, catalog(*entries), max_reads=32)
        linked = [c for c in collected['candidates'] if c['origin'] == 'condition_link']
        self.assertEqual(len(linked), 32)
        self.assertTrue(all(sum(r['request_id'] in c['per_request'] for c in linked) <= 8 for r in requests))
        self.assertTrue(any(d['reason'] == 'candidate_limit' and d.get('origin') == 'condition_link' for d in collected['deferred']))
        self.assertFalse(any(n == 'fetch' for n, a in self.notes.calls))

    async def test_failed_later_page_cannot_erase_observed_revision_conflict(self):
        original = self.notes.call
        for i in range(51):
            self.notes.put(f'page-{i}.md', 'unannotated')
        for failed_query, good_query in (('b', 'a'), ('a', 'b')):
            self.notes.calls.clear()
            self.notes.rankings[good_query] = ['tpu.md']
            self.notes.rankings[failed_query] = ['tpu.md'] + [f'page-{i}.md' for i in range(51)]
            self.notes.overrides = {(failed_query, 'tpu.md'): {'revision': 'f' * 64}}
            async def later_failure(tool, args):
                if tool == 'search' and args['query'] == failed_query and args['offset']:
                    raise KnowledgeError('Synthetic second-page failure')
                return await original(tool, args)
            self.client = KnowledgeClient(later_failure)
            result = await self.search([request('a', 'a'), request('b', 'b')], budget=13)
            with self.subTest(failed_query=failed_query):
                self.assertEqual(result['documents'], [])
                self.assertEqual(result['read_plan'], [])
                self.assertFalse(any(n == 'fetch' for n, a in self.notes.calls))
                self.assertEqual({d['request_id'] for d in result['deferred']
                                  if d['reason'] == 'revision_conflict' and d['id'] == 'tpu.md'}, {'a', 'b'})
                self.assertFalse(any(c['id'].startswith('page-') for c in result['candidates']))

    async def test_global_link_cap_keeps_first_parent_conditions_for_later_requests(self):
        entries, requests = [], []
        for q in 'abcde':
            parents = []
            for rank in (1, 2):
                refs = []
                for i in range(4):
                    condition = self.notes.annotated(f'{q}-{rank}-c{i}.md', kind='condition', hardware=(), phase=())
                    entries.append(condition)
                    refs.append({k: condition[k] for k in ('document_id', 'revision')})
                parent = self.notes.annotated(f'{q}-{rank}.md', refs=refs)
                entries.append(parent)
                parents.append(parent['document_id'])
            self.notes.rankings[q] = parents
            requests.append(request(q, q))
        results = []
        for ordered in (requests, list(reversed(requests))):
            result = await self.search(ordered, budget=10, declarations=catalog(*entries))
            self.assertTrue({f'{q}-1-c{i}.md' for q in 'abcde' for i in range(4)} <= set(by_id(result)))
            self.assertEqual(len([c for c in result['candidates'] if c['origin'] == 'condition_link']), 32)
            self.assertEqual(read_ids(result), [f'{q}-1.md' for q in 'abcde'] + [f'{q}-1-c0.md' for q in 'abcde'])
            results.append(result['read_plan'])
        self.assertEqual(*results)

    async def test_remaining_conditions_keep_declared_ref_order(self):
        c1 = self.notes.annotated('condition-1.md', kind='condition', hardware=(), phase=())
        c2 = self.notes.annotated('condition-2.md', kind='condition', hardware=(), phase=())
        target = copy.deepcopy(self.tpu)
        target['declaration']['condition_refs'].extend(
            {k: item[k] for k in ('document_id', 'revision')} for item in (c1, c2))
        self.notes.rankings['DMA overlap'] = ['tpu.md', 'condition-2.md']
        result = await self.search(budget=3, declarations=catalog(target, self.condition, c1, c2))
        self.assertEqual(read_ids(result), ['tpu.md', 'condition.md', 'condition-1.md'])

    async def test_search_error_preserves_other_requests_and_invalid_paging_is_not_success(self):
        original = self.notes.call
        async def interrupted(tool, args):
            if tool == 'search' and args['query'] == 'fails':
                raise KnowledgeError('Synthetic search failure')
            return await original(tool, args)
        self.client = KnowledgeClient(interrupted)
        result = await self.search([request('good'), request('bad', 'fails')])
        self.assertEqual(read_ids(result), ['tpu.md', 'condition.md'])
        self.assertEqual(result['availability']['knowledge'], 'partial')
        self.assertTrue(any(d['request_id'] == 'bad' and d['operation'] == 'search'
                            for d in result['deferred'] if d.get('operation')))
        async def gap(tool, args):
            result = await original(tool, args)
            if tool == 'fetch':
                result['content'] = result['content'][:-1]
            return result
        self.client = KnowledgeClient(gap)
        result = await self.search()
        self.assertEqual(read_ids(result), [])
        self.assertTrue(all(s['outcome'] == 'unavailable' for s in result['reading_status']))

    async def test_malformed_search_log_preserves_unaffected_request(self):
        original = self.notes.call
        self.notes.rankings['a-good'] = ['tpu.md']
        async def malformed(tool, args):
            if tool == 'search' and args['query'] == 'z-bad':
                return {'results': [], 'total': 0, 'next_offset': None, 'content': '\ud800'}
            return await original(tool, args)
        self.client = KnowledgeClient(malformed)
        try:
            result = await self.search([request('a', 'a-good'), request('z', 'z-bad')], budget=1)
        except Exception as error:
            self.fail('Malformed logging must not abort unaffected requests: ' + type(error).__name__)
        self.assertEqual(read_ids(result), ['tpu.md'])
        self.assertEqual(result['availability']['knowledge'], 'partial')
        bad = next(row for row in result['request_log'] if row['request'].get('query') == 'z-bad')
        self.assertEqual(bad['status'], 'unavailable')
        self.assertIn('UnicodeEncodeError', bad['reason'])
        self.assertTrue(any(d['request_id'] == 'z' and d.get('operation') == 'search'
                            for d in result['deferred']))

    async def test_malformed_fetch_log_is_unavailable_and_spends_attempt(self):
        original = self.notes.call
        async def malformed(tool, args):
            result = await original(tool, args)
            if tool == 'fetch' and args['id'] == 'condition.md':
                result['content'] = '\ud800'
            return result
        self.client = KnowledgeClient(malformed)
        result = await self.search()
        self.assertEqual(read_ids(result), ['tpu.md'])
        self.assertEqual(len(result['reading_status']), 2)
        bad = next(row for row in result['request_log'] if row['request'].get('id') == 'condition.md')
        self.assertEqual(bad.get('status'), 'unavailable')
        self.assertIn('UnicodeEncodeError', bad['reason'])
        self.assertEqual(result['reading_status'][1]['outcome'], 'unavailable')

    async def test_stale_conflicting_and_unlinked_conditions_do_not_get_reserved_slots(self):
        for mutation in ('stale', 'conflict', 'unlinked'):
            declarations = copy.deepcopy(self.catalog)
            source = next(a for a in declarations['entries'] if a['document_id'] == 'condition.md')
            if mutation == 'stale':
                self.notes.rankings['DMA overlap'] = ['tpu.md', 'condition.md']
                self.notes.overrides['DMA overlap', 'condition.md'] = {'revision': 'f' * 64}
            elif mutation == 'conflict':
                self.notes.overrides.clear()
                source['declaration']['hardware'] = {'allow': ['cuda_gpu'], 'exclude': [], 'closed': True}
                source['evidence'].append(dict(source['evidence'][0], field='hardware'))
            else:
                target = next(a for a in declarations['entries'] if a['document_id'] == 'tpu.md')
                target['declaration']['condition_refs'] = []
            result = await self.search(declarations=declarations)
            self.assertEqual(read_ids(result), ['tpu.md'])
            self.assertNotEqual(by_id(result)['condition.md']['per_request']['q']['lane'], 'condition')
            self.assertIn('condition_missing', [d['reason'] for d in result['deferred']])

    async def test_pure_plan_and_unavailable_transport(self):
        collected = await self.api.collect_candidates(self.client, [request()], self.catalog, max_reads=2)
        before = copy.deepcopy(collected)
        planned = self.api.plan_reads(collected, [request()], max_reads=2)
        self.assertEqual(collected, before)
        self.assertEqual([row['id'] for row in planned['read_plan']], ['tpu.md', 'condition.md'])
        unavailable = await self.api.search_scoped_sources(None, [request()], catalog=self.catalog)
        self.assertEqual(unavailable['documents'], [])
        self.assertEqual(unavailable['request_log'], [])
        self.assertEqual(unavailable['availability']['knowledge'], 'unavailable')


if __name__ == '__main__':
    unittest.main()
