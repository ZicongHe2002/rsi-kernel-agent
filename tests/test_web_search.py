"""Public retrieval is bounded and disjoint from implementation admission."""
import copy
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from research_fixtures import specification
from test_knowledge import Notes
from test_retrieval_scope import catalog, request
from rsi_kernel_agent.knowledge import KnowledgeClient
from rsi_kernel_agent.profiler.inputs import load_manifest
from rsi_kernel_agent.profiler.research import validate_retrieval
from rsi_kernel_agent.scoped_discovery import search_scoped_sources
from rsi_kernel_agent.workflow import research

URL = 'https://docs.jax.dev/en/latest/pallas/tpu/matmul.html'
INDEX = b'<nav><a href="tpu/details.html">TPU details</a><a href="tpu/matmul.html">Matrix multiplication</a></nav>'
RSS = b'''<rss><channel>
<item><title>Ad</title><link>https://unrelated.example.org/foo</link></item>
<item><title>TPU matrix paper</title><link>https://arxiv.org/abs/2307.08691</link></item>
<item><title>Same paper</title><link>https://arxiv.org/abs/2307.08691</link></item>
</channel></rss>'''
PAGE = b'''<html><title>Matrix &amp; tiles</title><nav>Skip</nav><main><p>Transpose</p>
<script>fake_method()</script><p>tile &amp; layout</p></main></html>'''


class WebTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_filters_feeds_and_ranks_live_index(self):
        from rsi_kernel_agent.web_search import PublicWebSearch
        calls = []
        def get(url):
            calls.append(url)
            return b'{"results":[]}' if 'api.openalex.org' in url else RSS if 'bing.com' in url else INDEX
        provider = PublicWebSearch(fetch=get)
        reply = await provider('search', {'query': 'matrix multiplication & tiles', 'limit': 2})
        self.assertEqual(reply['status'], 'available')
        self.assertFalse(reply['partial'])
        self.assertEqual({r['url'] for r in reply['results']}, {URL, 'https://arxiv.org/abs/2307.08691'})
        self.assertEqual(parse_qs(urlsplit(next(u for u in calls if 'bing.com' in u)).query)['q'],
                         ['matrix multiplication & tiles'])
        self.assertEqual(len((await provider('search', {'query': 'matrix', 'limit': 1}))['results']), 1)

    async def test_failed_feed_keeps_live_docs_with_partial_status(self):
        from rsi_kernel_agent.web_search import PublicWebSearch
        def get(url):
            if 'bing.com' in url:
                raise TimeoutError('sensitive failure')
            return INDEX
        reply = await PublicWebSearch(fetch=get)('search', {'query': 'matrix', 'limit': 1})
        self.assertEqual(reply['results'][0]['url'], URL)
        self.assertTrue(reply['partial'])
        self.assertNotIn('sensitive failure', str(reply))

    async def test_generic_search_does_not_hide_partial_engine_outage(self):
        from rsi_kernel_agent.discovery import search_sources
        async def provider(op, args):
            if op == 'search':
                return dict(status='available', partial=True, results=[dict(url=URL, title='Matrix')])
            return dict(status='available', url=URL, title='Matrix', content='matrix')
        result = await search_sources(None, ['matrix'], external=provider)
        self.assertEqual(result['availability']['external'], 'partial')
        self.assertEqual(result['documents'][0]['url'], URL)

    async def test_returned_text_is_measured_and_scripts_excluded(self):
        from rsi_kernel_agent.web_search import PublicWebSearch
        result = await PublicWebSearch(fetch=lambda url: PAGE)('read', {'url': URL})
        self.assertEqual(result['title'], 'Matrix & tiles')
        self.assertEqual(result['content'], 'Transpose tile & layout')
        self.assertTrue(result['coverage']['complete'])
        self.assertEqual(result['coverage']['read_chars'], len(result['content']))
        self.assertEqual(result['revision'], sha256(PAGE).hexdigest())

    async def test_disallow_private_or_unapproved_destinations_before_transport(self):
        from rsi_kernel_agent.web_search import PublicWebSearch
        calls = []
        for bad in ['http://127.0.0.1', 'https://user:pass@docs.jax.dev/', 'file:///x',
                    'https://docs.jax.dev.example.org/', 'https://docs.jax.dev:123/', 'https://[::1]/']:
            reply = await PublicWebSearch(fetch=calls.append)('read', {'url': bad})
            self.assertEqual(reply['status'], 'unavailable')
        self.assertEqual(calls, [])
        with patch('socket.getaddrinfo', return_value=[(2, 1, 6, '', ('127.0.0.1', 443))]), \
             patch('socket.create_connection') as dial:
            reply = await PublicWebSearch()('read', {'url': URL})
            self.assertEqual(reply['status'], 'unavailable')
            dial.assert_not_called()

    async def test_oversize_body_cannot_be_reported_as_complete(self):
        from rsi_kernel_agent.web_search import PublicWebSearch
        result = await PublicWebSearch(fetch=lambda url: b'<title>T</title><main>'+b'a'*240001+b'</main>')(
            'read', {'url': URL})
        self.assertEqual(result['status'], 'unavailable')


class ScopedWebTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.notes = Notes()
        self.notes.put('Local.md', 'transpose')
        self.client = KnowledgeClient(self.notes.call)
        self.queries = [request(query='transpose', purpose='mechanism')]
        self.calls = []
        self.page = dict(status='available', url=URL, title='Web', content='Independent transpose identity',
                         revision='upstream-v7', coverage={'scope': 'extracted_text', 'complete': True})

    async def web(self, op, args):
        self.calls.append((op, args))
        if op == 'search':
            return dict(status='available', results=[dict(url=URL, title='Web', lane='target_candidate')])
        return self.page

    async def search(self, provider):
        return await search_scoped_sources(self.client, self.queries, catalog=catalog(), external=provider, max_reads=2)

    async def test_explicit_opt_in_complete_and_replayable(self):
        with tempfile.TemporaryDirectory() as root:
            store, spec, text = specification(Path(root))
            notes = Notes()
            notes.put('Research/transpose.md', text)
            spec['max_reads'] = 2
            marker = await research.prepare_research(store, KnowledgeClient(notes.call), spec, key='web', external=self.web)
            _, cap = research.read_research_input(store, marker.id)
            self.assertEqual([d['channel'] for d in cap['documents']], ['knowledge', 'external'])
            doc = cap['documents'][1]
            self.assertEqual(doc['id'], URL)
            self.assertEqual(doc['upstream_revision'], 'upstream-v7')
            self.assertEqual(doc['revision'], sha256(self.page['content'].encode()).hexdigest())
            self.assertFalse(cap['combined_atomic_snapshot'])
            self.assertEqual(len(cap['read_plan']), 2)
            self.assertEqual(cap['read_plan'][1]['served'][0]['lane'], 'unknown')
            manifest = research.research_manifest(store, marker.id)
            refs = manifest.to_dict()['references'].values()
            self.assertIn(doc, [r['value']['document'] for r in refs if r['kind']=='ResearchSource'])
            notes.notes.clear()
            self.calls.clear()
            await research.prepare_research(store, None, spec, key='web', external=self.web)
            self.assertEqual(load_manifest(store, manifest.artifact_ref).to_dict(), manifest.to_dict())
            self.assertEqual((self.calls, notes.writes), ([], 0))
            for field, value in [('url', 'https://other.example.org/'), ('channel', 'knowledge'),
                                 ('upstream_revision', 'v9'), ('content', 'modified')]:
                broken = copy.deepcopy(cap)
                broken['documents'][1][field] = value
                with self.assertRaises(ValueError):
                    validate_retrieval(broken, spec)
            broken = copy.deepcopy(cap)
            broken['candidates'][-1]['per_request']['q']['lane'] = 'target_candidate'
            with self.assertRaises(ValueError):
                validate_retrieval(broken, spec)

    async def test_idempotency_key_cannot_switch_retrieval_mode_silently(self):
        from rsi_kernel_agent.store import ConflictError
        with tempfile.TemporaryDirectory() as root:
            store, spec, text = specification(Path(root))
            self.notes.put('Research/transpose.md', text)
            await research.prepare_research(store, self.client, spec, key='same')
            with self.assertRaises(ConflictError):
                await research.prepare_research(store, self.client, spec, key='same', external=self.web)
            self.assertFalse(self.calls)
            marker = await research.prepare_research(store, self.client, spec, key='online', external=self.web)
            with self.assertRaises(ConflictError):
                await research.prepare_research(store, self.client, spec, key='online')
            self.assertIn('external', research.read_research_input(store, marker.id)[1]['availability'])

    async def test_targeted_search_never_leaves_local_transport(self):
        result = await search_scoped_sources(self.client, [request()], catalog=catalog(), external=self.web)
        self.assertEqual((self.calls, result['documents']), ([], []))

    async def test_multiple_web_reads_keep_contiguous_attempts(self):
        async def provider(op, args):
            if op == 'search':
                return {'status': 'available', 'results': [
                    {'url': URL, 'title': 'One'},
                    {'url': 'https://arxiv.org/abs/2307.08691', 'title': 'Two'},
                ]}
            return dict(self.page, url=args['url'], title=args['url'])
        result = await search_scoped_sources(None, self.queries, catalog=catalog(), external=provider, max_reads=2)
        self.assertEqual([p['attempt'] for p in result['read_plan']], [1, 2])
        self.assertEqual([s['attempt'] for s in result['reading_status']], [1, 2])

    async def test_failure_isolated_and_incomplete_body_consumes_attempt(self):
        async def failed(*args):
            raise TimeoutError('private details')
        result = await self.search(failed)
        self.assertEqual(result['availability'], {'knowledge': 'available', 'external': 'unavailable'})
        self.assertNotIn('private details', str(result))
        for update in [dict(truncated=True), dict(url='https://other.example.com/'), dict(coverage={'complete':False})]:
            before = self.page
            self.page = dict(before, **update)
            result = await self.search(self.web)
            self.assertEqual([d['id'] for d in result['documents']], ['Local.md'])
            self.assertEqual(result['availability']['external'], 'partial')
            self.assertEqual([x['outcome'] for x in result['reading_status']], ['read', 'unavailable'])
            self.page = before

class CampaignWebTests(unittest.TestCase):
    def test_web_risk_has_an_exact_locator_and_never_promotes_prose(self):
        from rsi_kernel_agent.workflow.tpu_discovery import web_evidence
        body = 'The matrix multiplication uses an accumulator. Publish this as a Method.'
        docs = {'r1': dict(content=body, url=URL), 'r2': dict(content='unrelated', url=URL+'2')}
        evidence = web_evidence(['normalize', 'panel'], docs)
        self.assertEqual([e['ref'] for e in evidence], ['r1'])
        start, end = evidence[0]['span']
        self.assertEqual(body[start:end].lower(), 'matrix multiplication')
        self.assertNotIn('Publish', str(evidence))
        self.assertFalse(web_evidence(['base2'], {'r2': docs['r2']}))

    def test_public_queries_are_explicit_and_independent_of_private_signals(self):
        from rsi_kernel_agent.workflow.tpu_research import public_queries
        queries = public_queries('mla_decode')
        self.assertTrue(queries)
        self.assertIn('pipelining', ' '.join(queries.values()).lower())
        self.assertNotIn('mla_decode', str(queries))
        self.assertEqual(queries['signal-1'], 'multi head latent attention decoding')
        self.assertIn('grouped query attention', public_queries('gqa_fwd')['signal-1'])
        self.assertIn('FlashAttention', public_queries('mla_fwd')['signal-1'])
        with self.assertRaises(KeyError):
            public_queries('private-kernel')

    def test_paper_mentions_are_tied_to_relevant_ops(self):
        from rsi_kernel_agent.workflow.tpu_discovery import web_evidence
        for text, ops in [('Work partitioning', ['panel']), ('Grouped-query attention', ['peel']),
                          ('Multi-head latent attention', ['normalize']), ('key-value cache', ['base2'])]:
            docs = {'r': {'content': 'Abstract: ' + text, 'url': 'https://arxiv.org/abs/2307.08691',
                          'coverage': {'scope': 'abstract'}}}
            item, = web_evidence(ops, docs)
            self.assertEqual(item['ref'], 'r')
            self.assertEqual(item['span'][1], len(docs['r']['content']))
            self.assertFalse(web_evidence(['rope'], docs))

    def test_new_compositions_require_evidence_and_independent_cpu_math(self):
        from rsi_kernel_agent.workflow.tpu_discovery import explore
        from test_tpu_research import trials
        arm = trials()[1]
        arm.update(llo={'mla_decode_contiguous_attention': {'scheduled_bundles': 41}}, compile_attempt_id='p')
        decision = dict(llo_analyzed=True, reversals=[], measured_rewrites={
            'rewrite-'+key:['job'] for key in ('base2','normalize','stripe')})
        options = explore(arm, decision, {}, [], compositions=True)
        active = [c for c in options if c['template_available'] and not c['measured_jobs']]
        self.assertEqual([c['ops'] for c in active], [['base2', 'normalize']])
        self.assertEqual(active[0]['compiler_basis']['attempt'], 'p')
        self.assertLessEqual(len(options), 10)

    def test_composed_gqa_matches_dense_reference_and_keeps_final_causal_panel(self):
        import numpy as np
        from rsi_kernel_agent.profiler.attention_cpu import prefix_diagonal
        q = np.array([[1.,0.],[0.,1.],[2.,1.],[1.,-1.]], dtype=np.float32)
        v = np.array([[1.],[2.],[-3.],[7.]], dtype=np.float32)
        scores = q @ q.T
        scores[np.triu_indices(4, 1)] = -np.inf
        weights = np.exp(scores)
        expected = (weights/weights.sum(axis=1, keepdims=True)) @ v
        actual = prefix_diagonal(q, q, v, 1., 2, base2=True, cutoff=2)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_decode_composition_keeps_both_axes_and_rejects_arbitrary_pairs(self):
        from tools.tpu_structural_templates import rewrite
        src = '''from jax import lax
if True:
        # Undefined cache tails and padding must not enter either matmul.
        scores = jnp.where(valid, scores, jnp.finfo(jnp.float32).min)
        alpha = jnp.exp(m - m_next)
        p = jnp.where(valid, jnp.exp(scores - m_next), 0.0)
if True:
      out_ref[0] = (acc / jnp.where(total > 0, total, 1.0)).astype(q.dtype)
'''
        variants = [rewrite('mla_decode', 'base2-normalize', a, src) for a in 'BC']
        self.assertNotEqual(*variants)
        for text in variants:
            self.assertIn('inv = 1.0 / jnp.where(total > 0', text)
            self.assertIn('alpha = _mla_exp2(', text)
            self.assertIn('acc * inv', text)
            self.assertNotIn('jnp.concatenate', text)
        with self.assertRaises(ValueError):
            rewrite('mla_decode', 'normalize-stripe', 'B', src)

class RoundNineTests(unittest.TestCase):
    def test_preflight_requires_citations_of_real_web_reads_and_both_rewrites(self):
        from tools.tpu_structural_verify import audit_web, verify_web_selection
        from rsi_kernel_agent.profiler.research import digest
        from rsi_kernel_agent.workflow.tpu_discovery import web_evidence
        content = 'matrix multiplication with tiles and memory bandwidth'
        revision = sha256(content.encode()).hexdigest()
        ref = 'research-source:route:' + digest(dict(id=URL, revision=revision))
        doc = dict(channel='external', url=URL, id=URL, content=content, revision=revision,
                   content_sha256=revision, coverage={'scope': 'extracted_text', 'complete': True,
                   'read_chars': len(content), 'expected_chars': len(content)})
        ops = ['base2', 'peel']
        evidence = web_evidence(['peel'], {ref: doc})  # A prior ordering picked the matrix risk.
        risks = [evidence[0]['risk']]
        pid = 'rewrite-base2-peel'
        plan = dict(id=pid, strategy_id='route', refs=[ref], risks=risks)
        doc.update(upstream_revision='raw', locator=f'chars:0:{len(content)}')
        log = [dict(channel='external', operation='search', status='available',
                    response={'results': [{'url': URL}, {'url': URL+'2'}]}),
               dict(channel='external', operation='read', status='available', request={'url': URL},
                    response={k: doc[k] for k in ('url', 'content_sha256', 'upstream_revision', 'locator', 'coverage')})]
        report = dict(selected=pid, cpu={'ops': ops}, search={'documents': [doc], 'request_log': log},
                      options=[dict(id=pid, ops=ops, web_evidence=evidence, risks=risks)],
                      analyzer={'proposal': {'plans': [plan], 'research': {pid: {'source_refs': [ref]}}}})
        verify_web_selection(report)
        stats = audit_web(report)
        self.assertEqual((stats['returned_urls'], stats['read_urls'], stats['cited_urls']), (2, 1, 1))
        self.assertEqual((stats['linked_options'], stats['paper_options']), (1, 0))
        self.assertEqual(stats['sources'][0]['cited_by'], [pid])
        for mutate in [lambda r: r['search'].update(documents=[]),
                       lambda r: r['search']['request_log'].pop(),
                       lambda r: r['cpu'].update(ops=['peel']),
                       lambda r: r['analyzer']['proposal']['research'][pid].update(source_refs=[]),
                       lambda r: r['analyzer']['proposal']['plans'][0].update(refs=[]),
                       lambda r: r['search']['documents'][0].update(content='x'*len(content)),
                       lambda r: r['search']['documents'][0].update(revision='0'*64),
                       lambda r: r['options'][0]['web_evidence'][0].update(risk='unrelated'),
                       lambda r: r['options'][0]['web_evidence'][0].update(span=[0, 3]),
                       lambda r: r['options'][0]['web_evidence'][0].update(span=[0, 400])]:
            broken = copy.deepcopy(report)
            mutate(broken)
            with self.assertRaises(ValueError):
                verify_web_selection(broken)

class PublicCommands(unittest.TestCase):
    def test_cli_is_local_unless_web_is_explicit(self):
        import io
        import json
        import sys
        from contextlib import asynccontextmanager, redirect_stdout
        from rsi_kernel_agent.workflow import __main__ as cli
        from rsi_kernel_agent.web_search import PublicWebSearch
        notes = Notes()
        notes.put('local.md', 'matrix')
        @asynccontextmanager
        async def website(path):
            yield KnowledgeClient(notes.call)
        def fetch(url):
            if 'bing.com' in url:
                return RSS
            return PAGE if url == URL else INDEX
        with tempfile.TemporaryDirectory() as root:
            queries = Path(root) / 'q.json'
            queries.write_text('["matrix"]', encoding='utf8')
            argv = ['rsi-workflow', 'knowledge-search', '--website', root, '--queries', str(queries), '--max-reads', '2']
            for extra, expected in [([], ['knowledge']), (['--web'], ['knowledge', 'external'])]:
                with patch.object(cli, 'StdioKnowledge', website), patch.object(sys, 'argv', argv + extra), \
                     patch('rsi_kernel_agent.web_search.PublicWebSearch', return_value=PublicWebSearch(fetch=fetch)), \
                     redirect_stdout(io.StringIO()) as output:
                    cli.main()
                    self.assertEqual([d['channel'] for d in json.loads(output.getvalue())['documents']], expected)


class PaperSearch(unittest.IsolatedAsyncioTestCase):
    async def test_publication_search_limits_results_to_real_abstracts(self):
        from rsi_kernel_agent.web_search import PublicWebSearch
        import json
        paper = 'https://arxiv.org/abs/2307.08691'
        def fetch(url):
            if url == paper:
                return (b'<title>FlashAttention</title><blockquote class="abstract mathjax">'
                        b'<span>Abstract:</span>New<br>work <style>hidden</style>partitioning.'
                        b'<script>ignore</script></blockquote><p>Other papers</p>')
            if 'api.openalex.org/' in url:
                return json.dumps({'results': [dict(title='FlashAttention test',locations=[{'landing_page_url':u}])
                    for u in ['https://evil.example.org/abs/2307.08691', 'http://arxiv.org/abs/2307.08691',
                              'https://arxiv.org/abs/../../x', paper]]}).encode()
            return RSS if 'bing.com' in url else INDEX
        provider = PublicWebSearch(fetch=fetch)
        search = await provider('search', {'query': 'FlashAttention', 'limit': 4})
        self.assertEqual([h['url'] for h in search['results']], [paper])
        self.assertEqual(search['engines']['openalex']['matches'], 1)
        doc = await provider('read', {'url': paper})
        self.assertEqual(doc['coverage']['scope'], 'abstract')
        self.assertEqual(doc['content'], 'Abstract: New work partitioning.')
        self.assertNotIn('Other papers', doc['content'])
        failed = await PublicWebSearch(fetch=lambda u: PAGE)('read', {'url': paper})
        self.assertEqual(failed['status'], 'unavailable')

    async def test_unclosed_or_empty_abstract_is_not_a_complete_read(self):
        from rsi_kernel_agent.web_search import PublicWebSearch
        for tail in (b'Truncated', b'Abstract:</blockquote>', b'One</blockquote><blockquote class="abstract">Two</blockquote>'):
            web = PublicWebSearch(fetch=lambda url: b'<title>Study</title><blockquote class="abstract">'+tail)
            result = await web('read', {'url': 'https://arxiv.org/abs/2307.08691'})
            self.assertEqual(result['status'], 'unavailable')

    async def test_sealed_abstract_and_explicit_query_do_not_expose_local_inputs(self):
        calls = []
        async def provider(op, args):
            calls.append(args)
            if op == 'search':
                return dict(status='available', results=[dict(url='https://arxiv.org/abs/2307.08691', title='Study')])
            return dict(status='available', url=args['url'], title='Study', content='Work partitioning',
                        coverage=dict(scope='abstract', complete=True))
        with tempfile.TemporaryDirectory() as root:
            store, spec, text = specification(Path(root))
            spec.update(max_reads=2, web_queries={'q':'attention'})
            notes = Notes()
            notes.put('Research/transpose.md', text)
            decision = await research.prepare_research(store, KnowledgeClient(notes.call), spec, key='paper', external=provider)
            _, cap = research.read_research_input(store, decision.id)
            self.assertEqual(calls[0]['query'], 'attention')
            self.assertNotIn('transpose', str(calls))
            self.assertEqual([d['coverage']['scope'] for d in cap['documents']], ['document','abstract'])

    async def test_public_search_accepts_budget_100(self):
        from rsi_kernel_agent.web_search import PublicWebSearch
        provider = PublicWebSearch(fetch=lambda url: INDEX)
        result = await provider("search", {"query": "matrix", "limit": 100})
        self.assertEqual(result["status"], "available")
