"""Frozen research captures, opt-in replay and evidence boundaries."""
from copy import deepcopy
from dataclasses import asdict
import importlib.util
from pathlib import Path
import tempfile
import unittest

from research_fixtures import specification
from test_knowledge import Notes
from rsi_kernel_agent.contracts import canonical_json
from rsi_kernel_agent.knowledge import KnowledgeClient
from rsi_kernel_agent.profiler.inputs import AnalysisRequest, capture_inputs, load_manifest
from rsi_kernel_agent.profiler.tools import AnalysisTools


class ResearchInputTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('rsi_kernel_agent.workflow.research'),
                             'Offline research input bridge is not implemented')
        from rsi_kernel_agent.workflow import research
        self.api = research
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store, self.spec, text = specification(Path(self.temp.name))
        self.notes = Notes()
        self.notes.put('Research/transpose.md', text)
        self.client = KnowledgeClient(self.notes.call)

    async def prepare(self, spec=None, key='first', client=True):
        return await self.api.prepare_research(self.store, self.client if client else None,
                                              self.spec if spec is None else spec, key=key)

    async def test_complete_raw_source_is_not_a_method_and_replays_without_notes(self):
        marker = await self.prepare()
        manifest = self.api.research_manifest(self.store, marker.id)
        data = manifest.to_dict()
        self.assertEqual(data['format_revision'], 8)
        refs = [key for key, row in data['references'].items() if row['kind'] == 'ResearchSource']
        self.assertEqual(len(refs), 1)
        self.assertEqual(data['knowledge'], {})
        tools = AnalysisTools(data, self.store.artifacts)
        source = tools.call('research', dict(strategy_id='A', section='source', ref=refs[0]))
        self.assertEqual(source['document']['id'], 'Research/transpose.md')
        self.assertEqual(source['document']['content'], self.notes.notes['Research/transpose.md']['content'])
        self.notes.notes.clear()
        self.assertEqual(load_manifest(self.store, manifest.artifact_ref).to_dict(), data)
        self.assertEqual(self.notes.writes, 0)

    async def test_wrong_case_or_parent_rejected_before_search(self):
        for name in ('case', 'parent'):
            spec = deepcopy(self.spec)
            if name == 'case': spec['case_id'] = 'other'
            else: spec['analysis_request']['strategies'][0]['parent_id'] = 'anchor'
            with self.subTest(name=name), self.assertRaises(ValueError): await self.prepare(spec, key=name)
        self.assertEqual(self.notes.writes, 0)

    async def test_unread_candidates_never_get_source_references(self):
        self.notes.put('Research/transpose-2.md', 'Another transpose example')
        marker = await self.prepare()
        data = self.api.research_manifest(self.store, marker.id).to_dict()
        sources = [r for r in data['references'].values() if r['kind'] == 'ResearchSource']
        self.assertEqual(len(sources), 1)
        retrieval = data['references']['research-retrieval:A']['value']
        self.assertEqual(len(retrieval['candidates']), 2)
        self.assertEqual(len(retrieval['documents']), 1)

    async def test_no_transport_keeps_unknown_and_is_not_repaired_on_replay(self):
        marker = await self.prepare(client=False)
        manifest = self.api.research_manifest(self.store, marker.id)
        retrieval = manifest.to_dict()['references']['research-retrieval:A']['value']
        self.assertEqual(retrieval['availability']['knowledge'], 'unavailable')
        self.assertEqual(retrieval['documents'], [])
        self.assertEqual(load_manifest(self.store, manifest.artifact_ref).to_dict(), manifest.to_dict())

    async def test_manifest_tampering_and_feature_downgrade_are_rejected(self):
        marker = await self.prepare()
        data = self.api.research_manifest(self.store, marker.id).to_dict()
        source = next(k for k,v in data['references'].items() if v['kind'] == 'ResearchSource')
        for change in ('body', 'feature', 'revision'):
            altered = deepcopy(data)
            if change == 'body': altered['references'][source]['value']['document']['content'] = 'forged'
            elif change == 'feature': del altered['request']['tool_versions']['offline_research']
            else: altered['format_revision'] = 7
            ref = self.store.artifacts.put(canonical_json(altered).encode())
            with self.subTest(change=change), self.assertRaises(ValueError): load_manifest(self.store, ref)

    async def test_retry_is_idempotent_and_changed_inputs_require_new_key(self):
        first = await self.prepare()
        self.notes.notes.clear()
        again = await self.prepare()
        self.assertEqual(first, again)
        altered = deepcopy(self.spec); altered['problem']['expression'] = 'other expression'
        with self.assertRaises(ValueError): await self.prepare(altered)

    async def test_old_request_keeps_revision_seven_without_research_tools(self):
        manifest = await capture_inputs(self.store, None, AnalysisRequest.from_dict(self.spec['analysis_request']))
        self.assertEqual(manifest.to_dict()['format_revision'], 7)
        self.assertNotIn('research', AnalysisTools(manifest.to_dict()).help())
        self.assertEqual(load_manifest(self.store, manifest.artifact_ref).to_dict(), manifest.to_dict())

    async def test_problem_descriptor_conflict_with_workload_is_rejected(self):
        from rsi_kernel_agent.contracts import Workload, EvaluationContext
        from rsi_kernel_agent.workflow.diagnostics import capture_baseline_diagnostic, read_diagnostic, _spec
        workload=Workload('matrix-workload','task',{'cases':[{'id':'small','inputs':[
            {'name':'A','shape':[2,4],'dtype':'float64'}, {'name':'B','shape':[4,3],'dtype':'float64'}],
            'outputs':[{'name':'O','shape':[2,3],'dtype':'float64'}]}]})
        self.store.append(workload,workload.id)
        context=EvaluationContext('matrix-context','task',workload.id,{'device':'synthetic'},{'scope':'test'},'synthetic')
        self.store.append(context,context.id)
        diag=read_diagnostic(self.store,self.spec['analysis_request']['environment']['baseline_diagnostic']['bundle_id'])
        spec=_spec(diag); spec['binding'].update(workload_id=workload.id,context_id=context.id,run_id=None)
        spec.update(evaluation_id=None,snapshot_id=self.store.create_snapshot('task','matrix-base')['id'])
        marker=capture_baseline_diagnostic(self.store,spec,key='matrix-diagnostic')
        changed=deepcopy(self.spec)
        raw=changed['analysis_request']; raw['workload_id']=workload.id
        raw['strategies'][0].update(context_id=context.id,run_id=None,benchmark_ids=[],
            snapshot_id=self.store.create_snapshot('task','matrix-design')['id'])
        raw['environment']['baseline_diagnostic']['bundle_id']=marker.id
        changed['problem']['inputs'][0]['shape']=[200,4]
        with self.assertRaises(ValueError): await self.prepare(changed,key='bad-dimensions')

    async def test_new_tool_rejects_unpinned_foreign_and_execute_requests(self):
        marker = await self.prepare()
        tools = AnalysisTools(self.api.research_manifest(self.store, marker.id).to_dict(), self.store.artifacts)
        for args in (dict(strategy_id='B',section='summary'), dict(strategy_id='A',section='source',ref='missing'),
                     dict(strategy_id='A',section='execute')):
            with self.subTest(args=args), self.assertRaises(ValueError): tools.call('research', args)
