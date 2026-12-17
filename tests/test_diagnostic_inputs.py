"""The new feature is opt-in and all diagnostics are frozen in the manifest."""
from copy import deepcopy
from pathlib import Path
from dataclasses import asdict
import tempfile
import unittest
from unittest.mock import patch
from diagnostic_fixtures import stored_fixture
from rsi_kernel_agent.contracts import ArtifactRef, Decision, canonical_json
from rsi_kernel_agent.profiler.inputs import AnalysisRequest, capture_inputs, load_manifest
from rsi_kernel_agent.profiler.tools import AnalysisTools
from rsi_kernel_agent.profiler.analyzer import Analyzer
from rsi_kernel_agent.workflow.diagnostics import capture_baseline_diagnostic


class DiagnosticInputTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store, spec = stored_fixture(Path(self.temp.name))
        self.marker = capture_baseline_diagnostic(self.store, spec, key='bundle')
        snapshot = self.store.create_snapshot('task', 'design')
        self.raw = dict(schema_version=2, request_id='request', task_id='task', workload_id='workload',
            strategies=[dict(strategy_id='A', parent_id='parent', context_id='context', snapshot_id=snapshot['id'],
                             run_id='run', source_artifact=spec['binding']['source_ref'],
                             config_artifact=spec['binding']['config_ref'], profile_ids=[], benchmark_ids=['evaluation'])],
            knowledge=[], environment=dict(design_round_id='round', design_batch_id='batch',
                 baseline_diagnostic=dict(schema_version=1, bundle_id=self.marker.id)),
            tool_versions=dict(route_progress='1', baseline_diagnostic='1'))

    async def capture(self, raw=None):
        return await capture_inputs(self.store, None, AnalysisRequest.from_dict(raw or self.raw))

    async def test_opt_in_adds_exact_diagnostic_reference_and_revision_seven(self):
        manifest = await self.capture()
        body = manifest.to_dict()
        self.assertEqual(body['format_revision'], 7)
        self.assertIn(self.marker.id, body['record_refs'])
        self.assertEqual(body['references']['diagnostic:A']['value']['binding']['parent_id'], 'parent')
        self.assertEqual(load_manifest(self.store, manifest.artifact_ref).to_dict(), body)
        packet = Analyzer(manifest, artifacts=self.store.artifacts).packet()
        self.assertIn('diagnostic', packet['tools'])
        result = AnalysisTools(body, self.store.artifacts).call('diagnostic', {'strategy_id': 'A', 'section': 'summary'})
        self.assertEqual(result['coverage']['baseline'], 'incomplete')

    async def test_old_requests_do_not_get_new_fields_or_tools(self):
        raw = deepcopy(self.raw)
        del raw['environment']['baseline_diagnostic']
        del raw['tool_versions']['baseline_diagnostic']
        manifest = await self.capture(raw)
        self.assertEqual(manifest.to_dict()['format_revision'], 6)
        self.assertNotIn('diagnostic:A', manifest.to_dict()['references'])
        self.assertNotIn('diagnostic', Analyzer(manifest).packet()['tools'])
        self.assertEqual(load_manifest(self.store, manifest.artifact_ref).to_dict(), manifest.to_dict())

    async def test_feature_pin_and_exact_run_must_agree(self):
        for change in ('feature', 'version', 'run', 'bundle'):
            raw = deepcopy(self.raw)
            if change == 'feature': del raw['tool_versions']['baseline_diagnostic']
            if change == 'version': raw['tool_versions']['baseline_diagnostic'] = '2'
            if change == 'run': raw['strategies'][0].update(run_id=None, benchmark_ids=[])
            if change == 'bundle': raw['environment']['baseline_diagnostic']['bundle_id'] = 'other'
            with self.subTest(change=change), self.assertRaises(ValueError): await self.capture(raw)

    async def test_manifest_revision_cannot_disagree_with_feature(self):
        body = (await self.capture()).to_dict()
        for revision in (6,8,True):
            changed = deepcopy(body); changed['format_revision'] = revision
            ref = self.store.artifacts.put(canonical_json(changed).encode())
            with self.subTest(revision=revision), self.assertRaises(ValueError): load_manifest(self.store,ref)
        del body['request']['tool_versions']['baseline_diagnostic']
        del body['request']['environment']['baseline_diagnostic']
        ref = self.store.artifacts.put(canonical_json(body).encode())
        with self.assertRaises(ValueError): load_manifest(self.store,ref)

    async def test_tampered_diagnostic_reference_is_rejected(self):
        body = (await self.capture()).to_dict()
        self.assertIn('diagnostic:A', body['references'])
        body['references']['diagnostic:A']['value']['coverage']['baseline'] = 'verified_existing_measurement'
        ref = self.store.artifacts.put(canonical_json(body).encode())
        with self.assertRaises(ValueError): load_manifest(self.store, ref)

    async def test_llo_evidence_artifact_closure_replays(self):
        import importlib.util
        if importlib.util.find_spec('lloscope') is None:
            self.skipTest('Installed optional SDK required')
        from diagnostic_fixtures import dump, compile_context
        from rsi_kernel_agent.workflow.diagnostics import import_compile_attempt, compare_compile_attempts, read_diagnostic
        spec = read_diagnostic(self.store, self.marker.id)
        bound = spec['binding']
        imported = import_compile_attempt(self.store, dict(schema_version=1, binding=bound,
            compile_context=compile_context(), hardware_profile=None), dump(Path(self.temp.name)/'dump'), key='llo')
        comparison = compare_compile_attempts(self.store, imported.id, imported.id, key='same')
        snap = self.store.create_snapshot('task', 'after-llo')
        from rsi_kernel_agent.workflow.diagnostics import _spec
        request = _spec(spec)
        request.update(snapshot_id=snap['id'], compile_attempt_ids=[imported.id], comparison_ids=[comparison.id])
        bundle = capture_baseline_diagnostic(self.store, request, key='llo-bundle')
        after = self.store.create_snapshot('task', 'after-bundle')
        raw = deepcopy(self.raw)
        raw['environment']['baseline_diagnostic']['bundle_id'] = bundle.id
        raw['strategies'][0]['snapshot_id'] = after['id']
        manifest = await self.capture(raw)
        self.assertIn('llo:A:' + imported.id, manifest.to_dict()['references'])
        self.assertEqual(load_manifest(self.store, manifest.artifact_ref).to_dict(), manifest.to_dict())

    async def test_tool_cannot_read_foreign_or_unpinned_data(self):
        tools = AnalysisTools((await self.capture()).to_dict(), self.store.artifacts)
        for arguments in ({'strategy_id': 'B', 'section': 'summary'},
                          {'strategy_id': 'A', 'section': 'llo', 'record_id': 'unknown'},
                          {'strategy_id': 'A', 'section': 'execute'}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError): tools.call('diagnostic', arguments)
