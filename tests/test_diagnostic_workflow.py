"""Opt-in design selection and new CLI operate only on local evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import inspect
from unittest.mock import patch
from diagnostic_fixtures import stored_fixture
from rsi_kernel_agent.contracts import Run
from rsi_kernel_agent.workflow.design import begin_design_round, route_manifest
from rsi_kernel_agent.workflow.diagnostics import capture_baseline_diagnostic
from rsi_kernel_agent.profiler.analyzer import Analyzer
from rsi_kernel_agent.profiler.inputs import load_manifest
from rsi_kernel_agent.profiler.outputs import publish_result
from rsi_kernel_agent.workflow.intake import _publication


class DiagnosticWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store, self.spec = stored_fixture(self.root)
        self.marker = capture_baseline_diagnostic(self.store, self.spec, key='diagnostic')
        self.assessments = {'A': dict(status='hypothesis', reason='Inspect partial diagnostic',
                                      hypothesis='Bounded model experiment', refs=[])}

    async def test_design_pins_diagnostic_run_not_latest(self):
        self.store.append(Run('latest-unmeasured', 'candidate', 'context'), 'latest-unmeasured')
        self.assertIn('diagnostics', inspect.signature(begin_design_round).parameters,
                      'Explicit diagnostic design binding is not implemented')
        batch = await begin_design_round(self.store, None, 'task', 'context', 'round', self.assessments,
                                         parents={'A': 'parent'}, diagnostics={'A': self.marker.id})
        manifest = route_manifest(self.store, batch.id, 'A')
        self.assertEqual(manifest.to_dict()['strategies']['A']['run']['id'], 'run')
        self.assertEqual(manifest.to_dict()['format_revision'], 7)
        self.assertEqual(load_manifest(self.store, manifest.artifact_ref).to_dict(), manifest.to_dict())
        self.assertEqual(self.store.run_state('latest-unmeasured')['execution_status'], 'not_run')
        self.assertIsNone(self.store.best('task', 'context'))
        with self.assertRaises(ValueError):
            await begin_design_round(self.store, None, 'task', 'context', 'round', self.assessments,
                                     parents={'A': 'parent'}, diagnostics={'A': 'different'})

    async def test_offline_diagnostic_analyzer_publication_replays(self):
        self.assertIn('diagnostics', inspect.signature(begin_design_round).parameters,
                      'Explicit diagnostic design binding is not implemented')
        import importlib.util
        if importlib.util.find_spec('lloscope') is None: self.skipTest('Installed SDK required for complete offline pipeline')
        from diagnostic_fixtures import dump, compile_context
        from rsi_kernel_agent.workflow.diagnostics import import_compile_attempt, compare_compile_attempts
        path = dump(self.root/'pipeline-dump')
        spec = dict(schema_version=1, binding=self.spec['binding'], compile_context=compile_context(), hardware_profile=None)
        attempts = [import_compile_attempt(self.store,spec,path,key=key) for key in ('left','right')]
        comparison = compare_compile_attempts(self.store, attempts[0].id, attempts[1].id, key='pipeline-diff')
        request = deepcopy(self.spec)
        request.update(snapshot_id=self.store.create_snapshot('task','pipeline-snapshot')['id'],
                       compile_attempt_ids=[attempts[0].id], comparison_ids=[comparison.id])
        bundle = capture_baseline_diagnostic(self.store,request,key='pipeline-bundle')
        batch = await begin_design_round(self.store, None, 'task', 'context', 'round', self.assessments,
                                         parents={'A': 'parent'}, diagnostics={'A': bundle.id})
        manifest = route_manifest(self.store, batch.id, 'A')
        self.assertEqual(manifest.to_dict()['references']['llo-diff:A:'+comparison.id]['value']['rows'][0]['status'], 'exploratory')
        analyzer = Analyzer(manifest, artifacts=self.store.artifacts)
        analyzer.advance({'tool_calls': [{'id': 'diagnostic-read', 'name': 'diagnostic',
                                         'arguments': {'strategy_id': 'A', 'section': 'summary'}}]})
        answer = dict(code_understanding=[dict(strategy_id='A', stages=['synthetic'], loops=['unknown'],
            movement=['unknown'], dependencies=['unknown'], layout_memory=['unknown'], synchronization=['unknown'],
            edge_cases=['unknown'], refs=['source:A'])], observations=[], hypotheses=[], plans=[],
            unknowns=['Complete compilation and timing evidence missing'],
            outcome=dict(status='needs_research', reason='Diagnostic is explicitly incomplete', refs=['diagnostic:A']))
        result = analyzer.advance({'final': answer})
        marker = publish_result(self.store, manifest, result, 'publication')
        saved, replay = _publication(self.store, marker)
        self.assertEqual(replay['plan_set']['plans'], [])
        self.assertEqual(saved['format_revision'], 7)
        self.assertEqual(self.store.run_state('run')['execution_status'], 'succeeded')
        self.assertIsNone(self.store.best('task', 'context'))

    async def test_capture_cli_does_not_create_remote_or_knowledge(self):
        from rsi_kernel_agent.workflow.__main__ import dispatch
        from rsi_kernel_agent.contracts import canonical_json
        path = self.root / 'capture.json'
        path.write_text(canonical_json(self.spec), encoding='utf-8')
        args = SimpleNamespace(command='diagnostic-capture', db=str(self.root/'store.sqlite3'),
            artifacts=str(self.root/'artifacts'), spec=str(path), key='via-cli')
        with patch('rsi_kernel_agent.workflow.__main__.StdioKnowledge', side_effect=AssertionError('No Knowledge')):
            try:
                result = await dispatch(args)
            except AttributeError:
                self.fail('Diagnostic command fell through into unrelated execution dispatch')
        self.assertEqual(result['details']['type'], 'baseline_diagnostic.v1')
        self.assertIsNone(self.store.best('task', 'context'))
