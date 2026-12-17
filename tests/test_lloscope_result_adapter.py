"""Result-bound offline analysis; fixtures are not TPU executions or cycle estimates."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import importlib.util
import json
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from diagnostic_fixtures import compile_context, dump, sdk_report, stored_fixture
from rsi_kernel_agent.contracts import ArtifactRef, Decision, Run, canonical_json
from rsi_kernel_agent.profiler import lloscope_adapter as llo
from rsi_kernel_agent.profiler.diagnostic_contracts import digest
from rsi_kernel_agent.workflow import diagnostics


def cycle_dump(path):
    path = dump(path)
    graph = b'{ lambda ; a:f32[1]. let b = add a a in (b,) }\n'
    (path / 'cycle-tool.jaxpr.txt').write_bytes(graph)
    record = dict(profile='fixture-profile', version='fixture-sdk', model='generic',
                  scope='global', hardware={'id': 'fixture'}, source='diagnostic trace',
                  bound_controls=[1], cycles=12.5, category_cycles={'compute': 8.0, 'dma': 9.0},
                  jaxpr='cycle-tool.jaxpr.txt', sha256=sha256(graph).hexdigest())
    manifest = {'modules': {'main': {'cycle_tool': record},
                            'other': {'cycle_tool': {'profile': 'fixture-profile', 'reason': 'unsupported grid'}}}}
    (path / 'manifest.json').write_text(canonical_json(manifest), encoding='utf-8')
    return path, record


class ResultLloscopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store, fixture = stored_fixture(self.root)
        self.spec = dict(schema_version=1, binding=fixture['binding'],
                         compile_context=compile_context(), hardware_profile=None)

    def installed(self, version=None):
        if importlib.util.find_spec('lloscope') is None:
            self.skipTest('Real optional LLOscope SDK not installed')
        if version and metadata.version('lloscope') != version:
            self.skipTest('Requires real LLOscope ' + version)

    def modern_sdk(self):
        self.installed()
        if metadata.version('lloscope') == '0.2.0':
            self.skipTest('LLOscope 0.2.0 predates the embedded Viewer and cycle provenance')

    def api(self):
        if importlib.util.find_spec('rsi_kernel_agent.workflow.llo_results') is None:
            self.fail('Result-to-LLOscope handoff is not implemented')
        from rsi_kernel_agent.workflow import llo_results
        return llo_results

    def test_new_sdk_import_archives_html_without_execution(self):
        self.modern_sdk()
        path = dump(self.root / 'dump')
        original = {p.name: p.read_bytes() for p in path.iterdir()}
        with patch('subprocess.Popen', side_effect=AssertionError('No compilation')), \
             patch('socket.socket', side_effect=AssertionError('No network')):
            marker = diagnostics.import_compile_attempt(self.store, self.spec, path, key='new-sdk')
        saved = diagnostics.read_compile_attempt(self.store, marker.id)
        self.assertEqual(saved['analysis']['status'], 'parsed')
        self.assertEqual(saved['producer']['adapter_revision'], '3')
        self.assertEqual(saved['producer']['sdk_version'], metadata.version('lloscope'))
        html = saved['analysis']['html']
        self.assertEqual(html['status'], 'available')
        self.assertEqual(html['viewer'], 'available')
        raw = self.store.artifacts.read(ArtifactRef(**html['artifact_ref'])).decode('utf-8')
        payload = json.loads(re.search(r'<script type="application/json" id="payload">(.*?)</script>', raw, re.S)[1])
        self.assertTrue(payload['viewer_document'])
        self.assertFalse(payload['viewer_issue'])
        self.assertTrue(payload['units'][0]['listing_lines'])
        self.assertTrue(any(f['path'].endswith('.js') for f in saved['producer']['sdk_files']))
        self.assertEqual(original, {p.name: p.read_bytes() for p in path.iterdir()})

    def test_legacy_archive_replays_with_changed_default_sdk(self):
        inventory = llo.snapshot_dump(self.store.artifacts, dump(self.root / 'legacy'))
        raw = sdk_report()
        summary = llo.normalize_sdk_report(raw, inventory=inventory)
        def put(value):
            return asdict(self.store.artifacts.put(canonical_json(value).encode()))
        producer = dict(kind='external_offline_dump', sdk_version='0.2.0', sdk_schema=3,
                        adapter_revision='1', sdk_files=[], sdk_fingerprint=digest([]),
                        python='3.12', hardware_profile=None)
        context = self.store.get('context')
        source, runtime = diagnostics._links(self.store, self.spec['binding'], context,
                                             self.spec['compile_context'], inventory)
        payload = dict(schema_version=1, binding=self.spec['binding'], dump_inventory=inventory,
                       compile_context=self.spec['compile_context'], producer=producer,
                       analysis=dict(status='parsed', raw_report_ref=put(raw), summary_ref=put(summary),
                                     cache_key=digest([inventory['inventory_digest'], producer]), reason=None),
                       source_link=source, runtime_link=runtime, issues=[])
        marker = Decision('legacy-archive', 'task', 'note', 'parent', 'Archived fixture',
                          dict(type='llo_compile_attempt.v1', schema_version=1,
                               request_digest=digest([self.spec, inventory, '0.2.0', 3, '1']), payload_ref=put(payload)))
        self.store.append(marker, marker.id)
        with patch.object(llo, 'SDK_VERSION', '0.3.1'), \
             patch.object(llo, '_sdk', side_effect=AssertionError('No SDK on replay')):
            try:
                restored = diagnostics.read_compile_attempt(self.store, marker.id)
            except ValueError as exc:
                self.fail('Legacy replay must use its archived adapter revision: ' + str(exc))
        self.assertEqual(restored, payload)
        with patch.object(llo, '_sdk', side_effect=AssertionError('Same import key must not reanalyze')):
            try:
                # Use the original marker's stable ID, as a real v1 import does.
                from rsi_kernel_agent.workflow.execution import stable_id
                retry_marker = Decision(stable_id('llo-import', 'task', 'legacy-key'), 'task', 'note', 'parent',
                                        marker.reason, marker.details)
                self.store.append(retry_marker, retry_marker.id)
                same = diagnostics.import_compile_attempt(self.store, self.spec, self.root / 'legacy', key='legacy-key')
            except ValueError as exc:
                self.fail('Unchanged legacy import key must remain idempotent: ' + str(exc))
        self.assertEqual(same.id, retry_marker.id)

    def test_revision_two_archive_retains_its_original_request_identity(self):
        from rsi_kernel_agent.workflow.execution import stable_id
        path = dump(self.root / 'revision-two')
        inventory = llo.snapshot_dump(self.store.artifacts, path, revision='2')
        raw = sdk_report()
        def put(value):
            return asdict(self.store.artifacts.put(canonical_json(value).encode()))
        producer = dict(kind='external_offline_dump', sdk_version='0.3.1', sdk_schema=3,
                        adapter_revision='2', sdk_files=[], sdk_fingerprint=digest([]),
                        python='3.12', hardware_profile=None)
        source, runtime = diagnostics._links(self.store, self.spec['binding'], self.store.get('context'),
                                             self.spec['compile_context'], inventory)
        payload = dict(schema_version=1, binding=self.spec['binding'], dump_inventory=inventory,
                       compile_context=self.spec['compile_context'], producer=producer,
                       analysis=dict(status='parsed', raw_report_ref=put(raw),
                                     summary_ref=put(llo.normalize_sdk_report(raw, inventory=inventory, revision='2')),
                                     cache_key=digest([inventory['inventory_digest'], producer]), reason=None,
                                     html=dict(status='unavailable', artifact_ref=None, viewer='unavailable',
                                               reason='Historical fixture did not retain HTML')),
                       source_link=source, runtime_link=runtime, issues=[])
        marker = Decision(stable_id('llo-import', 'task', 'revision-two'), 'task', 'note', 'parent',
                          'Archived revision-two fixture', dict(type='llo_compile_attempt.v1', schema_version=1,
                          request_digest=digest([self.spec, inventory, ['0.2.0', '0.3.1'], 3, '2']),
                          payload_ref=put(payload)))
        self.store.append(marker, marker.id)
        with patch.object(llo, '_sdk', side_effect=AssertionError('Archived imports must not use the installed SDK')):
            self.assertEqual(diagnostics.read_compile_attempt(self.store, marker.id), payload)
            self.assertEqual(diagnostics.import_compile_attempt(self.store, self.spec, path, key='revision-two'), marker)
            (path / '1-demo-03-final_bundles.txt').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                diagnostics.import_compile_attempt(self.store, self.spec, path, key='revision-two')

    def test_cycle_jaxpr_escape_or_hash_mismatch_is_rejected(self):
        path, record = cycle_dump(self.root / 'cycle')
        for changed in ({'jaxpr': '../outside.txt'}, {'sha256': '0' * 64}, {'jaxpr': 'missing.txt'}):
            (path / 'manifest.json').write_text(canonical_json({'modules': {'main': {'cycle_tool': {**record, **changed}}}}), encoding='utf-8')
            with self.subTest(change=changed), self.assertRaises(ValueError):
                llo.snapshot_dump(self.store.artifacts, path)

    def test_archived_cycles_remain_entry_models_not_unit_timings(self):
        self.modern_sdk()
        path, record = cycle_dump(self.root / 'cycle')
        with patch('subprocess.Popen', side_effect=AssertionError('No compiler')), \
             patch('socket.socket', side_effect=AssertionError('No network')):
            marker = diagnostics.import_compile_attempt(self.store, self.spec, path, key='cycles')
        saved = diagnostics.read_compile_attempt(self.store, marker.id)
        self.assertEqual(saved['analysis']['status'], 'parsed')
        summary = diagnostics._json(self.store, saved['analysis']['summary_ref'])
        self.assertIn('entry_cycle_models', summary)
        model = summary['entry_cycle_models']['main']
        self.assertEqual(model['cycles']['value'], 12.5)
        self.assertEqual(model['cycles']['evidence_kind'], 'model_predicted')
        self.assertEqual(model['cycles']['scope']['kind'], 'whole_entry')
        self.assertEqual(model['category_cycles'], {'compute': 8.0, 'dma': 9.0})
        self.assertIsNone(summary['entry_cycle_models']['other']['cycles']['value'])
        self.assertIn('unsupported grid', summary['entry_cycle_models']['other']['cycles']['reason'])
        self.assertIsNone(summary['units'][0]['metrics']['estimated_cycles']['value'])
        self.assertEqual(saved['runtime_link']['status'], 'unverified')
        self.assertNotIn('cycle_analyzer.sdk', __import__('sys').modules)

    def test_cycle_diagnostic_change_does_not_break_static_diff(self):
        self.modern_sdk()
        from diagnostic_fixtures import full_dump, complete_compile_context
        attempts = []
        bound = deepcopy(self.spec['binding'])
        specialization = dict(case_id='small', shape=[2, 3, 4], dtype='float32', lengths=[1],
                              input_arrays=[dict(name='a', shape=[1], dtype='float32', layout='row-major')])
        bound['specialization_ref'] = asdict(self.store.artifacts.put(canonical_json(specialization).encode()))
        spec = dict(self.spec, binding=bound, compile_context=complete_compile_context(self.store))
        for index, estimate in enumerate((12.5, 25.0)):
            path = full_dump(self.root / ('diff-' + str(index)))
            manifest = json.loads((path / 'manifest.json').read_bytes())
            graph = b'archived synthetic diagnostic graph\n'
            (path / 'cycle-tool.jaxpr.txt').write_bytes(graph)
            manifest['modules']['main']['cycle_tool'] = dict(cycles=estimate, model='generic',
                profile='fixture-profile', version='fixture-sdk', source='diagnostic trace',
                jaxpr='cycle-tool.jaxpr.txt', sha256=sha256(graph).hexdigest())
            (path / 'manifest.json').write_text(canonical_json(manifest), encoding='utf-8')
            attempts.append(diagnostics.import_compile_attempt(self.store, spec, path, key='model-' + str(index)))
        try:
            marker = diagnostics.compare_compile_attempts(self.store, *(a.id for a in attempts), key='static-only')
        except ValueError as exc:
            self.fail('Independent model diagnostics must not break an otherwise valid static comparison: ' + str(exc))
        compared = diagnostics.read_comparison(self.store, marker.id)
        self.assertEqual(compared['rows'][0]['status'], 'matched')
        self.assertEqual(compared['rows'][0]['metrics']['bundles']['trusted_delta'], 0)
        self.assertNotIn('cycles', compared['rows'][0]['metrics'])

    def test_cycle_values_must_match_archived_manifest_on_replay(self):
        self.modern_sdk()
        path, record = cycle_dump(self.root / 'cycle')
        marker = diagnostics.import_compile_attempt(self.store, self.spec, path, key='original')
        payload = diagnostics.read_compile_attempt(self.store, marker.id)
        raw = diagnostics._json(self.store, payload['analysis']['raw_report_ref'])
        raw['provenance']['cycle_tool']['main']['cycles'] = 999.0
        payload['analysis']['raw_report_ref'] = asdict(self.store.artifacts.put(canonical_json(raw).encode()))
        summary = llo.normalize_sdk_report(raw, inventory=payload['dump_inventory'], revision='2')
        payload['analysis']['summary_ref'] = asdict(self.store.artifacts.put(canonical_json(summary).encode()))
        forged = Decision('forged-cycle', 'task', 'note', 'parent', 'Untrusted modified model',
                          {**marker.details, 'payload_ref': asdict(self.store.artifacts.put(canonical_json(payload).encode()))})
        self.store.append(forged, forged.id)
        with self.assertRaises(ValueError):
            diagnostics.read_compile_attempt(self.store, forged.id)

    def test_rendered_html_tampering_is_rejected_on_replay(self):
        self.modern_sdk()
        marker = diagnostics.import_compile_attempt(self.store, self.spec, dump(self.root / 'dump'), key='html')
        payload = diagnostics.read_compile_attempt(self.store, marker.id)
        ref = ArtifactRef(**payload['analysis']['html']['artifact_ref'])
        self.store.artifacts.path_for(ref).write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            diagnostics.read_compile_attempt(self.store, marker.id)

    def test_html_failure_keeps_json_analysis(self):
        self.modern_sdk()
        with patch('lloscope.render.html.render_scan_html', side_effect=RuntimeError('fixture rendering failure')):
            marker = diagnostics.import_compile_attempt(self.store, self.spec, dump(self.root / 'dump'), key='html-failure')
        saved = diagnostics.read_compile_attempt(self.store, marker.id)
        self.assertEqual(saved['analysis']['status'], 'parsed')
        self.assertIn('html', saved['analysis'])
        self.assertEqual(saved['analysis']['html']['status'], 'failed')
        self.assertIsNone(saved['analysis']['html']['artifact_ref'])
        self.assertIn('fixture rendering failure', saved['analysis']['html']['reason'])
        self.assertTrue(saved['analysis']['raw_report_ref'])

    def test_old_sdk_retains_static_analysis_and_manifest_cycle_records(self):
        self.installed('0.2.0')
        path, record = cycle_dump(self.root / 'cycle-old-sdk')
        marker = diagnostics.import_compile_attempt(self.store, self.spec, path, key='old-sdk-cycles')
        saved = diagnostics.read_compile_attempt(self.store, marker.id)
        self.assertEqual(saved['analysis']['status'], 'parsed')
        raw = diagnostics._json(self.store, saved['analysis']['raw_report_ref'])
        self.assertNotIn('cycle_tool', raw['provenance'])
        summary = diagnostics._json(self.store, saved['analysis']['summary_ref'])
        self.assertEqual(summary['units'][0]['metrics']['listed_bundles']['value'], 1)
        self.assertEqual(summary['entry_cycle_models']['main']['cycles']['value'], 12.5)
        self.assertEqual(summary['entry_cycle_models']['main']['cycles']['evidence_kind'], 'model_predicted')
        self.assertIsNone(summary['entry_cycle_models']['other']['cycles']['value'])
        self.assertEqual(saved['analysis']['html']['status'], 'available')
        with patch.object(llo, '_sdk', side_effect=AssertionError('Cold replay must not use SDK')):
            self.assertEqual(diagnostics.read_compile_attempt(self.store, marker.id), saved)

    def test_legacy_retry_preserves_opaque_cycle_metadata_but_checks_bytes(self):
        from rsi_kernel_agent.workflow.execution import stable_id
        path, record = cycle_dump(self.root / 'opaque-cycle')
        del record['sha256']
        (path / 'manifest.json').write_text(canonical_json({'modules': {'main': {'cycle_tool': record}}}), encoding='utf-8')
        # The old import format treated cycle_tool as opaque. Construct that
        # archived envelope without weakening the current snapshot validator.
        roles = {'1-demo-03-final_bundles.txt': 'bundles',
                 '1-demo-02-schedule-analysis_final_bundles.txt': 'schedule',
                 'cycle-tool.jaxpr.txt': 'other', 'manifest.json': 'manifest'}
        files = [dict(path=p.name, role=roles[p.name], artifact_ref=asdict(self.store.artifacts.put(p.read_bytes())))
                 for p in sorted(path.iterdir())]
        inventory = dict(manifest_ref=next(r['artifact_ref'] for r in files if r['path'] == 'manifest.json'), files=files)
        inventory['inventory_digest'] = digest(inventory)
        source, runtime = diagnostics._links(self.store, self.spec['binding'], self.store.get('context'),
                                             self.spec['compile_context'], inventory)
        payload = dict(schema_version=1, binding=self.spec['binding'], dump_inventory=inventory,
                       compile_context=self.spec['compile_context'],
                       producer=dict(kind='external_offline_dump', sdk_version=None, sdk_schema=None,
                                     adapter_revision='1', sdk_files=[], sdk_fingerprint=None,
                                     python='3.12', hardware_profile=None),
                       analysis=dict(status='unavailable', raw_report_ref=None, summary_ref=None,
                                     cache_key=None, reason='Old import without optional SDK'),
                       source_link=source, runtime_link=runtime, issues=[])
        marker = Decision(stable_id('llo-import', 'task', 'legacy-opaque'), 'task', 'note', 'parent', 'Legacy fixture',
                          dict(type='llo_compile_attempt.v1', schema_version=1,
                               request_digest=digest([self.spec, inventory, '0.2.0', 3, '1']),
                               payload_ref=asdict(self.store.artifacts.put(canonical_json(payload).encode()))))
        self.store.append(marker, marker.id)
        self.assertEqual(diagnostics.read_compile_attempt(self.store, marker.id), payload)
        with patch.object(llo, '_sdk', side_effect=AssertionError('Retry must not reanalyze')):
            try:
                retried = diagnostics.import_compile_attempt(self.store, self.spec, path, key='legacy-opaque')
            except ValueError as exc:
                self.fail('Unchanged revision-1 dump must use its original validation: ' + str(exc))
            self.assertEqual(retried, marker)
            with self.assertRaises(ValueError):
                diagnostics.import_compile_attempt(self.store, self.spec, path, key='new-opaque')
            (path / 'cycle-tool.jaxpr.txt').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                diagnostics.import_compile_attempt(self.store, self.spec, path, key='legacy-opaque')

    def test_manifest_placeholder_is_not_parsed_llo(self):
        self.modern_sdk()
        path = self.root / 'manifest-only'
        path.mkdir()
        (path / 'manifest.json').write_text(canonical_json({'lloscope': {'version': 2}, 'modules': {'main': {}}}), encoding='utf-8')
        marker = diagnostics.import_compile_attempt(self.store, self.spec, path, key='placeholder')
        saved = diagnostics.read_compile_attempt(self.store, marker.id)
        self.assertEqual(saved['analysis']['status'], 'failed')
        self.assertIsNone(saved['analysis']['raw_report_ref'])
        self.assertEqual(saved['analysis']['html']['status'], 'unavailable')
        self.assertEqual(saved['analysis']['html']['viewer'], 'unavailable')

    def test_real_llo_plus_missing_trace_keeps_partial_report(self):
        self.modern_sdk()
        path = dump(self.root / 'mixed')
        (path / 'manifest.json').write_text(canonical_json({'lloscope': {'version': 2}, 'modules': {'missing': {}}}), encoding='utf-8')
        marker = diagnostics.import_compile_attempt(self.store, self.spec, path, key='mixed')
        saved = diagnostics.read_compile_attempt(self.store, marker.id)
        self.assertEqual(saved['analysis']['status'], 'parsed')
        summary = diagnostics._json(self.store, saved['analysis']['summary_ref'])
        self.assertEqual(summary['coverage'], 'partial')
        self.assertTrue(any(u['metrics']['listed_bundles']['value'] == 1 for u in summary['units']))
        self.assertTrue(any(u['locator']['name'] == '<trace>' for u in summary['units']))

    def test_hlo_only_does_not_count_as_llo_analysis(self):
        self.installed()
        path = self.root / 'hlo-only'
        path.mkdir()
        (path / 'program.hlo').write_text('HloModule no_llo', encoding='utf-8')
        marker = diagnostics.import_compile_attempt(self.store, self.spec, path, key='no-llo')
        saved = diagnostics.read_compile_attempt(self.store, marker.id)
        self.assertEqual(saved['analysis']['status'], 'failed')
        self.assertIsNone(saved['analysis']['raw_report_ref'])

    def result(self):
        value = Decision('existing-result', 'task', 'note', 'run', 'Saved synthetic result',
                         dict(type='workflow_result.v1', job_id='fixture-job', cancelled=False,
                              result=dict(run_id='run', candidate_id='candidate', evaluation_id='evaluation',
                                          provenance='synthetic', latency_ms=10, classification='success')))
        self.store.append(value, value.id)
        return value

    def test_result_handoff_and_export_replay_without_sdk(self):
        self.modern_sdk()
        api = self.api()
        result = self.result()
        before = self.store.run_state('run'), self.store.best('task', 'context')
        path = dump(self.root / 'dump')
        marker = api.import_result_llo(self.store, result.id, self.spec, path, key='result-llo')
        self.assertEqual(marker, api.import_result_llo(self.store, result.id, self.spec, path, key='result-llo'))
        linked = api.read_result_llo(self.store, marker.id)
        self.assertEqual(linked['result_id'], result.id)
        self.assertEqual(linked['binding']['run_id'], 'run')
        self.assertEqual(result, self.store.get(result.id))
        self.assertEqual(before, (self.store.run_state('run'), self.store.best('task', 'context')))
        self.assertEqual(len([r for r in self.store.history('task') if type(r) is Run]), 1)
        shutil.rmtree(path)
        with patch.object(llo, '_sdk', side_effect=AssertionError('No SDK on replay')):
            self.assertEqual(api.read_result_llo(self.store, marker.id), linked)
            files = api.export_compile_attempt(self.store, linked['compile_attempt_id'], self.root / 'export')
        self.assertEqual(set(files), {'import.json', 'evidence.json', 'summary.json', 'report.html'})
        self.assertIn('viewer_document', (self.root / 'export/report.html').read_text(encoding='utf-8'))
        with self.assertRaises(FileExistsError):
            api.export_compile_attempt(self.store, linked['compile_attempt_id'], self.root / 'export')

    def test_wrong_result_binding_is_rejected_before_import(self):
        api = self.api()
        result = self.result()
        changed = deepcopy(self.spec)
        changed['binding']['run_id'] = None
        before = len(self.store.history('task'))
        with self.assertRaises(ValueError):
            api.import_result_llo(self.store, result.id, changed, dump(self.root / 'dump'), key='wrong')
        self.assertEqual(len(self.store.history('task')), before)

    def test_cli_result_import_and_cold_export(self):
        self.modern_sdk()
        import os
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[1]
        result = self.result()
        path = dump(self.root / 'dump')
        spec_path = self.root / 'spec.json'
        spec_path.write_text(canonical_json(self.spec), encoding='utf-8')
        env = dict(os.environ, PYTHONPATH=str(root / 'src'), PYTHONUTF8='1')
        command = [sys.executable, '-B', '-m', 'rsi_kernel_agent.workflow',
                   '--db', str(self.root / 'store.sqlite3'), '--artifacts', str(self.root / 'artifacts')]
        done = subprocess.run(command + ['llo-import', '--result', result.id, '--spec', str(spec_path),
            '--dump', str(path), '--key', 'cli', '--output-dir', str(self.root / 'cli-report')],
            cwd=self.root, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        response = json.loads(done.stdout)
        link = self.api().read_result_llo(self.store, response['marker']['id'])
        self.assertEqual(response['analysis']['status'], 'parsed')
        self.assertTrue((self.root / 'cli-report/report.html').is_file())
        shutil.rmtree(path)
        done = subprocess.run(command + ['llo-export', '--attempt', link['compile_attempt_id'],
            '--output-dir', str(self.root / 'cold-report')], cwd=self.root, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.root / 'cold-report/report.html').read_bytes(),
                         (self.root / 'cli-report/report.html').read_bytes())

    def test_export_unavailable_analysis_keeps_status_and_dump_inventory(self):
        api = self.api()
        with patch.object(llo, '_sdk', side_effect=ModuleNotFoundError('lloscope')):
            marker = diagnostics.import_compile_attempt(self.store, self.spec, dump(self.root / 'dump'), key='unavailable')
        files = api.export_compile_attempt(self.store, marker.id, self.root / 'export')
        self.assertEqual(set(files), {'import.json'})
        saved = json.loads((self.root / 'export/import.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['analysis']['status'], 'unavailable')
        self.assertTrue(saved['dump_inventory']['files'])
