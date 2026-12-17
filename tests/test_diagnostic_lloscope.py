"""Safety and evidence classification at the optional offline SDK boundary."""
from copy import deepcopy
from pathlib import Path
import importlib
import importlib.util
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from diagnostic_fixtures import dump, sdk_report
from rsi_kernel_agent.artifacts import ArtifactStore
from rsi_kernel_agent.contracts import ArtifactRef


class DiagnosticLloscopeTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('rsi_kernel_agent.profiler.lloscope_adapter')
        except ModuleNotFoundError:
            self.fail('Offline LLO adapter has not been implemented')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dump = dump(self.root / 'dump')
        self.artifacts = ArtifactStore(self.root / 'blobs')

    def inventory(self):
        return self.api.snapshot_dump(self.artifacts, self.dump)

    def test_inventory_preserves_raw_bytes_and_does_not_write_input(self):
        before = {p.name: p.read_bytes() for p in self.dump.iterdir()}
        inventory = self.inventory()
        self.assertIsNone(inventory['manifest_ref'])
        self.assertEqual({row['path']: self.artifacts.read(ArtifactRef(**row['artifact_ref']))
                          for row in inventory['files']}, before)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.dump.iterdir()})
        (self.dump / '1-demo-03-final_bundles.txt').write_bytes(b'new bytes')
        self.assertNotEqual(inventory['inventory_digest'], self.inventory()['inventory_digest'])

    def test_manifest_escape_and_hash_conflict_are_rejected(self):
        for name in ('../outside.txt', '/etc/hosts', 'C:/outside', 'a\\b', '//server/share'):
            (self.dump / 'manifest.json').write_text(json.dumps({'modules': {'main': {'opt_hlo_file': name}}}))
            with self.subTest(path=name), self.assertRaises(ValueError):
                self.inventory()
        (self.dump / 'manifest.json').write_text(json.dumps({'modules': {'main': {
            'listing_sha256': {'1-demo-03-final_bundles.txt': '0' * 64}}}}))
        with self.assertRaises(ValueError): self.inventory()

    def test_manifest_duplicate_keys_and_size_limit_rejected(self):
        (self.dump / 'manifest.json').write_bytes(b'{"modules":{},"modules":{}}')
        with self.assertRaises(ValueError): self.inventory()
        (self.dump / 'manifest.json').unlink()
        with patch.object(self.api, 'MAX_FILE_BYTES', 1), self.assertRaises(ValueError): self.inventory()
        with patch.object(self.api, 'MAX_FILES', 1), self.assertRaises(ValueError): self.inventory()

    def test_symlink_not_followed(self):
        external = self.root / 'external'
        external.write_text('private')
        try:
            (self.dump / 'link.txt').symlink_to(external)
        except OSError:
            self.skipTest('Platform does not permit symlink creation')
        with self.assertRaises(ValueError): self.inventory()

    def test_portable_path_rejects_case_collision(self):
        if os.name == 'nt':
            with self.assertRaises(ValueError): self.api._path('NUL.txt')
            with self.assertRaises(ValueError): self.api._path('trailing. ')
        else:
            (self.dump / 'A.txt').write_bytes(b'a')
            (self.dump / 'a.txt').write_bytes(b'b')
            with self.assertRaises(ValueError): self.inventory()

    @unittest.skipUnless(os.name == 'nt', 'Windows junction test')
    def test_windows_junction_is_rejected(self):
        import subprocess
        outside = self.root / 'outside'
        outside.mkdir()
        junction = self.dump / 'junction'
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(junction), str(outside)], check=True, capture_output=True)
        try:
            with self.assertRaises(ValueError): self.inventory()
        finally:
            junction.rmdir()

    def test_json_integer_keys_are_explicit_and_collision_is_rejected(self):
        self.assertEqual(self.api.sdk_json({1: {2: 3}}), {'1': {'2': 3}})
        for value in ({1: 2, '1': 3}, {True: 1}, {'x': float('nan')}):
            with self.subTest(value=value), self.assertRaises(ValueError): self.api.sdk_json(value)

    def test_static_missing_values_do_not_become_zero_or_measured(self):
        inventory = self.inventory()
        result = self.api.normalize_sdk_report(sdk_report(), inventory=inventory)
        unit = result['units'][0]
        self.assertEqual(unit['metrics']['listed_bundles']['value'], 1)
        self.assertEqual(unit['metrics']['listed_bundles']['evidence_kind'], 'code_fact')
        self.assertIsNone(unit['metrics']['flops']['value'])
        self.assertTrue(unit['metrics']['flops']['reason'])
        self.assertTrue(result['dump_directory'].startswith('artifact-tree:'))
        raw = sdk_report()
        raw['schema_version'] = 99
        with self.assertRaises(ValueError): self.api.normalize_sdk_report(raw, inventory=inventory)

    def test_diff_eligibility_does_not_upgrade_sdk_or_context(self):
        row = dict(status='exploratory', reason='No provenance', context_conflict=False,
                   before_ids=['1'], after_ids=['1'], before={'bundles': 1}, after={'bundles': 1},
                   deltas={'bundles': 0}, name='demo', folder='.')
        before = {'compile_context': {}, 'binding': {'context_id': 'context'}, 'producer': {'sdk_fingerprint': 'same'}}
        after = deepcopy(before)
        raw = {'rows': [row]}
        result = self.api.normalize_sdk_comparison(raw, before=before, after=after)
        self.assertFalse(result['rows'][0]['strict_static_eligible'])
        self.assertIsNone(result['rows'][0]['metrics']['bundles']['trusted_delta'])
        row['status'] = 'matched'
        after['binding']['context_id'] = 'different'
        self.assertFalse(self.api.normalize_sdk_comparison(raw, before=before, after=after)['rows'][0]['strict_static_eligible'])

    def test_sdk_absence_is_explicit_and_replay_normalization_needs_no_sdk(self):
        with patch.object(self.api, '_sdk', side_effect=ModuleNotFoundError('lloscope')):
            result = self.api.analyze_dump(self.artifacts, self.inventory())
        self.assertEqual(result['analysis']['status'], 'unavailable')
        self.assertIsNone(result['analysis']['summary_ref'])
        self.assertTrue(result['analysis']['reason'])

    def test_all_manifest_fingerprints_are_checked(self):
        name = '1-demo-03-final_bundles.txt'
        for manifest in (
            {'modules': {'main': {'opt_hlo_file': name, 'hlo_sha256': '0'*64}}},
            {'modules': {'main': {'companion_sha256': {name: {'schedule': '0'*64}}}}},
            {'diagnostics': {'main': [{'custom_call': 'demo', 'passes': {'final_bundles': name},
                                      'pass_sha256': {name: '0'*64}}]}},
            {'entry_inventory_file': '../outside.json'},
        ):
            (self.dump / 'manifest.json').write_text(json.dumps(manifest))
            with self.subTest(manifest=manifest), self.assertRaises(ValueError): self.inventory()

    def test_incomplete_roofline_does_not_publish_a_numeric_bound(self):
        raw = sdk_report()
        raw['units'][0]['roofline_vliw'] = {'status': 'unaligned', 'ideal_onchip_cycles': 2}
        summary = self.api.normalize_sdk_report(raw, inventory=self.inventory())
        self.assertIsNone(summary['units'][0]['metrics']['schedule_floor']['value'])

    def test_unknown_compile_context_cannot_be_strict_even_with_sdk_matched(self):
        raw = {'rows': [dict(status='matched', reason=None, before_ids=['1'], after_ids=['1'],
                            before={'bundles': 1}, after={'bundles': 1}, deltas={'bundles': 0})]}
        attempt = dict(binding={'context_id': 'context'}, compile_context={}, producer={'sdk_fingerprint': 'same'})
        self.assertFalse(self.api.normalize_sdk_comparison(raw, before=attempt, after=attempt)['rows'][0]['strict_static_eligible'])

    def test_same_observations_without_frozen_reports_cannot_be_strict(self):
        from diagnostic_fixtures import compile_context
        context = compile_context()
        context['compiler'].update(jax='v', jaxlib='v', libtpu='v')
        context['target']['topology'] = 'v6e:1x1'
        context['flags']['codegen_flags'] = []
        before = dict(binding={'context_id': 'c'}, compile_context=context, producer={'sdk_fingerprint': 'same'})
        after = deepcopy(before)
        after['compile_context']['basis'] = {'different': 'artifact locator only'}
        raw = {'rows': [dict(status='matched', reason=None, before_ids=['1'], after_ids=['2'],
                            before={'bundles': 2}, after={'bundles': 1}, deltas={'bundles': -1})]}
        result = self.api.normalize_sdk_comparison(raw, before=before, after=after)
        self.assertFalse(result['rows'][0]['strict_static_eligible'])
        self.assertIsNone(result['rows'][0]['metrics']['bundles']['trusted_delta'])

    def test_effective_input_scope_is_required_for_trusted_delta(self):
        from diagnostic_fixtures import compile_context
        context = compile_context()
        context['compiler'].update(jax='test', jaxlib='test', libtpu='test')
        context['target']['topology'] = 'v6e:1x1'
        context['flags']['codegen_flags'] = []
        report = sdk_report()
        report.update(compiler=context['compiler'], topology='v6e:1x1', provenance=dict(
            version=2, manifest_sha256='a'*64, workload={'kernel':'matmul','provider':'fixture'},
            mesh={'x':1}, inputs={'main':[{'shape':[1], 'dtype':'float32', 'sharding':'{replicated}'}]},
            hlo_inputs={'main':[{'shape':[1], 'dtype':'float32', 'sharding':'{replicated}'}]},
            trace_settings={'main':{}}, compile_settings={'XLA_FLAGS':[], 'LIBTPU_INIT_ARGS':[]}))
        unit = report['units'][0]
        unit.update(trace='main', call_site='main/demo', resource_rows=1, call_kind='tpu_custom_call',
                    compiler_flags=[], source={'op_name':'demo'},
                    evidence_files={role: role+'.txt' for role in ('bundles','schedule','resources','allocations')})
        values = dict(bundles=1, spills=None, loop_spills=None, vmem=None, stretch=None)
        raw = {'rows':[dict(name='demo', trace='main', folder='.', call_site='main/demo', status='matched',
            before_ids=['1'], after_ids=['1'], before=values, after=deepcopy(values),
            deltas={k:0 if v is not None else None for k,v in values.items()})]}
        scope = dict(case_id='small', shape=[2,3,4], dtype='float32', params=None,
                     input_signature=[dict(name='a',shape=[2,4],dtype='float32',layout='row-major')],
                     effective_lengths=[1], input_digest=None, complete=True)
        before = dict(binding={'context_id':'context'}, compile_context=context,
                      producer={'sdk_fingerprint':'same'}, report=report, input_scope=scope)
        positive = self.api.normalize_sdk_comparison(raw, before=before, after=deepcopy(before))
        self.assertTrue(positive['rows'][0]['strict_static_eligible'])
        for change in ('missing_row', 'split_ambiguous'):
            after = deepcopy(before)
            extra = deepcopy(after['report']['units'][0]); extra['compilation_id'] = '2'
            after['report']['units'].append(extra)
            left = deepcopy(after)
            forged = deepcopy(raw)
            if change == 'split_ambiguous':
                other = deepcopy(forged['rows'][0]); other.update(before_ids=['2'],after_ids=['2'])
                forged['rows'].append(other)
            with self.subTest(coverage=change), self.assertRaises(ValueError):
                self.api.normalize_sdk_comparison(forged,before=left,after=after)
        for change in ('implementation', 'provider_version', 'requested', 'requested_static', 'native', 'future_context_field'):
            after = deepcopy(before)
            after['report']['provenance'][change] = {'seed':42} if change == 'requested' else {'n':42} if change == 'requested_static' else 'different'
            with self.subTest(provenance=change), self.assertRaises(ValueError):
                self.api.normalize_sdk_comparison(raw, before=before, after=after)
        for change in ('lengths', 'shape', 'dtype', 'layout', 'unknown'):
            after = deepcopy(before)
            if change == 'lengths': after['input_scope']['effective_lengths'] = [3]
            if change == 'shape': after['input_scope']['shape'] = [9,3,4]
            if change == 'dtype': after['input_scope']['dtype'] = 'int8'
            if change == 'layout': after['input_scope']['input_signature'][0]['layout'] = 'column-major'
            if change == 'unknown': after['input_scope'] = None
            with self.subTest(change=change):
                result = self.api.normalize_sdk_comparison(raw, before=before, after=after)
                self.assertFalse(result['rows'][0]['strict_static_eligible'])
                self.assertIsNone(result['rows'][0]['metrics']['bundles']['trusted_delta'])

    def test_backend_plugins_refused_before_loading_plugin(self):
        from types import SimpleNamespace
        def plugin(): raise AssertionError('Plugin was executed')
        with patch.object(self.api.metadata, 'version', return_value='0.2.0'), \
             patch.object(self.api.metadata, 'entry_points', return_value=[SimpleNamespace(name='foreign', load=plugin)]):
            result = self.api.analyze_dump(self.artifacts, self.inventory())
        self.assertEqual(result['analysis']['status'], 'unsupported')
        self.assertIsNone(result['analysis']['raw_report_ref'])

    def test_sdk_parser_failure_is_not_an_empty_success(self):
        from types import SimpleNamespace
        def fail(*args, **kwargs): raise ValueError('Malformed synthetic listing')
        sdk = SimpleNamespace(load=fail, HardwareProfile=lambda name: name)
        with patch.object(self.api,'_sdk',return_value=(sdk,{})):
            result = self.api.analyze_dump(self.artifacts,self.inventory())
        self.assertEqual(result['analysis']['status'],'failed')
        self.assertIsNone(result['analysis']['raw_report_ref'])
        self.assertIsNone(result['analysis']['summary_ref'])
        self.assertIn('Malformed synthetic listing',result['analysis']['reason'])

    def test_unknown_sdk_version_is_explicit(self):
        with patch.object(self.api.metadata, 'version', return_value='99.0'):
            result = self.api.analyze_dump(self.artifacts, self.inventory())
        self.assertEqual(result['analysis']['status'], 'unsupported')

    def test_changes_during_snapshot_are_rejected(self):
        put = self.artifacts.put
        changed = False
        def mutate(data):
            nonlocal changed
            ref = put(data)
            if not changed:
                changed = True
                (self.dump / 'late.txt').write_bytes(b'late')
            return ref
        with patch.object(self.artifacts, 'put', side_effect=mutate), self.assertRaises(ValueError): self.inventory()

    def test_real_sdk_load_and_self_diff_remain_exploratory(self):
        if importlib.util.find_spec('lloscope') is None:
            self.skipTest('Optional installed SDK unavailable; real SDK acceptance is still required')
        inventory = self.inventory()
        with patch('subprocess.Popen', side_effect=AssertionError('No compiler/process')), \
             patch('socket.socket', side_effect=AssertionError('No network')):
            analysis = self.api.analyze_dump(self.artifacts, inventory)
            self.assertEqual(analysis['analysis']['status'], 'parsed')
            attempt = dict(dump_inventory=inventory, compile_context={}, binding={'context_id': 'context'}, **analysis)
            comparison = self.api.compare_dumps(self.artifacts, attempt, attempt)
        self.assertTrue(comparison['rows'])
        self.assertTrue(all(not row['strict_static_eligible'] for row in comparison['rows']))
        self.assertEqual(comparison['rows'][0]['status'], 'exploratory')
