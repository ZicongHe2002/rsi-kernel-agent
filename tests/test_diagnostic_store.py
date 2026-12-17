"""Snapshots and exact parents constrain offline diagnostics without promoting runs."""
from copy import deepcopy
from pathlib import Path
from dataclasses import asdict
import importlib
import tempfile
import unittest
from unittest.mock import patch
from diagnostic_fixtures import stored_fixture, dump, compile_context
from rsi_kernel_agent.contracts import (ArtifactRef, Candidate, Decision, EvaluationBundle, ParentCandidate,
                                        Run, RunEvent, canonical_json)


class DiagnosticStoreTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('rsi_kernel_agent.workflow.diagnostics')
        except ModuleNotFoundError:
            self.fail('Diagnostic store integration has not been implemented')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store, self.spec = stored_fixture(self.root)

    def capture(self, spec=None, key='bundle'):
        return self.api.capture_baseline_diagnostic(self.store, spec or self.spec, key=key)

    def test_idempotent_marker_does_not_promote(self):
        before = self.store.best('task', 'context'), self.store.run_state('run')
        marker = self.capture()
        self.assertEqual(marker, self.capture())
        body = self.api.read_diagnostic(self.store, marker.id)
        self.assertEqual(body['binding']['parent_id'], 'parent')
        self.assertEqual(body['runtime']['availability'], 'incomplete')
        self.assertIn('receipts', ' '.join(body['runtime']['reasons']).lower())
        self.assertEqual(before, (self.store.best('task', 'context'), self.store.run_state('run')))
        changed = deepcopy(self.spec)
        changed['evaluation_id'] = None
        with self.assertRaises(ValueError): self.capture(changed)

    def test_wrong_identity_context_and_ancestor_rejected(self):
        for key, value in [('parent_id', 'anchor'), ('context_id', 'missing'), ('case_id', 'other'),
                           ('candidate_id', None), ('task_id', 'other')]:
            changed = deepcopy(self.spec)
            changed['binding'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): self.capture(changed, key=key)
        changed = deepcopy(self.spec)
        changed['binding']['candidate_identity']['build_digest'] = '0' * 64
        with self.assertRaises(ValueError): self.capture(changed, key='build')

    def test_late_records_cannot_enter_snapshot(self):
        self.store.append(EvaluationBundle('late', 'run', 'passed', 'valid', 10, True, ('timing',)), 'late')
        changed = deepcopy(self.spec)
        changed['evaluation_id'] = 'late'
        with self.assertRaises(ValueError): self.capture(changed)
        marker = self.capture()
        self.store.append(Decision('late-note', 'task', 'note', 'run', 'Later data'), 'late-note')
        body = self.api.read_diagnostic(self.store, marker.id)
        self.assertNotIn('late-note', body['record_digests'])

    def test_frozen_running_state_not_upgraded_by_success(self):
        self.store.append(Run('later-run', 'candidate', 'context'), 'later-run')
        event = RunEvent('later-start', 'later-run', 'running', 'active', 'synthetic')
        self.store.transition(event, None, event.id)
        snapshot = self.store.create_snapshot('task', 'running-snapshot')
        changed = deepcopy(self.spec)
        changed.update(snapshot_id=snapshot['id'], evaluation_id=None)
        changed['binding']['run_id'] = 'later-run'
        marker = self.capture(changed)
        original = self.api.read_diagnostic(self.store, marker.id)
        done = RunEvent('later-done', 'later-run', 'succeeded', 'finished', 'synthetic')
        self.store.transition(done, event.id, done.id)
        self.assertEqual(self.api.read_diagnostic(self.store, marker.id), original)
        self.assertNotEqual(original['runtime']['availability'], 'verified_existing_measurement')

    def test_failed_run_or_correctness_cannot_be_a_verified_baseline(self):
        from rsi_kernel_agent.contracts import Evidence
        for reason in ('run_failed','correctness_failed','unconfirmed','predicted'):
            run = Run('run-'+reason,'candidate','context')
            self.store.append(run,run.id)
            start = RunEvent(reason+'-start',run.id,'running','active','local fixture')
            self.store.transition(start,None,start.id)
            end = RunEvent(reason+'-end',run.id,'failed' if reason == 'run_failed' else 'succeeded','finished','local fixture')
            self.store.transition(end,start.id,end.id)
            ref = self.store.artifacts.put(canonical_json({'fixture':reason}).encode())
            evidence = Evidence('timing-'+reason,run.id,'model_predicted' if reason == 'predicted' else 'measured_timing',
                'available','completed','supported',10,'ms',(ref,),source={'provenance':'synthetic'})
            self.store.append(evidence,evidence.id)
            evaluation = EvaluationBundle('evaluation-'+reason,run.id,'failed' if reason == 'correctness_failed' else 'passed',
                'valid',10,reason not in ('correctness_failed','unconfirmed'),(evidence.id,))
            self.store.append(evaluation,evaluation.id)
            changed = deepcopy(self.spec); changed['binding']['run_id'] = run.id
            changed.update(evaluation_id=evaluation.id,snapshot_id=self.store.create_snapshot('task',reason+'-snapshot')['id'])
            body = self.api.read_diagnostic(self.store,self.capture(changed,key=reason).id)
            with self.subTest(reason=reason):
                self.assertNotEqual(body['runtime']['availability'],'verified_existing_measurement')
                if reason in ('run_failed','correctness_failed'): self.assertEqual(body['runtime']['availability'],'failed')
                else: self.assertIsNone(body['runtime']['benchmark']['latency_ms'])

    def test_wrong_run_profile_or_evidence_is_rejected(self):
        from rsi_kernel_agent.contracts import ProfileBundle, Evidence
        self.store.append(Run('other-run','candidate','context'),'other-run')
        ref = self.store.artifacts.put(b'local fixture')
        evidence = Evidence('other-timing','other-run','measured_timing','available','completed','supported',10,'ms',(ref,),
                            source={'provenance':'synthetic'})
        self.store.append(evidence,evidence.id)
        profile = ProfileBundle('other-profile','other-run',(evidence.id,),'available')
        self.store.append(profile,profile.id)
        changed = deepcopy(self.spec)
        changed.update(snapshot_id=self.store.create_snapshot('task','wrong-profile-snapshot')['id'],profile_ids=[profile.id])
        with self.assertRaises(ValueError): self.capture(changed,key='wrong-profile')

    def test_ancestor_cycles_and_cross_run_evidence_cannot_be_followed(self):
        from rsi_kernel_agent.contracts import Evidence
        # Exercise read-time guards with corrupted views; a valid append-only Store
        # prevents forward-reference cycles before these helpers are called.
        ident = self.store.get('parent').identity
        records = dict(p=ParentCandidate('p','task',ident,'c'), c=Candidate('c','plan','p',ident))
        class View:
            def get(self,rid): return records[rid]
        with self.assertRaises(ValueError): self.api._ancestors(View(),'p','anchor')
        ref = self.store.artifacts.put(b'fixture')
        records.update(root=Evidence('root','run','derived_measurement','available','completed','supported',10,'ms',(ref,),('foreign',)),
                       foreign=Evidence('foreign','other-run','measured_timing','available','completed','supported',10,'ms',(ref,)))
        with self.assertRaises(ValueError): self.api._evidence(View(),'root','run')

    def test_source_or_raw_artifact_tampering_rejected_on_read(self):
        marker = self.capture()
        self.store.artifacts.path_for(ArtifactRef(**self.spec['binding']['source_ref'])).write_bytes(b'corrupt')
        with self.assertRaises(ValueError): self.api.read_diagnostic(self.store, marker.id)

    def test_runless_import_never_claims_measured_baseline(self):
        changed = deepcopy(self.spec)
        changed['binding'].update(parent_id='anchor', candidate_id=None, run_id=None)
        changed['evaluation_id'] = None
        marker = self.capture(changed)
        body = self.api.read_diagnostic(self.store, marker.id)
        self.assertEqual(body['runtime']['availability'], 'unavailable')
        self.assertIsNone(body['runtime']['benchmark']['latency_ms'])

    def test_offline_import_retains_unverified_source_and_runtime(self):
        from rsi_kernel_agent.profiler import lloscope_adapter
        spec = dict(schema_version=1, binding=self.spec['binding'], compile_context=compile_context(), hardware_profile=None)
        path = dump(self.root / 'dump')
        with patch.object(lloscope_adapter, '_sdk', side_effect=ModuleNotFoundError('lloscope')):
            marker = self.api.import_compile_attempt(self.store, spec, path, key='attempt')
        payload = self.api.read_compile_attempt(self.store, marker.id)
        self.assertEqual(payload['analysis']['status'], 'unavailable')
        self.assertEqual(payload['source_link']['status'], 'declared_unverified')
        self.assertEqual(payload['runtime_link']['status'], 'unverified')
        snapshot = self.store.create_snapshot('task', 'after-import')
        changed = deepcopy(self.spec)
        changed.update(snapshot_id=snapshot['id'], compile_attempt_ids=[marker.id])
        bundle = self.capture(changed)
        self.assertEqual(self.api.read_diagnostic(self.store, bundle.id)['llo']['compile_attempt_ids'], [marker.id])

    def test_real_sdk_import_diff_bundle_and_replay_without_sdk(self):
        import importlib.util
        import shutil
        if importlib.util.find_spec('lloscope') is None:
            self.skipTest('Installed optional SDK required')
        from rsi_kernel_agent.profiler import lloscope_adapter
        spec = dict(schema_version=1, binding=self.spec['binding'], compile_context=compile_context(), hardware_profile=None)
        path = dump(self.root / 'dump')
        before = self.api.import_compile_attempt(self.store, spec, path, key='before')
        after = self.api.import_compile_attempt(self.store, spec, path, key='after')
        comparison = self.api.compare_compile_attempts(self.store, before.id, after.id, key='comparison')
        snapshot = self.store.create_snapshot('task', 'with-llo')
        request = deepcopy(self.spec)
        request.update(snapshot_id=snapshot['id'], compile_attempt_ids=[before.id], comparison_ids=[comparison.id])
        marker = self.capture(request)
        original = self.api.read_diagnostic(self.store, marker.id)
        shutil.rmtree(path)
        with patch.object(lloscope_adapter, '_sdk', side_effect=AssertionError('Replay must not invoke SDK')):
            self.assertEqual(self.api.read_diagnostic(self.store, marker.id), original)
        self.assertEqual(self.api.read_comparison(self.store, comparison.id)['rows'][0]['status'], 'exploratory')

    def test_added_removed_sdk_units_are_retained_without_trusted_deltas(self):
        import importlib.util
        if importlib.util.find_spec('lloscope') is None: self.skipTest('Installed SDK required')
        paths = [dump(self.root/name) for name in ('before-dump','after-dump')]
        for path in paths[1].iterdir(): path.rename(path.with_name(path.name.replace('demo','other')))
        spec = dict(schema_version=1,binding=self.spec['binding'],compile_context=compile_context(),hardware_profile=None)
        attempts = [self.api.import_compile_attempt(self.store,spec,path,key=str(index)) for index,path in enumerate(paths)]
        marker = self.api.compare_compile_attempts(self.store,*(a.id for a in attempts),key='unpaired')
        rows = self.api.read_comparison(self.store,marker.id)['rows']
        self.assertEqual({row['status'] for row in rows},{'added','removed'})
        self.assertTrue(all(metric['trusted_delta'] is None for row in rows for metric in row['metrics'].values()))

    def test_independent_cost_report_is_bound_to_artifact_bytes(self):
        from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
        from diagnostic_fixtures import scope
        value = scope()
        sid = scope_digest(value)
        inputs = dict(m=2, n=3, k=4, dtype_bytes=2)
        term = dict(id='matmul', role='semantic', model='compute_memory', inputs=inputs, scope_id=sid,
                    input_bindings={k: {'assumption': 'Illustrative only'} for k in inputs},
                    evidence_refs=[], assumptions=['Illustrative only'])
        changed = deepcopy(self.spec)
        changed['cost_spec'] = dict(scopes={sid: value}, terms=[term])
        marker = self.capture(changed)
        result = self.api.read_diagnostic(self.store, marker.id)
        ref = result['costs']['report_ref']
        report = self.api._json(self.store, ref)
        self.assertEqual(report['terms'][0]['calculation']['outputs']['work_flops'], 48)
        self.assertIsNone(report['totals'][sid]['semantic_flops']['value'])

    def test_cost_lengths_resolve_selected_specialization_field(self):
        from diagnostic_fixtures import scope
        from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
        value = dict(case_id='small', shape=[2,3,4], lengths=[1,2])
        changed = deepcopy(self.spec)
        changed['binding']['specialization_ref'] = asdict(self.store.artifacts.put(canonical_json(value).encode()))
        value = scope(); value.update(effective_lengths=[1,2], length_basis_refs=['specialization'])
        sid = scope_digest(value)
        changed['cost_spec'] = dict(scopes={sid:value}, terms=[])
        try:
            body = self.api.read_diagnostic(self.store, self.capture(changed).id)
        except ValueError as error:
            self.fail('Matching bound lengths must resolve their field, not the whole object: ' + str(error))
        report = self.api._json(self.store, body['costs']['report_ref'])
        self.assertEqual(report['scopes'][sid]['effective_lengths'], [1,2])
        value['effective_lengths'] = [99]
        changed['cost_spec']['scopes'] = {scope_digest(value):value}
        with self.assertRaises(ValueError): self.capture(changed, key='wrong-lengths')

    def test_missing_timing_repair_cannot_upgrade_saved_bundle(self):
        evidence = self.store.get('timing')
        ref = evidence.artifacts[0]
        original_bytes = self.store.artifacts.read(ref)
        self.store.artifacts.path_for(ref).unlink()
        marker = self.capture()
        old = self.api.read_diagnostic(self.store, marker.id)
        self.store.artifacts.put(original_bytes)
        self.assertEqual(self.api.read_diagnostic(self.store, marker.id), old)
        self.assertIsNone(old['runtime']['benchmark']['latency_ms'])

    def test_manifest_compiler_conflict_cannot_hide_behind_unknown_context(self):
        import importlib.util
        if importlib.util.find_spec('lloscope') is None: self.skipTest('Installed SDK required')
        from rsi_kernel_agent.contracts import EvaluationContext
        old = self.store.get('context')
        self.store.append(EvaluationContext('known-context', 'task', 'workload', {'device': 'synthetic', 'jax': 'old'},
                                           old.protocol, 'synthetic'), 'known-context')
        bound = deepcopy(self.spec['binding'])
        bound.update(context_id='known-context', run_id=None)
        path = dump(self.root / 'dump')
        (path / 'manifest.json').write_text(canonical_json({'compiler': {'jax': 'new'}}), encoding='utf-8')
        marker = self.api.import_compile_attempt(self.store, dict(schema_version=1, binding=bound,
            compile_context=compile_context(), hardware_profile=None), path, key='different-compiler')
        body = self.api.read_compile_attempt(self.store, marker.id)
        self.assertEqual(body['runtime_link']['status'], 'separate_compilation')
        self.assertIn('jax', body['runtime_link']['mismatches'])

    def test_comparison_replay_rejects_fabricated_rows(self):
        import importlib.util
        if importlib.util.find_spec('lloscope') is None: self.skipTest('Installed SDK required')
        from rsi_kernel_agent.profiler import lloscope_adapter as adapter
        spec = dict(schema_version=1, binding=self.spec['binding'], compile_context=compile_context(), hardware_profile=None)
        path = dump(self.root / 'dump')
        attempt = self.api.import_compile_attempt(self.store, spec, path, key='actual')
        original = self.api.compare_compile_attempts(self.store, attempt.id, attempt.id, key='actual-diff')
        payload = self.api.read_comparison(self.store, original.id)
        attempt_body = self.api.read_compile_attempt(self.store, attempt.id)
        for mutation in ('unknown_unit', 'fabricated_value', 'fabricated_status', 'wrong_delta'):
            bad = deepcopy(payload)
            raw = self.api._json(self.store, bad['raw_comparison_ref'])
            row = raw['rows'][0]
            if mutation == 'unknown_unit': row['before_ids'] = ['nonexistent']
            if mutation == 'fabricated_value': row['before']['bundles'] = 500
            if mutation == 'fabricated_status': row['status'] = 'matched'
            if mutation == 'wrong_delta': row['deltas']['bundles'] = -499
            bad['raw_comparison_ref'] = asdict(self.store.artifacts.put(canonical_json(raw).encode()))
            # Preserve a consistent outer normalization, as an untrusted appended marker can do.
            try:
                bad.update(adapter.normalize_sdk_comparison(raw, before=attempt_body, after=attempt_body))
            except ValueError:
                continue
            ref = asdict(self.store.artifacts.put(canonical_json(bad).encode()))
            forged = Decision('forged-' + mutation, 'task', 'note', 'parent', 'untrusted appended fixture',
                              {**original.details, 'payload_ref': ref})
            self.store.append(forged, forged.id)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.api.read_comparison(self.store, forged.id)

    def test_manifested_partial_dump_never_gets_trusted_delta(self):
        import importlib.util
        if importlib.util.find_spec('lloscope') is None: self.skipTest('Installed SDK required')
        from diagnostic_fixtures import manifested_dump, complete_compile_context
        path = manifested_dump(self.root / 'dump')
        spec = dict(schema_version=1, binding=self.spec['binding'], compile_context=complete_compile_context(self.store), hardware_profile=None)
        attempt = self.api.import_compile_attempt(self.store, spec, path, key='partial')
        report = self.api.read_compile_attempt(self.store, attempt.id)
        self.assertEqual(self.api._json(self.store, report['analysis']['summary_ref'])['coverage'], 'partial')
        marker = self.api.compare_compile_attempts(self.store, attempt.id, attempt.id, key='self')
        compared = self.api.read_comparison(self.store, marker.id)
        self.assertEqual(compared['rows'][0]['status'], 'matched')
        self.assertFalse(compared['rows'][0]['strict_static_eligible'])
        self.assertIsNone(compared['rows'][0]['metrics']['bundles']['trusted_delta'])
        self.assertEqual(compared['coverage'], 'partial')

    def test_aot_marker_target_mismatch_is_separate_compilation(self):
        from rsi_kernel_agent.contracts import EvaluationContext
        old = self.store.get('context')
        self.store.append(EvaluationContext('target-context', 'task', 'workload', {'topology': 'v6e:1x1'},
                                           old.protocol, 'synthetic'), 'target-context')
        bound = deepcopy(self.spec['binding']); bound.update(context_id='target-context', run_id=None)
        path = dump(self.root/'dump')
        (path/'lloscope-aot-target.txt').write_text('v5e:1x1', encoding='utf-8')
        marker = self.api.import_compile_attempt(self.store, dict(schema_version=1,binding=bound,
            compile_context=compile_context(),hardware_profile=None),path,key='target-mismatch')
        body = self.api.read_compile_attempt(self.store,marker.id)
        self.assertEqual(body['runtime_link']['status'],'separate_compilation')
        self.assertIn('topology',body['runtime_link']['mismatches'])

    def test_comparison_resolves_effective_lengths_from_bound_artifacts(self):
        import importlib.util
        if importlib.util.find_spec('lloscope') is None: self.skipTest('Installed SDK required')
        from diagnostic_fixtures import manifested_dump, complete_compile_context
        path = manifested_dump(self.root/'dump')
        attempts = []
        for length in (1, 3):
            bound = deepcopy(self.spec['binding'])
            value = dict(case_id='small', shape=[2,3,4], dtype='float32', lengths=[length],
                         input_arrays=[dict(name='a', shape=[2,4], dtype='float32', layout='row-major')])
            bound['specialization_ref'] = asdict(self.store.artifacts.put(canonical_json(value).encode()))
            attempts.append(self.api.import_compile_attempt(self.store, dict(schema_version=1, binding=bound,
                compile_context=complete_compile_context(self.store), hardware_profile=None), path, key=str(length)))
        scopes = []
        for attempt in attempts:
            if not hasattr(self.api, '_input_scope'): self.fail('Bound input scope resolver is missing')
            scopes.append(self.api._input_scope(self.store, self.api.read_compile_attempt(self.store, attempt.id)['binding']))
        self.assertEqual([s['effective_lengths'] for s in scopes], [[1],[3]])
        marker = self.api.compare_compile_attempts(self.store, *(a.id for a in attempts), key='lengths')
        body = self.api.read_comparison(self.store, marker.id)
        self.assertIn('input_scope_unverified', [issue['code'] for issue in body['issues']])
        self.assertTrue(all(not row['strict_static_eligible'] for row in body['rows']))

    def test_full_pass_diff_preserves_conflict_and_rejects_forged_match(self):
        import importlib.util
        if importlib.util.find_spec('lloscope') is None: self.skipTest('Installed SDK required')
        from diagnostic_fixtures import full_dump, complete_compile_context
        from rsi_kernel_agent.profiler import lloscope_adapter as adapter
        bound = deepcopy(self.spec['binding'])
        specialization = dict(case_id='small', shape=[2,3,4], dtype='float32', lengths=[1],
            input_arrays=[dict(name='a',shape=[1],dtype='float32',layout='row-major')])
        bound['specialization_ref'] = asdict(self.store.artifacts.put(canonical_json(specialization).encode()))
        spec = dict(schema_version=1,binding=bound,compile_context=complete_compile_context(self.store),hardware_profile=None)
        left,right = [self.api.import_compile_attempt(self.store,spec,full_dump(self.root/name, name),key=name)
                      for name in ('left','right')]
        own = self.api.compare_compile_attempts(self.store,left.id,left.id,key='self-full')
        self.assertTrue(self.api.read_comparison(self.store,own.id)['rows'][0]['strict_static_eligible'])
        marker = self.api.compare_compile_attempts(self.store,left.id,right.id,key='conflict-full')
        body = self.api.read_comparison(self.store,marker.id)
        self.assertEqual(body['rows'][0]['status'],'exploratory')
        self.assertFalse(body['rows'][0]['strict_static_eligible'])
        raw = self.api._json(self.store,body['raw_comparison_ref'])
        raw['rows'][0].update(status='matched',context_conflict=False,reason=None)
        attempts = [self.api.read_compile_attempt(self.store,rid) for rid in (left.id,right.id)]
        attempts = [{**p,'report':self.api._json(self.store,p['analysis']['raw_report_ref']),
                     'input_scope':self.api._input_scope(self.store,p['binding'])} for p in attempts]
        with self.assertRaises(ValueError): adapter.normalize_sdk_comparison(raw,before=attempts[0],after=attempts[1])

    def test_specialization_cannot_override_saved_params_or_arrays(self):
        from rsi_kernel_agent.contracts import CandidateIdentity
        fixed = dict(shape=[2,3,4],dtype='float32',params={'scale':1},
                     input_signature=[dict(name='x',shape=[2,4],dtype='float32',layout='row-major')])
        ref = asdict(self.store.artifacts.put(canonical_json(fixed).encode()))
        ident = CandidateIdentity(self.spec['binding']['source_ref']['digest'],ref['digest'],self.spec['binding']['build_ref']['digest'])
        self.store.append(ParentCandidate('configured','task',ident),'configured')
        bound = deepcopy(self.spec['binding'])
        bound.update(parent_id='configured',candidate_id=None,run_id=None,config_ref=ref,candidate_identity=asdict(ident))
        for change in ('params','arrays','alias'):
            value = dict(case_id='small',shape=[2,3,4],dtype='float32',params={'scale':1},lengths=[1],
                         input_arrays=deepcopy(fixed['input_signature']))
            if change == 'params': value['params']['scale'] = 999
            if change == 'arrays': value['input_arrays'][0].update(shape=[999,999],dtype='int8')
            if change == 'alias': value['input_signature'] = [dict(name='invented',shape=[2,4],dtype='float32',layout='row-major')]
            bound['specialization_ref'] = asdict(self.store.artifacts.put(canonical_json(value).encode()))
            with self.subTest(change=change), self.assertRaises(ValueError): self.api._binding(self.store,bound)

    def test_effective_scope_retains_seed_and_input_hashes(self):
        scopes = []
        bound = deepcopy(self.spec['binding'])
        for seed in (1,2):
            value = dict(case_id='small',shape=[2,3,4],dtype='float32',lengths=[1],seed=seed,
                         input_arrays=[dict(name='a',shape=[2,4],dtype='float32',layout='row-major',sha256=str(seed)*64)])
            bound['specialization_ref'] = asdict(self.store.artifacts.put(canonical_json(value).encode()))
            self.api._binding(self.store,bound)
            scopes.append(self.api._input_scope(self.store,bound))
        self.assertNotEqual(scopes[0],scopes[1])
        self.assertEqual([s.get('seed') for s in scopes],[1,2])
        self.assertEqual([s['input_signature'][0].get('sha256') for s in scopes],['1'*64,'2'*64])

    def test_import_request_digest_is_checked_on_read(self):
        from rsi_kernel_agent.profiler import lloscope_adapter
        spec = dict(schema_version=1, binding=self.spec['binding'], compile_context=compile_context(), hardware_profile=None)
        with patch.object(lloscope_adapter, '_sdk', side_effect=ModuleNotFoundError('lloscope')):
            marker = self.api.import_compile_attempt(self.store, spec, dump(self.root / 'dump'), key='attempt')
        forged = Decision('forged-import', 'task', 'note', 'parent', 'Forged',
                          {**marker.details, 'request_digest': '0' * 64})
        self.store.append(forged, forged.id)
        with self.assertRaises(ValueError): self.api.read_compile_attempt(self.store, forged.id)

    def test_crash_before_marker_retries_without_half_complete_record(self):
        append = self.store.append
        def fail(record, key):
            if record.details.get('type') == 'baseline_diagnostic.v1': raise OSError('Simulated disk failure')
            return append(record, key)
        before = len(self.store.history('task'))
        with patch.object(self.store, 'append', side_effect=fail), self.assertRaises(OSError): self.capture()
        self.assertEqual(len(self.store.history('task')), before)
        self.assertEqual(self.api.read_diagnostic(self.store, self.capture().id)['binding']['parent_id'], 'parent')

    def test_bound_specialization_cannot_change_declared_shape(self):
        value = dict(case_id='small', shape=[999, 3, 4])
        changed = deepcopy(self.spec)
        changed['binding']['specialization_ref'] = asdict(self.store.artifacts.put(canonical_json(value).encode()))
        with self.assertRaises(ValueError): self.capture(changed)

    def test_untrusted_marker_summary_cannot_override_recomputed_payload(self):
        marker = self.capture()
        body = self.api.read_diagnostic(self.store, marker.id)
        body['runtime']['availability'] = 'verified_existing_measurement'
        ref = asdict(self.store.artifacts.put(canonical_json(body).encode()))
        forged = Decision('forged', 'task', 'note', 'parent', 'Forged', {**marker.details, 'payload_ref': ref})
        self.store.append(forged, forged.id)
        with self.assertRaises(ValueError): self.api.read_diagnostic(self.store, forged.id)
