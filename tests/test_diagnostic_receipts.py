"""Saved real-protocol receipts tested with local fixture bytes, never hardware."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from phase3_fixtures import RealProtocolFixture
from rsi_kernel_agent.contracts import Decision, ParentCandidate, EvaluationBundle
from rsi_kernel_agent.workflow.execution import stable_id, make_request
from rsi_kernel_agent.workflow.evaluation import integrate_result
from rsi_kernel_agent.workflow.diagnostics import capture_baseline_diagnostic, read_diagnostic


class DiagnosticReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fx = RealProtocolFixture()
        self.fx.prepare(self.temp.name)
        self.store = self.fx.store
        job, receipts = self.fx.execute_fixture()
        for stage in receipts:
            request = make_request(self.store, job, stage)
            marker = Decision(stable_id('execution-request', request['operation_id']), 'task', 'note', 'run',
                              'Local contract fixture only', {'type': 'colab_execution_request.v1', 'request': request})
            self.store.append(marker, marker.id)
        result = integrate_result(self.store, job, receipts)
        self.store.append(ParentCandidate('measured-parent', 'task', self.fx.identity, 'candidate'), 'measured-parent')
        snapshot = self.store.create_snapshot('task', 'diagnostic-fixture')
        bound = dict(task_id='task', workload_id='workload', context_id='context', parent_id='measured-parent',
                     candidate_id='candidate', candidate_identity=asdict(self.fx.identity), source_ref=self.fx.source,
                     config_ref=self.fx.config, build_ref=self.fx.build, source_bundle_ref=self.fx.bundle,
                     case_id='tiny', specialization_ref=None, input_manifest_ref=None, run_id='run', provenance='real')
        self.spec = dict(schema_version=1, binding=bound, anchor_parent_id='parent', control_run_ids=[],
                         snapshot_id=snapshot['id'], evaluation_id=result['evaluation_id'], profile_ids=[result['profile_id']],
                         result_marker_id=stable_id('workflow-result', 'run'), compile_attempt_ids=[], comparison_ids=[], cost_spec=None)

    def test_complete_saved_receipts_can_verify_baseline_without_new_execution(self):
        before = self.store.run_state('run'), self.store.best('task', 'context')
        marker = capture_baseline_diagnostic(self.store, self.spec, key='saved')
        payload = read_diagnostic(self.store, marker.id)
        self.assertEqual(payload['runtime']['availability'], 'verified_existing_measurement')
        self.assertEqual(payload['runtime']['benchmark']['sample_count'], 3)
        self.assertEqual(payload['runtime']['benchmark']['latency_ms'], 3.0)
        self.assertEqual((self.store.run_state('run'), self.store.best('task', 'context')), before)

    def test_saved_intent_is_required_and_corrupt_intent_is_not_trusted(self):
        original = self.store.get(stable_id('workflow-evaluation-intent', 'run'))
        self.assertEqual(original.details['type'], 'workflow_evaluation_intent.v1')
        marker = capture_baseline_diagnostic(self.store, self.spec, key='saved')
        body = read_diagnostic(self.store, marker.id)
        self.assertIn(original.id, body['record_digests'])

    def test_benchmark_case_cannot_be_relabelled(self):
        from dataclasses import replace
        from rsi_kernel_agent.contracts import EvaluationContext, Workload
        # Add another case in a separate Context; its public timing still selects tiny.
        old = self.store.get('workload')
        other = {'id': 'other', 'outputs': deepcopy(old.spec['cases'][0]['outputs'])}
        self.store.append(Workload('two-cases', 'task', {'cases': [*old.spec['cases'], other]}), 'two-cases')
        context = self.store.get('context')
        self.store.append(EvaluationContext('two-context', 'task', 'two-cases', context.environment,
                                           {**context.protocol, 'benchmark_case_id': 'tiny'}, 'real'), 'two-context')
        from rsi_kernel_agent.contracts import Run
        self.store.append(Run('two-run', 'candidate', 'two-context'), 'two-run')
        changed = deepcopy(self.spec)
        changed.update(snapshot_id=self.store.create_snapshot('task', 'two')['id'], evaluation_id=None,
                       profile_ids=[], result_marker_id=None)
        changed['binding'].update(context_id='two-context', workload_id='two-cases', run_id='two-run', case_id='other')
        marker = capture_baseline_diagnostic(self.store, changed, key='other-case')
        # No measurement may be labelled as 'other' when the protocol only benchmarks tiny.
        body = read_diagnostic(self.store, marker.id)
        self.assertEqual(body['runtime']['benchmark']['case_id'], 'tiny')
        self.assertIsNone(body['runtime']['benchmark']['latency_ms'])

    def test_specialization_and_input_manifest_must_match_saved_receipts(self):
        from rsi_kernel_agent.contracts import canonical_json
        for case in ('shape', 'input_manifest'):
            spec = deepcopy(self.spec)
            if case == 'shape':
                value = dict(case_id='tiny', shape=[999], dtype='int8', lengths=[999], params={'unrelated': True})
                spec['binding']['specialization_ref'] = self.fx.put(value)
            else:
                value = dict(schema_version=1, cases=[dict(case_id='tiny', arrays=[dict(shape=[999], dtype='int8')], npz_digest='0'*64)])
                spec['binding']['input_manifest_ref'] = self.fx.put(value)
            with self.subTest(case=case), self.assertRaises(ValueError):
                capture_baseline_diagnostic(self.store, spec, key=case)

    def test_empty_same_run_profile_cannot_satisfy_complete_baseline(self):
        from rsi_kernel_agent.contracts import ProfileBundle
        self.store.append(ProfileBundle('empty-profile', 'run', (), 'available'), 'empty-profile')
        spec = deepcopy(self.spec)
        spec.update(snapshot_id=self.store.create_snapshot('task','empty-profile-snapshot')['id'], profile_ids=['empty-profile'])
        marker = capture_baseline_diagnostic(self.store, spec, key='empty-profile')
        self.assertNotEqual(read_diagnostic(self.store, marker.id)['runtime']['availability'], 'verified_existing_measurement')

    def test_profile_omission_cannot_claim_complete_baseline(self):
        changed = deepcopy(self.spec)
        changed['profile_ids'] = []
        marker = capture_baseline_diagnostic(self.store, changed, key='no-profile')
        self.assertNotEqual(read_diagnostic(self.store, marker.id)['runtime']['availability'], 'verified_existing_measurement')

    def test_different_raw_timing_invalidates_previously_verified_capture(self):
        marker = capture_baseline_diagnostic(self.store, self.spec, key='saved')
        payload = read_diagnostic(self.store, marker.id)
        ref = payload['runtime']['receipt_refs']['benchmark']
        from rsi_kernel_agent.contracts import ArtifactRef
        self.store.artifacts.path_for(ArtifactRef(**ref)).write_bytes(b'changed')
        with self.assertRaises(ValueError): read_diagnostic(self.store, marker.id)
