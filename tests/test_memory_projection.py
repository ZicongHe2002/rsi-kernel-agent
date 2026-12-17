"""Behavioral contracts for the optional, result-only Kernel Memory boundary."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_fixtures import Fixture, PROBLEM, digest, require_adapter, runs, shape
from rsi_kernel_agent.contracts import Decision, EvaluationBundle, record_to_dict


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.f = Fixture(self.temp.name)
        self.api = require_adapter(self)

    def test_foreign_job_receipts_cannot_be_projected_as_another_run(self):
        from memory_fixtures import clone_records, project_store
        from rsi_kernel_agent.workflow.execution import make_request
        self.f.run(scenario='compile_failure')
        self.f.context('Context:B')
        other = self.f.run('Run:B', candidate='Candidate:B', context='Context:B', scenario='compile_failure')
        requests = {stage: make_request(self.f.store, self.f.jobs['Run:B'], stage) for stage in ('generate', 'compile')}
        def transform(record):
            if type(record) is not Decision or record.target_id != 'Run:A': return record
            details = deepcopy(record.details)
            if details.get('type') == 'execution_request.v1':
                details['request'] = requests[details['request']['stage']]
            elif details.get('type') == 'workflow_evaluation_intent.v1':
                details.update(job_id=self.f.jobs['Run:B']['id'], request_digest=requests['generate']['request_digest'],
                               receipt_refs=other['receipt_refs'])
            elif details.get('type') == 'workflow_result.v1':
                details['job_id'] = self.f.jobs['Run:B']['id']
                details['result']['receipt_refs'] = other['receipt_refs']
            return replace(record, details=details)
        cloned = clone_records(Path(self.temp.name) / 'foreign-job', self.f.store, self.f.store.history('Task:A'), transform)
        with self.assertRaises(self.api.MemoryProjectionError): project_store(cloned, self.f.catalog, 'Task:A')

    def test_boolean_problem_is_not_equal_to_archived_integer(self):
        self.f.run()
        catalog = deepcopy(self.f.catalog)
        catalog['bindings'][0]['problem']['parameters']['scale'] = True
        with self.assertRaises(self.api.MemoryProjectionError):
            self.api.project_memory(self.f.freeze(), catalog)

    def test_source_digest_cannot_be_used_as_git_commit(self):
        self.f.run()
        catalog = deepcopy(self.f.catalog)
        catalog['bindings'][0]['commit'] = self.f.identity.source_digest
        catalog['bindings'][0]['code_sources'] = [{'record_id': 'Candidate:A',
            'json_pointer': '/identity/source_digest', 'target_pointer': '/commit'}]
        with self.assertRaises(self.api.MemoryProjectionError): self.api.project_memory(self.f.freeze(), catalog)

    def test_truncated_second_snapshot_pass_is_rejected(self):
        self.f.run()
        note = Decision('last-note', 'Task:A', 'note', 'Task:A', 'Not an execution fact')
        self.f.store.append(note, note.id)
        sid = self.f.snapshot()
        base = self.f.store
        class Incomplete:
            artifacts = base.artifacts
            calls = 0
            def snapshot_page(self, *args, **kwargs):
                self.calls += 1
                page = base.snapshot_page(*args, **kwargs)
                if self.calls == 2: page['records'] = page['records'][:-1]
                return page
        adapter = Incomplete()
        frozen = self.api.freeze_memory_source(adapter, (sid,), source_namespace=self.f.catalog['source_namespace'])
        self.assertEqual(adapter.calls, 1)
        self.assertEqual(len(frozen.snapshots[0]['records']), frozen.snapshots[0]['record_count'])
        self.assertEqual(frozen.get('last-note'), note)

    def test_invalid_pending_problem_is_validated_even_without_public_run(self):
        self.f.run()
        self.f.candidate('Candidate:pending')
        binding = self.f.catalog['bindings'][1]
        del binding['problem']['output_signature']['y']['dtype']
        binding['problem_sources'] = [
            {'record_id': 'Work:A', 'json_pointer': '/spec/cases/0/problem/input_signature', 'target_pointer': '/input_signature'},
            {'record_id': 'Work:A', 'json_pointer': '/spec/cases/0/problem/output_signature/y/shape', 'target_pointer': '/output_signature/y/shape'},
            {'record_id': 'Work:A', 'json_pointer': '/spec/cases/0/problem/parameters', 'target_pointer': '/parameters'}]
        with self.assertRaises(self.api.MemoryProjectionError): self.f.project()

    def test_unit_conversion_does_not_depend_on_decimal_context(self):
        from decimal import localcontext
        self.f.run()
        with localcontext() as ctx:
            ctx.prec = 3
            self.assertEqual(runs(self.f.project().input)[0]['result']['latency_us'], 503.94)

    def test_unit_conversion_ignores_decimal_exponent_limits_and_traps(self):
        from decimal import localcontext, ROUND_DOWN
        self.f.run()
        frozen = self.f.freeze()
        with localcontext() as ctx:
            ctx.prec, ctx.Emin, ctx.Emax, ctx.clamp = 3, -1, 1, 1
            ctx.rounding = ROUND_DOWN
            for signal in ctx.traps: ctx.traps[signal] = True
            ctx.clear_flags()
            self.assertEqual(runs(self.api.project_memory(frozen, self.f.catalog).input)[0]['result']['latency_us'], 503.94)
            self.assertFalse(any(ctx.flags.values()))
            self.assertEqual((ctx.prec, ctx.Emin, ctx.Emax, ctx.clamp, ctx.rounding), (3, -1, 1, 1, ROUND_DOWN))

    def test_shared_case_id_is_scoped_by_workload(self):
        from rsi_kernel_agent.contracts import Workload, EvaluationContext
        self.f.candidate()
        protocol = deepcopy(self.f.store.get('Context:A').protocol)
        self.f.store.append(Workload('Work:B', 'Task:A', {'cases': [{'id': 'tiny', 'problem': deepcopy(PROBLEM)}]}), 'Work:B')
        self.f.store.append(EvaluationContext('Context:B', 'Task:A', 'Work:B', {'device': 'synthetic'}, protocol, 'synthetic'), 'Context:B')
        binding = deepcopy(self.f.catalog['bindings'][0])
        binding['workload_id'] = 'Work:B'
        binding['problem_sources'][0]['record_id'] = 'Work:B'
        self.f.catalog['bindings'].append(binding)
        pending = self.api.merge_memory(None, None, self.f.project())
        self.assertEqual(len(pending.projection['rows']), 2)
        self.assertEqual({r['rsi_refs']['workload_id'] for r in pending.projection['rows']}, {'Work:A', 'Work:B'})
        self.f.run()
        self.f.run('Run:B', context='Context:B')
        projected = self.api.merge_memory(None, None, self.f.project())
        self.assertEqual(len(runs(projected.input)), 2)
        self.assertEqual({(r['rsi_refs']['run_id'], r['rsi_refs']['workload_id'], r['case_id']) for r in projected.projection['rows']},
                         {('Run:A', 'Work:A', 'tiny'), ('Run:B', 'Work:B', 'tiny')})
        ambiguous = deepcopy(self.f.catalog)
        ambiguous['methods'].append({**ambiguous['methods'][0], 'algorithm_id': 'other'})
        ambiguous['bindings'].append({**binding, 'algorithm_id': 'other'})
        with self.assertRaises(self.api.MemoryProjectionError): self.api.project_memory(self.f.freeze(), ambiguous)

    def test_archived_verdict_cannot_contradict_its_correctness_receipt(self):
        from memory_fixtures import clone_records, project_store
        self.f.run(scenario='inconclusive')
        def transform(record):
            if type(record) is EvaluationBundle: return replace(record, correctness='failed')
            if type(record) is Decision and record.details.get('type') == 'workflow_result.v1':
                details = deepcopy(record.details)
                details['result']['correctness'] = 'failed'
                return replace(record, details=details)
            return record
        store = clone_records(Path(self.temp.name) / 'contradiction', self.f.store, self.f.store.history('Task:A'), transform)
        with self.assertRaises(self.api.MemoryProjectionError): project_store(store, self.f.catalog, 'Task:A')

    def test_comparison_claim_requires_the_exact_archived_parent(self):
        from memory_fixtures import clone_records, project_store
        self.f.run()
        def transform(record):
            if type(record) is Decision and record.details.get('type') == 'workflow_result.v1':
                details = deepcopy(record.details)
                details['result'].update(classification='correct_faster', parent_latency_ms=99)
                return replace(record, details=details)
            return record
        store = clone_records(Path(self.temp.name) / 'fake-comparison', self.f.store, self.f.store.history('Task:A'), transform)
        with self.assertRaises(self.api.MemoryProjectionError): project_store(store, self.f.catalog, 'Task:A')

    def test_hlo_only_link_does_not_claim_llo_was_collected(self):
        from memory_fixtures import attach_llo
        from unittest.mock import patch
        self.f.run()
        result_id = self.f.project().projection['rows'][0]['rsi_refs']['result_id']
        def hlo_only(path):
            path.mkdir()
            (path / 'main-opt_hlo.txt').write_bytes(b'HloModule fixture\n')
            return path
        with patch('diagnostic_fixtures.dump', side_effect=hlo_only): attach_llo(self.f, result_id)
        result = runs(self.f.project().input)[0]['result']
        self.assertEqual(result['hlo'], 'recorded')
        self.assertEqual(result['llo'], 'not_collected')

    def test_readonly_source_does_not_create_wal_or_shm(self):
        self.f.run()
        sid = self.f.snapshot()
        before = {p.name: p.read_bytes() for p in self.f.store.db_path.parent.iterdir() if p.is_file()}
        reader = self.api.open_memory_source(self.f.store.db_path, self.f.store.artifacts.root)
        frozen = self.api.freeze_memory_source(reader, (sid,), source_namespace=self.f.catalog['source_namespace'])
        self.assertEqual(runs(self.api.project_memory(frozen, self.f.catalog).input)[0]['result']['latency_us'], 503.94)
        after = {p.name: p.read_bytes() for p in self.f.store.db_path.parent.iterdir() if p.is_file()}
        self.assertEqual(after, before)

    def test_readonly_source_accepts_normal_parent_segments(self):
        self.f.run()
        sid = self.f.snapshot()
        spelling = self.f.store.db_path.parent / '..' / self.f.store.db_path.parent.name / self.f.store.db_path.name
        reader = self.api.open_memory_source(spelling, self.f.store.artifacts.root)
        self.assertEqual(reader.snapshot_page(sid)['snapshot']['id'], sid)

    def test_candidate_runs_match_only_their_context_workload(self):
        from rsi_kernel_agent.contracts import Workload, EvaluationContext
        self.f.run()
        protocol = deepcopy(self.f.store.get('Context:A').protocol)
        protocol['benchmark_case_id'] = 'wide'
        self.f.store.append(Workload('Work:B', 'Task:A', {'cases': [{'id': 'wide', 'problem': deepcopy(PROBLEM)}]}), 'Work:B')
        self.f.store.append(EvaluationContext('Context:B', 'Task:A', 'Work:B', {'device': 'synthetic'}, protocol, 'synthetic'), 'Context:B')
        binding = deepcopy(self.f.catalog['bindings'][0])
        binding.update(workload_id='Work:B', case_id='wide')
        binding['problem_sources'][0]['record_id'] = 'Work:B'
        self.f.catalog['bindings'].append(binding)
        self.f.run('Run:B', context='Context:B')
        p = self.f.project()
        self.assertEqual(p.projection['coverage']['runs'], 2)
        self.assertEqual({(r['rsi_refs']['run_id'], r['case_id']) for r in p.projection['rows']}, {('Run:A', 'tiny'), ('Run:B', 'wide')})

    def test_legal_source_tensor_name_is_not_raw_code(self):
        from memory_fixtures import clone_records, project_store
        from rsi_kernel_agent.contracts import Workload, Run, RunEvent, Evidence, ProfileBundle
        self.f.run()
        def transform(record):
            if type(record) is Workload:
                spec = deepcopy(record.spec)
                signature = spec['cases'][0]['problem']['input_signature']
                signature['source'] = signature.pop('x')
                return replace(record, spec=spec)
            if type(record) in (Run, RunEvent, Evidence, EvaluationBundle, ProfileBundle): return None
            if type(record) is Decision and record.target_id == 'Run:A': return None
            return record
        store = clone_records(Path(self.temp.name) / 'tensor-name', self.f.store, self.f.store.history('Task:A'), transform)
        catalog = deepcopy(self.f.catalog)
        signature = catalog['bindings'][0]['problem']['input_signature']
        signature['source'] = signature.pop('x')
        self.assertEqual(project_store(store, catalog, 'Task:A').projection['coverage']['unrun_candidates'], 1)

    def test_readonly_cli_source_rejects_live_wal_without_modifying_it(self):
        import sqlite3
        from contextlib import closing
        self.f.run()
        sid = self.f.snapshot()
        with closing(sqlite3.connect(self.f.store.db_path)) as writer:
            writer.execute('PRAGMA wal_autocheckpoint=0')
            writer.execute('CREATE TABLE transient_fixture(value)')
            writer.commit()
            wal = Path(str(self.f.store.db_path) + '-wal')
            before = wal.read_bytes()
            with self.assertRaises(self.api.MemoryProjectionError) as error:
                self.api.open_memory_source(self.f.store.db_path, self.f.store.artifacts.root)
            self.assertEqual(error.exception.code, 'SOURCE_BUSY')
            self.assertEqual(wal.read_bytes(), before)

    def test_success_uses_formal_ms_not_trace_and_preserves_source(self):
        self.f.run()
        p = self.f.project()
        r = runs(p.input)[0]
        self.assertEqual(r['result']['latency_us'], 503.94)
        self.assertEqual(r['result']['correctness'], 'pass')
        self.assertIsNone(r['result']['p90_latency_us'])
        self.assertIsNone(r['result']['samples'])
        self.assertNotIn('artifacts', r['result'])
        self.assertEqual(p.projection['rows'][0]['source_context']['provenance'], 'synthetic')
        self.assertEqual(p.projection['rows'][0]['rsi_refs']['run_id'], 'Run:A')
        self.assertRegex(r['run_id'], r'^r-[a-f0-9]{64}$')
        from kernel_memory.services.memory_input import build_memory_input_documents
        docs = build_memory_input_documents(p.input)
        result = next(d for d in docs.values() if d['document_type'] == 'result')['runs'][0]
        self.assertEqual(result['provenance'], 'imported_unverified')
        self.assertIsNone(result['comparison_key'])
        detached = p.input
        detached['kernels'].clear()
        self.assertEqual(len(p.input['kernels']), 1)

    def test_identity_merges_retries_and_keeps_repairs_separate(self):
        self.f.run()
        self.f.run('Run:B')
        self.f.candidate('Candidate:Repair', kind='repair')
        self.f.run('Run:Repair', candidate='Candidate:Repair')
        self.f.context('Context:Other')
        self.f.run('Run:Other', context='Context:Other')
        p = self.f.project()
        self.assertEqual(len(p.input['kernels'][0]['algorithms'][0]['shapes']), 1)
        self.assertEqual(len(shape(p.input)['attempts']), 2)
        self.assertEqual(sorted(len(a['runs']) for a in shape(p.input)['attempts']), [1, 3])
        self.assertEqual(shape(p.input)['problem'], PROBLEM)
        self.assertEqual(p.projection['coverage']['runs'], 4)
        self.assertNotIn('commit', shape(p.input)['attempts'][0])

    def test_result_projection_matrix(self):
        cases = [('compile_failure', 'compile_error', 'not_run', None),
                 ('execution_failure', 'runtime_error', 'not_run', None),
                 ('correctness_failure', 'succeeded', 'fail', None),
                 ('timeout', 'timeout', 'not_run', None),
                 ('inconclusive', 'succeeded', 'pass', None),
                 ('generation_failure', None, None, None),
                 ('incomplete', None, None, None),
                 ('invalid_measurement', None, None, None)]
        for index, (scenario, status, correctness, latency) in enumerate(cases):
            self.f.run('Run:' + str(index), scenario=scenario)
        self.f.run('Run:cancel', cancel_after='compile')
        p = self.f.project()
        rows = {r['rsi_refs']['run_id']: r for r in p.projection['rows']}
        public = {r['run_id']: r['result'] for r in runs(p.input)}
        for index, (scenario, status, correctness, latency) in enumerate(cases):
            with self.subTest(scenario=scenario):
                row = rows['Run:' + str(index)]
                if status is None:
                    self.assertEqual(row['projection_status'], 'unprojected')
                    self.assertIsNone(row['result'])
                else:
                    self.assertEqual(public[row['run_id']]['execution_status'], status)
                    self.assertEqual(public[row['run_id']]['correctness'], correctness)
                    self.assertEqual(public[row['run_id']]['latency_us'], latency)
        self.assertEqual(public[rows['Run:cancel']['run_id']]['execution_status'], 'cancelled')
        self.assertEqual(p.projection['coverage']['runs'], 9)

    def test_missing_and_trace_scopes_cannot_export_public_latency(self):
        self.f.run()
        for scope in ('unknown', 'trace'):
            with self.subTest(scope=scope):
                self.f.catalog['measurement_bindings'][0]['scope_kind'] = scope
                r = runs(self.f.project().input)[0]
                self.assertIsNone(r['result']['latency_us'])
        self.f.catalog['measurement_bindings'] = []
        self.assertIsNone(runs(self.f.project().input)[0]['result']['latency_us'])

    def test_catalog_facts_must_match_archived_values(self):
        self.f.run()
        for mutation in ('dtype', 'method', 'duplicate', 'smuggled', 'source', 'scope'):
            catalog = deepcopy(self.f.catalog)
            if mutation == 'dtype':
                del catalog['bindings'][0]['problem']['input_signature']['x']['dtype']
            elif mutation == 'method':
                catalog['methods'][0]['algorithm_id'] = 'CON'
            elif mutation == 'duplicate':
                catalog['bindings'].append(deepcopy(catalog['bindings'][0]))
            elif mutation == 'smuggled':
                catalog['bindings'][0]['problem']['parameters']['raw_llo'] = 'HLO text'
            elif mutation == 'source':
                catalog['bindings'][0]['problem_sources'][0]['record_id'] = 'Plan:A'
            else:
                catalog['measurement_bindings'][0]['protocol_digest'] = '0' * 64
            with self.subTest(mutation=mutation), self.assertRaises(self.api.MemoryProjectionError):
                self.api.project_memory(self.f.freeze(), catalog)

    def test_snapshot_is_detached_and_new_completion_never_leaks(self):
        self.f.run()
        sid = self.f.snapshot()
        frozen = self.api.freeze_memory_source(self.f.store, (sid,), source_namespace='fixture-repository')
        original = self.api.project_memory(frozen, self.f.catalog)
        self.f.run('Run:later')
        replay = self.api.project_memory(frozen, self.f.catalog)
        self.assertEqual(replay.input, original.input)
        self.assertEqual(replay.projection, original.projection)
        self.assertEqual(replay.projection['coverage']['runs'], 1)

    def test_artifact_corruption_is_rejected(self):
        result = self.f.run()
        frozen = self.f.freeze()
        ref = result['receipt_refs']['benchmark']
        path = self.f.store.artifacts.root / 'sha256' / ref['digest'][:2] / ref['digest']
        path.write_bytes(b'changed')
        with self.assertRaises((self.api.MemoryProjectionError, ValueError)):
            self.api.project_memory(frozen, self.f.catalog)

    def test_result_llo_is_availability_only_and_keeps_original_identity(self):
        self.f.run()
        frozen = self.f.freeze()
        from memory_fixtures import attach_llo
        result_id = next(r.id for r in self.f.store.history('Task:A') if isinstance(r, Decision)
                         and r.details.get('type') == 'workflow_result.v1')
        link = attach_llo(self.f, result_id)
        p = self.f.project()
        self.assertEqual(runs(p.input)[0]['result']['llo'], 'recorded')
        self.assertEqual(runs(p.input)[0]['result']['latency_us'], 503.94)
        row = p.projection['rows'][0]
        self.assertEqual(row['compiler_links'][0]['link_id'], link.id)
        self.assertEqual(row['compiler_links'][0]['source_link']['status'], 'declared_unverified')
        self.assertEqual(row['rsi_refs']['result_id'], result_id)
        self.assertEqual(runs(self.api.project_memory(frozen, self.f.catalog).input)[0]['result']['llo'], 'not_collected')
        self.assertNotIn('raw_report_ref', runs(p.input)[0]['result'])

    def test_valid_timing_rejects_nonmeasurement_ancestor(self):
        self.f.run()
        frozen = self.f.freeze()
        real = frozen.get
        from rsi_kernel_agent.contracts import Evidence
        timing = next(r for r in frozen.history() if type(r) is Evidence and r.evidence_kind == 'measured_timing')
        ancestor = replace(timing, id='untrusted-input', evidence_kind='model_predicted')
        changed = replace(timing, input_ids=(ancestor.id,))
        from unittest.mock import patch
        def getter(s, rid):
            return changed if rid == timing.id else ancestor if rid == ancestor.id else real(rid)
        with patch.object(type(frozen), 'get', getter), self.assertRaises(self.api.MemoryProjectionError):
            self.api.project_memory(frozen, self.f.catalog)

    def test_result_statements_must_match_receipt_classification(self):
        self.f.run(scenario='inconclusive')
        frozen = self.f.freeze()
        real = frozen.get
        marker = next(r for r in frozen.history() if isinstance(r, Decision) and r.details.get('type') == 'workflow_result.v1')
        changed = deepcopy(marker.details)
        changed['result']['classification'] = 'correct_faster'
        from unittest.mock import patch
        with patch.object(type(frozen), 'get', lambda s, rid: replace(marker, details=changed) if rid == marker.id else real(rid)):
            with self.assertRaises(self.api.MemoryProjectionError):
                self.api.project_memory(frozen, self.f.catalog)

    def test_readonly_open_never_creates_missing_paths(self):
        self.f.run()
        sid = self.f.snapshot()
        source = self.api.open_memory_source(self.f.store.db_path, self.f.store.artifacts.root)
        p = self.api.project_memory(self.api.freeze_memory_source(source, (sid,),
            source_namespace='fixture-repository'), self.f.catalog)
        self.assertEqual(runs(p.input)[0]['result']['latency_us'], 503.94)
        target = Path(self.temp.name) / 'absent'
        with self.assertRaises(self.api.MemoryProjectionError):
            self.api.open_memory_source(target / 'facts.sqlite', target / 'blobs')
        self.assertFalse(target.exists())

    def test_nonpositive_nonfinite_or_boolean_latency_is_never_exported(self):
        self.f.run()
        frozen = self.f.freeze()
        real = frozen.get
        marker = next(r for r in frozen.history() if isinstance(r, Decision) and r.details.get('type') == 'workflow_result.v1')
        evaluation = real(marker.details['result']['evaluation_id'])
        from unittest.mock import patch
        for number in (True, 0, -1, float('nan'), float('inf')):
            changed = deepcopy(marker.details)
            changed['result']['latency_ms'] = number
            def getter(source, rid):
                if rid == marker.id: return replace(marker, details=changed)
                if rid == evaluation.id: return replace(evaluation, latency_ms=number)
                return real(rid)
            with self.subTest(number=number), patch.object(type(frozen), 'get', getter):
                with self.assertRaises(self.api.MemoryProjectionError):
                    self.api.project_memory(frozen, self.f.catalog)

    def test_saved_context_without_archived_result_is_not_promoted(self):
        from rsi_kernel_agent.contracts import Run
        self.f.run()
        self.f.context('Context:saved', provenance='saved')
        self.f.store.append(Run('Run:saved', 'Candidate:A', 'Context:saved'), 'Run:saved')
        p = self.f.project()
        row = next(r for r in p.projection['rows'] if r['rsi_refs']['run_id'] == 'Run:saved')
        self.assertEqual(row['source_context']['provenance'], 'saved')
        self.assertEqual(row['projection_status'], 'unprojected')
        self.assertIsNone(row['rsi_refs']['result_id'])
        self.assertEqual(len(runs(p.input)), 1)

    def test_all_unprojected_draft_retains_rows_without_fake_kernel(self):
        self.f.candidate()
        p = self.f.project()
        self.assertEqual(p.input['kernels'], [])
        self.assertEqual(p.projection['coverage']['unrun_candidates'], 1)
        from rsi_kernel_agent.workflow.memory import publish_memory
        target = Path(self.temp.name) / 'empty-view'
        with self.assertRaises(self.api.MemoryProjectionError) as error:
            publish_memory(p, target, expect_revision=0)
        self.assertEqual(error.exception.code, 'NO_EXPORTABLE_RESULTS')
        self.assertFalse(target.exists())

    def test_pending_runs_and_unrun_candidates_are_not_fake_results(self):
        self.f.run()
        self.f.run('Run:pending', pending=True)
        self.f.candidate('Candidate:unrun')
        p = self.f.project()
        self.assertEqual(len(runs(p.input)), 1)
        self.assertEqual(p.projection['coverage']['runs'], 2)
        self.assertEqual(p.projection['coverage']['unrun_candidates'], 1)
        pending = next(r for r in p.projection['rows'] if r['rsi_refs']['run_id'] == 'Run:pending')
        self.assertEqual(pending['source_status']['execution_status'], 'not_run')
        self.assertIsNone(pending['result'])

    def test_different_context_and_result_claims_cannot_be_forged(self):
        self.f.run()
        frozen = self.f.freeze()
        real = frozen.get
        result_id = next(r.id for r in self.f.store.history('Task:A') if isinstance(r, Decision)
                         and r.details.get('type') == 'workflow_result.v1')
        from unittest.mock import patch
        changed = deepcopy(record_to_dict(real(result_id)))
        changed['details']['result']['latency_ms'] = 999
        from rsi_kernel_agent.contracts import record_from_dict
        with patch.object(type(frozen), 'get', lambda s, rid: record_from_dict('Decision', changed)
                          if rid == result_id else real(rid)):
            with self.assertRaises(self.api.MemoryProjectionError):
                self.api.project_memory(frozen, self.f.catalog)


class RealProjectionTests(unittest.TestCase):
    def setUp(self):
        require_adapter(self)

    def test_case_cannot_cite_a_sibling_problem(self):
        from memory_fixtures import RealFixture
        with tempfile.TemporaryDirectory() as root:
            f = RealFixture(root, multi_case=True)
            f.catalog['bindings'][0]['problem'] = deepcopy(f.catalog['bindings'][1]['problem'])
            f.catalog['bindings'][0]['problem_sources'] = deepcopy(f.catalog['bindings'][1]['problem_sources'])
            from rsi_kernel_agent.memory_projection import MemoryProjectionError
            with self.assertRaises(MemoryProjectionError): f.project()

    def test_same_shape_same_candidate_cannot_silently_choose_case_tuning(self):
        from memory_fixtures import RealFixture
        with tempfile.TemporaryDirectory() as root:
            f = RealFixture(root, multi_case=True, same_problem=True)
            for i, binding in enumerate(f.catalog['bindings']):
                binding['tuning_sources'] = [{'record_id': 'workload', 'json_pointer': f'/spec/cases/{i}/tuning', 'target_pointer': ''}]
            from rsi_kernel_agent.memory_projection import MemoryProjectionError
            with self.assertRaises(MemoryProjectionError): f.project()

    def test_real_protocol_statistics_and_cases_are_not_duplicate_measurements(self):
        from memory_fixtures import RealFixture
        with tempfile.TemporaryDirectory() as root:
            f = RealFixture(root, multi_case=True)
            p = f.project()
            self.assertEqual(p.projection['coverage']['runs'], 1)
            self.assertEqual(p.projection['coverage']['projected_run_cases'], 2)
            self.assertEqual(sorted(r['result']['latency_us'] for r in runs(p.input) if r['result']['latency_us'] is not None), [3000.0])
            measured = next(r for r in runs(p.input) if r['result']['latency_us'] is not None)
            self.assertEqual(measured['result']['samples'], 3)
            self.assertIsNone(measured['result']['p90_latency_us'])
            self.assertTrue(all(r['source_context']['provenance'] == 'real' for r in p.projection['rows']))

    def test_sequence_overlap_and_empty_profile_are_not_confirmed(self):
        from memory_fixtures import RealFixture, clone_records, project_store, rewrite_refs
        from rsi_kernel_agent.contracts import ArtifactRef, Evidence, canonical_json, record_from_dict
        from dataclasses import asdict
        for mode in ('overlap', 'empty_profile'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                f = RealFixture(Path(root) / 'original')
                old_ref = f.result['receipt_refs']['profile']
                receipt = json.loads(f.store.artifacts.read(ArtifactRef(**old_ref)))
                refs = {}
                if mode == 'overlap':
                    receipt['outputs']['lease']['started_ns'] = 15
                else:
                    report_ref = receipt['outputs']['report_ref']
                    report = json.loads(f.store.artifacts.read(ArtifactRef(**report_ref)))
                    report['groups'] = []
                    refs[report_ref['digest']] = asdict(f.store.artifacts.put(canonical_json(report).encode()))
                    receipt = rewrite_refs(receipt, refs)
                refs[old_ref['digest']] = asdict(f.store.artifacts.put(canonical_json(receipt).encode()))
                def transform(record):
                    value = rewrite_refs(record_to_dict(record), refs)
                    if type(record) is Evidence and record.source.get('stage') == 'profile':
                        value['value']['outputs'] = deepcopy(receipt['outputs'])
                    return record_from_dict(type(record).__name__, value)
                cloned = clone_records(Path(root) / 'altered', f.store, f.store.history('task'), transform)
                from rsi_kernel_agent.memory_projection import MemoryProjectionError
                with self.assertRaises(MemoryProjectionError): project_store(cloned, f.catalog, 'task')

    def test_profile_failed_retains_benchmark_fact_without_public_success(self):
        from memory_fixtures import RealFixture
        with tempfile.TemporaryDirectory() as root:
            f = RealFixture(root, profile_failed=True)
            p = f.project()
            self.assertEqual(p.input['kernels'], [])
            row = p.projection['rows'][0]
            self.assertEqual(row['projection_status'], 'unprojected')
            self.assertEqual(row['source_status']['classification'], 'profile_failed')
            self.assertEqual(row['source_status']['latency_ms'], 3.0)
            self.assertIsNone(row['result'])


if __name__ == '__main__':
    unittest.main()
