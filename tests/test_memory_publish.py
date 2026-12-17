"""Whole-snapshot retention, CAS publication and interruption contracts."""
from copy import deepcopy
from pathlib import Path
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_fixtures import Fixture, attach_llo, require_adapter, runs, shape


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        if os.name == 'nt':
            self.temp.name = chr(92) * 2 + '?' + chr(92) + self.temp.name
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.f = Fixture(self.root / 'rsi')
        self.api = require_adapter(self)
        self.assertIsNotNone(importlib.util.find_spec('rsi_kernel_agent.workflow.memory'),
                             'Missing approved snapshot publisher')
        from rsi_kernel_agent.workflow import memory
        self.publisher = memory
        self.target = self.root / 'view'

    def publish(self, revision=0):
        return self.publisher.publish_memory(self.f.project(), self.target, expect_revision=revision)

    def current(self):
        current = json.loads((self.target / 'current.json').read_bytes())
        directory = self.target / 'generations' / current['generation_id']
        return current, json.loads((directory / 'input.json').read_bytes()), json.loads((directory / 'projection.json').read_bytes())

    def test_pending_state_changes_do_not_block_new_results(self):
        from rsi_kernel_agent.contracts import RunEvent
        self.f.run()
        self.f.run('Run:pending', pending=True)
        self.publish()
        self.f.store.transition(RunEvent('defer', 'Run:pending', 'not_run', 'deferred', 'Waiting for budget'), None, 'defer')
        self.publish(1)
        self.f.store.transition(RunEvent('start', 'Run:pending', 'running', 'active', 'Started'), 'defer', 'start')
        self.f.run('Run:new')
        self.publish(2)
        _, data, index = self.current()
        self.assertEqual(len(runs(data)), 2)
        pending = next(r for r in index['rows'] if r['rsi_refs'].get('run_id') == 'Run:pending')
        self.assertEqual(pending['source_status']['execution_status'], 'running')
        self.assertEqual(pending['projection_status'], 'unprojected')

    def test_terminal_event_can_gain_its_original_completion_marker(self):
        from memory_fixtures import clone_records
        from rsi_kernel_agent.contracts import Decision
        self.f.run()
        self.f.run('Run:late')
        records = self.f.store.history('Task:A')
        marker = next(r for r in records if type(r) is Decision and r.target_id == 'Run:late'
                      and r.details.get('type') == 'workflow_result.v1')
        store = clone_records(self.root / 'interrupted', self.f.store, records,
                              lambda r: None if r.id == marker.id else r)
        def project(key):
            snapshot = store.create_snapshot('Task:A', key)['id']
            return self.api.project_memory(self.api.freeze_memory_source(store, (snapshot,),
                source_namespace=self.f.catalog['source_namespace']), self.f.catalog)
        before = project('before-marker')
        row = next(r for r in before.projection['rows'] if r['rsi_refs']['run_id'] == 'Run:late')
        self.assertEqual(row['source_status']['execution_status'], 'succeeded')
        self.assertEqual(row['projection_reason'], 'missing_archived_result')
        old = self.publisher.publish_memory(before, self.target, expect_revision=0)
        pointer = (self.target / 'current.json').read_bytes()
        store.append(marker, 'late-marker')
        after = project('after-marker')
        for field, changed in (('event_id', 'Run:late:start'), ('execution_status', 'failed'), ('scheduling_status', 'deferred')):
            with self.subTest(field=field):
                index = after.projection
                new = next(r for r in index['rows'] if r['rsi_refs']['run_id'] == 'Run:late')
                new['source_status'][field] = changed
                with self.assertRaises(self.api.MemoryProjectionError):
                    self.publisher.publish_memory(self.api.MemoryProjection(after.input, index), self.target, expect_revision=1)
                self.assertEqual((self.target / 'current.json').read_bytes(), pointer)
        result = self.publisher.publish_memory(after, self.target, expect_revision=1)
        self.assertEqual(result['revision'], 2)
        current = self.publisher.read_generation(self.target)
        new = next(r for r in current['projection']['rows'] if r['rsi_refs']['run_id'] == 'Run:late')
        self.assertEqual(new['source_status']['event_id'], row['source_status']['event_id'])
        self.assertEqual(new['rsi_refs']['result_id'], marker.id)
        self.assertEqual(new['result']['latency_us'], 503.94)
        self.assertEqual(len(runs(current['input'])), 2)
        self.assertFalse(self.publisher.publish_memory(after, self.target, expect_revision=2)['written'])
        historical = self.publisher.read_generation(self.target, old['generation_id'])
        self.assertEqual(len(runs(historical['input'])), 1)
        self.assertIsNone(next(r for r in historical['projection']['rows'] if r['rsi_refs']['run_id'] == 'Run:late')['rsi_refs']['result_id'])

    def test_cross_task_record_id_conflict_is_rejected_before_pointer_switch(self):
        from rsi_kernel_agent.contracts import (Task, Workload, EvaluationContext, Strategy, Plan, ParentCandidate,
                                              Candidate, Run, record_from_dict, record_to_dict)
        from rsi_kernel_agent.store import ExperimentStore
        from memory_fixtures import project_store
        self.f.run()
        self.publish()
        before = (self.target / 'current.json').read_bytes()
        other = ExperimentStore(self.root / 'other/db.sqlite', self.root / 'other/blobs')
        mapping = {'Task:A': 'Task:B', 'Work:A': 'Work:B', 'Strategy:A': 'Strategy:B', 'Plan:A': 'Plan:B',
                   'Parent:A': 'Parent:B', 'Candidate:A': 'Candidate:B'}
        def remap(value):
            if isinstance(value, str): return mapping.get(value, value)
            if isinstance(value, dict): return {k: remap(v) for k, v in value.items()}
            if isinstance(value, list): return [remap(v) for v in value]
            return value
        for record in self.f.store.history('Task:A'):
            if type(record) in (Task, Workload, EvaluationContext, Strategy, Plan, ParentCandidate, Candidate):
                changed = record_from_dict(type(record).__name__, remap(record_to_dict(record)))
                other.append(changed, changed.id)
        other.append(Run('Run:B', 'Candidate:B', 'Context:A'), 'Run:B')
        catalog = remap(deepcopy(self.f.catalog))
        catalog['bindings'][0]['tuning_sources'] = []
        projection = project_store(other, catalog, 'Task:B')
        with self.assertRaises(self.api.MemoryProjectionError):
            self.publisher.publish_memory(projection, self.target, expect_revision=1)
        self.assertEqual((self.target / 'current.json').read_bytes(), before)
        self.assertEqual(self.publisher.read_generation(self.target)['current']['revision'], 1)

    def test_unrun_placeholder_is_superseded_when_candidate_gets_a_run(self):
        self.f.run()
        self.f.candidate('Candidate:late')
        old = self.publish()
        self.f.run('Run:late', candidate='Candidate:late')
        self.publish(1)
        _, _, index = self.current()
        self.assertEqual(index['coverage']['unrun_candidates'], 0)
        self.assertFalse(any(r['rsi_refs'].get('candidate_id') == 'Candidate:late' and r['rsi_refs'].get('run_id') is None
                             for r in index['rows']))
        self.assertEqual(self.publisher.read_generation(self.target, old['generation_id'])['projection']['coverage']['unrun_candidates'], 1)

    def test_legacy_shape_alias_applies_to_pending_rows_and_completion(self):
        external_fixture = Fixture(self.root / 'external')
        external_fixture.run()
        base = external_fixture.project().input
        s = shape(base)
        s['shape_id'] = 'legacy-shape'
        s['attempts'][0]['attempt_id'] = 'legacy-attempt'
        s['attempts'][0]['runs'][0]['run_id'] = 'legacy-run'
        self.f.run('Run:pending', pending=True)
        incoming = self.api.merge_memory(base, None, self.f.project())
        self.publisher.publish_memory(incoming, self.target, expect_revision=0)
        self.assertEqual({r['shape_id'] for r in self.current()[2]['rows']}, {'legacy-shape'})
        self.f.run('Run:pending')
        self.publish(1)
        self.assertEqual(len(runs(self.current()[1])), 2)

    def test_baseline_selects_the_only_timed_case_of_its_result(self):
        from memory_fixtures import RealFixture
        f = RealFixture(self.root / 'real', multi_case=True, same_problem=True)
        p = f.project()
        row = next(r for r in p.projection['rows'] if r['case_id'] == 'tiny')
        f.catalog['baselines'] = [{'kernel_id': row['kernel_id'], 'algorithm_id': row['algorithm_id'],
                                 'shape_id': row['shape_id'], 'context_id': 'context', 'result_id': row['rsi_refs']['result_id']}]
        merged = self.api.merge_memory(None, None, f.project())
        self.assertEqual(shape(merged.input)['baseline_run_id'], row['run_id'])

    def test_new_rsi_baseline_cannot_select_an_external_unknown_context(self):
        external = Fixture(self.root / 'external')
        external.run()
        base = external.project().input
        self.f.candidate()
        self.f.catalog['baselines'] = [{'kernel_id': 'vector', 'algorithm_id': 'elementwise',
            'shape_id': shape(base)['shape_id'], 'context_id': None, 'result_id': None}]
        with self.assertRaises(self.api.MemoryProjectionError):
            self.api.merge_memory(base, None, self.f.project())

    def test_base_optional_display_name_is_preserved(self):
        self.f.run()
        incoming = self.f.project()
        base = deepcopy(incoming.input)
        base['kernels'][0]['algorithms'][0]['display_name'] = 'Human readable method'
        shape(base)['attempts'][0]['attempt_id'] = 'external-attempt'
        shape(base)['attempts'][0]['runs'][0]['run_id'] = 'external-run'
        merged = self.api.merge_memory(base, None, incoming)
        self.assertEqual(len(runs(merged.input)), 2)
        self.assertEqual(merged.input['kernels'][0]['algorithms'][0]['display_name'], 'Human readable method')

    def test_late_llo_on_unprojected_result_does_not_block_publish(self):
        self.f.run()
        self.f.run('Run:invalid', scenario='invalid_measurement')
        self.publish()
        row = next(r for r in self.f.project().projection['rows'] if r['rsi_refs']['run_id'] == 'Run:invalid')
        attach_llo(self.f, row['rsi_refs']['result_id'])
        self.publish(1)
        updated = next(r for r in self.current()[2]['rows'] if r['rsi_refs']['run_id'] == 'Run:invalid')
        self.assertEqual(updated['projection_status'], 'unprojected')
        self.assertTrue(updated['compiler_links'])

    def test_multiple_enrichments_stay_idempotent_on_retry(self):
        self.f.run()
        self.f.run('Run:pending', pending=True)
        row = next(r for r in self.f.project().projection['rows'] if r['rsi_refs']['run_id'] == 'Run:A')
        self.f.catalog['baselines'] = [{k: row[k] for k in ('kernel_id', 'algorithm_id', 'shape_id')} |
                                      {'context_id': 'Context:A', 'result_id': row['rsi_refs']['result_id']}]
        self.publish()
        self.f.run('Run:pending')
        self.f.context('Context:B')
        self.f.run('Run:B', context='Context:B')
        p = self.f.project()
        second = self.publisher.publish_memory(p, self.target, expect_revision=1)
        repeated = self.publisher.publish_memory(p, self.target, expect_revision=2)
        self.assertFalse(repeated['written'])
        self.assertEqual(second['generation_id'], repeated['generation_id'])

    def test_staging_rename_does_not_interrupt_pinned_history(self):
        self.f.run()
        old = self.publish()
        staging = self.api.safe_path(self.target / 'generations/.staging-interleave')
        staging.mkdir()
        destination = staging.parent / ('g-' + '0' * 64)
        original = type(staging).is_dir
        def interleave(path):
            if path == staging and staging.exists(): os.replace(staging, destination)
            return original(path)
        with patch.object(type(staging), 'is_dir', interleave):
            result = self.publisher.read_generation(self.target, old['generation_id'])
        self.assertEqual(result['generation_id'], old['generation_id'])

    def test_recovery_removes_only_its_redundant_staging(self):
        self.f.run()
        self.publish()
        self.f.run('Run:new')
        original = os.replace
        def fail_pointer(src, dst):
            if Path(dst).name == 'current.json': raise OSError('injected interruption')
            return original(src, dst)
        with patch('os.replace', side_effect=fail_pointer), self.assertRaises(OSError): self.publish(1)
        self.publish(1)
        staging = [p for p in (self.target / 'generations').iterdir() if p.name.startswith('.staging-')]
        self.assertEqual(staging, [])

    @unittest.skipUnless(os.name == 'nt', 'Windows pointer-sharing regression')
    def test_transient_pointer_reader_does_not_make_publish_fail(self):
        self.f.run()
        self.publish()
        self.f.run('Run:new')
        import threading
        original = os.replace
        handle = (self.target / 'current.json').open('rb')
        released = threading.Event()
        def replace_and_release(src, dst):
            try:
                return original(src, dst)
            except PermissionError:
                handle.close()
                released.set()
                raise
        try:
            with patch('os.replace', side_effect=replace_and_release): result = self.publish(1)
            self.assertTrue(result['written'])
            self.assertTrue(released.is_set())
            self.assertEqual(self.current()[0]['revision'], 2)
        finally:
            handle.close()

    def test_union_keeps_success_failure_and_is_idempotent(self):
        self.f.run()
        self.f.run('Run:failed', scenario='compile_failure')
        first = self.publish()
        before = {p.relative_to(self.target).as_posix(): p.read_bytes() for p in self.target.rglob('*') if p.is_file()}
        same = self.publish(1)
        self.assertFalse(same['written'])
        self.assertEqual(same['generation_id'], first['generation_id'])
        self.assertEqual(before, {p.relative_to(self.target).as_posix(): p.read_bytes() for p in self.target.rglob('*') if p.is_file()})
        self.f.run('Run:new')
        second = self.publish(1)
        self.assertEqual(second['revision'], 2)
        cur, document, projection = self.current()
        self.assertEqual(len(runs(document)), 3)
        self.assertIn('compile_error', [r['result']['execution_status'] for r in runs(document)])
        self.assertTrue((self.target / 'generations' / first['generation_id']).is_dir())
        self.assertEqual(projection['previous_generation'], first['generation_id'])

    def test_base_input_keeps_other_kernels_and_external_zero(self):
        self.f.run()
        incoming = self.f.project()
        external = deepcopy(incoming.input)
        external['kernels'][0]['kernel_id'] = 'external'
        external['kernels'][0]['algorithms'][0]['shapes'][0]['shape_id'] = 'legacy-name'
        runs(external)[0]['result']['mxu'] = 0
        merged = self.api.merge_memory(external, None, incoming)
        self.publisher.publish_memory(merged, self.target, expect_revision=0)
        _, doc, index = self.current()
        self.assertEqual({k['kernel_id'] for k in doc['kernels']}, {'vector', 'external'})
        self.assertEqual(index['coverage']['external_rows'], 1)
        self.assertEqual(next(r for r in runs(doc) if r['result']['mxu'] == 0)['result']['mxu'], 0)
        self.f.run('Run:new')
        self.publish(1)
        self.assertEqual(len(runs(self.current()[1])), 3)

    def test_same_problem_base_shape_alias_is_retained(self):
        self.f.run()
        incoming = self.f.project()
        external = deepcopy(incoming.input)
        s = shape(external)
        s['shape_id'] = 'legacy-shape'
        s['attempts'][0]['attempt_id'] = 'legacy-attempt'
        s['attempts'][0]['runs'][0]['run_id'] = 'legacy-run'
        merged = self.api.merge_memory(external, None, incoming)
        self.assertEqual(len(merged.input['kernels'][0]['algorithms'][0]['shapes']), 1)
        self.assertEqual(shape(merged.input)['shape_id'], 'legacy-shape')
        self.assertEqual({r['shape_id'] for r in merged.projection['rows']}, {'legacy-shape'})

    def test_stale_cas_and_backward_snapshot_leave_bytes_unchanged(self):
        self.f.run()
        old = self.f.project()
        self.publish()
        self.f.run('Run:new')
        self.publish(1)
        before = (self.target / 'current.json').read_bytes()
        with self.assertRaises(self.api.MemoryProjectionError):
            self.publisher.publish_memory(self.f.project(), self.target, expect_revision=1)
        with self.assertRaises(self.api.MemoryProjectionError):
            self.publisher.publish_memory(old, self.target, expect_revision=2)
        self.assertEqual((self.target / 'current.json').read_bytes(), before)

    def test_identity_conflict_does_not_drop_previous_history(self):
        self.f.run()
        self.publish()
        incoming = self.f.project()
        data = incoming.input
        runs(data)[0]['result']['latency_us'] = 1
        changed = self.api.MemoryProjection(data, incoming.projection)
        with self.assertRaises(self.api.MemoryProjectionError):
            self.publisher.publish_memory(changed, self.target, expect_revision=1)
        self.assertEqual(runs(self.current()[1])[0]['result']['latency_us'], 503.94)

    def test_late_llo_enrichment_keeps_latency_and_old_generation(self):
        self.f.run()
        old = self.publish()
        result_id = self.f.project().projection['rows'][0]['rsi_refs']['result_id']
        attach_llo(self.f, result_id)
        new = self.publish(1)
        self.assertNotEqual(old['generation_id'], new['generation_id'])
        _, doc, index = self.current()
        self.assertEqual(runs(doc)[0]['result']['llo'], 'recorded')
        self.assertEqual(runs(doc)[0]['result']['latency_us'], 503.94)
        self.assertTrue(any(e['kind'] == 'compiler_information_added' for e in index['enrichments']))

    def test_baseline_with_second_context_is_withdrawn_not_deleted(self):
        self.f.run()
        initial = self.f.project()
        row = initial.projection['rows'][0]
        self.f.catalog['baselines'] = [{'kernel_id': 'vector', 'algorithm_id': 'elementwise',
            'shape_id': row['shape_id'], 'context_id': 'Context:A', 'result_id': row['rsi_refs']['result_id']}]
        self.publish()
        self.assertEqual(shape(self.current()[1])['baseline_run_id'], row['run_id'])
        self.f.context('Context:B')
        self.f.run('Run:B', context='Context:B')
        self.publish(1)
        _, doc, index = self.current()
        self.assertNotIn('baseline_run_id', shape(doc))
        self.assertEqual(len(runs(doc)), 2)
        self.assertTrue(any(e['kind'] == 'baseline_withdrawn' for e in index['enrichments']))

    def test_crash_before_pointer_preserves_previous_generation(self):
        self.f.run()
        old = self.publish()
        self.f.run('Run:new')
        import os
        original = os.replace
        def fail_pointer(src, dst):
            if Path(dst).name == 'current.json':
                raise OSError('simulated interruption')
            return original(src, dst)
        with patch('os.replace', side_effect=fail_pointer), self.assertRaises(OSError):
            self.publish(1)
        self.assertEqual(self.current()[0]['generation_id'], old['generation_id'])
        recovered = self.publish(1)
        self.assertEqual(recovered['revision'], 2)
        self.assertEqual(len(runs(self.current()[1])), 2)

    def test_foreign_files_and_nested_target_cannot_be_overwritten(self):
        self.f.run()
        self.target.mkdir()
        (self.target / 'my-notes.txt').write_text('keep me')
        with self.assertRaises(self.api.MemoryProjectionError):
            self.publish()
        self.assertEqual((self.target / 'my-notes.txt').read_text(), 'keep me')
        with self.assertRaises(self.api.MemoryProjectionError):
            self.publisher.publish_memory(self.f.project(), self.f.store.artifacts.root, expect_revision=0)

    def test_two_publishers_cannot_overwrite_one_revision(self):
        self.f.run()
        self.publish()
        self.f.run('Run:new')
        projection = self.f.project()
        import threading
        start = threading.Barrier(2)
        outcomes = []
        def worker():
            start.wait()
            try:
                outcomes.append(self.publisher.publish_memory(projection, self.target, expect_revision=1))
            except self.api.MemoryProjectionError as exc:
                outcomes.append(exc.code)
        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads: t.start()
        for t in threads: t.join(30)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(len([v for v in outcomes if type(v) is dict and v['written']]), 1)
        self.assertEqual(len([v for v in outcomes if v in ('PUBLISH_BUSY', 'REVISION_CONFLICT')]), 1)
        self.assertEqual(self.current()[0]['revision'], 2)
        self.assertEqual(len(runs(self.current()[1])), 2)

    def test_pending_run_can_gain_completion_without_replacing_other_rows(self):
        self.f.run()
        self.f.run('Run:pending', pending=True)
        self.publish()
        self.f.run('Run:pending')
        self.publish(1)
        _, data, index = self.current()
        self.assertEqual(len(runs(data)), 2)
        self.assertEqual(index['coverage']['unprojected_run_cases'], 0)
        self.assertTrue(any(e['kind'] == 'archived_completion_added' for e in index['enrichments']))

    def test_import_and_validation_failure_cannot_switch_current(self):
        self.f.run()
        first = self.publish()
        self.f.run('Run:new')
        from kernel_memory.services import memory_input, output_memory
        for target, name in ((memory_input, 'import_memory_input'), (output_memory, 'verify_output_memory')):
            with self.subTest(failure=name), patch.object(target, name, side_effect=ValueError('interruption')):
                with self.assertRaises(ValueError): self.publish(1)
            self.assertEqual(self.current()[0]['generation_id'], first['generation_id'])
        self.assertEqual(self.publish(1)['revision'], 2)

    @unittest.skipUnless(os.name == 'nt', 'Windows junction regression')
    def test_windows_junction_root_is_rejected(self):
        self.f.run()
        destination = self.root / 'untouched'
        destination.mkdir()
        import subprocess
        # cmd accepts ordinary drive paths; extended paths are only needed for deeply nested generated files.
        strip = lambda p: str(p)[4:] if str(p).startswith(chr(92) * 2 + '?' + chr(92)) else str(p)
        result = subprocess.run(['cmd.exe', '/c', 'mklink', '/J', strip(self.target), strip(destination)],
                                capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.addCleanup(lambda: self.target.rmdir() if self.target.is_junction() else None)
        with self.assertRaises(self.api.MemoryProjectionError): self.publish()
        self.assertEqual(list(destination.iterdir()), [])

    def test_dry_run_writes_nothing_and_rejects_wrong_revision(self):
        self.f.run()
        projection = self.f.project()
        result = self.publisher.publish_memory(projection, self.target, expect_revision=0, dry_run=True)
        self.assertFalse(result['written'])
        self.assertEqual(result['counts']['runs'], 1)
        self.assertFalse(self.target.exists())
        self.publish()
        with self.assertRaises(self.api.MemoryProjectionError):
            self.publisher.publish_memory(projection, self.target, expect_revision=0, dry_run=True)


if __name__ == '__main__':
    unittest.main()
