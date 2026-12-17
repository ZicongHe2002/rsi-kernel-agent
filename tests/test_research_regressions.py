"""Regression cases from the bounded offline-research review; synthetic stores only."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import tempfile
import unittest

from research_fixtures import specification, proposal
from test_research_review import host_review
from rsi_kernel_agent.contracts import ArtifactRef, Decision, canonical_json
from rsi_kernel_agent.profiler.analyzer import Analyzer
from rsi_kernel_agent.profiler.inputs import load_manifest
from rsi_kernel_agent.profiler.research import digest
from rsi_kernel_agent.workflow import research as api
from rsi_kernel_agent.workflow.diagnostics import capture_baseline_diagnostic, read_diagnostic, _spec
from rsi_kernel_agent.workflow.intake import _publication


class ResearchRegressionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store, self.spec, _ = specification(Path(self.temp.name))

    def diagnostic(self, *, changes=None, runless=False, key='new-diagnostic'):
        spec = _spec(read_diagnostic(self.store,
            self.spec['analysis_request']['environment']['baseline_diagnostic']['bundle_id']))
        spec['binding'].update(changes or {})
        if runless:
            spec['binding']['run_id'] = None
            spec['evaluation_id'] = None
        marker = capture_baseline_diagnostic(self.store, spec, key=key)
        raw = self.spec['analysis_request']
        raw['environment']['baseline_diagnostic']['bundle_id'] = marker.id
        raw['strategies'][0]['snapshot_id'] = self.store.create_snapshot('task', key + '-snapshot')['id']
        if runless:
            raw['strategies'][0].update(run_id=None, benchmark_ids=[])

    async def prepare(self, key='input'):
        marker = await api.prepare_research(self.store, None, self.spec, key=key)
        return marker, api.research_manifest(self.store, marker.id)

    def analyze(self, manifest, value=None, *, m=2):
        analyzer = Analyzer(manifest, artifacts=self.store.artifacts)
        analyzer.advance({'tool_calls':[dict(id='cost', name='calculate', arguments=dict(
            model='compute_memory', inputs=dict(m=m,n=3,k=4,dtype_bytes=8),
            evidence_refs=['source:A'], assumptions=['Synthetic component dimensions']))]})
        return analyzer.advance({'final': value or proposal()})

    async def test_repaired_missing_blob_cannot_change_frozen_input_or_seal(self):
        timing = self.store.get('timing').artifacts[0]
        raw = self.store.artifacts.read(timing)
        # Read the original diagnostic before removing its temporary timing blob.
        old = _spec(read_diagnostic(self.store,
            self.spec['analysis_request']['environment']['baseline_diagnostic']['bundle_id']))
        self.store.artifacts.path_for(timing).unlink()
        marker = capture_baseline_diagnostic(self.store, old, key='missing-timing')
        self.spec['analysis_request']['environment']['baseline_diagnostic']['bundle_id'] = marker.id
        self.spec['analysis_request']['strategies'][0]['snapshot_id'] = self.store.create_snapshot('task','missing-snapshot')['id']
        initial, before = await self.prepare()
        self.assertEqual(before.to_dict()['references']['evidence:timing']['availability'], 'unavailable')
        result = self.analyze(before)
        self.store.artifacts.put(raw)
        after = api.research_manifest(self.store, initial.id)
        self.assertEqual(before.artifact_ref, after.artifact_ref)
        self.assertEqual(load_manifest(self.store, after.artifact_ref).to_dict(), before.to_dict())
        sealed = api.seal_research(self.store, initial.id, result, key='stable-draft')
        self.assertEqual(api.read_research_draft(self.store, sealed.id)['result'], result)

    async def test_archived_input_descriptors_cannot_be_contradicted(self):
        for location in ('specialization_ref', 'input_manifest_ref'):
            descriptors = deepcopy(self.spec['problem']['inputs'])
            data = (dict(case_id='small', input_signature=descriptors) if location == 'specialization_ref'
                    else dict(schema_version=1, cases=[dict(case_id='small', arrays=descriptors, npz_digest='a'*64)]))
            ref = asdict(self.store.artifacts.put(canonical_json(data).encode()))
            self.diagnostic(changes={location: ref}, key=location)
            for field, wrong in (('shape', [999,4]), ('dtype', 'int8')):
                spec = deepcopy(self.spec)
                spec['problem']['inputs'][0][field] = wrong
                with self.subTest(location=location, field=field), self.assertRaises(ValueError):
                    await api.prepare_research(self.store, None, spec, key=location + field)

    async def _reviewed_premise(self, *, calculation_ref=False):
        initial, manifest = await self.prepare()
        p = proposal()
        p['plans'][0]['observation_ids'] = ['premise']
        p['plans'][0]['calculation_ids'] = [] if calculation_ref else ['cost']
        p['observations'] = [dict(id='premise', strategy_id='A', category='hypothesis',
            text='Original premise', refs=['calculation:cost' if calculation_ref else 'source:A'], predicate=None)]
        result = self.analyze(manifest, p)
        draft = api.seal_research(self.store, initial.id, result, key='draft')
        record = host_review(self.store, result['plan_set']['plans'][0]['research']['hypothesis_digest'], self.spec['problem'])
        following = api.revise_research(self.store, initial.id, draft.id, [record], key='review')
        p['research']['transpose']['review_id'] = digest(record)
        return p, api.research_manifest(self.store, following.id)

    async def test_changed_observation_body_invalidates_review(self):
        p, manifest = await self._reviewed_premise()
        p['observations'][0]['text'] = 'Opposite premise with the same ID'
        with self.assertRaises(ValueError): self.analyze(manifest, p)

    async def test_changed_calculation_body_invalidates_review(self):
        p, manifest = await self._reviewed_premise()
        with self.assertRaises(ValueError): self.analyze(manifest, p, m=999)

    async def test_observation_calculation_dependency_invalidates_review(self):
        p, manifest = await self._reviewed_premise(calculation_ref=True)
        with self.assertRaises(ValueError): self.analyze(manifest, p, m=999)

    async def test_absolute_tolerance_contradiction_is_not_passed(self):
        initial, manifest = await self.prepare()
        result = self.analyze(manifest)
        draft = api.seal_research(self.store, initial.id, result, key='draft')
        record = host_review(self.store, result['plan_set']['plans'][0]['research']['hypothesis_digest'], self.spec['problem'])
        receipt = json.loads(self.store.artifacts.read(ArtifactRef(**record['numerics']['report_ref'])))
        receipt.update(max_abs_error=1000, atol=1e-12, rtol=0)
        record['numerics']['report_ref'] = asdict(self.store.artifacts.put(canonical_json(receipt).encode()))
        with self.assertRaises(ValueError):
            api.revise_research(self.store, initial.id, draft.id, [record], key='impossible-pass')

    async def test_repeated_rounds_do_not_revalidate_ancestors_exponentially(self):
        initial, manifest = await self.prepare()
        current = initial
        # Two ancestors already reproduce repeated validation. Count real reads,
        # rather than imposing a machine-dependent wall-clock timeout.
        for depth in range(2):
            result = self.analyze(manifest)
            draft = api.seal_research(self.store, current.id, result, key=f'draft-{depth}')
            current = api.revise_research(self.store, current.id, draft.id, [], key=f'round-{depth}')
            manifest = api.research_manifest(self.store, current.id)
        base, _ = api.read_research_input(self.store, initial.id)
        base_ref = ArtifactRef(**base['base_manifest'])
        reads = []
        original = self.store.artifacts.read
        def counted(ref):
            reads.append(ref)
            return original(ref)
        with patch.object(self.store.artifacts, 'read', side_effect=counted):
            replay = api.research_manifest(self.store, current.id)
        self.assertEqual(replay.artifact_ref, manifest.artifact_ref)
        self.assertLessEqual(reads.count(base_ref), 12, 'Shared frozen base is repeatedly revalidated')
        # Reuse must end with the call: later tampering still fails.
        self.store.artifacts.path_for(base_ref).write_bytes(b'tampered')
        with self.assertRaises(ValueError): api.research_manifest(self.store, current.id)

    async def test_dependency_merge_reuses_one_verified_capture(self):
        from rsi_kernel_agent.profiler.inputs import _Capture, _validation_scope
        initial, manifest = await self.prepare()
        capture = _Capture(self.store, format_revision=8, replay=manifest.to_dict())
        reads = []
        original = self.store.artifacts.read
        def counted(ref):
            reads.append(ref)
            return original(ref)
        with _validation_scope():
            api.read_research_input(self.store, initial.id, capture=capture)
            expected_records = deepcopy(capture.records)
            expected_artifacts = deepcopy(capture.artifacts)
            with patch.object(self.store.artifacts, 'read', side_effect=counted):
                payload, _ = api.read_research_input(self.store, initial.id, capture=capture)
            self.assertEqual(reads, [], 'Merging the same dependency closure rereads verified bytes')
            self.assertEqual(capture.records, expected_records)
            self.assertEqual(capture.artifacts, expected_artifacts)
            # Memoized content cannot escape a different manifest's allow-list.
            excluded = ArtifactRef(**payload['base_manifest'])
            limited = deepcopy(manifest.to_dict())
            limited['verified_artifacts'] = [ref for ref in limited['verified_artifacts']
                                             if ref['digest'] != excluded.digest]
            with self.assertRaisesRegex(ValueError, '(?i)unavailable|frozen'):
                api.read_research_input(self.store, initial.id,
                    capture=_Capture(self.store, format_revision=8, replay=limited))
            # Same digest with a different size is not an already-verified ref.
            capture.artifacts[excluded.digest]['size'] += 1
            with self.assertRaises(ValueError):
                api.read_research_input(self.store, initial.id, capture=capture)

    async def test_cache_does_not_hide_changed_artifacts_across_calls(self):
        initial, manifest = await self.prepare()
        result = self.analyze(manifest)
        draft = api.seal_research(self.store, initial.id, result, key='tamper-draft')
        review = host_review(self.store, result['plan_set']['plans'][0]['research']['hypothesis_digest'],
                             self.spec['problem'])
        current = api.revise_research(self.store, initial.id, draft.id, [review], key='tamper-review')
        expected = api.research_manifest(self.store, current.id)
        input_payload, _ = api.read_research_input(self.store, initial.id)
        draft_payload = api.read_research_draft(self.store, draft.id)
        refs = [input_payload['base_manifest'], input_payload['retrieval_ref'], draft_payload['manifest_ref'],
                self.store.get(draft.id).details['payload_ref'], review['numerics']['report_ref']]
        for value in refs:
            ref = ArtifactRef(**value)
            original = self.store.artifacts.read(ref)
            path = self.store.artifacts.path_for(ref)
            with self.subTest(artifact=ref.digest):
                path.write_bytes(b'tampered')
                try:
                    with self.assertRaises(ValueError): api.research_manifest(self.store, current.id)
                finally:
                    path.write_bytes(original)
                self.assertEqual(api.research_manifest(self.store, current.id).artifact_ref, expected.artifact_ref)

    async def test_cyclic_review_history_is_rejected_before_recursive_replay(self):
        initial, _ = await self.prepare()
        payload, _ = api.read_research_input(self.store, initial.id)
        for current, previous in (('cycle-a', 'cycle-b'), ('cycle-b', 'cycle-a')):
            request = {**payload['request'], 'previous_input_id':previous, 'previous_draft_id':'unused-draft'}
            api._publish(self.store, current, 'task', 'parent', request, {**payload, 'request':request})
        with self.assertRaisesRegex(ValueError, '(?i)cyclic'):
            api.read_research_input(self.store, 'cycle-a')

    async def test_excessive_review_history_is_rejected_before_replay(self):
        initial, _ = await self.prepare()
        payload, _ = api.read_research_input(self.store, initial.id)
        previous = initial.id
        for depth in range(17):
            current = f'excessive-{depth}'
            request = {**payload['request'], 'previous_input_id':previous, 'previous_draft_id':'unused-draft'}
            api._publish(self.store, current, 'task', 'parent', request, {**payload, 'request':request})
            previous = current
        with self.assertRaisesRegex(ValueError, '(?i)excessive'):
            api.read_research_input(self.store, previous)

    async def _maximum_depth_history(self):
        from rsi_kernel_agent.profiler.inputs import _validation_scope
        current, _ = await self.prepare()
        # Genuine API-created history; sharing validation during setup avoids
        # replaying every prefix while preserving real manifests and drafts.
        with _validation_scope():
            for depth in range(16):
                manifest = api.research_manifest(self.store, current.id)
                result = Analyzer(manifest, artifacts=self.store.artifacts).advance({'final': proposal()})
                draft = api.seal_research(self.store, current.id, result, key=f'limit-draft-{depth}')
                previous = current
                current = api.revise_research(self.store, current.id, draft.id, [], key=f'limit-input-{depth + 1}')
        return previous, draft, current

    async def test_maximum_depth_round_replays_and_next_revision_writes_nothing(self):
        previous, previous_draft, current = await self._maximum_depth_history()
        self.assertEqual(api.revise_research(self.store, previous.id, previous_draft.id, [],
                                            key='limit-input-16'), current)
        manifest = api.research_manifest(self.store, current.id)
        self.assertEqual(load_manifest(self.store, manifest.artifact_ref).artifact_ref, manifest.artifact_ref)
        result = Analyzer(manifest, artifacts=self.store.artifacts).advance({'final': proposal()})
        draft = api.seal_research(self.store, current.id, result, key='limit-draft-16')
        self.assertEqual(api.read_research_draft(self.store, draft.id)['result'], result)
        records = self.store.history('task')
        blobs = {path.relative_to(self.store.artifacts.root): sha256(path.read_bytes()).hexdigest()
                 for path in self.store.artifacts.root.rglob('*') if path.is_file()}
        for attempt in range(2):
            with self.subTest(attempt=attempt):
                with self.assertRaisesRegex(ValueError, '(?i)excessive'):
                    api.revise_research(self.store, current.id, draft.id, [], key='limit-input-17')
                self.assertEqual(self.store.history('task'), records)
                self.assertEqual({path.relative_to(self.store.artifacts.root): sha256(path.read_bytes()).hexdigest()
                                  for path in self.store.artifacts.root.rglob('*') if path.is_file()}, blobs)

    async def test_warm_history_cache_rejects_overdeep_archive_and_same_key_retry(self):
        from rsi_kernel_agent.profiler.inputs import _validation_scope
        previous, _, current = await self._maximum_depth_history()
        manifest = api.research_manifest(self.store, current.id)
        result = Analyzer(manifest, artifacts=self.store.artifacts).advance({'final': proposal()})
        draft = api.seal_research(self.store, current.id, result, key='limit-draft-16')
        payload, _ = api.read_research_input(self.store, current.id)
        request = dict(spec=payload['request']['spec'], previous_input_id=current.id,
                       previous_draft_id=draft.id, reviews=[])
        # Preserve the exact malformed archive the old writer could create.
        key = 'archived-input-17'
        rid = api.stable_id('research-input', 'task', key)
        archived = api._publish(self.store, rid, 'task', 'parent', request, {**payload, 'request': request})
        for warmed in (None, previous.id, current.id):
            with self.subTest(warmed=warmed), _validation_scope():
                if warmed is not None:
                    api.read_research_input(self.store, warmed)
                with self.assertRaisesRegex(ValueError, '(?i)excessive'):
                    api.read_research_input(self.store, archived.id)
        records = self.store.history('task')
        with self.assertRaisesRegex(ValueError, '(?i)excessive'):
            api.revise_research(self.store, current.id, draft.id, [], key=key)
        self.assertEqual(self.store.history('task'), records)

    async def test_publication_reader_rejects_research_even_with_valid_mapping(self):
        self.diagnostic(runless=True)
        _, manifest = await self.prepare()
        result = self.analyze(manifest)
        prefix = 'analysis:' + sha256(b'research-cannot-publish').hexdigest()[:24]
        marker = Decision(prefix + ':complete', 'task', 'note', 'task', 'Synthetic read-side probe', dict(
            type='analysis_result.v1', manifest=asdict(manifest.artifact_ref),
            result=asdict(self.store.artifacts.put(canonical_json(result).encode())), bundles=[],
            plans=[dict(proposal_id=p['id'], record_id=prefix + ':plan:' + sha256(p['id'].encode()).hexdigest()[:16])
                   for p in result['plan_set']['plans']]))
        before = len(self.store.history('task'))
        with self.assertRaisesRegex(ValueError, '(?i)research'):
            _publication(self.store, marker)
        self.assertEqual(len(self.store.history('task')), before)
