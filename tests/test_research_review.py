"""Research readiness requires immutable host evidence, not model self-certification."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from research_fixtures import specification, proposal
from rsi_kernel_agent.contracts import canonical_json
from rsi_kernel_agent.profiler.analyzer import Analyzer
from rsi_kernel_agent.profiler.outputs import publish_result, review_proposal, validate_result
from rsi_kernel_agent.profiler.models import calculate
from rsi_kernel_agent.workflow import research as api


def host_review(store, hypothesis, problem, *, failed=False):
    """Structurally complete synthetic receipts, not proof the scripts executed."""
    def blob(value):
        return asdict(store.artifacts.put(value if type(value) is bytes else canonical_json(value).encode()))
    original = blob(b'def reference(a,b): return sum(x*y for x,y in zip(a,b))\n')
    transformed = blob(b'def transformed(a,b):\n result=0\n for x,y in zip(a,b): result+=y*x\n return result\n')
    harness = blob(b'# Synthetic test receipt only; not a live execution assertion\n')
    receipt = dict(schema_version=1, hypothesis_digest=hypothesis, domain=['finite real matrices, A[2,4], B[4,3]'],
        precision='float64', seed=9, cases=3, failures=1 if failed else 0, max_abs_error=1.0 if failed else 0.0,
        atol=1e-12, rtol=1e-12, exit_code=1 if failed else 0, status='failed' if failed else 'passed',
        reference_ref=original, transformed_ref=transformed, harness_ref=harness,
        inputs_ref=blob(dict(seed=9, description='synthetic receipt fixture')),
        log_ref=blob(b'synthetic failed example' if failed else b'synthetic passed example'),
        independence='Independent indexing; distinct source bytes, host assertion only')
    math = dict(hypothesis_digest=hypothesis, reviewer='synthetic independent reviewer',
        status='refuted' if failed else 'reviewed_under_assumptions',
        domain=['finite real matrices, A[2,4], B[4,3]'], assumptions=['Exact real arithmetic identity'],
        reasoning='Entrywise distributive sum; not a machine checked proof.',
        counterexamples=['Nonlinear reorder is not covered.'])
    cost = dict(hypothesis_digest=hypothesis, scope='single synthetic dense matmul component',
        original=calculate('compute_memory',dict(m=2,n=3,k=4,dtype_bytes=8),assumptions=['explicit component only']),
        transformed=calculate('compute_memory',dict(m=3,n=2,k=4,dtype_bytes=8),assumptions=['explicit component only']))
    return dict(schema_version=1, hypothesis_digest=hypothesis,
        derivation=dict(status=math['status'],report_ref=blob(math)),
        numerics=dict(status=receipt['status'],report_ref=blob(receipt)),
        finite_precision=dict(status='not_checked',report_ref=None),
        cost=dict(status='partial',report_ref=blob(cost)))


class ResearchReviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.store, self.spec, _ = specification(Path(self.temp.name))
        self.input = await api.prepare_research(self.store, None, self.spec, key='input')
        self.manifest = api.research_manifest(self.store,self.input.id)

    def analyze(self, value=None, manifest=None):
        return Analyzer(manifest or self.manifest,artifacts=self.store.artifacts).advance({'final':value or proposal()})

    async def round_trip(self, *, failed=False):
        result = self.analyze()
        draft = api.seal_research(self.store,self.input.id,result,key='draft')
        h = result['plan_set']['plans'][0]['research']['hypothesis_digest']
        record = host_review(self.store,h,self.spec['problem'],failed=failed)
        following = api.revise_research(self.store,self.input.id,draft.id,[record],key='review')
        manifest = api.research_manifest(self.store,following.id)
        return result,draft,record,following,manifest

    async def test_self_derived_without_paper_remains_draft_not_proven(self):
        result = self.analyze()
        plan = result['plan_set']['plans'][0]
        self.assertEqual(plan['research']['origin'],'self_derived')
        self.assertEqual(plan['status'],'research_draft')
        self.assertEqual(plan['research']['validation']['numerics'],'not_run')
        self.assertFalse(plan['research']['executable'])
        self.assertFalse(plan['research']['mathematical_proof'])

    async def test_source_derived_requires_successful_raw_source_capture(self):
        for refs in ([], ['research-source:A:missing']):
            with self.subTest(refs=refs),self.assertRaises(ValueError):
                self.analyze(proposal('source_derived',source_refs=refs))

    async def test_research_cannot_publish_or_enter_legacy_result_paths(self):
        result = self.analyze()
        before = len(self.store.history('task'))
        with self.assertRaises(ValueError): publish_result(self.store,self.manifest,result,'forbidden')
        with self.assertRaises(ValueError): validate_result(self.store,self.manifest,result)
        self.assertEqual(len(self.store.history('task')),before)

    async def test_math_round_trip_is_new_input_and_original_stays_unreviewed(self):
        original,_,record,next_input,manifest = await self.round_trip()
        p = proposal()
        from rsi_kernel_agent.profiler.research import digest
        p['research']['transpose']['review_id'] = digest(record)
        result = self.analyze(p,manifest)
        self.assertEqual(result['plan_set']['plans'][0]['status'],'research_design_reviewed')
        self.assertEqual(result['plan_set']['plans'][0]['research']['validation']['finite_precision'],'not_checked')
        self.assertFalse(result['plan_set']['plans'][0]['research']['executable'])
        self.assertNotEqual(next_input.id,self.input.id)
        self.assertEqual(self.analyze()['plan_set']['plans'][0]['status'],'research_draft')
        self.assertEqual(api.research_manifest(self.store,next_input.id).to_dict(),manifest.to_dict())

    async def test_failed_math_cannot_be_hidden_by_omitting_review_id(self):
        _,_,record,_,manifest = await self.round_trip(failed=True)
        with self.assertRaises(ValueError): self.analyze(proposal(),manifest)
        from rsi_kernel_agent.profiler.research import digest
        p=proposal(); p['research']['transpose']['review_id']=digest(record)
        result=self.analyze(p,manifest)
        self.assertEqual(result['plan_set']['plans'][0]['status'],'research_refuted')

    async def test_changed_transform_or_domain_cannot_reuse_review(self):
        _,_,record,_,manifest = await self.round_trip()
        from rsi_kernel_agent.profiler.research import digest
        for part in ('transformed','domain','modification'):
            p=proposal(); p['research']['transpose']['review_id']=digest(record)
            if part=='domain': p['research']['transpose']['domain']=['different domain']
            elif part=='modification': p['plans'][0]['modification']='different algorithm'
            else: p['research']['transpose'][part]='A@B@B'
            with self.subTest(part=part),self.assertRaises(ValueError): self.analyze(p,manifest)

    async def test_passed_flag_without_bound_evidence_rejected(self):
        result=self.analyze(); draft=api.seal_research(self.store,self.input.id,result,key='draft')
        h=result['plan_set']['plans'][0]['research']['hypothesis_digest']
        record=host_review(self.store,h,self.spec['problem'])
        for part in ('derivation','numerics','cost'):
            altered=deepcopy(record); altered[part]['report_ref']=None
            with self.subTest(part=part),self.assertRaises(ValueError):
                api.revise_research(self.store,self.input.id,draft.id,[altered],key=part)

    async def test_no_plan_may_remain_needs_research(self):
        p=proposal(); p['plans']=[]; p['research']={}
        p['outcome']=dict(status='needs_research',reason='No viable derivation yet',refs=['source:A'])
        result=self.analyze(p)
        self.assertEqual(result['plan_set']['outcome']['status'],'needs_research')
        draft=api.seal_research(self.store,self.input.id,result,key='no-plan')
        self.assertFalse(api.read_research_draft(self.store,draft.id)['executable'])

    async def test_following_empty_review_round_cannot_erase_prior_failure(self):
        from rsi_kernel_agent.profiler.research import digest
        _,_,record,next_input,manifest = await self.round_trip(failed=True)
        p=proposal(); p['research']['transpose']['review_id']=digest(record)
        result=self.analyze(p,manifest)
        sealed=api.seal_research(self.store,next_input.id,result,key='failed-draft')
        again=api.revise_research(self.store,next_input.id,sealed.id,[],key='empty-following')
        later=api.research_manifest(self.store,again.id)
        with self.assertRaises(ValueError): self.analyze(proposal(),later)
        self.assertEqual(self.analyze(p,later)['plan_set']['plans'][0]['status'],'research_refuted')

    async def test_review_tool_exposes_reasoning_and_prior_draft_not_just_refs(self):
        from rsi_kernel_agent.profiler.research import digest
        from rsi_kernel_agent.profiler.tools import AnalysisTools
        _,_,record,_,manifest=await self.round_trip()
        tools=AnalysisTools(manifest.to_dict(),self.store.artifacts)
        summary=tools.call('research',dict(strategy_id='A',section='summary'))
        self.assertEqual(summary['previous_plans'][0]['id'],'transpose')
        value=tools.call('research',dict(strategy_id='A',section='review',ref='research-review:A:'+digest(record)))
        self.assertEqual(value['reports']['numerics']['precision'],'float64')
        self.assertIn('Entrywise',value['reports']['derivation']['reasoning'])
        self.assertEqual(value['evidence'][record['numerics']['report_ref']['digest']]['encoding'],'utf-8')

    async def test_completed_cost_gate_cannot_be_invented_or_omitted(self):
        from rsi_kernel_agent.profiler.research import digest
        result=self.analyze(); draft=api.seal_research(self.store,self.input.id,result,key='draft-cost')
        h=result['plan_set']['plans'][0]['research']['hypothesis_digest']
        record=host_review(self.store,h,self.spec['problem']); record['cost']=dict(status='unknown',report_ref=None)
        following=api.revise_research(self.store,self.input.id,draft.id,[record],key='no-cost')
        p=proposal(); p['research']['transpose']['review_id']=digest(record)
        result=self.analyze(p,api.research_manifest(self.store,following.id))
        self.assertEqual(result['plan_set']['plans'][0]['status'],'research_draft')

    async def test_source_or_review_predicate_does_not_certify_mathematics(self):
        from rsi_kernel_agent.profiler.outputs import _predicate
        for kind in ('ResearchInput','ResearchRetrieval','ResearchReview'):
            obs=dict(strategy_id='A',refs=['x'],predicate=dict(ref='x',path=['passed'],value=True))
            self.assertIsNone(_predicate(obs,{'x':dict(kind=kind,availability='available',value={'passed':True})}))
