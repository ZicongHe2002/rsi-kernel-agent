"""One-case real-MCP research round trip; no candidate, TPU or model API execution."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

from phase2b_fixtures import TemporaryKnowledgeSite
from research_fixtures import specification, proposal
from research_math_example import check, nonlinear_wrong, review
from rsi_kernel_agent.contracts import ArtifactRef, canonical_json, record_to_dict
from rsi_kernel_agent.profiler.analyzer import Analyzer
from rsi_kernel_agent.profiler.context import decode_context
from rsi_kernel_agent.profiler.research import digest
from rsi_kernel_agent.workflow import research as api

ROOT=Path(__file__).resolve().parents[1]


class ResearchWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def test_independent_math_check_and_invalid_nonlinear_counterexample(self):
        good=check(); bad=check(nonlinear_wrong)
        self.assertEqual(len(good['cases']),26)
        self.assertEqual(good['failures'],0)
        self.assertGreater(bad['failures'],0)
        # Illegal move of ReLU through multiplication: ReLU(-1 * -1) != ReLU(-1) * -1.
        self.assertEqual((max(0,(-1)*(-1)),max(0,-1)*(-1)),(1,0))

    async def test_real_mcp_two_routes_reviews_and_no_execution_state_changes(self):
        with tempfile.TemporaryDirectory() as directory, TemporaryKnowledgeSite() as site:
            root=Path(directory)
            store,spec,text=specification(root)
            source=site.root/'Research'/'transpose.md';source.parent.mkdir();source.write_bytes(text.encode())
            protected={r.id:record_to_dict(r) for r in store.history('task')}
            before_state=store.run_state('run')
            async with site.connect() as client:
                marker=await api.prepare_research(store,client,spec,key='real-mcp-input')
            manifest=api.research_manifest(store,marker.id)
            packet=Analyzer(manifest,artifacts=store.artifacts).packet()
            context=decode_context(packet['manifest'])
            self.assertFalse(context['references']['research:A']['value']['executable'])
            self.assertIn('research',packet['tools'])
            source_ref=next(k for k,v in manifest.to_dict()['references'].items() if v['kind']=='ResearchSource')
            p=proposal('source_derived','implementation',[source_ref])
            p['plans'][0]['id']='layout'
            p['research']['layout']=p['research'].pop('transpose')
            second=proposal()['plans'][0]
            second['mechanism']='mathematical transpose transformation'
            second['modification']='Derive equivalent transposed contraction, then check it'
            p['plans'].append(second);p['research']['transpose']=proposal()['research']['transpose']
            result=Analyzer(manifest,artifacts=store.artifacts).advance({'final':p})
            self.assertEqual({row['research']['route_kind'] for row in result['plan_set']['plans']},{'implementation','algorithm'})
            sealed=api.seal_research(store,marker.id,result,key='two-route-draft')
            reviews=[review(store,row) for row in result['plan_set']['plans']]
            updated=api.revise_research(store,marker.id,sealed.id,reviews,key='numeric-review')
            after=api.research_manifest(store,updated.id)
            for row in result['plan_set']['plans']:
                matching=next(r for r in reviews if r['hypothesis_digest']==row['research']['hypothesis_digest'])
                p['research'][row['id']]['review_id']=digest(matching)
            revised=Analyzer(after,artifacts=store.artifacts).advance({'final':p})
            self.assertEqual([r['status'] for r in revised['plan_set']['plans']],['research_design_reviewed']*2)
            final=api.seal_research(store,updated.id,revised,key='reviewed-draft')
            self.assertFalse(api.read_research_draft(store,final.id)['executable'])
            source.unlink()
            # A fresh interpreter has no Knowledge connection and no optional SDK.
            code=("import sys;sys.path.insert(0,sys.argv[1]);from rsi_kernel_agent.store import ExperimentStore;"
                  "from rsi_kernel_agent.workflow.research import research_manifest;"
                  "s=ExperimentStore(sys.argv[2],sys.argv[3]);m=research_manifest(s,sys.argv[4]);"
                  "assert m.artifact_ref.digest==sys.argv[5];print('cold replay passed')")
            run=subprocess.run([sys.executable,'-I','-B','-X','utf8','-c',code,str(ROOT/'src'),
                str(root/'store.sqlite3'),str(root/'artifacts'),updated.id,after.artifact_ref.digest],
                capture_output=True,text=True,encoding='utf-8',timeout=90,cwd=directory)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            self.assertEqual(store.run_state('run'),before_state)
            current={r.id:record_to_dict(r) for r in store.history('task')}
            self.assertEqual({key:current[key] for key in protected},protected)
            added=[r for r in store.history('task') if r.id not in protected]
            self.assertTrue(all(type(r).__name__=='Decision' and r.details['type'] in ('research_input.v1','research_draft.v1') for r in added))
            self.assertFalse(any(r.kind in ('publish','promote') for r in added))

    async def test_blob_tampering_blocks_cold_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            store,spec,_=specification(Path(directory))
            marker=await api.prepare_research(store,None,spec,key='tamper')
            manifest=api.research_manifest(store,marker.id)
            payload,_=api.read_research_input(store,marker.id)
            ref=ArtifactRef(**payload['retrieval_ref'])
            path=store.artifacts.path_for(ref)
            path.write_bytes(b'tampered')
            with self.assertRaises(ValueError):api.research_manifest(store,marker.id)
