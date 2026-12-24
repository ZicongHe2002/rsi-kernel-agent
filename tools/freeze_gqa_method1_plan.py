from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path('/mnt/d/rsi-kernel-agent'); ROUND=ROOT/'.artifacts/rsi-loop/20261221-v2/S1/implementation/gqa-method1'; PAY=ROUND/'source/payload'; STATE=ROUND/'state'; PRE=ROUND/'preflight'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 desc=json.loads((PAY/'round.json').read_bytes()); manifest=json.loads((PAY/'payload-manifest.json').read_bytes()); checks=[c['id'] for c in desc['candidates']]
 files={'payload/'+name:digest for name,digest in manifest.items()};files['payload/payload-manifest.json']=sha(PAY/'payload-manifest.json');files['launch_round.py']=sha(ROUND/'source/launch_round.py')
 plan={'name':'rsi-gqa-stripe-20261223','round_id':desc['round_id'],'checks':checks,'execution_sequence':[checks[0],checks[1],checks[0]],'preflight_sha256':{cid:sha(PRE/cid/'report.json') for cid in checks},'files':files,'budget':{'candidates':2,'calls':3,'kernel':'gqa_fwd','events_per_window':20},'source_identity':{'parent':'gqa-d256-heads4-q128','candidate':'gqa-d256-heads4-q128-rewrite-stripe','fixture_sha256':sha(PAY/'fixtures/gqa_fwd/fixture.json')},'preflight_contract':{'cpu_interpret':True,'tpu_lowering':True,'device_correctness_required':True,'independent_confirmation_required':True}}
 STATE.mkdir(parents=True,exist_ok=True);(ROUND/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n');(STATE/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n'); print(json.dumps({'checks':checks,'execution_sequence':plan['execution_sequence'],'files':len(files),'plan_sha256':sha(ROUND/'plan.json')},indent=2))
if __name__=='__main__':main()
