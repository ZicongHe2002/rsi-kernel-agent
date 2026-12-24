from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path('/mnt/d/rsi-kernel-agent')
PAY=Path('/home/fengluo/.cache/rsi-campaign-20261214/round-10/source/payload')
CAND=ROOT/'.artifacts/rsi-loop/20261221-v2/S1/implementation/sources/gqa-fwd-stripe'
sys.path.insert(0,str(PAY));sys.path.insert(0,str(CAND))
import tpu_round_runner as runner
round_data=json.loads((PAY/'round.json').read_bytes())
parent=next(c for c in round_data['candidates'] if c['id']=='gqa-d256-heads4-q128')
candidate=dict(parent, id='gqa-d256-heads4-q128-rewrite-stripe', source_root=str(CAND), source_commit='rsi-synthesis-gqa-stripe')
fixture_dir=PAY/'fixtures/gqa_fwd'; meta=json.loads((fixture_dir/'fixture.json').read_bytes())
inputs=runner.load_tree(meta['inputs'],fixture_dir); ref=runner.load_tree(meta['reference'],fixture_dir)
jax,kernel,env=runner.runtime(candidate,cpu=True)
actual=jax.block_until_ready(kernel(*inputs,interpret_mode=True))
report=runner.compare_outputs(actual,ref)
print(json.dumps({'status':'passed' if report['passed'] else 'failed','report':report,'env':env,'shape':list(actual.shape),'dtype':str(actual.dtype)},indent=2))

