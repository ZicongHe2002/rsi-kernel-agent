from __future__ import annotations
import json,sys,traceback,hashlib
from pathlib import Path
ROOT=Path('/mnt/d/rsi-kernel-agent'); PAY=Path('/home/fengluo/.cache/rsi-campaign-20261214/round-10/source/payload'); CAND=ROOT/'.artifacts/rsi-loop/20261221-v2/S1/implementation/sources/gqa-fwd-stripe'; OUT=ROOT/'.artifacts/rsi-loop/20261221-v2/S1/implementation/gqa-fwd-stripe-preflight'; OUT.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(PAY),str(CAND)]
import tpu_round_runner as runner

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 rd=json.loads((PAY/'round.json').read_bytes()); parent=next(c for c in rd['candidates'] if c['id']=='gqa-d256-heads4-q128')
 candidate=dict(parent,id='gqa-d256-heads4-q128-rewrite-stripe',source_root=str(CAND),source_commit='rsi-synthesis-gqa-stripe')
 fixture=PAY/'fixtures/gqa_fwd'; meta=json.loads((fixture/'fixture.json').read_bytes()); result={'id':candidate['id'],'kernel':'gqa_fwd','status':'running','candidate_root':str(CAND),'fixture_sha256':sha(fixture/'fixture.json')}
 try:
  jax,kernel,env=runner.runtime(candidate,cpu=True); result['environment']=env
  inputs=runner.load_tree(meta['inputs'],fixture); ref=runner.load_tree(meta['reference'],fixture)
  def public(*args): return kernel(*args,interpret_mode=False)
  compiled=jax.jit(public)
  args=jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape,a.dtype),inputs)
  abstract=jax.eval_shape(compiled,*args)
  result['abstract_shapes']=[(list(a.shape),str(a.dtype)) for a in jax.tree.leaves(abstract)]
  lowered=compiled.trace(*args).lower(lowering_platforms=('tpu',))
  (OUT/'public.stablehlo').write_text(lowered.as_text(),encoding='utf-8')
  opts=runner._hlo_module_api().HloPrintOptions();opts.print_backend_config=True;opts.print_large_constants=True
  hlo=lowered.compiler_ir('hlo').as_hlo_module().to_string(opts);(OUT/'public.hlo').write_text(hlo,encoding='utf-8')
  result['hlo']=runner.public_hlo_report(hlo,'gqa_fwd');result['stablehlo_sha256']=sha(OUT/'public.stablehlo');result['hlo_sha256']=sha(OUT/'public.hlo');result['status']='passed';result['stage']='cpu_interpret_and_tpu_lowering'
 except Exception:
  result['status']='failed';result['error']=traceback.format_exc()
 (OUT/'report.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print(json.dumps(result,indent=2,sort_keys=True));return 0 if result['status']=='passed' else 1
if __name__=='__main__': raise SystemExit(main())
