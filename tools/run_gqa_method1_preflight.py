from __future__ import annotations
import contextlib, json, os, sys, traceback, hashlib
from pathlib import Path
ROOT=Path('/mnt/d/rsi-kernel-agent')
ROUND=ROOT/'.artifacts/rsi-loop/20261221-v2/S1/implementation/gqa-method1'
PAY=ROUND/'source/payload'; REPORTS=ROUND/'preflight'; REPORTS.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('JAX_PLATFORMS','cpu');os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.chdir(PAY);sys.path.insert(0,str(PAY))
import tpu_round_runner as runner

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
 descriptor=json.loads((PAY/'round.json').read_bytes())
 fixture=PAY/'fixtures/gqa_fwd'; fixture_hash=sha(fixture/'fixture.json'); meta=json.loads((fixture/'fixture.json').read_bytes())
 selected=[c for c in descriptor['candidates'] if len(sys.argv)==1 or c['id']==sys.argv[1]]
 for candidate in selected:
  out=REPORTS/candidate['id']; out.mkdir(parents=True,exist_ok=True)
  report={'id':candidate['id'],'kernel':candidate['kernel'],'status':'running','candidate_hash':runner.json_sha256(candidate),'fixture_sha256':fixture_hash,'tpu_performance':False}
  try:
   runner.validate_candidate(candidate); jax,kernel,env=runner.runtime(candidate,cpu=True);report['environment']=env; report['loaded_modules']={name:getattr(module,'__file__',None) for name,module in sys.modules.items() if name.endswith('gqa_fwd')}
   inputs=runner.load_tree(meta['inputs'],fixture); ref=runner.load_tree(meta['reference'],fixture)
   def public(*args):return kernel(*args,interpret_mode=False)
   compiled=jax.jit(public); args=jax.tree.map(lambda a:jax.ShapeDtypeStruct(a.shape,a.dtype),inputs)
   abstract=jax.eval_shape(compiled,*args); report['inputs']=[(list(a.shape),str(a.dtype)) for a in jax.tree.leaves(inputs)];report['outputs']=[(list(a.shape),str(a.dtype)) for a in jax.tree.leaves(ref)];report['abstract']=[(list(a.shape),str(a.dtype)) for a in jax.tree.leaves(abstract)]
   lowered=compiled.trace(*args).lower(lowering_platforms=('tpu',));(out/'public.stablehlo').write_text(lowered.as_text())
   opts=runner._hlo_module_api().HloPrintOptions();opts.print_backend_config=True;opts.print_large_constants=True
   hlo=lowered.compiler_ir('hlo').as_hlo_module().to_string(opts);(out/'public.hlo').write_text(hlo);report['hlo']=runner.public_hlo_report(hlo,'gqa_fwd');report['stablehlo_sha256']=sha(out/'public.stablehlo');report['hlo_sha256']=sha(out/'public.hlo')
   actual=jax.block_until_ready(kernel(*inputs,interpret_mode=True)); report['numerics']=runner.compare_outputs(actual,ref); 
   if not report['numerics']['passed']: raise ValueError(report['numerics'])
   report['status']='passed';report['stage']='cpu_interpret_and_tpu_lowering'
  except Exception: report['status']='failed';report['error']=traceback.format_exc()
  save(out/'report.json',report);print(json.dumps(report,indent=2,sort_keys=True))
if __name__=='__main__':main()


