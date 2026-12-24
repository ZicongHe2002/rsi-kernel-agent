from __future__ import annotations
import copy, hashlib, json, shutil
from pathlib import Path

ROOT=Path('/mnt/d/rsi-kernel-agent')
BASE=Path('/home/fengluo/.cache/rsi-campaign-20261214/round-10/source/payload')
SRC_CAND=ROOT/'.artifacts/rsi-loop/20261221-v2/S1/implementation/sources/gqa-fwd-stripe'
OUT=ROOT/'.artifacts/rsi-loop/20261221-v2/S1/implementation/gqa-method1'
PAY=OUT/'source/payload'
REL='pallas_kernels/kernels/gqa_fwd.py'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def hashes(root): return {p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file() and not p.is_symlink()}
def copytree(src,dst): shutil.copytree(src,dst,symlinks=False)

def main():
 if OUT.exists(): raise RuntimeError('round exists')
 PAY.mkdir(parents=True); (PAY/'tooling').mkdir(parents=True,exist_ok=True)
 for name in ('run_batch.py','input_archive.py','tpu_round_runner.py','main-requirements.in','main-requirements.lock'):
  shutil.copy2(BASE/name,PAY/name)
 shutil.copy2(BASE/'tooling/uv', PAY/'tooling/uv'); (PAY/'tooling/uv').chmod(0o755)
 copytree(BASE/'fixtures/gqa_fwd', PAY/'fixtures/gqa_fwd')
 copytree(BASE/'sources/main', PAY/'sources/main')
 copytree(SRC_CAND, PAY/'sources/gqa-fwd-stripe')
 parent=next(c for c in json.loads((BASE/'round.json').read_bytes())['candidates'] if c['id']=='gqa-d256-heads4-q128')
 candidate=copy.deepcopy(parent)
 candidate.update({
  'id':'gqa-d256-heads4-q128-rewrite-stripe',
  'baseline':False,
  'method_label':'Feature-stripe QK and PV accumulation generated from rewrite-stripe',
  'parent_candidate_id':'gqa-d256-heads4-q128',
  'source_root':'sources/gqa-fwd-stripe',
  'source_commit':'rsi-synthesis-gqa-stripe',
 })
 candidate['source_files']=hashes(PAY/'sources/gqa-fwd-stripe')
 parent2=copy.deepcopy(parent);parent2['baseline']=True;parent2['source_root']='sources/main';parent2['source_commit']='89600868fbec8616ae7163ad4a1a3e12bdc40965';parent2['id']='gqa-d256-heads4-q128';parent2['source_files']=hashes(PAY/'sources/main')
 descriptor={'candidate_timeout_seconds':5400,'candidates':[parent2,candidate], 'fixture_candidates':{'gqa_fwd':'gqa-d256-heads4-q128'}, 'measurement_qualification':json.loads((BASE/'round.json').read_bytes())['measurement_qualification'], 'parent_job_id':1419, 'round_id':'round-15', 'run_order':['gqa_fwd']}
 (PAY/'round.json').write_text(json.dumps(descriptor,indent=2,sort_keys=True)+'\n')
 manifest=hashes(PAY); (PAY/'payload-manifest.json').write_text(json.dumps(dict(sorted(manifest.items())),indent=2,sort_keys=True)+'\n')
 shutil.copy2(BASE/'../launch_round.py', OUT/'source/launch_round.py')
 print(json.dumps({'payload':str(PAY),'files':len(manifest),'parent_source_files':len(parent2['source_files']),'candidate_source_files':len(candidate['source_files']),'round_sha256':sha(PAY/'round.json')},indent=2))
if __name__=='__main__':main()

