from pathlib import Path
import os,sys,subprocess,json,hashlib
base=Path(__file__).resolve().parent/'payload'; out=Path(os.environ['TPU_OUTPUT_DIR'])/os.environ['ROUND_ID']; out.mkdir(mode=0o700,exist_ok=False)
manifest=json.loads((base/'payload-manifest.json').read_bytes())
actual={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}
if actual != set(manifest)|{'payload-manifest.json'}: raise ValueError('manifest inventory')
for name,digest in manifest.items():
    if hashlib.sha256((base/name).read_bytes()).hexdigest()!=digest: raise ValueError('manifest digest '+name)
status={'round_id':os.environ['ROUND_ID'],'input_sha256':os.environ['RSI_INPUT_SHA256'],'members':len(manifest),'stage':'verified'}
def checkpoint(stage,**extra):
    status.update(stage=stage,**extra); tmp=out/'stage.tmp'; tmp.write_text(json.dumps(status,indent=2)+'\n'); tmp.replace(out/'stage.json'); print('paired stage',stage,flush=True)
def run(cmd,stage,python=None,timeout=7200):
    checkpoint(stage)
    env=dict(os.environ,JAX_PLATFORMS='tpu,cpu',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    for key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CONDA_PREFIX'): env.pop(key,None)
    with (out/(stage+'.log')).open('w') as log:
        rc=subprocess.run(cmd,cwd=base/'src',env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
    if rc: checkpoint(stage+'_failed',exit_code=rc); raise SystemExit(rc)
checkpoint('verifying')
uv=str(base/'tooling/uv')
flexvenv=base.parent/'venv-flex'; mainvenv=base.parent/'venv-main'
run([uv,'venv','--allow-existing','--python','3.12.3',str(flexvenv)],'flex-venv',timeout=900)
run([uv,'pip','install','--python',str(flexvenv/'bin/python'),'--require-hashes','--index-url','https://pypi.org/simple','-r',str(base/'requirements.lock')],'flex-install',timeout=1800)
run([str(flexvenv/'bin/python'),'-B','-u','measure.py','device','flex',str(out/'flex')],'flex-measure')
run([uv,'venv','--allow-existing','--python','3.11.15',str(mainvenv)],'main-venv',timeout=900)
run([uv,'pip','install','--python',str(mainvenv/'bin/python'),'--require-hashes','--index-url','https://pypi.org/simple','-r',str(base/'main-requirements.lock')],'main-install',timeout=1800)
for key in ('MLA-0','MLA-P','MLA-X'):
    run([str(mainvenv/'bin/python'),'-B','-u','measure.py','device',key,str(out/('mla-'+key[-1].lower()))],key.lower()+'-measure')
checkpoint('finished'); sys.exit(0)
