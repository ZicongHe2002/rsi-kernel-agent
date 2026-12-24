"""CPU preflight and TPU execution share the exact public wrappers. Run from payload."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'src'))


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2)+'\n')
    tmp.replace(path)


def compiler(low, folder, cpu):
    stable = low.as_text()
    (folder/'stable.hlo').write_text(stable)
    if cpu:
        return None
    exe = low.compile()
    optimized = exe.as_text()
    require(optimized, 'empty optimized program')
    (folder/'optimized.hlo').write_text(optimized)
    return exe


def progress(phase, reserved, completed, **details):
    path = os.environ.get("RSI_DEVICE_PROGRESS")
    if path:
        save(Path(path), dict(phase=phase, reserved=[w["id"] for w in reserved],
                              reserved_events=sum(w["events"] for w in reserved),
                              completed=[w["id"] for w in completed], **details))


def trace(folder, label, count, call):
    import jax
    with tempfile.TemporaryDirectory() as tmp:
        with jax.profiler.trace(tmp, create_perfetto_link=False):
            for i in range(count):
                fn, args = call(i)
                with jax.profiler.StepTraceAnnotation('public_call', step_num=i):
                    jax.block_until_ready(fn(*args))
        profile, = Path(tmp).rglob('*.xplane.pb')
        blob = profile.read_bytes()
    (folder / (label+'.xplane.pb')).write_bytes(blob)
    return blob


def configure_flex_tpu():
    # Match the frozen M512 and F16 compiler contract before importing JAX.
    flag = "--xla_tpu_scoped_vmem_limit_kib=98304"
    args = os.environ.get("LIBTPU_INIT_ARGS", "").split()
    matches = [arg for arg in args if arg.split("=")[0] == flag.split("=")[0]]
    require(not matches or matches == [flag], "conflicting Flex scoped VMEM limit")
    if not matches:
        os.environ["LIBTPU_INIT_ARGS"] = " ".join([*args, flag])


def flex_checkpoint(results, layouts, key, metrics, reference):
    require(layouts[len(results):len(results)+1] == [key] and key not in results,
            "out-of-order or duplicate layout")
    require(metrics["passed"] and metrics["n"] == 100663296, "incomplete Flex output")
    results[key] = dict(numerics=metrics, reference_sha256=reference)
    return dict(layout_results=dict(results), layouts_checked=list(results),
                status="passed" if list(results) == layouts else "running")


def flex(out, cpu, spec):
    if not cpu:
        progress("initialize", [], [])
        configure_flex_tpu()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from grouped import public, reader, check, check_abi, builder, SegmentIds, SHAPE
    from gold import _reference_by_head
    from pallas_kernels.kernels.utils._mosaic_lowering_helpers import tpu_lowering_context
    require(jax.__version__ == '0.11.2', 'wrong JAX')
    if not cpu:
        from batch_trace import parse_group
        from importlib.metadata import version
        require(version('libtpu')=='0.0.48.1', 'wrong libtpu')
        chip, = jax.devices()
        require(chip.platform == 'tpu' and chip.device_kind.lower() in ('tpu v6e','tpu v6 lite'), 'wrong device')
    else:
        require(jax.default_backend() == 'cpu', 'cpu preflight only')
    meta = read(BASE/'fixture.json')
    data = tuple(jax.device_put(np.array(reader(BASE/'fixtures', meta, key))) for key in 'qkv')
    plan = spec['manifest']
    layout = {r['id']: r['segment_lengths'] for r in plan['layout_catalog']}
    def schedule(lengths):
        ids = np.repeat(np.arange(1,len(lengths)+1,dtype=np.int32),lengths)[None,:]
        s = jax.block_until_ready(builder(512,512,512)(jnp.asarray(ids)))
        n = int(s.max_active)
        qs = np.asarray(s.q_blocks).ravel()[:n]
        ks = np.asarray(s.kv_blocks).ravel()[:n]
        states = np.asarray(s.inner_states).ravel()[:n]
        ends = np.asarray(s.ends_row).ravel()[:n].astype(bool)
        starts = np.repeat(np.cumsum([0]+lengths[:-1]),lengths)
        expected = [(q,k,2 if k<q and k*512>=starts[(q+1)*512-1] else 1)
                    for q in range(16) for k in range(starts[q*512]//512,q+1)]
        require(list(zip(qs,ks,states)) == expected and n==int(s.num_active[0]), 'CSR mismatch')
        np.testing.assert_array_equal(ends, qs==ks)
        np.testing.assert_array_equal(np.asarray(s.starts_row).ravel()[:n].astype(bool),np.r_[True,qs[1:]!=qs[:-1]])
        np.testing.assert_array_equal(np.asarray(s.q_segment_starts)[0], starts)
        require((states[ends] == 1).all(), 'final must be partial')
        return jnp.asarray(ids), s
    @jax.jit
    def golden(q,k,v,ids):
        return _reference_by_head(q,k,v,causal=True,segment_ids=SegmentIds(ids,ids))
    checked = {name: {} for name in spec["flex"]}
    compiled = {}
    rows = []
    if cpu:
        for key in plan['selected_layouts']:
            schedule(layout[key])
    for idx,key in enumerate(plan['selected_layouts']):
        if not cpu:
            progress("reference", [], rows, layout=key)
        ids, s = schedule(layout[key])
        args = data+(s,)
        ref = np.asarray(golden(*data,ids))
        ref_sha = digest(ref.tobytes())
        numbers = {}
        for arm,cfg in spec['flex'].items():
            folder = out/arm
            folder.mkdir(exist_ok=True)
            if not cpu:
                progress("compile" if arm not in compiled else "numerics", [], rows, layout=key, arm=arm)
            if arm not in compiled:
                fn = jax.jit(public(cfg))
                if cpu:
                    with tpu_lowering_context():
                        low = fn.trace(*args).lower(lowering_platforms=('tpu',))
                else:
                    low = fn.lower(*args)
                hlo = low.compiler_ir('hlo').as_hlo_text()
                check_abi(hlo)
                require(low.out_info.shape==SHAPE and low.out_info.dtype==jnp.bfloat16,'wrong output')
                (folder/'public.hlo').write_text(hlo)
                exe = compiler(low,folder,cpu)
                compiled[arm] = jax.jit(public(cfg,True)) if cpu else exe
            values = np.asarray(compiled[arm](*args))
            metrics = check(values, ref, .001)
            require(metrics['passed'] and metrics['n']==100663296, (arm,key,metrics))
            numbers[arm] = metrics
            report = dict(arm=arm,config=cfg,layout=key,scope='main_kernel',numerics=metrics,
                          reference_sha256=ref_sha,fixture_sha256=sha(BASE/'fixture.json'),
                          round_sha256=sha(BASE/'round.json'),hlo_sha256=sha(folder/'public.hlo'),
                          stable_sha256=sha(folder/'stable.hlo'),custom_calls=1,backend=jax.default_backend())
            report.update(flex_checkpoint(checked[arm], plan["selected_layouts"], key, metrics, ref_sha))
            report["measure_sha256"] = sha(Path(__file__))
            if not cpu:
                report["scoped_vmem_limit_kib"] = 98304
                report.update(device=chip.device_kind,device_id=chip.id,executable=sha(folder/'optimized.hlo'))
            save(folder/'report.json', report)
            print(key,arm,metrics['n'],metrics['max_abs'],flush=True)
        if cpu:
            continue
        for direction in ('forward','reverse'):
            block = [w for w in plan['windows'] if w['layout']==key and w['direction']==direction]
            for w in block:
                for _ in range(3):
                    jax.block_until_ready(compiled[w['arm']](*args))
            label = key+'-'+direction
            progress("tracing", block, rows)
            blob = trace(out,label,20*len(block),lambda i:(compiled[block[i//20]['arm']],args))
            events = parse_group(blob,chip.id,20*len(block))
            for j,w in enumerate(block):
                sample = events[j*20:j*20+20]
                require(len({e['pid'] for e in sample})==1,'program changed in window')
                rows.append(dict(w,numerics=numbers[w['arm']],reference_sha256=ref_sha,
                                 input_ids_sha256=digest(np.asarray(ids).tobytes()),path=label+'.xplane.pb',
                                 trace_sha256=digest(blob),first_step=j*20,device_events=sample,
                                 samples_ps=[e['main_ps'] for e in sample]))
            save(out/'flex.json', rows)
            progress("measured", [], rows)


def owner(inputs, updated):
    import numpy as np
    _, new, cache, lengths = map(np.asarray,inputs)
    require(lengths.shape==(cache.shape[0],) and lengths.dtype==np.int32 and
            np.all((lengths>=1)&(lengths<=cache.shape[1])), 'invalid lengths')
    expected = cache.copy()
    expected[np.arange(len(lengths)),lengths-1,:new.shape[1]] = new
    np.testing.assert_array_equal(expected.view(np.uint16),np.asarray(updated).view(np.uint16))


def decode(out,cpu,spec,arm,direction):
    import numpy as np
    import tpu_round_runner as runner
    cfg = spec['decode'][arm]
    jax,kernel,env = runner.runtime(cfg,cpu=cpu)
    path=BASE/'fixtures/mla_decode'
    fixture=read(path/'fixture.json')
    inputs=runner.load_tree(fixture['inputs'],path)
    ref=runner.load_tree(fixture['reference'],path)
    def fresh():
        return jax.block_until_ready(jax.tree.map(lambda a:jax.device_put(np.array(a,copy=True)),inputs))
    def public_call(*a):
        return kernel(*a,interpret_mode=False)
    fn=jax.jit(public_call,donate_argnums=(2,))
    low=fn.trace(*fresh()).lower(lowering_platforms=('tpu',)) if cpu else fn.lower(*fresh())
    opts=runner._hlo_module_api().HloPrintOptions()
    opts.print_backend_config=True
    hlo=low.compiler_ir('hlo').as_hlo_module().to_string(opts)
    graph=runner.validate_public_decode_hlo(hlo)
    require(runner.public_hlo_report(hlo,'mla_decode')['call_count_matches'],'decode call count')
    (out/'public.hlo').write_text(hlo)
    exe=compiler(low,out,cpu)
    actual=jax.block_until_ready(kernel(*fresh(),interpret_mode=True) if cpu else exe(*fresh()))
    owner(inputs,actual[1])
    numbers=runner.compare_outputs(actual,ref,{(1,)})
    require(numbers['passed'],numbers)
    report=dict(arm=arm, direction=direction, backend=jax.default_backend(),environment=env,
                config_sha256=digest(json.dumps(cfg,sort_keys=True).encode()), graph=graph,
                scope='public_call',custom_calls=2,cache_bit_exact=True,numerics=numbers,
                fixture_sha256=sha(path/'fixture.json'),round_sha256=sha(BASE/'round.json'),
                hlo_sha256=sha(out/'public.hlo'), stable_sha256=sha(out/'stable.hlo'))
    report["measure_sha256"] = sha(Path(__file__))
    if cpu:
        varying=(*inputs[:3],np.array([1,2,127,128,4095,4096,4097,16384],np.int32))
        updated=jax.block_until_ready(kernel(*jax.device_put(varying),interpret_mode=True))
        owner(varying,updated[1])
        second=runner.cpu_reference(jax,kernel,jax.device_put(varying))
        report['boundary']=runner.compare_outputs(updated,second,{(1,)})
        require(report['boundary']['passed'],report['boundary'])
    else:
        from timing import parse
        chip, = jax.devices()
        report.update(device_id=chip.id, executable=sha(out/'optimized.hlo'))
        for i,arr in enumerate(actual):
            np.asarray(arr).tofile(out/f'actual_{i}.bin')
        for _ in range(3):
            jax.block_until_ready(exe(*fresh()))
        window, = [w for w in spec["manifest"]["windows"] if w["arm"] == arm and w["direction"] == direction]
        progress("tracing", [window], [])
        raw=trace(out,'decode',20,lambda _:(exe,fresh()))
        report['window']=parse(raw,chip.id)
        progress("measured", [], [window])
    report['status']='passed'
    save(out/'report.json',report)
    print(arm,direction,report['status'],flush=True)


if __name__=='__main__':
    mode, label, dest, *extra = sys.argv[1:]
    spec=read(BASE/'round.json')
    out=Path(dest).resolve()
    out.mkdir(parents=True,exist_ok=True)
    require(__debug__ and mode in ('cpu','device'), 'invalid runtime')
    if label=='flex':
        flex(out,mode=='cpu',spec)
    else:
        decode(out,mode=='cpu',spec,label,extra[0] if extra else 'cpu')
