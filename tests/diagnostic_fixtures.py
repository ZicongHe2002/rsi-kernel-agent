"""Explicit synthetic diagnostic data. Never imports or executes a kernel."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256


def binding():
    refs = [{"digest": sha256(value).hexdigest(), "size": len(value)}
            for value in (b'source', b'config', b'build')]
    return dict(task_id='task', workload_id='workload', context_id='context', parent_id='parent',
                candidate_id=None, candidate_identity=dict(zip(
                    ('source_digest', 'config_digest', 'build_digest'), (r['digest'] for r in refs))),
                source_ref=refs[0], config_ref=refs[1], build_ref=refs[2], source_bundle_ref=None,
                case_id='small', specialization_ref=None, input_manifest_ref=None,
                run_id=None, provenance='synthetic')


def scope():
    return dict(case_id='small', boundary='component', component='matmul',
                input_signature=[dict(name='a', shape=[2, 4], dtype='bfloat16', layout=None),
                                 dict(name='b', shape=[4, 3], dtype='bfloat16', layout=None)],
                effective_lengths=None, length_basis_refs=[], invocations=1,
                included_ops=['matmul'], excluded_ops=['softmax'], coverage='partial')


def cost_spec():
    from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
    value = scope()
    key = scope_digest(value)
    inputs = dict(m=2, n=3, k=4, dtype_bytes=2)
    term = dict(id='matmul', role='semantic', model='compute_memory', inputs=inputs,
                input_bindings={k: {'ref': 'shape', 'path': [k]} for k in inputs},
                scope_id=key, evidence_refs=['shape'], assumptions=[])
    refs = {'shape': {'value': {**deepcopy(inputs), 'input_signature':deepcopy(value['input_signature'])},
                      'artifact_ref': binding()['config_ref']}}
    return dict(scopes={key: value}, terms=[term]), refs


def dump(root):
    root.mkdir()
    (root / '1-demo-03-final_bundles.txt').write_bytes(b'0x0 : { %x = vadd %v, %v }\n')
    (root / '1-demo-02-schedule-analysis_final_bundles.txt').write_bytes(
        b'Schedule analysis:\n  total scheduled bundles: 1\n  empty scheduled bundles: 0\n  non empty scheduled bundles: 1\n')
    return root


def stored_fixture(root):
    from rsi_kernel_agent.contracts import (Task, Workload, EvaluationContext, ParentCandidate,
        CandidateIdentity, Strategy, Plan, Candidate, Run, RunEvent, Evidence, EvaluationBundle, canonical_json)
    from rsi_kernel_agent.store import ExperimentStore
    store = ExperimentStore(root / 'store.sqlite3', root / 'artifacts')
    def add(record):
        store.append(record, record.id)
    add(Task('task', 'Synthetic diagnostic test', 'test-v1'))
    add(Workload('workload', 'task', {'cases': [{'id': 'small', 'shape': [2, 3, 4]}]}))
    add(EvaluationContext('context', 'task', 'workload', {'device': 'synthetic'},
                          {'benchmark': {'scope': 'component', 'unit': 'ms'}}, 'synthetic'))
    bound = binding()
    for raw in (b'source', b'config', b'build'): store.artifacts.put(raw)
    ident = CandidateIdentity(**bound['candidate_identity'])
    add(ParentCandidate('anchor', 'task', ident))
    add(Strategy('A', 'task', 'Synthetic route'))
    add(Plan('plan', 'A', 'Synthetic plan'))
    add(Candidate('candidate', 'plan', 'anchor', ident))
    add(ParentCandidate('parent', 'task', ident, 'candidate'))
    add(Run('run', 'candidate', 'context'))
    running = RunEvent('running', 'run', 'running', 'active', 'fixture only')
    store.transition(running, None, running.id)
    done = RunEvent('done', 'run', 'succeeded', 'finished', 'fixture only')
    store.transition(done, running.id, done.id)
    timing = store.artifacts.put(canonical_json({'synthetic': True, 'latency_ms': 10}).encode())
    add(Evidence('timing', 'run', 'measured_timing', 'available', 'completed', 'supported',
                 10, 'ms', (timing,), source={'provenance': 'synthetic'}))
    add(EvaluationBundle('evaluation', 'run', 'passed', 'valid', 10, True, ('timing',)))
    bound.update(candidate_id='candidate', run_id='run')
    snapshot = store.create_snapshot('task', 'initial')
    spec = dict(schema_version=1, binding=bound, anchor_parent_id='anchor', control_run_ids=[],
                snapshot_id=snapshot['id'], evaluation_id='evaluation', profile_ids=[], result_marker_id=None,
                compile_attempt_ids=[], comparison_ids=[], cost_spec=None)
    return store, spec


def compile_context():
    return dict(mode='unknown', compiler={k: None for k in ('jax', 'jaxlib', 'libtpu', 'xla_build')},
                target=dict(backend='google_tpu', topology=None, mesh=None, device_kind=None),
                flags=dict(XLA_FLAGS=None, LIBTPU_INIT_ARGS=None, codegen_flags=None,
                           JAX_ENABLE_X64=None, JAX_DEFAULT_MATMUL_PRECISION=None), basis={})


def manifested_dump(root):
    """Self-contained static text, not compiler or hardware output."""
    from rsi_kernel_agent.contracts import canonical_json
    path = dump(root)
    hlo = b'''HloModule test, entry_computation_layout={(f32[1]{0})->f32[1]{0}}
ENTRY main {
  p = f32[1]{0} parameter(0), sharding={replicated}
  ROOT demo = f32[1]{0} custom-call(p), custom_call_target="tpu_custom_call", metadata={op_name="demo"}, backend_config={"flag_configs":[]}
}
'''
    (path / 'main-opt_hlo.txt').write_bytes(hlo)
    passes = {'final_bundles': '1-demo-03-final_bundles.txt',
              'schedule-analysis_final_bundles': '1-demo-02-schedule-analysis_final_bundles.txt'}
    manifest = dict(compiler=dict(jax='test', jaxlib='test', libtpu='test'), topology='v6e:1x1', mesh={'x': 1},
        lloscope=dict(version=2, workload=dict(provider='fixture', kernel='matmul', params={}),
                      compile_settings=dict(XLA_FLAGS=[], LIBTPU_INIT_ARGS=[])),
        modules={'main': dict(opt_hlo_file='main-opt_hlo.txt', hlo_sha256=sha256(hlo).hexdigest(),
                             call_sites={'demo': 'main/demo'}, input_specs=[dict(shape=[1], dtype='float32', sharding='{replicated}')])},
        diagnostics={'main': [dict(custom_call='demo', compilation_id='1', passes=passes,
                                  pass_sha256={name: sha256((path/name).read_bytes()).hexdigest() for name in passes.values()})]},
        traces={'main': ['1-demo-03-final_bundles.txt']})
    (path / 'manifest.json').write_bytes(canonical_json(manifest).encode())
    return path


def full_dump(root, implementation='fixture'):
    """All four pass roles in a hand-written, non-hardware capture."""
    from rsi_kernel_agent.contracts import canonical_json
    import json
    path = manifested_dump(root)
    resources = '1-demo-04-final_hlo-static-per-bundle-utilization.txt'
    allocations = '1-demo-01-post-delay-converter.txt'
    (path/resources).write_bytes(b'== CAPACITY:\nMXU,VLOAD,VSTORE,VLOAD:FILL,VSTORE:SPILL\n1 1 1 1 1\n== UTILIZATION:\n0 0 0 0 0\n')
    (path/allocations).write_bytes(b'$region0:\n_\n')
    manifest = json.loads((path/'manifest.json').read_bytes())
    manifest['implementation'] = implementation
    entry = manifest['diagnostics']['main'][0]
    entry['passes'].update({'final_hlo-static-per-bundle-utilization':resources, 'post-delay-converter':allocations})
    entry['pass_sha256'] = {name:sha256((path/name).read_bytes()).hexdigest() for name in entry['passes'].values()}
    (path/'manifest.json').write_bytes(canonical_json(manifest).encode())
    return path


def complete_compile_context(store):
    from rsi_kernel_agent.contracts import canonical_json
    value = compile_context()
    value['compiler'].update(jax='test', jaxlib='test', libtpu='test')
    value['target']['topology'] = 'v6e:1x1'
    value['flags']['codegen_flags'] = []
    ref = asdict(store.artifacts.put(canonical_json({k: value[k] for k in ('compiler', 'target', 'flags')}).encode()))
    for group in ('compiler', 'target', 'flags'):
        for key, item in value[group].items():
            if key != 'backend' and item is not None:
                value['basis'][group + '.' + key] = dict(artifact_ref=ref, path=[group, key])
    return value


def sdk_report():
    return dict(schema_version=3, backend='google_tpu', topology=None, hardware_profile='unspecified',
                dump_directory='/temporary', compiler={}, provenance={}, warnings=[], units=[dict(
                    name='demo', compilation_id='1', trace=None, call_site=None, comparison_issue=None,
                    listed_bundles=1, scheduled_bundles=1, resource_rows=None,
                    listed_vmem_spills=None, listed_vmem_fills=None, scoped_vmem_bytes=None,
                    flops=None, hbm_bytes=None, cost_source=None, cost_model=None,
                    estimated_cycles=None, roofline_vliw=None, tracks={},
                    evidence_files={'bundles': '1-demo-03-final_bundles.txt'}, warnings=[])])
