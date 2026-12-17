"""Temporary, synthetic archived facts; no kernel, compiler or network execution."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rsi_kernel_agent.contracts import (Candidate, CandidateIdentity, Decision, EvaluationContext,
    ParentCandidate, Plan, Run, RunEvent, Strategy, Task, Workload, canonical_json)
from rsi_kernel_agent.store import ExperimentStore
from rsi_kernel_agent.workflow.execution import SyntheticBackend, execution_contract, make_request, stable_id
from rsi_kernel_agent.workflow.evaluation import integrate_result


def digest(value):
    return sha256(canonical_json(value).encode()).hexdigest()


PROBLEM = {'input_signature': {'x': {'shape': [4], 'dtype': 'float32'}},
           'output_signature': {'y': {'shape': [4], 'dtype': 'float32'}},
           'parameters': {'scale': 1, 'interface': 'contiguous'}}


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.store = ExperimentStore(self.root / 'facts.sqlite', self.root / 'blobs')
        self.catalog = {'format': 'rsi-kernel-memory-catalog', 'schema_version': 1,
            'source_namespace': 'fixture-repository',
            'kernels': [{'kernel_id': 'vector', 'description': 'Synthetic vector fixture'}],
            'methods': [{'kernel_id': 'vector', 'algorithm_id': 'elementwise',
                         'method_summary': 'Multiply each vector element by a fixed scale.',
                         'summary_author': 'human'}],
            'bindings': [], 'measurement_bindings': [], 'baselines': []}
        for rec in (Task('Task:A', 'Fixture only', 'v1'),
                    Workload('Work:A', 'Task:A', {'cases': [{'id': 'tiny', 'problem': PROBLEM}]}),
                    Strategy('Strategy:A', 'Task:A', 'Route, not method'),
                    Plan('Plan:A', 'Strategy:A', 'Fixture plan')):
            self.store.append(rec, rec.id)
        self.context('Context:A')
        self.refs = [self.store.artifacts.put(x) for x in
                     (b'# fixture source, never execute\n', b'{"tile":2}', b'fixture-build')]
        self.identity = CandidateIdentity(*(r.digest for r in self.refs))
        self.store.append(ParentCandidate('Parent:A', 'Task:A', self.identity), 'Parent:A')
        self.backend = SyntheticBackend(self.store, self.root / 'workspaces')
        self.jobs = {}

    def context(self, cid, scope='public_call', provenance='synthetic'):
        protocol = {'correctness': {'rtol': 0}, 'benchmark_case_id': 'tiny',
                    'benchmark': {'scope': 'public call including preparation', 'timer': 'fixture', 'warmup': 2}}
        rec = EvaluationContext(cid, 'Task:A', 'Work:A', {'device': 'synthetic'}, protocol, provenance)
        self.store.append(rec, cid)
        self.catalog['measurement_bindings'].append({'context_id': cid, 'scope_kind': scope,
            'protocol_digest': digest(protocol),
            'source_refs': [{'record_id': cid, 'json_pointer': '/protocol/benchmark/scope'}]})

    def candidate(self, cid='Candidate:A', *, kind='proposal'):
        record = Candidate(cid, 'Plan:A', 'Parent:A', self.identity, kind)
        self.store.append(record, cid)
        marker = Decision('source:' + cid, 'Task:A', 'note', cid, 'Archived candidate inputs',
            {'type': 'workflow_candidate.v1', 'source_ref': asdict(self.refs[0]),
             'config_ref': asdict(self.refs[1]), 'build_ref': asdict(self.refs[2]),
             'job_id': cid, 'provenance': 'synthetic'})
        self.store.append(marker, marker.id)
        self.catalog['bindings'].append({'task_id': 'Task:A', 'workload_id': 'Work:A', 'case_id': 'tiny',
            'candidate_id': cid, 'kernel_id': 'vector', 'algorithm_id': 'elementwise',
            'problem': deepcopy(PROBLEM), 'problem_sources': [{'record_id': 'Work:A',
                'json_pointer': '/spec/cases/0/problem', 'target_pointer': ''}],
            'tuning_sources': [{'artifact_ref': asdict(self.refs[1]), 'json_pointer': '', 'target_pointer': ''}]})
        return cid

    def run(self, rid='Run:A', *, candidate='Candidate:A', context='Context:A', scenario='success',
            latency=0.50394, cancel_after=None, pending=False):
        if not any(x['candidate_id'] == candidate for x in self.catalog['bindings']):
            self.candidate(candidate)
        self.store.append(Run(rid, candidate, context), rid)
        contract, contract_digest = execution_contract(self.store, context)
        job = {'id': 'job:' + rid, 'task_id': 'Task:A', 'round_id': 'round:1', 'strategy_id': 'Strategy:A',
            'plan_id': 'Plan:A', 'parent_id': 'Parent:A', 'candidate_id': candidate, 'run_id': rid,
            'context_id': context, 'parent_evaluation_id': None, 'contract': contract,
            'contract_digest': contract_digest, 'variant': {'label': candidate,
                'source_ref': asdict(self.refs[0]), 'config_ref': asdict(self.refs[1]),
                'build_ref': asdict(self.refs[2]), 'scenario': scenario, 'latency_ms': latency,
                'priority': 0, 'device': 'fixture', 'cost': {'executions': 1, 'tokens': 0, 'time_s': 1}}}
        self.jobs[rid] = job
        if pending:
            return None
        self.store.transition(RunEvent(rid + ':start', rid, 'running', 'active', 'fixture'), None, rid + ':start')
        receipts = {}
        for stage in ('generate', 'compile', 'correctness', 'benchmark'):
            response = self.backend.submit(make_request(self.store, job, stage))
            receipts[stage] = response['receipt']
            if receipts[stage]['status'] != 'succeeded' or stage == cancel_after:
                break
        return integrate_result(self.store, job, receipts, cancelled=cancel_after is not None)

    def snapshot(self):
        return self.store.create_snapshot('Task:A', 'snapshot:' + str(len(self.store.history('Task:A'))))['id']

    def freeze(self):
        from rsi_kernel_agent.memory_projection import freeze_memory_source
        return freeze_memory_source(self.store, (self.snapshot(),), source_namespace=self.catalog['source_namespace'])

    def project(self):
        from rsi_kernel_agent.memory_projection import project_memory
        return project_memory(self.freeze(), self.catalog)


def runs(document):
    return [r for k in document['kernels'] for a in k['algorithms'] for s in a['shapes']
            for attempt in s['attempts'] for r in attempt['runs']]


def shape(document):
    return document['kernels'][0]['algorithms'][0]['shapes'][0]


def attach_llo(fixture, result_id, *, unavailable=True):
    """Archive a real result-LLO link through the existing importer, offline only."""
    from diagnostic_fixtures import compile_context, dump
    from rsi_kernel_agent.workflow.llo_results import import_result_llo
    marker = fixture.store.get(result_id)
    run = fixture.store.get(marker.target_id)
    candidate = fixture.store.get(run.candidate_id)
    parent = ParentCandidate('diagnostic:' + candidate.id, 'Task:A', candidate.identity, candidate.id)
    fixture.store.append(parent, parent.id)
    bound = {'task_id': 'Task:A', 'workload_id': 'Work:A', 'context_id': run.context_id,
        'parent_id': parent.id, 'candidate_id': candidate.id, 'run_id': run.id,
        'candidate_identity': asdict(candidate.identity), 'provenance': 'synthetic', 'case_id': 'tiny',
        'source_ref': asdict(fixture.refs[0]), 'config_ref': asdict(fixture.refs[1]), 'build_ref': asdict(fixture.refs[2]),
        'source_bundle_ref': None, 'specialization_ref': None, 'input_manifest_ref': None}
    path = dump(fixture.root / ('dump-' + str(len(fixture.store.history('Task:A')))))
    return import_result_llo(fixture.store, result_id,
        {'schema_version': 1, 'binding': bound, 'compile_context': compile_context(), 'hardware_profile': None},
        path, key='llo-' + result_id)


class RealFixture:
    """Exercise the real receipt protocol using hand-authored CPU fixture bytes only."""
    def __init__(self, root, *, multi_case=False, profile_failed=False, same_problem=False):
        from phase3_fixtures import RealProtocolFixture
        class Producer(RealProtocolFixture):
            pass
        p = Producer()
        p.root = Path(root)
        p.store = ExperimentStore(p.root / 'db.sqlite', p.root / 'artifacts')
        p.source = p.put(b'def kernel(x): return x\n')
        p.oracle = p.put(b'def reference(x): return x\n')
        p.config = p.put({'tile': 2})
        p.bundle = p.put({'schema_version': 1, 'entry': {'path': 'kernel.py', 'symbol': 'kernel'},
                         'files': [{'path': 'kernel.py', 'artifact_ref': p.source, 'role': 'source'}]})
        p.oracle_bundle = p.put({'schema_version': 1, 'entry': {'path': 'oracle.py', 'symbol': 'reference'},
                                'files': [{'path': 'oracle.py', 'artifact_ref': p.oracle, 'role': 'oracle'}]})
        p.runner_digest, p.parser_digest = 'a' * 64, 'b' * 64
        p.build = p.put({'schema_version': 1, 'source_bundle_digest': p.bundle['digest'],
            'oracle_bundle_digest': p.oracle_bundle['digest'], 'runner_digest': p.runner_digest, 'oracle_digest': p.oracle['digest']})
        p.environment = {'runtime_session_id': 'local-fixture-session', 'tpu_model': 'TPU fixture, no execution', 'device_count': 1, 'jax': 'fixture'}
        p.protocol = {'backend_id': 'colab.v1', 'runner_digest': p.runner_digest, 'oracle_digest': p.oracle['digest'],
            'oracle_bundle_ref': p.oracle_bundle, 'trusted_files': {'parser.py': p.parser_digest},
            'correctness': {'rtol': 0.01, 'atol': 0.01}, 'benchmark_case_id': 'tiny',
            'benchmark': {'version': 'fixture-v1', 'timer': 'host_perf_counter_block_until_ready', 'warmup': 2,
                          'measurements': 3, 'statistic': 'median', 'unit': 'ms', 'scope': 'public_call', 'outlier_rule': 'none'},
            'profile': {'required': True, 'parser_digest': p.parser_digest, 'trace_mode': 'fixture'}}
        problem = {'input_signature': {'x': {'shape': [2], 'dtype': 'float32'}},
                   'output_signature': {'attention': {'shape': [2], 'dtype': 'float32'}, 'cache': {'shape': [2], 'dtype': 'float32'}}}
        p.case = {'id': 'tiny', 'problem': problem, 'tuning': {'block_size': 128}, 'outputs': [
            {'name': 'attention', 'shape': [2], 'dtype': 'float32', 'comparison': 'allclose'},
            {'name': 'cache', 'shape': [2], 'dtype': 'float32', 'comparison': 'exact'}]}
        cases = [p.case]
        if multi_case:
            larger = deepcopy(p.case)
            larger['id'] = 'large'
            larger['tuning'] = {'block_size': 256}
            if not same_problem:
                larger['problem']['input_signature']['x']['shape'] = [8]
                for name in larger['problem']['output_signature']: larger['problem']['output_signature'][name]['shape'] = [8]
                for value in larger['outputs']: value['shape'] = [8]
            cases.append(larger)
        for rec in (Task('task', 'CPU protocol only', 'v1'), Workload('workload', 'task', {'kernel': 'fixture', 'cases': cases}),
                    EvaluationContext('context', 'task', 'workload', p.environment, p.protocol, 'real'),
                    Strategy('A', 'task', 'A'), Plan('plan', 'A', 'fixture')):
            p.store.append(rec, rec.id)
        p.identity = CandidateIdentity(p.source['digest'], p.config['digest'], p.build['digest'])
        for rec in (ParentCandidate('parent', 'task', p.identity), Candidate('candidate', 'plan', 'parent', p.identity),
                    Run('run', 'candidate', 'context')):
            p.store.append(rec, rec.id)
        p.variant = {'label': 'fixture', 'source_ref': p.source, 'config_ref': p.config, 'build_ref': p.build,
                     'source_bundle_ref': p.bundle, 'priority': 0, 'device': 'local-fixture-session',
                     'cost': {'executions': 1, 'tokens': 0, 'time_s': 1}}
        marker = Decision('candidate-source', 'task', 'note', 'candidate', 'Fixture inputs',
            {'type': 'workflow_candidate.v1', 'source_ref': p.source, 'config_ref': p.config, 'build_ref': p.build,
             'source_bundle_ref': p.bundle, 'job_id': 'job', 'provenance': 'real'})
        p.store.append(marker, marker.id)
        p.store.transition(RunEvent('run:start', 'run', 'running', 'active', 'fixture'), None, 'run:start')
        job = p.job()
        outputs = p.outputs(job)
        if multi_case:
            extra = deepcopy(outputs['correctness']['cases'][0])
            extra['id'] = 'large'
            if not same_problem:
                for item in extra['outputs']: item['shape'] = [8]
            outputs['correctness']['cases'].append(extra)
        receipts = {}
        for stage, output in outputs.items():
            request = make_request(p.store, job, stage)
            marker = Decision(stable_id('execution-request', request['operation_id']), 'task', 'note', 'run', 'CPU original request',
                              {'type': 'colab_execution_request.v1', 'request': request, 'runtime_id': 'local-fixture-session'})
            p.store.append(marker, marker.id)
            fail = profile_failed and stage == 'profile'
            receipts[stage] = p.receipt(job, stage, {'error_type': 'CaptureError', 'message': 'fixture'} if fail else output,
                                        'failed' if fail else 'succeeded')
        self.result = integrate_result(p.store, job, receipts)
        self.store, self.producer = p.store, p
        self.catalog = {'format': 'rsi-kernel-memory-catalog', 'schema_version': 1, 'source_namespace': 'real-protocol-fixture',
            'kernels': [{'kernel_id': 'vector', 'description': 'CPU validation, no TPU execution'}],
            'methods': [{'kernel_id': 'vector', 'algorithm_id': 'identity', 'method_summary': 'Identity test fixture', 'summary_author': 'human'}],
            'bindings': [{'task_id': 'task', 'workload_id': 'workload', 'case_id': case['id'], 'candidate_id': 'candidate',
                'kernel_id': 'vector', 'algorithm_id': 'identity', 'problem': case['problem'],
                'problem_sources': [{'record_id': 'workload', 'json_pointer': f'/spec/cases/{i}/problem', 'target_pointer': ''}],
                'tuning_sources': [{'artifact_ref': p.config, 'json_pointer': '', 'target_pointer': ''}]} for i, case in enumerate(cases)],
            'measurement_bindings': [{'context_id': 'context', 'scope_kind': 'public_call', 'protocol_digest': digest(p.protocol),
                                    'source_refs': [{'record_id': 'context', 'json_pointer': '/protocol/benchmark/scope'}]}]}

    def project(self):
        from rsi_kernel_agent.memory_projection import freeze_memory_source, project_memory
        sid = self.store.create_snapshot('task', 'snapshot')['id']
        return project_memory(freeze_memory_source(self.store, (sid,), source_namespace='real-protocol-fixture'), self.catalog)


def clone_records(root, source, records, transform=lambda record: record):
    """Re-archive a tampered history through the real Store, not mock get()."""
    target = ExperimentStore(Path(root) / 'clone.sqlite', source.artifacts.root)
    for original in records:
        if type(original) is Decision and original.kind in ('promotion', 'frontier'):
            continue
        record = transform(original)
        if record is None:
            continue
        if type(record) is RunEvent:
            target.transition(record, target.run_state(record.run_id)['event_id'], 'clone:' + record.id)
        else:
            target.append(record, 'clone:' + record.id)
    return target


def project_store(store, catalog, task_id):
    from rsi_kernel_agent.memory_projection import freeze_memory_source, project_memory
    snapshot = store.create_snapshot(task_id, 'test-snapshot')['id']
    return project_memory(freeze_memory_source(store, (snapshot,), source_namespace=catalog['source_namespace']), catalog)


def rewrite_refs(value, mapping):
    if isinstance(value, dict):
        if set(value) == {'digest', 'size'} and value['digest'] in mapping:
            return deepcopy(mapping[value['digest']])
        return {key: rewrite_refs(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [rewrite_refs(item, mapping) for item in value]
    return value


def require_adapter(test):
    """Fail an assertion (not test discovery) before the new implementation exists."""
    import importlib.util
    test.assertIsNotNone(importlib.util.find_spec('rsi_kernel_agent.memory_projection'),
                         'Missing approved memory_projection implementation')
    from rsi_kernel_agent import memory_projection
    if importlib.util.find_spec('kernel_memory') is None:
        test.skipTest('Optional Kernel Memory package is not installed; contract suite also runs with explicit offline source path')
    return memory_projection
