"""Small synthetic research examples; no actual kernel or hardware execution."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256

from diagnostic_fixtures import stored_fixture
from rsi_kernel_agent.workflow.diagnostics import capture_baseline_diagnostic
from test_retrieval_scope import annotation, catalog, request


def specification(root):
    store, diagnostic = stored_fixture(root)
    marker = capture_baseline_diagnostic(store, diagnostic, key='research-baseline')
    snapshot = store.create_snapshot('task', 'research-snapshot')
    bound = diagnostic['binding']
    analysis = dict(schema_version=2, request_id='research-request', task_id='task', workload_id='workload',
        strategies=[dict(strategy_id='A', parent_id='parent', context_id='context', snapshot_id=snapshot['id'],
                         run_id='run', source_artifact=bound['source_ref'], config_artifact=bound['config_ref'],
                         profile_ids=[], benchmark_ids=['evaluation'])],
        knowledge=[], environment=dict(design_round_id='research-round', design_batch_id='research-batch',
            baseline_diagnostic=dict(schema_version=1, bundle_id=marker.id)),
        tool_versions=dict(route_progress='1', baseline_diagnostic='1'))
    text = 'Matrix transpose identity: (AB)^T = B^T A^T over real matrices. Floating point requires testing.'
    entry = annotation('Research/transpose.md', text, kind='mechanism', hardware=(), phase=())
    return store, dict(schema_version=1, analysis_request=analysis, case_id='small',
        problem=dict(expression='O=A@B', domain=['finite real matrices, A[2,4], B[4,3]'],
                     assumptions=['synthetic mathematical example, not the saved timing measurement'],
                     inputs=[dict(name='A', shape=[2,4], dtype='float64'), dict(name='B', shape=[4,3], dtype='float64')],
                     outputs=[dict(name='O', shape=[2,3], dtype='float64')]),
        search_requests=[request(query='transpose', purpose='mechanism')], catalog=catalog(entry), max_reads=1), text


def proposal(origin='self_derived', route_kind='algorithm', source_refs=()):
    plan = dict(id='transpose', strategy_id='A', parent_id='parent', mechanism='transpose output orientation',
        modification='Compute B.T @ A.T and transpose result', refs=['source:A', *source_refs],
        observation_ids=[], calculation_ids=[], tradeoffs=['Output layout conversion'],
        risks=['Floating point order'], unknowns=['Target precision and hardware effect'],
        variants=['baseline orientation', 'transposed orientation'],
        validation=dict(correctness=['Independent matrix reference including tails'],
                        performance=['Same context paired test after explicit execution approval']))
    research = dict(route_kind=route_kind, origin=origin, original='O=A@B', transformed='O=(B.T@A.T).T',
                    domain=['finite real matrices, A[2,4], B[4,3]'], assumptions=['Exact real arithmetic identity'],
                    derivation='For each i,j: sum_k A[i,k]*B[k,j] = sum_k B[k,j]*A[i,k].',
                    source_refs=list(source_refs), review_id=None)
    return dict(code_understanding=[dict(strategy_id='A', stages=['multiply'], loops=['reduction'],
        movement=['input loads'], dependencies=['reduction'], layout_memory=['unknown layout'],
        synchronization=['not examined'], edge_cases=['non-square matrices'], refs=['source:A'])],
        observations=[], hypotheses=[dict(id='h1', strategy_id='A', text='Orientation may improve mapping',
                                         refs=['source:A'], alternatives=['Conversion may dominate'])],
        plans=[plan], research={'transpose':research}, unknowns=['No hardware validation'])
