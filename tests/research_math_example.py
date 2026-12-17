"""Host-owned small math example; not a runner for arbitrary candidate programs."""
from dataclasses import asdict
from decimal import Decimal
import inspect
from pathlib import Path
import random

from rsi_kernel_agent.contracts import canonical_json
from rsi_kernel_agent.profiler.models import calculate


def reference(a,b):
    """Independent high-precision dot products, indexed directly by output."""
    return [[sum((Decimal(str(a[i][k]))*Decimal(str(b[k][j])) for k in range(len(b))),Decimal(0))
             for j in range(len(b[0]))] for i in range(len(a))]


def transposed(a,b):
    """Float64 outer-product updates in the transposed output orientation."""
    out=[[0.0 for _ in a] for _ in b[0]]
    for k,brow in enumerate(b):
        for j,bval in enumerate(brow):
            for i,arow in enumerate(a):
                out[j][i]+=bval*arow[k]
    return [list(row) for row in zip(*out)]


def nonlinear_wrong(a,b):
    return [[max(0.0,float(v)) for v in row] for row in transposed(a,b)]


def check(implementation=transposed, *, seed=20261209):
    randomizer=random.Random(seed)
    # Fixed one-case shape A[2,4], B[4,3], including non-square and signed inputs.
    cases=[([[0.0]*4 for _ in range(2)],[[0.0]*3 for _ in range(4)]),
           ([[-1.0]*4 for _ in range(2)],[[1.0]*3 for _ in range(4)])]
    for scale in (1e-8,1.0,1e6):
        for _ in range(8):
            cases.append(([[randomizer.uniform(-scale,scale) for _ in range(4)] for _ in range(2)],
                          [[randomizer.uniform(-scale,scale) for _ in range(3)] for _ in range(4)]))
    failures,max_error=0,0.0
    for a,b in cases:
        expected=reference(a,b); actual=implementation(a,b)
        bad=False
        for i,row in enumerate(expected):
            for j,want in enumerate(row):
                error=abs(float(want)-actual[i][j]); max_error=max(max_error,error)
                if error>1e-12+1e-12*abs(float(want)):bad=True
        failures+=bad
    return dict(cases=cases, failures=failures, max_abs_error=max_error, seed=seed, atol=1e-12,rtol=1e-12)


def review(store, plan):
    """Execute only this audited example and archive independent evidence bytes."""
    def put(value):
        return asdict(store.artifacts.put(value if type(value) is bytes else canonical_json(value).encode()))
    study=plan['research']; h=study['hypothesis_digest']
    expected='O=(B.T@A.T).T'
    if study['transformed']!=expected:
        raise ValueError('This fixed example only checks the explicit transpose hypothesis')
    tested=check()
    report=dict(schema_version=1,hypothesis_digest=h,domain=study['domain'],precision='float64',
        seed=tested['seed'],cases=len(tested['cases']),failures=tested['failures'],max_abs_error=tested['max_abs_error'],
        atol=tested['atol'],rtol=tested['rtol'],exit_code=int(bool(tested['failures'])),
        status='failed' if tested['failures'] else 'passed',
        reference_ref=put(inspect.getsource(reference).encode()),transformed_ref=put(inspect.getsource(transposed).encode()),
        harness_ref=put(Path(__file__).read_bytes()),inputs_ref=put(tested['cases']),
        log_ref=put(canonical_json({k:v for k,v in tested.items() if k!='cases'}).encode()),
        independence='Decimal direct-index dot products vs float64 transposed outer products; host-reviewed example, no BF16 proof')
    math=dict(hypothesis_digest=h,reviewer='host example derivation review, not a formal prover',
        status='reviewed_under_assumptions',domain=study['domain'],assumptions=study['assumptions'],
        reasoning='For finite real matrices, O_ij=sum_k A_ik B_kj; the transpose formulation has the same scalar products. '
                  'No nonlinear operation may be moved through this equality.',
        counterexamples=['ReLU(A B) is not ReLU(A) B; with scalar A=-1,B=-1 the outputs are 1 and 0.'])
    cost=dict(hypothesis_digest=h,scope='A[2,4] B[4,3] dense matmul only; layout conversion omitted',
        original=calculate('compute_memory',dict(m=2,n=3,k=4,dtype_bytes=8),assumptions=['component only']),
        transformed=calculate('compute_memory',dict(m=3,n=2,k=4,dtype_bytes=8),assumptions=['component only']))
    return dict(schema_version=1,hypothesis_digest=h,derivation=dict(status=math['status'],report_ref=put(math)),
        numerics=dict(status=report['status'],report_ref=put(report)),finite_precision=dict(status='not_checked',report_ref=None),
        cost=dict(status='partial',report_ref=put(cost)))
