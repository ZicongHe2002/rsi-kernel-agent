"""One fresh interpreter per offline scoring run. No registry or receipt capability."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def evaluate_fixture(plan, table):
    if table.get("evidence_kind") != "synthetic":
        raise ValueError("fixture input required")
    source = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="rsi-score-") as cwd:
        probe=Path(cwd)/"protected"
        probe.write_bytes(b"isolation-probe")
        proc = subprocess.run([sys.executable,"-I","-B","-S","-c",BOOTSTRAP,str(source)],
                              cwd=cwd, input=json.dumps([plan,table],allow_nan=False).encode(),
                              capture_output=True,timeout=60,env={},close_fds=True)
    if proc.returncode:
        raise RuntimeError("evaluation worker failed: "+proc.stderr.decode(errors="replace")[-480:])
    return json.loads(proc.stdout)


BOOTSTRAP="""
import json, os, sys
sys.path.insert(0,sys.argv[1])
from rsi_kernel_agent.evaluation.experiment import score_experiment
from rsi_kernel_agent.evaluation.restrict import confine
assert os.path.isfile("protected")
probe = confine("protected")
plan, table = json.load(sys.stdin)
try:
    result = score_experiment(plan,table)
except (ValueError,TypeError,KeyError,IndexError,OverflowError):
    result = dict(status="inconclusive", decision="retain", reason="invalid_experiment")
result.update(worker_pid=os.getpid(), evidence_kind="synthetic", filesystem_probe=probe)
print(json.dumps(result,allow_nan=False))
"""
