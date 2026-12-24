import sys
from pathlib import Path
sys.path.insert(0,'/mnt/d/rsi-kernel-agent/tools')
from tpu_structural_aot import worker
root=Path('/mnt/d/rsi-kernel-agent/.artifacts/rsi-loop/20261221-v2/S1/implementation/gqa-method1/preflight/gqa-d256-heads4-q128-rewrite-stripe')
out=root/'aot';out.mkdir(exist_ok=True);worker(root/'public.stablehlo',out);print((out/'compiler.json').read_text())
