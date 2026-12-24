from pathlib import Path
import shutil
import sys
sys.path.insert(0, '/mnt/d/rsi-kernel-agent/tools')
from tpu_structural_aot import worker
root=Path('/mnt/d/rsi-kernel-agent/.artifacts/rsi-loop/20261221-v2/S1/implementation/gqa-fwd-stripe-preflight')
out=root/'aot';out.mkdir(parents=True,exist_ok=True)
worker(root/'public.stablehlo',out)
print((out/'compiler.json').read_text())
print('optimized_bytes', (out/'after.hlo').stat().st_size)


