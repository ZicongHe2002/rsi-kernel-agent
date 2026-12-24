from __future__ import annotations

import difflib
import json
import shutil
from pathlib import Path

from rsi_kernel_agent.loop.synthesis import (
    ImplementationSpec,
    apply_patch_to_isolated,
    source_digest,
    write_synthesis_receipt,
)

ROOT = Path(__file__).resolve().parents[1]
PARENT = Path('/home/fengluo/.cache/rsi-campaign-20261214/round-10/source/payload/sources/main')
DEST = ROOT / '.artifacts/rsi-loop/20261221-v2/S1/implementation/sources/gqa-fwd-stripe'
REL = 'pallas_kernels/kernels/gqa_fwd.py'


def build_patch(original: str) -> str:
    needle = '''      acc = lax.dot(p.astype(v_ref.dtype), value, preferred_element_type=jnp.float32)\n'''
    replacement = '''      # Feature-stripe realization. QK and PV are accumulated in two 128-wide\n      # slices so the K/V fragments can be released between contractions by\n      # the compiler scheduler. The online softmax state remains unchanged.\n      stripe = d // 2\n      scores_left = lax.dot_general(\n        query[:, :stripe],\n        key[..., :stripe],\n        TRANS_B_DIM_NUMBERS,\n        preferred_element_type=jnp.float32,\n      )\n      scores_right = lax.dot_general(\n        query[:, stripe:],\n        key[..., stripe:],\n        TRANS_B_DIM_NUMBERS,\n        preferred_element_type=jnp.float32,\n      )\n      scores = scores_left + scores_right\n'''
    # This method replaces the first score dot and value dot in the exact
    # compute block. The score replacement retains all masks and softmax code.
    old_score = '''      scores = lax.dot_general(\n        query, key, TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32\n      )\n'''
    if original.count(old_score) != 1 or original.count(needle) != 1:
        raise RuntimeError('expected one GQA QK and PV dot')
    updated = original.replace(old_score, replacement, 1)
    updated = updated.replace(needle, '''      acc_left = lax.dot(\n        p.astype(v_ref.dtype), value[..., :stripe], preferred_element_type=jnp.float32\n      )\n      acc_right = lax.dot(\n        p.astype(v_ref.dtype), value[..., stripe:], preferred_element_type=jnp.float32\n      )\n      acc = jnp.concatenate((acc_left, acc_right), axis=-1)\n''', 1)
    return ''.join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                        f'a/{REL}', f'b/{REL}'))


def main():
    parent_file = PARENT / REL
    original = parent_file.read_text(encoding='utf-8')
    digest = source_digest(PARENT, [REL])
    patch = build_patch(original)
    spec = ImplementationSpec(
        method_id='proposal-2e4a2319d81c7d0b791651b801d1e5983709e2740542c5ddeda3b0b3b020d4fd',
        source_kind='agent_discovered',
        formula='N_j=sum_i exp(s_i-m)V_ij, Z=sum_i exp(s_i-m), O_j=N_j/Z',
        preconditions=['gqa_fwd', 'bf16', 'causal', 'head_dim=256', 'q_compute_heads=4'],
        allowed_paths=[REL],
        allowed_symbols=['_gqa_fwd_streaming_kernel'],
        inputs=['q', 'k', 'v', 'q_segment_ids', 'kv_segment_ids'],
        outputs=['o', 'normalizer', 'maximum'],
        risks=['re-read V feature stripes', 'rounding order changes in the two dots'],
        expected_resources={'feature_stripes': 2, 'stripe_width': 128, 'cache_mutation': 'none'},
        target_llo={'kernel': 'gqa_fwd', 'region': 'QK/PV update'},
        tests=['syntax', 'cpu_interpret', 'tpu_lowering', 'aot', 'device_correctness'],
        parent_digest=digest,
    )
    if DEST.exists():
        raise RuntimeError(f'candidate already exists: {DEST}')
    result = apply_patch_to_isolated(spec, PARENT, DEST, patch, expected_parent_digest=digest)
    if result.get('status') != 'applied':
        raise RuntimeError(result)
    out = DEST.parent
    (out / 'patch.diff').write_text(patch, encoding='utf-8')
    (out / 'implementation-spec.json').write_text(json.dumps(spec.to_dict(), indent=2, sort_keys=True) + '\n', encoding='utf-8')
    write_synthesis_receipt(out / 'synthesis-receipt.json', spec, result, stage='applied')
    print(json.dumps({'status': 'applied', 'candidate_root': str(DEST), 'parent_digest': digest,
                      'candidate_digest': result['source_digest'], 'patch_lines': len(patch.splitlines())}, indent=2))


if __name__ == '__main__':
    main()

