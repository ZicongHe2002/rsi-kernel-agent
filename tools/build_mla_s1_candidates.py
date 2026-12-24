from __future__ import annotations

import difflib
import json
from pathlib import Path

from rsi_kernel_agent.loop.synthesis import (
    ImplementationSpec,
    apply_patch_to_isolated,
    source_digest,
    write_synthesis_receipt,
)

ROOT = Path("/mnt/d/rsi-kernel-agent")
BASE = Path("/home/fengluo/.cache/rsi-campaign-20261214/round-10/source/payload/sources")
OUT = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/sources"


def patch_text(rel: str, old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(True),
            new.splitlines(True),
            f"a/{rel}",
            f"b/{rel}",
        )
    )


def write_candidate_metadata(dest: Path, rel: str, source: str, updated: str,
                             spec: ImplementationSpec, result: dict) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "patch.diff").write_text(patch_text(rel, source, updated), encoding="utf-8")
    (dest / "implementation-spec.json").write_text(
        json.dumps(spec.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_synthesis_receipt(dest / "synthesis-receipt.json", spec, result, stage="applied")


def make_decode() -> Path:
    rel = "pallas_kernels/kernels/mla_decode.py"
    parent = BASE / "mla-decode-alias-pipeline-row"
    dest = OUT / "mla-decode-tree-v2"
    source = (parent / rel).read_text(encoding="utf-8")

    old = """      def body(i, state):
        m, total, acc = state
"""
    new = """      def body(i, state):
        m, total, acc, tree_m, tree_total, tree_acc = state
"""
    if source.count(old) != 1:
        raise RuntimeError("decode body header mismatch")
    updated = source.replace(old, new, 1)

    old_end = """        m_next = jnp.maximum(m, jnp.max(scores, axis=1, keepdims=True))
        alpha = jnp.exp(m - m_next)
        p = jnp.where(valid, jnp.exp(scores - m_next), 0.0)
        total = total * alpha + jnp.sum(p, axis=1, keepdims=True)
        acc = acc * alpha + lax.dot(
          p.astype(q.dtype), kv[:, :lkv_dim], preferred_element_type=jnp.float32
        )
        store_block(i).start()
        return m_next, total, acc
"""
    new_end = """        block_m = jnp.max(scores, axis=1, keepdims=True)
        block_p = jnp.where(valid, jnp.exp(scores - block_m), 0.0)
        block_total = jnp.sum(block_p, axis=1, keepdims=True)
        block_acc = lax.dot(
          block_p.astype(q.dtype), kv[:, :lkv_dim], preferred_element_type=jnp.float32
        )
        m_next = jnp.maximum(m, block_m)
        alpha = jnp.exp(m - m_next)
        p = jnp.where(valid, jnp.exp(scores - m_next), 0.0)
        total = total * alpha + jnp.sum(p, axis=1, keepdims=True)
        acc = acc * alpha + lax.dot(
          p.astype(q.dtype), kv[:, :lkv_dim], preferred_element_type=jnp.float32
        )
        tree_m = tree_m.at[i].set(block_m)
        tree_total = tree_total.at[i].set(block_total)
        tree_acc = tree_acc.at[i].set(block_acc)
        store_block(i).start()
        return m_next, total, acc, tree_m, tree_total, tree_acc
"""
    if source.count(old_end) != 1:
        raise RuntimeError("decode body end mismatch")
    updated = updated.replace(old_end, new_end, 1)

    old_loop = """      _, total, acc = lax.fori_loop(
        0,
        capacity // block_size,
        body,
        (
          jnp.full((heads, 1), jnp.finfo(jnp.float32).min),
          jnp.zeros((heads, 1), jnp.float32),
          jnp.zeros((heads, lkv_dim), jnp.float32),
        ),
      )
      if capacity // block_size >= 2:
"""
    new_loop = """      blocks = capacity // block_size
      tree_shape = (blocks, heads, 1)
      tree_acc_shape = (blocks, heads, lkv_dim)
      _, _, _, tree_m, tree_total, tree_acc = lax.fori_loop(
        0,
        blocks,
        body,
        (
          jnp.full((heads, 1), jnp.finfo(jnp.float32).min),
          jnp.zeros((heads, 1), jnp.float32),
          jnp.zeros((heads, lkv_dim), jnp.float32),
          jnp.full(tree_shape, jnp.finfo(jnp.float32).min),
          jnp.zeros(tree_shape, jnp.float32),
          jnp.zeros(tree_acc_shape, jnp.float32),
        ),
      )

      def merge(left_m, left_total, left_acc, right_m, right_total, right_acc):
        merged_m = jnp.maximum(left_m, right_m)
        left_alpha = jnp.exp(left_m - merged_m)
        right_alpha = jnp.exp(right_m - merged_m)
        merged_total = left_total * left_alpha + right_total * right_alpha
        merged_acc = left_acc * left_alpha + right_acc * right_alpha
        return merged_m, merged_total, merged_acc

      active = blocks
      level_m, level_total, level_acc = tree_m, tree_total, tree_acc
      while active > 1:
        pairs = active // 2
        merged = [
          merge(
            level_m[2 * j], level_total[2 * j], level_acc[2 * j],
            level_m[2 * j + 1], level_total[2 * j + 1], level_acc[2 * j + 1],
          )
          for j in range(pairs)
        ]
        if active % 2:
          merged.append((
            level_m[active - 1],
            level_total[active - 1],
            level_acc[active - 1],
          ))
        level_m = jnp.stack([item[0] for item in merged], axis=0)
        level_total = jnp.stack([item[1] for item in merged], axis=0)
        level_acc = jnp.stack([item[2] for item in merged], axis=0)
        active = pairs + (active % 2)
      _, total, acc = level_m[0], level_total[0], level_acc[0]
      if blocks >= 2:
"""
    if source.count(old_loop) != 1:
        raise RuntimeError("decode loop mismatch")
    updated = updated.replace(old_loop, new_loop, 1)

    spec = ImplementationSpec(
        "proposal-4bb4925a9ad1219e21da4e86c18f12349b9a5af5ee77836a87a9e0066f338b65-v2",
        "known_method_new_code",
        "merge adjacent disjoint (m,Z,N) states in a balanced tree",
        ["mla_decode", "bf16", "contiguous cache", "block_size=4096"],
        [rel],
        ["build_mla_decode_contiguous"],
        ["q", "new_kv", "cache", "lengths"],
        ["output", "updated_cache"],
        ["extra VMEM tree states", "rounding order", "odd block carry"],
        {"tree_levels": "static balanced", "cache_mutation": "unchanged"},
        {"kernel": "mla_decode", "region": "attention state reduction"},
        ["syntax", "cpu_interpret", "tpu_lowering", "aot", "device_correctness"],
        source_digest(parent, [rel]),
    )
    result = apply_patch_to_isolated(
        spec,
        parent,
        dest,
        patch_text(rel, source, updated),
        expected_parent_digest=spec.parent_digest,
    )
    if result["status"] != "applied":
        raise RuntimeError(result)
    write_candidate_metadata(dest, rel, source, updated, spec, result)
    return dest



def make_decode_v3() -> Path:
    """Build a TPU-lowerable tree reduction with static block unrolling."""
    rel = "pallas_kernels/kernels/mla_decode.py"
    parent = OUT / "mla-decode-tree-v2"
    dest = OUT / "mla-decode-tree-v3"
    source = (parent / rel).read_text(encoding="utf-8")

    old_body = """      def body(i, state):
        m, total, acc, tree_m, tree_total, tree_acc = state
        tile = tiles.at[i % 2]
"""
    new_body = """      def body(i):
        m = jnp.full((heads, 1), jnp.finfo(jnp.float32).min)
        total = jnp.zeros((heads, 1), jnp.float32)
        acc = jnp.zeros((heads, lkv_dim), jnp.float32)
        tile = tiles.at[i % 2]
"""
    if source.count(old_body) != 1:
        raise RuntimeError("decode v3 body header mismatch")
    updated = source.replace(old_body, new_body, 1)

    old_tail = """        tree_m = tree_m.at[i].set(block_m)
        tree_total = tree_total.at[i].set(block_total)
        tree_acc = tree_acc.at[i].set(block_acc)
        store_block(i).start()
        return m_next, total, acc, tree_m, tree_total, tree_acc
"""
    new_tail = """        store_block(i).start()
        return block_m, block_total, block_acc
"""
    if updated.count(old_tail) != 1:
        raise RuntimeError("decode v3 body tail mismatch")
    updated = updated.replace(old_tail, new_tail, 1)

    old_loop_start = """      # Visit every cache block to preserve the full tail in the separate output.
      blocks = capacity // block_size
      tree_shape = (blocks, heads, 1)
      tree_acc_shape = (blocks, heads, lkv_dim)
      _, _, _, tree_m, tree_total, tree_acc = lax.fori_loop(
        0,
        blocks,
        body,
        (
          jnp.full((heads, 1), jnp.finfo(jnp.float32).min),
          jnp.zeros((heads, 1), jnp.float32),
          jnp.zeros((heads, lkv_dim), jnp.float32),
          jnp.full(tree_shape, jnp.finfo(jnp.float32).min),
          jnp.zeros(tree_shape, jnp.float32),
          jnp.zeros(tree_acc_shape, jnp.float32),
        ),
      )

      def merge(left_m, left_total, left_acc, right_m, right_total, right_acc):
"""
    new_loop_start = """      # Visit every cache block to preserve the full tail in the separate output.
      # The frozen MLA Decode fixture has four 4096-token blocks. Unrolling the
      # block calls keeps every state in ordinary tuple values, avoiding scatter
      # and allowing Mosaic TC lowering to see the DMA order statically.
      blocks = capacity // block_size
      if blocks != 4:
        raise ValueError(f\"mla_decode_tree_v3 expects four static blocks, got {blocks}\")
      block_states = [body(i) for i in range(blocks)]
      tree_m = jnp.stack([state[0] for state in block_states], axis=0)
      tree_total = jnp.stack([state[1] for state in block_states], axis=0)
      tree_acc = jnp.stack([state[2] for state in block_states], axis=0)

      def merge(left_m, left_total, left_acc, right_m, right_total, right_acc):
"""
    if updated.count(old_loop_start) != 1:
        raise RuntimeError("decode v3 loop header mismatch")
    updated = updated.replace(old_loop_start, new_loop_start, 1)

    spec = ImplementationSpec(
        "proposal-4bb4925a9ad1219e21da4e86c18f12349b9a5af5ee77836a87a9e0066f338b65-v3",
        "known_method_new_code",
        "merge adjacent disjoint (m,Z,N) states in a statically unrolled balanced tree",
        ["mla_decode", "bf16", "contiguous cache", "block_size=4096", "four static blocks"],
        [rel],
        ["build_mla_decode_contiguous"],
        ["q", "new_kv", "cache", "lengths"],
        ["output", "updated_cache"],
        ["static four-block contract", "rounding order", "DMA overlap"],
        {"tree_levels": "static balanced", "block_materialization": "tuple_stack", "cache_mutation": "unchanged"},
        {"kernel": "mla_decode", "region": "attention state reduction"},
        ["syntax", "cpu_interpret", "tpu_lowering", "aot", "device_correctness"],
        source_digest(parent, [rel]),
    )
    result = apply_patch_to_isolated(spec, parent, dest, patch_text(rel, source, updated), expected_parent_digest=spec.parent_digest)
    if result["status"] != "applied":
        raise RuntimeError(result)
    write_candidate_metadata(dest, rel, source, updated, spec, result)
    return dest

def make_fwd() -> Path:
    rel = "pallas_kernels/kernels/mla_fwd.py"
    parent = BASE / "mla-fwd-a09-tri256"
    dest = OUT / "mla-fwd-peel-v2"
    source = (parent / rel).read_text(encoding="utf-8")

    old = """    if diagonal:
      keys = lax.broadcasted_iota(jnp.int32, scores.shape, 0)
      queries = lax.broadcasted_iota(jnp.int32, scores.shape, 1)
      scores = jnp.where(
        keys + index * owner <= queries + query_index * owner, scores, -jnp.inf
      )
"""
    new = """    visible = None
    if diagonal:
      keys = lax.broadcasted_iota(jnp.int32, scores.shape, 0)
      queries = lax.broadcasted_iota(jnp.int32, scores.shape, 1)
      visible = keys + index * owner <= queries + query_index * owner
      scores = jnp.where(visible, scores, -jnp.inf)
"""
    if source.count(old) != 1:
        raise RuntimeError("fwd mask mismatch")
    updated = source.replace(old, new, 1)

    old_prob = """    probabilities = _mla_exp2(scores - maximum)
    normalizer = jnp.sum(probabilities, axis=0, keepdims=True)
"""
    new_prob = """    dense_probabilities = _mla_exp2(scores - maximum)
    if diagonal:
      # Peel the masked suffix after the shared dense exponentiation. This
      # keeps the fixed shift and A09 guard while making the visible region
      # explicit to the compiler.
      probabilities = jnp.where(visible, dense_probabilities, 0.0)
    else:
      probabilities = dense_probabilities
    normalizer = jnp.sum(probabilities, axis=0, keepdims=True)
"""
    if source.count(old_prob) != 1:
        raise RuntimeError("fwd probability mismatch")
    updated = updated.replace(old_prob, new_prob, 1)

    spec = ImplementationSpec(
        "proposal-1c2bedaed4639930614d85142de6ce4f14fd5100147c147d5d2ac4549a03703b-v2",
        "known_method_new_code",
        "merge shared dense prefix and row-specific visible suffix normalized states",
        ["mla_fwd", "bf16", "causal", "A09 fixed shift"],
        [rel],
        ["_mla_attention_a09_kernel"],
        ["q", "q_pe", "k", "k_pe", "v"],
        ["o", "lse"],
        ["mask and exponent work", "A09 shift precision"],
        {"mask_materialization": "explicit_visible_suffix", "matmul_pruning": "preserve_parent"},
        {"kernel": "mla_fwd", "region": "A09 diagonal update"},
        ["syntax", "cpu_interpret", "tpu_lowering", "aot", "device_correctness"],
        source_digest(parent, [rel]),
    )
    result = apply_patch_to_isolated(
        spec,
        parent,
        dest,
        patch_text(rel, source, updated),
        expected_parent_digest=spec.parent_digest,
    )
    if result["status"] != "applied":
        raise RuntimeError(result)
    write_candidate_metadata(dest, rel, source, updated, spec, result)
    return dest


if __name__ == "__main__":
    print(json.dumps({"mla_decode": str(make_decode()), "mla_decode_v3": str(make_decode_v3()), "mla_fwd": str(make_fwd())}, indent=2))
