from pathlib import Path
p = Path("/mnt/d/rsi-kernel-agent/tools/build_mla_s1_candidates.py")
text = p.read_text()
if "def make_decode_v3()" in text:
    print("v3 builder already present")
    raise SystemExit
insert = r'''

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
'''
marker = "\ndef make_fwd() -> Path:\n"
if marker not in text:
    raise RuntimeError("make_fwd marker missing")
text = text.replace(marker, insert + marker, 1)
old = 'print(json.dumps({"mla_decode": str(make_decode()), "mla_fwd": str(make_fwd())}, indent=2))'
new = 'print(json.dumps({"mla_decode": str(make_decode()), "mla_decode_v3": str(make_decode_v3()), "mla_fwd": str(make_fwd())}, indent=2))'
if old not in text:
    raise RuntimeError("main marker missing")
text = text.replace(old, new, 1)
p.write_text(text)
print("updated", p)

