"""Closed set of aligned Pallas rewrites. Input is pinned source, never research prose."""

import ast
import inspect
import textwrap


# Embedded verbatim in the sealed GQA overlay by inspect.getsource.
# fmt: off
def peel_boundaries(start, end, width, diagonal, cutoff):
    cut = max(start, min(diagonal, end)) if end > cutoff else end
    return tuple((i, min(i + width, stop)) for left, stop in ((start, cut), (cut, end))
                 for i in range(left, stop, width))
# fmt: on


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected implementation at {old[:64]!r}")
    return source.replace(old, new)


def peel(source, arm, *, cutoff=None):
    if cutoff is None:
        cutoff = 0 if arm == "B" else 512
    geometry = textwrap.indent(inspect.getsource(peel_boundaries), "        ")
    source = once(
        source,
        """        stages = tuple(
          _GqaFwdStage(k, min(max_width, end - k)) for k in range(start, end, max_width)
        )""",
        geometry
        + f"""        stages = tuple(_GqaFwdStage(i, j-i) for i, j in
                       peel_boundaries(start, end, max_width, q_base + q_local, {cutoff}))""",
    )
    return once(
        source,
        """      else:
        scores = (scores + jnp.where(causal_mask, 0.0, DEFAULT_MASK_VALUE)).reshape((""",
        """      elif stage.start + stage.width <= q_local:
        scores = masked_scores = scores.reshape((rows, stage.width))
      else:
        scores = (scores + jnp.where(causal_mask, 0.0, DEFAULT_MASK_VALUE)).reshape((""",
    )


def stripe(source, arm):
    cut = 256 if arm == "B" else 512
    source = once(
        source,
        """        scores = (
          lax.dot_general(
            query, kv, TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
          )
          * sm_scale
        )""",
        f"""        scores = (lax.dot_general(query[:, :{cut}], kv[:, :{cut}], TRANS_B_DIM_NUMBERS,
                                  preferred_element_type=jnp.float32) +
                  lax.dot_general(query[:, {cut}:], kv[:, {cut}:], TRANS_B_DIM_NUMBERS,
                                  preferred_element_type=jnp.float32)) * sm_scale""",
    )
    return once(
        source,
        """        acc = acc * alpha + lax.dot(
          p.astype(q.dtype), kv[:, :lkv_dim], preferred_element_type=jnp.float32
        )""",
        """        def project(lo):
          values = jnp.where(cache_valid, tile[:, lo:lo+256], 0)
          return lax.dot(p.astype(q.dtype), values, preferred_element_type=jnp.float32)
        acc = acc * alpha + jnp.concatenate((project(0), project(256)), axis=1)""",
    )


def rope(source, arm):
    # Both variants avoid concatenating content and PE. C changes the diagonal panel size.
    source = once(
        source,
        """  query = jnp.pad(
    jnp.concatenate((q_ref[0, 0].T, q_pe_ref[0, 0]), axis=0), ((0, 64), (0, 0))
  )""",
        """  query = q_ref[0, 0].T
  positional = jnp.pad(q_pe_ref[0, 0], ((0, 64), (0, 0)))""",
    )
    if arm == "C":
        source = once(
            source, "  if triangular_a09:\n    tile = 256", "  if triangular_a09:\n    tile = 512"
        )
    source = once(
        source,
        """    key = jnp.pad(
      jnp.concatenate((k_ref[0, 0, span, :], k_pe_ref[0, span, :]), axis=1),
      ((0, 0), (0, 64)),
    )""",
        """    key = k_ref[0, 0, span, :]
    pe_key = jnp.pad(k_pe_ref[0, span, :], ((0, 0), (0, 64)))
    def contract(stop, lo, hi):
      return (lax.dot(key[:stop], query[:, lo:hi], preferred_element_type=jnp.float32) +
              lax.dot(pe_key[:stop], positional[:, lo:hi], preferred_element_type=jnp.float32))""",
    )
    source = once(
        source,
        """            lax.dot(
              key[: start + tile],
              query[:, start : start + tile],
              preferred_element_type=jnp.float32,
            ),""",
        """            contract(start + tile, start, start + tile),""",
    )
    return once(
        source,
        """      scores = lax.dot(key, query, preferred_element_type=jnp.float32)""",
        """      scores = contract(owner, 0, owner)""",
    )


TEMPLATES = {("gqa_fwd", "peel"): peel, ("mla_fwd", "rope"): rope, ("mla_decode", "stripe"): stripe}


def fold_gqa(source, arm):
    denominator = "      normalizer = _repeat(jnp.sum(p, axis=1)[:, None], 128, axis=1)"
    if arm == "C":
        return once(source, denominator, denominator.replace("jnp.sum(p,", "jnp.sum(p.astype(v_ref.dtype).astype(jnp.float32),"))
    source = once(source, denominator + "\n", "")
    return once(source,
        "      acc = lax.dot(p.astype(v_ref.dtype), value, preferred_element_type=jnp.float32)",
        """      augmented = jnp.concatenate((value, jnp.ones((stage.width, 128), value.dtype)), axis=1)
      fused = lax.dot(p.astype(v_ref.dtype), augmented, preferred_element_type=jnp.float32)
      acc, normalizer = fused[:, :d], fused[:, d:]""")


def fold_decode(source, arm):
    denominator = "        total = total * alpha + jnp.sum(p, axis=1, keepdims=True)"
    if arm == "C":
        return once(source, denominator, denominator.replace("jnp.sum(p,", "jnp.sum(p.astype(q.dtype).astype(jnp.float32),"))
    return once(source, denominator + """
        acc = acc * alpha + lax.dot(
          p.astype(q.dtype), kv[:, :lkv_dim], preferred_element_type=jnp.float32
        )""", """        augmented = jnp.concatenate((kv[:, :lkv_dim], jnp.ones((block_size, 128), kv.dtype)), axis=1)
        fused = lax.dot(p.astype(q.dtype), augmented, preferred_element_type=jnp.float32)
        total = total * alpha + fused[:, lkv_dim:lkv_dim + 1]
        acc = acc * alpha + fused[:, :lkv_dim]""")


def fold_forward(source, arm):
    denominator = "    normalizer = jnp.sum(probabilities, axis=0, keepdims=True)"
    if arm == "C":
        return once(source, denominator, denominator.replace("jnp.sum(probabilities,", "jnp.sum(probabilities.astype(value.dtype).astype(jnp.float32),"))
    start = source.index(denominator)
    stop = source.index("    if not initialize:", start)
    # Retain the exact triangular prefixes and the A09 shift. The constant
    # channels are local to the contraction and never part of the public ABI.
    body = once(source[start:stop], denominator,
                "    augmented = jnp.concatenate((value, jnp.ones((owner, 128), value.dtype)), axis=1)")
    body = once(body, "value[: start + tile].T,", "augmented[: start + tile].T,")
    body = once(body, "        value.T,", "        augmented.T,")
    body += """    normalizer = projected[value.shape[1]:value.shape[1]+1, :]
    projected = projected[:value.shape[1], :]
"""
    return source[:start] + body + source[stop:]


TEMPLATES.update({
    ("gqa_fwd", "fold"): fold_gqa,
    ("mla_decode", "fold"): fold_decode,
    ("mla_fwd", "fold"): fold_forward,
})


def rewrite(kernel, op, arm, source):
    if arm not in ("B", "C"):
        raise ValueError("Invalid treatment")
    # Both treatments keep the same partition. Vary a single placement within the pair.
    if (kernel, op) == ('gqa_fwd', 'base2-peel'):
        return rewrite(kernel, 'base2', arm, peel(source, arm, cutoff=896))
    if (kernel, op) == ('mla_decode', 'base2-normalize'):
        return rewrite(kernel, 'base2', arm, rewrite(kernel, 'normalize', 'B', source))
    if (kernel, op) == ('mla_fwd', 'normalize-panel'):
        return rewrite(kernel, 'normalize', arm, rewrite(kernel, 'panel', 'B', source))
    if (kernel, op) not in TEMPLATES:
        raise ValueError("Unsupported structural rewrite")
    target = TEMPLATES[kernel, op](source, arm)
    if ast.dump(ast.parse(target)) == ast.dump(ast.parse(source)):
        raise ValueError("Inert rewrite")
    return target


def binary(source, arm, decode):
    # Use the same native lowering as the frozen A09 source, including interpreter fallback.
    source = once(
        source,
        "from jax import lax\n",
        "from jax import lax\nfrom pallas_kernels.kernels.mla_fwd import _mla_exp2\n",
    )
    if decode:
        start = source.index("        # Undefined cache tails and padding must not enter either matmul.")
        tail = source[start:]
        tail = once(
            tail, "alpha = jnp.exp(m - m_next)", "alpha = _mla_exp2((m - m_next)*math.log2(math.e))"
        )
        tail = once(
            tail,
            "p = jnp.where(valid, jnp.exp(scores - m_next), 0.0)",
            "p = jnp.where(valid, _mla_exp2((scores - m_next)*math.log2(math.e)), 0.0)",
        )
        if arm == "C":
            tail = once(
                tail,
                "        scores = jnp.where(valid, scores, jnp.finfo(jnp.float32).min)",
                "        scores = jnp.where(valid, scores * math.log2(math.e), jnp.finfo(jnp.float32).min)",
            )
            tail = tail.replace(
                "_mla_exp2((m - m_next)*math.log2(math.e))", "_mla_exp2(m - m_next)"
            ).replace("_mla_exp2((scores - m_next)*math.log2(math.e))", "_mla_exp2(scores - m_next)")
        return source[:start] + tail
    if arm == "B":
        return once(
            source,
            "        p = jnp.exp(scores - broadcast(m, stage.width))",
            "        p = _mla_exp2((scores - broadcast(m, stage.width))*math.log2(math.e))",
        )
    source = once(
        source,
        "      m = _repeat(jnp.max(masked_scores, axis=1)[:, None], 128, axis=1)",
        """      if q_ids is None and not return_lse:
        scores = masked_scores = masked_scores * math.log2(math.e)
      m = _repeat(jnp.max(masked_scores, axis=1)[:, None], 128, axis=1)""",
    )
    source = once(
        source,
        "        p = jnp.exp(scores - broadcast(m, stage.width))",
        "        p = (jnp.exp if return_lse else _mla_exp2)(scores - broadcast(m, stage.width))",
    )
    return once(
        source,
        "        alpha = jnp.exp(old_m - m)",
        "        alpha = (jnp.exp if q_ids is not None or return_lse else _mla_exp2)(old_m - m)",
    )


def panel(source, arm):
    marker = "    value = v_ref[0, 0, span, :]\n    if diagonal and (not fixed_shift or triangular_a09):"
    width = "tile" if arm == "B" else "128"
    return once(
        source,
        marker,
        """    value = v_ref[0, 0, span, :]
    if triangular_a09 and diagonal and initialize:
      def causal_panel(lo, width):
        hi = lo + width
        scores = lax.dot(key[:hi], query[:,lo:hi], preferred_element_type=jnp.float32)
        scores *= sm_scale * math.log2(math.e)
        keys = lax.broadcasted_iota(jnp.int32, scores.shape, 0)
        queries = lax.broadcasted_iota(jnp.int32, scores.shape, 1) + lo
        p = _mla_exp2(jnp.where(keys <= queries, scores, -jnp.inf) - shift[:,lo:hi])
        return (jnp.sum(p, axis=0, keepdims=True),
                lax.dot(value[:hi].T, p.astype(value.dtype), preferred_element_type=jnp.float32))
      panel_width = """
        + width
        + """
      partials = tuple(causal_panel(lo, panel_width) for lo in range(0,owner,panel_width))
      normalizer = jnp.concatenate(tuple(part[0] for part in partials),axis=1)
      projected = jnp.concatenate(tuple(part[1] for part in partials),axis=1)
      return shift, normalizer, projected
    if diagonal and (not fixed_shift or triangular_a09):""",
    )


TEMPLATES.update(
    {
        ("gqa_fwd", "base2"): lambda src, arm: binary(src, arm, False),
        ("mla_decode", "base2"): lambda src, arm: binary(src, arm, True),
        ("mla_fwd", "panel"): panel,
    }
)


def normalize_gqa(source, arm):
    if arm == "B":
        # In the frozen plan all rows finish within one stage. Retain the general online path.
        source = once(
            source,
            "      acc = lax.dot(p.astype(v_ref.dtype), value, preferred_element_type=jnp.float32)",
            """      if (q_ids is None and not return_lse and state is None and t.kv_dma_tile == seq
          and t.kv_compute_tile * t.kv_compute_merge_tile >= seq):
        p = p * broadcast(1.0 / normalizer, stage.width)
        normalizer = jnp.ones_like(normalizer)
      acc = lax.dot(p.astype(v_ref.dtype), value, preferred_element_type=jnp.float32)""",
        )
        return source
    return once(
        source,
        "          (acc * broadcast(inverse_normalizer, d))",
        """          (acc / broadcast(normalizer, d) if q_segment_ids_ref is None
           else acc * broadcast(inverse_normalizer, d))""",
    )


def normalize_decode(source, arm):
    expr = (
        "acc * inv" if arm == "B" else "jnp.concatenate((acc[:, :256] * inv, acc[:, 256:] * inv), axis=1)"
    )
    return once(
        source,
        "      out_ref[0] = (acc / jnp.where(total > 0, total, 1.0)).astype(q.dtype)",
        f"""      inv = 1.0 / jnp.where(total > 0, total, 1.0)
      out_ref[0] = ({expr}).astype(q.dtype)""",
    )


def normalize_forward(source, arm):
    expr = "(accumulator * (1.0 / normalizer)).T" if arm == "B" else "accumulator.T * (1.0 / normalizer.T)"
    return once(
        source,
        "  o_ref[0, 0] = (accumulator / normalizer).T.astype(o_ref.dtype)",
        f"  o_ref[0, 0] = ({expr}).astype(o_ref.dtype)",
    )


TEMPLATES.update(
    {
        ("gqa_fwd", "normalize"): normalize_gqa,
        ("mla_decode", "normalize"): normalize_decode,
        ("mla_fwd", "normalize"): normalize_forward,
    }
)
