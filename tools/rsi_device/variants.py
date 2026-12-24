"""Materialize a static 2x2 intervention on the verified grouped F16 source."""
import ast
import difflib
import hashlib


def grouped_flex(source):
    if hashlib.sha256(source).hexdigest() != '09b67bb6cd9b63423ed0e20a979c5624ef533f6a3f0e91baaf7ddf774c16e110':
        raise ValueError('F16 anchor changed')
    text = source.decode().replace('\r\n', '\n')
    for name in ('_packed_head_groups', '_flex_attention_fwd_pallas', 'flex_attention'):
        start = text.index('def ' + name + '(')
        end = text.index(') ->', start)
        text = text[:end] + '  full_fast_path: bool,\n  fused_final_store: bool,\n' + text[end:]
    text = text.replace('    "compute_heads",\n  ],', '    "compute_heads",\n    "full_fast_path",\n    "fused_final_store",\n  ],')
    for name, indent in (('_packed_head_groups', '      '), ('_flex_attention_fwd_pallas', '    ')):
        at = text.index('compute_heads=compute_heads,', text.index('return '+name+'('))
        text = text[:at] + ('full_fast_path=full_fast_path,\n'+indent+'fused_final_store=fused_final_store,\n'+indent) + text[at:]
    start = text.index('        def dispatch(final):')
    end = text.index('      inner(0, first[w]', start)
    text = text[:start] + '''        def dispatch(final):
          def run(masked):
            lax.cond(pending, lambda: update(masked, True, final),
                     lambda: update(masked, False, final))
          # CSR has no Empty entries. Every last tile contains the causal
          # diagonal, so it cannot be Full (verified on the host per layout).
          if full_fast_path and not final:
            # Mosaic requires an int32 scalar comparison, as in M512.
            state = states[w, j].astype(jnp.int32)
            lax.cond(state == FULL_TILE, lambda: run(False), lambda: run(True))
          else:
            run(True)

        if fused_final_store:
          lax.cond(last[w].astype(jnp.bool_), lambda: dispatch(True), lambda: dispatch(False))
        else:
          dispatch(False)

          @pl.when(last[w].astype(jnp.bool_))
          def store():
            for h in group:
              inv = 1.0 / jnp.maximum(denom_ref[h, :, :], 1.0)
              out[0, h] = (acc[h, :, :] * inv).astype(out.dtype)

''' + text[end:]
    ast.parse(text)
    return text


def decode_probe(parent):
    """Isolate a base-2 exponential in the contiguous update, keeping the fold and cache owner."""
    filename = 'pallas_kernels/kernels/mla_decode.py'
    start = parent.index('        alpha = jnp.exp(m - m_next)\n        p = jnp.where(valid, jnp.exp(scores - m_next), 0.0)\n        augmented =')
    end = parent.index('        augmented =', start)
    replacement = '''        log2e = jnp.float32(1.4426950408889634)
        alpha = jnp.exp2((m - m_next) * log2e)
        p = jnp.where(valid, jnp.exp2((scores - m_next) * log2e), 0.0)
'''
    candidate = parent[:start] + replacement + parent[end:]
    ast.parse(candidate)
    return candidate, ''.join(difflib.unified_diff(parent.splitlines(True), candidate.splitlines(True),
                                                  'a/'+filename, 'b/'+filename))
