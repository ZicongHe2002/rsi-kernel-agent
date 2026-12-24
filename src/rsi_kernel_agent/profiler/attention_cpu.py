"""Optional NumPy full-shape shadow implementations for independent host checking."""

import json
import math
from hashlib import sha256

import numpy as np


def prefix_diagonal(q, k, v, scale, panel, *, base2=False, cutoff=0):
    """Merge a common dense prefix and a visible-only ragged suffix per query."""
    out = np.empty((len(q), v.shape[1]), dtype=q.dtype)
    def exp(x):
        return np.exp2(x * math.log2(math.e)) if base2 else np.exp(x)

    if cutoff:
        out[:cutoff] = normalized(q[:cutoff], k[:cutoff], v[:cutoff], scale, ['base2'] if base2 else [], causal=True)
    for start in range(cutoff, len(q), panel):
        block = q[start : start + panel]
        if start:
            scores = (block @ k[:start].T) * scale
            maximum = scores.max(axis=1)
            p = exp(scores - maximum[:, None])
            z = p.sum(axis=1)
            numerator = p @ v[:start]
        for j, row in enumerate(block):
            end = start + j + 1
            tail = (k[start:end] @ row) * scale
            m = max(maximum[j], tail.max()) if start else tail.max()
            w = exp(tail - m)
            num = w @ v[start:end]
            den = w.sum()
            if start:
                correction = exp(maximum[j] - m)
                num += correction * numerator[j]
                den += correction * z[j]
            out[start + j] = num / den
    return out


def feature_stripes(q, kv, width, scale):
    """Split K reduction, release K fragments, then replay value features."""
    keys = kv[:, : q.shape[1]]
    split = (keys.shape[1] + 1) // 2
    scores = (q[:, :split] @ keys[:, :split].T + q[:, split:] @ keys[:, split:].T) * scale
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return np.concatenate([weights @ x for x in np.array_split(kv[:, :width], 2, axis=1)], axis=1)


def position_parts(query, key, qpe, kpe):
    return query @ key.T + qpe @ kpe.T


def _bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _round_bf16(x):
    result = np.asarray(x, dtype=np.float32).view(np.uint32)
    return _bf16((result + 32767 + ((result >> 16) & 1)) >> 16)


def _project(x, w):
    return _round_bf16(x @ w)


def normalized(q, key, v, scale, ops, *, causal=False, panel=None):
    out = np.empty((len(q),v.shape[1]), dtype=np.float32)
    step = panel if 'panel' in ops else len(q)
    for lo in range(0,len(q), step):
        hi = min(len(q), lo+step)
        stop = hi if causal else len(key)
        scores=(q[lo:hi]@key[:stop].T)*scale
        if causal:
            scores[np.arange(stop)[None,:] > np.arange(lo,hi)[:,None]]=-np.inf
        scores -= scores.max(axis=1,keepdims=True)
        p = np.exp2(scores*math.log2(math.e)) if 'base2' in ops else np.exp(scores)
        if ops == ["fold"]:
            # The fused value-plus-one dot casts probabilities to BF16 before
            # the FP32 accumulation, so check the extra denominator channel
            # under the same rounding model as the kernel rewrite.
            folded_p = _round_bf16(p)
            fused = folded_p @ np.pad(v[:stop], ((0, 0), (0, 1)), constant_values=1)
            if not np.all(fused[:, -1] > 0):
                raise ValueError('Invalid folded denominator')
            out[lo:hi] = fused[:, :-1] / fused[:, -1:]
            continue
        z = p.sum(axis=1,keepdims=True)
        if ops==["normalize"] and causal and panel is None:
            # Frozen GQA has one stage. Its B treatment rounds normalized probabilities before PV.
            rounded = _round_bf16(p * np.reciprocal(z))
            out[lo:hi]=rounded@v[:stop]
        else:
            out[lo:hi] = (p @ v[:stop]) * np.reciprocal(z) if 'normalize' in ops else (p @ v[:stop])/z
    return out


def check_frozen(directory, arm, ops):
    """Read-only BF16 fixtures. Keep cache bytes in their packed representation."""
    cfg = arm["config"]
    k = cfg["kernel"]
    fixture = json.loads((directory / "fixture.json").read_bytes())

    def read(row):
        path = directory / row["file"]
        if (
            path.parent != directory
            or path.is_symlink()
            or sha256(path.read_bytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError("Changed array")
        return np.memmap(
            path, mode="r", dtype={"bfloat16": "<u2", "int32": "<i4"}[row["dtype"]], shape=tuple(row["shape"])
        )

    inputs = list(map(read, fixture["inputs"]["items"]))
    reference = fixture["reference"]
    refs = list(map(read, reference.get("items", [reference])))
    target = _bf16(refs[0])
    out = np.empty_like(target)
    cache = None
    if k == "mla_decode" and ops in (["stripe"],["base2"],["normalize"],["base2", "normalize"],["fold"]):
        query, new, packed, lengths = inputs
        if cfg["params"]["sliding_window"] or cfg["params"]["soft_cap"]:
            raise ValueError("Unsupported decode contract")
        updated = packed.copy()
        out.fill(0)
        for b, stop in enumerate(lengths):
            if not 0 <= stop <= packed.shape[1]:
                raise ValueError("Invalid length")
            if not stop:
                continue
            updated[b, stop - 1, : new.shape[1]] = new[b]
            if ops != ["stripe"]:
                keys=_bf16(updated[b,:stop,:query.shape[-1]])
                out[b]=normalized(_bf16(query[b]),keys,keys[:,:out.shape[-1]],cfg["params"]["sm_scale"],ops)
                continue
            out[b] = feature_stripes(
                _bf16(query[b]), _bf16(updated[b, :stop]), out.shape[-1], cfg["params"]["sm_scale"]
            )
        cache = {
            "bytes": updated.nbytes,
            "identical": bool(np.array_equal(updated, refs[1])),
            "lengths": lengths.tolist(),
        }
    elif k == "gqa_fwd" and ops in (["peel"],["base2"],["normalize"],["base2", "peel"],["fold"]):
        q, key, v = map(_bf16, inputs)
        group = q.shape[1] // key.shape[1]
        for b, h in np.ndindex(q.shape[:2]):
            if "peel" not in ops:
                out[b,h]=normalized(q[b,h],key[b,h//group],v[b,h//group],1/math.sqrt(q.shape[-1]),ops,causal=True)
                continue
            out[b, h] = prefix_diagonal(
                q[b, h],
                key[b, h // group],
                v[b, h // group],
                1 / math.sqrt(q.shape[-1]),
                cfg["tiling"]["q_compute_tile"],
                base2='base2' in ops,
                cutoff=q.shape[-2] - cfg['tiling']['q_compute_tile'] if 'base2' in ops else 0,
            )
    elif k == "mla_fwd" and ops in (["rope"],["panel"],["normalize"],["normalize", "panel"],["fold"]):
        if not fixture["a09"]["passed"]:
            raise ValueError("Unverified A09 domain")
        x, kv, qpe, kpe, wq, wk, wv = map(_bf16, inputs)
        for b, h in np.ndindex(qpe.shape[:2]):
            q = _project(x[b], wq[h])
            key = _project(kv[b], wk[h])
            v = _project(kv[b], wv[h])
            if ops != ["rope"]:
                full_q=np.concatenate((q,qpe[b,h]),axis=1)
                full_k=np.concatenate((key,kpe[b]),axis=1)
                out[b,h]=normalized(full_q,full_k,v,1/math.sqrt(full_q.shape[-1]),ops,causal=True,panel=arm["features"]["panel_width"])
                continue
            s = position_parts(q, key, qpe[b, h], kpe[b]) / math.sqrt(q.shape[1] + kpe.shape[-1])
            s[np.triu_indices(len(s), 1)] = -np.inf
            p = np.exp(s - s.max(axis=1, keepdims=True))
            out[b, h] = (p / p.sum(axis=1, keepdims=True)) @ v
    else:
        return {"status": "unsupported", "ops": ops}
    err = np.abs(out - target)
    tol = cfg["tolerance"]
    if not np.all(np.isfinite(err)):
        raise ValueError("Nonfinite full-shape result")
    failed = int(np.count_nonzero(err > tol["atol"] + tol["rtol"] * np.abs(target)))
    passed = not failed and (cache is None or cache["identical"])
    return {
        "status": "passed" if passed else "failed",
        "ops": ops,
        "precision": "BF16 inputs, FP32 NumPy vs frozen reference",
        "output_shape": list(out.shape),
        "elements": out.size,
        "cache": cache,
        "failed_elements": failed,
        "tolerance": tol,
        "max_abs_error": float(err.max()),
        "relative_l2": float(np.linalg.norm(err) / np.linalg.norm(target)),
        "run": arm["run"],
        "source_sha256": arm["source"],
        "fixture_sha256": sha256((directory / "fixture.json").read_bytes()).hexdigest(),
    }
