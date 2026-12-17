"""Small composable rewrites of normalized attention, with independent falsification.

The search language is data, never Python supplied by a retrieved note. A bounded
check covers the row algebra only. It cannot certify a compiled BF16 program.
"""

import math
import random
from struct import pack, unpack

# Each action rewrites a different axis of sum(exp(score)*value)/sum(exp(score)).
RULES = {
    "base2": (
        "fusion_boundary", "base-two online softmax",
        "use the native binary exponential for shifted scores and state rescaling",
        "For every finite x, exp(x) = 2**(x*log2(e)). Apply this both to s-m and to a previous maximum minus the new maximum.",
        "Rounding the scale twice can change scores. The compiler may already lower exp efficiently.",
    ),
    "panel": (
        "layout_lifetime", "panel-local masked normalization",
        "apply masks, exponentials and reductions on each clipped column panel before concatenation",
        "For queries in [a,b), all keys j>=b have zero weight. Partition query columns, truncate each panel to [0,b), and preserve the original mask j<=i within it. Every query appears once.",
        "Smaller masks and exponentials may duplicate schedules. Fixed shift is required for A09.",
    ),
    "normalize": (
        "reduction", "reciprocal placement in the normalized contraction",
        "move the reciprocal through the final contraction or replace a broadcast quotient by multiplication",
        "For a visible row Z>0. N/Z = N*(1/Z) = sum_i ((p_i/Z)*V_i). Rescale only after the entire row denominator is available.",
        "Changing the placement relative to BF16 rounding can change the output.",
    ),
    "tree": (
        "reduction",
        "balanced key-state merge",
        "merge adjacent disjoint (m,Z,N) states in a balanced tree",
        "Rescale both Z and N by exp(m_child-max(m_children)). Each weight becomes exp(s-max). Empty leaves are identities.",
        "Extra partial states and synchronization",
    ),
    "fold": (
        "fusion_boundary",
        "augmented value contraction",
        "replace the separate row reduction by P @ [V,1] and split the last coordinate",
        "By column linearity P @ [V,1] = [PV,sum(P)]. Divide the first coordinates by the last after merging.",
        "A padded extra column can cost a full vector. Rounding P before summation changes Z.",
    ),
    "stripe": (
        "layout_lifetime",
        "feature-streamed score and value replay",
        "accumulate QK in feature strips, release K, then stream V strips against retained weights",
        "Partition the dot feature sum into disjoint strips before exponentiation. Concatenation of PV strips recovers every output coordinate once.",
        "Rereading V may increase traffic. Decode cache mutation must occur only once.",
    ),
    "rope": (
        "movement_wait",
        "native-layout positional contraction",
        "consume positional operands at entry strides and add the PE dot to the content dot before scaling",
        "dot([q,r],[k,t]) = dot(q,k)+dot(r,t). Address the same token and feature coordinates under both stride maps.",
        "The compiler may insert copies again. Two contractions can add overhead.",
    ),
    "peel": (
        "decomposition",
        "dense prefix and ragged diagonal states",
        "compute a shared dense prefix and row-specific visible suffix separately and merge normalized states",
        "For row i of a causal panel starting at a, [0,i] is the disjoint union [0,a) and [a,i]. Merge shifted weights with their common maximum.",
        "Ragged execution may serialize lanes or reintroduce padding.",
    ),
}


def validate_ops(ops):
    if (
        type(ops) is not list
        or len(ops) > 2
        or any(type(op) is not str or op not in RULES for op in ops)
        or len(set(ops)) != len(ops)
        or {"stripe", "rope"} <= set(ops)
        or {"tree", "peel"} <= set(ops)
    ):
        raise ValueError("Invalid or overlapping attention rewrites")


def partitions(length, valid, ops):
    # Include a deliberately empty leaf when valid is shorter than the padded extent.
    if "peel" in ops:
        a = (valid - 1) // 3 * 3
        return [list(range(a)), list(range(a, valid))]
    if "panel" in ops:
        stop = min(length, ((valid+2)//3)*3)
        return [list(range(min(stop,valid)))]
    width = 2 if "tree" in ops else length
    return [list(range(i, min(valid, i + width))) for i in range(0, length, width)]


def derive(ops):
    """Expand output terms in (key,feature,value-column) coordinates.

    Under a common real-valued shift, every leaf has the same basis exp(s_i-m).
    Check token multiplicity, dot axis, output columns and denominator separately.
    """
    validate_ops(ops)
    checks = 0
    for n in range(1, 14):
        for count in range(1, n + 1):
            keys = [k for group in partitions(n, count, ops) for k in group]
            axes = [i for group in feature_groups(5, ops) for i in group]
            # The extra coordinate in the folded dot is the denominator.
            channels = 3 + int("fold" in ops)
            cols = [i for stripe in value_groups(channels, ops) for i in stripe]
            denominator = [i for i in keys for j in cols if j == 3] if "fold" in ops else keys
            numerator = [(i, j) for i in keys for j in cols if j < 3]
            if (
                sorted(keys) != list(range(count))
                or sorted(axes) != list(range(5))
                or sorted(denominator) != list(range(count))
                or sorted(numerator) != [(i, j) for i in range(count) for j in range(3)]
            ):
                return {"valid": False, "counterexample": [n, count, keys, axes, cols]}
            checks += 1
    return {
        "valid": True,
        "partition_checks": checks,
        "normal_form": "N_j=sum_i exp(s_i-m)*V_ij, Z=sum_i exp(s_i-m), O_j=N_j/Z",
        "steps": [RULES[op][3] for op in ops],
        "exclusions": [
            "No visible token makes Z=0.",
            "NaN/Inf scores invalidate the shift identity.",
            "Changing reduction order need not preserve floating point bits.",
        ],
    }


def feature_groups(d, ops):
    if "rope" in ops:
        return [range(d - 2), range(d - 2, d)]
    width = (d + 1) // 2 if "stripe" in ops else d
    return [range(i, min(i + width, d)) for i in range(0, d, width)]


def value_groups(d, ops):
    width = (d + 1) // 2 if "stripe" in ops else d
    return [range(i, min(i + width, d)) for i in range(0, d, width)]


def reference(q, k, v, count):
    """Dense FP64 oracle. No leaf partition or streaming state."""
    scores = [math.fsum(x * y for x, y in zip(q, row, strict=True)) for row in k[:count]]
    peak = max(scores)
    p = [math.exp(x - peak) for x in scores]
    return [
        math.fsum(x * y for x, y in zip(col, p, strict=True)) / math.fsum(p)
        for col in zip(*v[:count], strict=True)
    ]


def fp32(x):
    return unpack("!f", pack("!f", x))[0]


def bf16(x):
    bits = unpack("!I", pack("!f", x))[0]
    return unpack("!f", pack("!I", (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000))[0]


def transformed(q, k, v, count, ops, *, round_weights=False, mutant=False):
    """FP32 row interpreter. Mutant deliberately corrupts the denominator."""

    def add(values):
        total = 0.0
        for x in values:
            total = fp32(total + fp32(x))
        return total

    # Simulate consuming the two PE dimensions with the opposite stride order.
    kt = list(zip(*k, strict=True)) if "rope" in ops else None

    def score(i):
        return add(
            add(q[j] * (kt[j][i] if kt is not None and j >= len(q) - 2 else k[i][j]) for j in g)
            for g in feature_groups(len(q), ops)
        )

    def exponential(x):
        return math.exp2(fp32(x*math.log2(math.e))) if "base2" in ops else math.exp(x)

    def leaf(ids):
        if not ids:
            return None
        s = list(map(score, ids))
        m = max(s)
        weights = [fp32(exponential(fp32(x - m))) for x in s]
        if ops == ["normalize"] and round_weights:
            denominator = add(weights)
            # Independent probe for moving normalization before the BF16 probability conversion.
            return m, 1.0, [add(bf16(fp32(w / denominator))*v[i][j] for w,i in zip(weights,ids,strict=True))
                            for j in range(len(v[0]))]
        p = list(map(bf16, weights)) if round_weights else weights
        values = [v[i] + ([1.0] if "fold" in ops else []) for i in ids]
        out = [
            add(w * row[j] for w, row in zip(p, values, strict=True))
            for group in value_groups(len(values[0]), ops)
            for j in group
        ]
        z = out.pop() if "fold" in ops else add(weights)
        return m, z, out

    def merge(left, right):
        if left is None:
            return right
        if right is None:
            return left
        m = max(left[0], right[0])
        a, b = (fp32(exponential(fp32(x[0] - m))) for x in (left, right))
        return (
            m,
            add([a * left[1], b * right[1]]),
            [add([a * x, b * y]) for x, y in zip(left[2], right[2], strict=True)],
        )

    leaves = [leaf(ids) for ids in partitions(len(k), count, ops)]
    while len(leaves) > 1:
        if len(leaves) % 2:
            leaves.append(None)
        leaves = [merge(a, b) for a, b in zip(leaves[::2], leaves[1::2], strict=True)]
    _, z, num = leaves[0]
    if "normalize" in ops:
        return [fp32(x * fp32(1 / (z + int(mutant)))) for x in num]
    return [fp32(x / (z + int(mutant))) for x in num]


def differential(ops, seed=73):
    """Probe FP32 arithmetic and a separate BF16 probability-rounding proxy."""
    validate_ops(ops)
    rng = random.Random(seed)
    cases = []
    peak = rounded = bad = detect = rounded_bad = 0
    for n in [1, 2, 3, 5, 8, 13, 19, 32]:
        for count in sorted({1, max(1, n - 2), n}):
            for mode in ("mixed", "equal", "extreme", "cancellation"):

                def row(size):
                    return [bf16(rng.uniform(-1, 1)) for _ in range(size)]

                q = row(5)
                k = [row(5) for _ in range(n)]
                v = [row(3) for _ in range(n)]
                if mode == "equal":
                    k = [k[0]] * n
                if mode == "extreme":
                    q[0] = 128.0
                    k[0][0] = 128.0
                    k[-1][0] = -128.0
                if mode == "cancellation":
                    v = [[(-1.0) ** i] * 3 for i in range(n)]
                args = (q, k, v, count)
                ref = reference(*args)

                def err(args=args, ref=ref, **kw):
                    result = transformed(*args, ops, **kw)
                    if not all(map(math.isfinite, result)):
                        raise ValueError("Nonfinite row")
                    return max(abs(a - b) for a, b in zip(ref, result, strict=True))

                error = err()
                r = err(round_weights=True)
                fault = err(mutant=True)
                peak = max(peak, error)
                rounded = max(rounded, r)
                bad += int(error > 2e-5)
                detect += int(fault > 2e-5)
                rounded_bad += int(r > 0.01)
                cases.append(
                    {
                        "n": n,
                        "visible": count,
                        "mode": mode,
                        "error": error,
                        "bf16_weight_error": r,
                        "mutant_error": fault,
                    }
                )
    return {
        "seed": seed,
        "cases": cases,
        "failures": bad,
        "max_abs_error": peak,
        "negative_controls": detect,
        "atol": 2e-5,
        "rounded_failures": rounded_bad,
        "bf16_weight_max_abs_error": rounded,
        "bf16_weight_atol": 0.01,
        "coverage": [
            "empty_partition" if "tree" in ops or "peel" in ops else "masked_tail",
            "singleton",
            "ragged_tail",
            "equal",
            "extreme",
            "cancellation",
        ],
    }
