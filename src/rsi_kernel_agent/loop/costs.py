"""Packed attention cost model with explicit logical and scheduled work."""
from __future__ import annotations
from decimal import Decimal
from typing import Any, Iterable


def packed_cost(lengths: Iterable[int], *, packed: bool = True, heads: int = 96, dim: int = 128,
                block: int = 512, compute_rate: float = 917.504e12, bandwidth: float = 1638e9) -> dict[str, Any]:
    lengths = tuple(lengths)
    if not lengths or any(type(x) is not int or x <= 0 for x in lengths) or sum(lengths) != 8192:
        raise ValueError("invalid segment_lengths")
    pairs = sum(n * (n + 1) // 2 for n in lengths)
    useful = 4 * heads * dim * pairs
    logical = 4 * heads * 8192 * dim * 2
    if packed:
        from .flex import classify_packed_layout
        geometry = classify_packed_layout(lengths, heads=heads, dim=dim, block=block)
        nonempty = geometry['nonempty_blocks']
        scheduled = 4 * heads * dim * block * block * nonempty
        mode = 'packed'
    else:
        geometry = None
        scheduled = None
        mode = 'regular'
    compute_bound = useful / compute_rate
    memory_bound = logical / bandwidth
    bound = max(compute_bound, memory_bound)
    return {'mode': mode, 'segment_lengths': list(lengths), 'useful_pairs': pairs,
            'useful_flops': useful, 'scheduled_flops': scheduled, 'logical_bytes': logical,
            'compute_bound_s': compute_bound, 'memory_bound_s': memory_bound,
            'bound_ms': bound * 1000, 'compute_rate_flops_s': compute_rate,
            'bandwidth_bytes_s': bandwidth, 'estimate_kind': 'model_predicted',
            'geometry': geometry, 'assumptions': ['logical QKVO bytes are counted once',
            'compute and memory bounds are maxed once for the whole call']}


def compare_packed_costs(parent: tuple[float, float], candidate: tuple[float, float]) -> dict[str, Any]:
    old, new = float(parent[1]), float(candidate[1])
    if old <= 0 or new <= 0:
        raise ValueError('latency must be positive')
    return {'winner': 'candidate' if new < old else 'parent', 'delta': new / old - 1,
            'speedup': old / new, 'parent_ms': old, 'candidate_ms': new}
