"""Audit a v6e-1 causal B1 boundary-schedule FlexAttention experiment."""

import math
import re
from statistics import mean


def cost(lengths, q, major, inner, heads=96, width=128):
    """Exact rectangular work for shared, consecutive segments. Bytes exclude reuse."""
    size = sum(lengths)
    if (not lengths or min(lengths) <= 0 or min(q, major, inner) <= 0
            or size % q or size % major or major % inner):
        raise ValueError('invalid segment lengths or tiles')
    # A query block sees the union [segment_start(first_query), last_query].
    starts = []
    for length in lengths:
        starts.extend([len(starts)] * length)
    groups = tiles = 0
    for i in range(0, size, q):
        groups += (i + q - 1) // major - starts[i] // major + 1
        tiles += (i + q - 1) // inner - starts[i] // inner + 1
    return dict(active=groups, inner_tiles=tiles,
                useful=4 * heads * width * sum(x * (x + 1) // 2 for x in lengths),
                issued=4 * heads * width * tiles * q * inner,
                kv_bytes=4 * heads * width * groups * major)


def metrics(work, device_ms):
    """Two matmuls, one BF16 chip at the benchmark's 918 TFLOP/s convention."""
    if not math.isfinite(device_ms) or device_ms <= 0:
        raise ValueError('missing device time')
    return {k + '_pct': 100 * work[k] / (device_ms * 918e9) for k in ('useful', 'issued')}


def check_abi(hlo):
    """Check the Mosaic call itself. Schedule parameters can survive at entry."""
    calls = [x for x in hlo.splitlines() if 'custom_call_target="tpu_custom_call"' in x]
    if len(calls) != 1 or 'operand_layout_constraints={' not in calls[0]:
        raise ValueError('expected exactly one TPU custom call with operand layouts')
    args = calls[0].split('operand_layout_constraints={', 1)[1].split('frontend_attributes=')[0]
    if re.findall(r's32\[[0-9,]+\]', args) != ['s32[8192]']:
        raise ValueError('not the compact segment-start ABI')


def paired(control, trial):
    """Use two sweeps in opposite order, one p50 per sweep, preset 2% guard."""
    if len(control) != 2 or len(trial) != 2 or not all(
        math.isfinite(x) and x > 0 for series in (control, trial) for x in series
    ):
        raise ValueError('need two p50s per arm')
    drift = 100 * abs(control[0] - control[1]) / mean(control)
    drops = [100 * (a - b) / a for a, b in zip(control, trial)]
    return dict(control_drift_pct=drift, sweep_drops_pct=drops,
                drop_pct=100 * (1 - mean(trial) / mean(control)),
                promote=drift <= 2 and min(drops) > 2)


def window_fits(lengths, q, window):
    """Check every Q tile can read all of its causal keys in one KV window."""
    size = sum(lengths)
    if not lengths or min(lengths) <= 0 or not 0 < q <= window <= size or size % q:
        return False
    # The first row in a block has the earliest segment start. For each segment, the last
    # block starting in the segment needs the widest window.
    start = 0
    for length in lengths:
        end = start + length
        last_block = (end - 1) // q * q
        if last_block >= start and last_block + q - window > start:
            return False
        start = end
    return True


def window_cost(lengths, q, window, heads=96, width=128):
    """One QK and one PV per tile, including the masked part of its window."""
    if not window_fits(lengths, q, window):
        raise ValueError('incomplete causal window')
    size = sum(lengths)
    tiles = size // q
    return dict(active=tiles, inner_tiles=tiles,
                useful=4 * heads * width * sum(n * (n + 1) // 2 for n in lengths),
                issued=4 * heads * width * size * window,
                kv_bytes=4 * heads * width * tiles * window)
