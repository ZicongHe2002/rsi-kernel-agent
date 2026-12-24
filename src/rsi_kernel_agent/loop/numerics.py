"""Numerical and cache ownership checks for attention experiments."""
from __future__ import annotations
import numpy as np
from typing import Any


def validate_decode_cache(before: np.ndarray, after: np.ndarray, update: np.ndarray, *,
                          owner_slice: tuple[int, int], lengths: np.ndarray | None = None,
                          owner_batch: int | None = None) -> dict[str, Any]:
    before = np.asarray(before); after = np.asarray(after); update = np.asarray(update)
    if before.shape != after.shape:
        return {"status": "rejected", "reason": "shape"}
    if before.ndim < 2 or update.ndim != before.ndim:
        return {"status": "rejected", "reason": "rank"}
    start, stop = owner_slice
    if type(start) is not int or type(stop) is not int or start < 0 or stop <= start or stop > before.shape[0]:
        return {"status": "rejected", "reason": "owner_slice"}
    if update.shape[0] != stop - start or any(update.shape[i] > before.shape[i] for i in range(1, before.ndim)):
        return {"status": "rejected", "reason": "update_shape"}
    if owner_batch is not None and (owner_batch < 0 or owner_batch >= before.shape[0]):
        return {"status": "rejected", "reason": "owner_batch"}
    if lengths is not None:
        values = np.asarray(lengths)
        if values.ndim != 1 or values.shape[0] != before.shape[0] or np.any(values < 0):
            return {"status": "rejected", "reason": "lengths"}
        if np.any(values[start:stop] < update.shape[1]):
            return {"status": "rejected", "reason": "update_exceeds_length"}
    expected = before.copy()
    target = (slice(start, stop),) + tuple(slice(0, n) for n in update.shape[1:])
    expected[target] = update
    if np.array_equal(expected, after):
        return {"status": "passed", "updated_region": [start, stop],
                "owner_batch": owner_batch, "untouched_bytes": int(np.count_nonzero(expected != after))}
    changed = np.argwhere(expected != after)
    return {"status": "rejected", "reason": "cache_ownership_or_update",
            "first_mismatch": changed[0].tolist() if changed.size else None}


def bfloat16_reference(values: np.ndarray) -> dict[str, Any]:
    data = np.asarray(values, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("non-finite input")
    bits = data.view(np.uint32)
    upper = bits >> np.uint32(16)
    lower = bits & np.uint32(0xFFFF)
    round_up = (lower > np.uint32(0x8000)) | ((lower == np.uint32(0x8000)) & ((upper & np.uint32(1)) == 1))
    rounded_bits = ((upper + round_up.astype(np.uint32)) << np.uint32(16)).astype(np.uint32)
    rounded = rounded_bits.view(np.float32)
    error = np.abs(rounded.astype(np.float64) - data.astype(np.float64))
    return {"finite": True, "max_abs_error": float(error.max(initial=0.0)),
            "values": rounded.tolist(), "accumulation": "fp32", "rounding": "bf16_ties_to_even"}
