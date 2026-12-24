import numpy as np
import pytest
from rsi_kernel_agent.loop.numerics import validate_decode_cache, bfloat16_reference


def test_decode_cache_reset_and_ownership():
    cache = np.zeros((2, 8, 4), dtype=np.float32)
    before = cache.copy()
    update = np.ones((1, 2, 4), dtype=np.float32)
    after = before.copy(); after[0:1, :2, :] = update
    result = validate_decode_cache(before, after, update, owner_slice=(0, 1))
    assert result['status'] == 'passed'
    bad = cache.copy(); bad[1, 0, 0] = 1
    assert validate_decode_cache(before, bad, update, owner_slice=(0, 1))['status'] == 'rejected'


def test_bfloat16_reference_handles_cancellation_and_boundary():
    values = np.array([1.0, -1.0, 2**-20, -2**-20], dtype=np.float32)
    result = bfloat16_reference(values)
    assert result['finite'] is True
    assert result['max_abs_error'] < 0.01
    with pytest.raises(ValueError):
        bfloat16_reference(np.array([np.nan], dtype=np.float32))




def test_bfloat16_uses_ties_to_even_and_decode_lengths_are_checked():
    # 1 + 2^-8 is exactly halfway between two BF16 values. The even lower
    # mantissa must be selected, whereas the next odd value rounds upward.
    values = np.array([1.0 + 2**-8, 1.0 + 3*2**-8], dtype=np.float32)
    result = bfloat16_reference(values)
    assert result['rounding'] == 'bf16_ties_to_even'
    assert result['values'][0] == np.float32(1.0)
    assert result['values'][1] > np.float32(1.0)
    before = np.zeros((2, 4, 3), dtype=np.float32)
    after = before.copy(); update = np.ones((1, 2, 3), dtype=np.float32)
    after[0:1, :2] = update
    assert validate_decode_cache(before, after, update, owner_slice=(0, 1), lengths=np.array([2, 0]))['status'] == 'passed'
    assert validate_decode_cache(before, after, update, owner_slice=(0, 1), lengths=np.array([1, 0]))['status'] == 'rejected'
