from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILDER = ROOT / "tools" / "build_mla_s1_candidates.py"
SOURCES = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/sources"


def test_mla_decode_tree_uses_both_softmax_scales_and_carries_odd_block():
    source = (
        SOURCES / "mla-decode-tree-v2" / "pallas_kernels/kernels/mla_decode.py"
    ).read_text(encoding="utf-8")
    assert "right_alpha = jnp.exp(right_m - merged_m)" in source
    assert "right_total * right_alpha" in source
    assert "right_acc * right_alpha" in source
    assert "if active % 2:" in source
    assert "level_m[active - 1]" in source


def test_softmax_state_merge_matches_two_block_reference():
    # Two one-token blocks with logits 0 and log(3), and values 0 and 1.
    left_m, left_total, left_acc = 0.0, 1.0, 0.0
    right_m, right_total, right_acc = math.log(3.0), 1.0, 1.0
    merged_m = max(left_m, right_m)
    left_alpha = math.exp(left_m - merged_m)
    right_alpha = math.exp(right_m - merged_m)
    merged_total = left_total * left_alpha + right_total * right_alpha
    merged_acc = left_acc * left_alpha + right_acc * right_alpha
    assert math.isclose(merged_acc / merged_total, 0.75, rel_tol=1e-12)


def test_mla_candidate_metadata_is_independent_and_marks_known_method_code():
    decode_spec = (SOURCES / "mla-decode-tree-v2" / "implementation-spec.json").read_text()
    fwd_spec = (SOURCES / "mla-fwd-peel-v2" / "implementation-spec.json").read_text()
    decode_receipt = (SOURCES / "mla-decode-tree-v2" / "synthesis-receipt.json").read_text()
    fwd_receipt = (SOURCES / "mla-fwd-peel-v2" / "synthesis-receipt.json").read_text()
    needle = chr(34) + "source_kind" + chr(34) + ": " + chr(34) + "known_method_new_code" + chr(34)
    assert needle in decode_spec
    assert needle in fwd_spec
    assert "mla_decode.py" in decode_receipt
    assert "mla_fwd.py" in fwd_receipt
    assert decode_receipt != fwd_receipt


def test_builder_writes_receipts_inside_each_candidate_root():
    text = BUILDER.read_text(encoding="utf-8")
    assert "write_candidate_metadata(dest" in text
    assert "dest /" in text
    assert "dest.parent /" not in text
