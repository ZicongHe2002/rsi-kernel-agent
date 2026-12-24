"""Method1 manifest binding for the loop.

This module only creates a sealed, inspectable manifest.  Submission is still
owned by tools/tpu_method1.py and requires a runtime binding.
"""
from __future__ import annotations
from .flex import build_flex_plan


def build_method1_manifest(*, profile: str = 'flex-smoke', include_mla_decode: bool = True) -> dict:
    plan = build_flex_plan(profile=profile, include_mla_decode=include_mla_decode)
    return {"schema_version": "rsi.method1-loop.v1", "profile": profile,
            "ready": False, "submit_via": "method1", "arms": plan["arms"],
            "budget": plan["budget"], "missing_dependencies": plan["missing_dependencies"],
            "execution_sequence": [arm["name"] for arm in plan["arms"]],
            "contracts": {"flex_packed": {"scope": "main_kernel", "locator": "flex_attention_fwd"},
                          "mla_decode": {"scope": "public_call", "locator": "mla_decode"}}}
