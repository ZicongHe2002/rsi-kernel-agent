"""Offline structural research. No account, accelerator, or campaign files required."""

import base64
import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rsi_kernel_agent.profiler.attention import derive, differential
from rsi_kernel_agent.profiler.models import calculate
from rsi_kernel_agent.workflow.tpu_compiler import compare, latest_context, parse_hlo
from rsi_kernel_agent.workflow.tpu_discovery import explore


def config(block):
    return {
        "kernel": "mla_decode",
        "shape": {"batch": 8, "num_q_heads": 16, "seq_len": 16384, "lkv_dim": 512, "r_dim": 64},
        "dtype": "bfloat16",
        "tiling": {"block_size": block},
        "params": {"sliding_window": 0},
    }


def trial(i, block, us, size):
    return {
        "run": str(i),
        "candidate": "trial-" + str(i),
        "config": config(block),
        "source": "x",
        "us": us,
        "cache_width": 640,
        "baseline": False,
        "hlo": {
            "scoped_bytes": size,
            "copies": [],
            "calls": ["prepare", "attention"],
            "alias": True,
            "bodies": [str(block)],
        },
    }


def trials():
    return [
        trial(1, 2048, 274, 10),
        trial(2, 4096, 258, 20),
        trial(3, 8192, 262, 40),
        trial(4, 4096, 258.2, 20),
        trial(5, 2048, 274.1, 10),
    ]


class CompilerTests(unittest.TestCase):
    def test_latest_job_not_lexicographic_or_wrong_workload(self):
        def ctx(job, work="w"):
            return SimpleNamespace(workload_id=work, protocol={"job_id": str(job)}, id=str(job))

        self.assertEqual(latest_context([ctx(99), ctx(101, "other"), ctx(100)], "w").id, "100")
        with self.assertRaises(ValueError):
            latest_context([ctx(1, "other")], "w")

    def test_hlo_requires_bound_body_and_reports_static_allocation(self):
        body = b"bytecode"
        digest = hashlib.sha256(body).hexdigest()
        backend = {
            "custom_call_config": {"body": base64.b64encode(body).decode()},
            "used_scoped_memory_configs": [{"memory_space": "1", "offset": "0", "size": "4096"}],
        }
        hlo = (
            'HloModule foo, is_scheduled=true\nENTRY %test {\n %x = bf16[2,8] copy(%args_2_.1)\n  ROOT %attention.1 = bf16[1] custom-call(%x), custom_call_target="tpu_custom_call", backend_config='
            + json.dumps(backend)
            + "\n}"
        )
        result = parse_hlo(hlo, [digest])
        self.assertEqual(result["scoped_bytes"], 4096)
        self.assertEqual(result["copies"], [2])
        self.assertFalse(result["alias"])
        with self.assertRaises(ValueError):
            parse_hlo(hlo, ["stale"])
        with self.assertRaises(ValueError):
            parse_hlo(hlo.replace("true", "false"), [digest])
        self.assertIsNone(
            parse_hlo(hlo.replace("used_scoped_memory_configs", "missing"), [digest])["scoped_bytes"]
        )

    def test_repeated_groups_and_counterexample(self):
        rows = trials()
        result = compare(rows)
        self.assertEqual(result["action"], "retain_replicated_control")
        self.assertEqual(result["parent_run"], "2")
        self.assertFalse(result["winner_confirmed"])
        self.assertEqual(result["reversals"][0]["steps"], [4, 2])
        self.assertEqual(result["reversals"][0]["scoped_bytes"], [20, 40])
        rows[2]["us"] = 99
        self.assertFalse(compare(rows)["reversals"])
        self.assertEqual(compare(rows)["action"], "replicate_singleton")
        self.assertEqual(compare(rows)["parent_run"], "2")

    def test_overlap_or_tiny_change_does_not_determine_parent(self):
        rows = trials()
        rows[1]["us"] = 274.01
        rows[3]["us"] = 274.2
        self.assertEqual(compare(rows)["action"], "inconclusive_retest")
        rows[1]["us"] = rows[3]["us"] = 273.99
        self.assertEqual(compare(rows)["action"], "inconclusive_retest")
        self.assertEqual(compare(rows)["parent_run"], "1")

    def test_reject_mixed_or_incomplete_replicates(self):
        for field, value in [("run", "2"), ("us", float("nan")), ("hlo", trials()[0]["hlo"])]:
            rows = trials()
            rows[3][field] = value
            with self.assertRaises(ValueError):
                compare(rows)
        rows = trials()
        rows[0]["config"]["shape"]["batch"] = 7
        with self.assertRaises(ValueError):
            compare(rows)


class AlgebraTests(unittest.TestCase):
    def test_estimates_are_replayable_and_distinguish_state_from_total_reads(self):
        def cost(block, ops):
            return calculate(
                "attention", {"config": config(block), "ops": ops, "copy_inputs": [], "cache_width": 640}
            )["outputs"]

        a = cost(4096, [])
        b = cost(8192, [])
        c = cost(4096, ["tree"])
        self.assertEqual(a["cache_read_bytes"], 160 * 1024**2)
        self.assertEqual(b["cache_read_bytes"], a["cache_read_bytes"])
        self.assertEqual(b["kv_tile_bytes"], 2 * a["kv_tile_bytes"])
        self.assertEqual(a["steps"], 4)
        self.assertLess(c["merge_depth"], a["merge_depth"])
        self.assertGreater(c["state_bytes"], a["state_bytes"])
        with self.assertRaises(ValueError):
            cost(0, [])
        with self.assertRaises(ValueError):
            cost(32, ["rope"])

    def test_causal_and_fold_costs(self):
        cfg = {
            "kernel": "gqa_fwd",
            "shape": {"batch": 2, "seq_len": 1024, "num_q_heads": 32, "num_kv_heads": 8, "head_dim": 256},
            "dtype": "bfloat16",
            "tiling": {"q_compute_tile": 128, "kv_compute_tile": 256, "kv_compute_merge_tile": 4},
        }
        cost = calculate(
            "attention", {"config": cfg, "ops": ["fold"], "copy_inputs": [], "cache_width": None}
        )["outputs"]
        self.assertEqual(cost["visible_pairs"], 64 * 1024 * 1025 // 2)
        self.assertEqual(cost["panel_pairs"], 64 * 128 * 128 * 36)
        self.assertEqual(cost["row_sum_terms"], 0)
        self.assertGreater(cost["extra_dot_flops"], 0)

    def test_empty_partition_tail_and_negative_control(self):
        for ops in [["tree"], ["fold"], ["rope"], ["tree", "fold"], ["stripe"]]:
            self.assertTrue(derive(ops)["valid"])
            report = differential(ops)
            self.assertEqual(report["failures"], 0)
            self.assertGreater(report["negative_controls"], 0)
            if "tree" in ops:
                self.assertIn("empty_partition", report["coverage"])
        with self.assertRaises(ValueError):
            derive(["tree", "tree"])
        with patch("rsi_kernel_agent.profiler.attention.transformed", return_value=[99.0, 99.0, 99.0]):
            self.assertGreater(differential(["tree"])["failures"], 0)

    def test_search_responds_to_evidence_and_exact_prior(self):
        rows = trials()
        decision = compare(rows)
        arm = rows[1]
        plans = explore(arm, decision, {}, [])
        self.assertGreaterEqual(len(plans), 2)
        self.assertTrue(any(len(p["ops"]) > 1 for p in plans))
        top = plans[0]
        self.assertIn("stripe", top["ops"])
        self.assertNotIn("rope", {op for p in plans for op in p["ops"]})
        prior = {"existing": {"mechanism": top["signature"], "description": "renamed plan"}}
        self.assertEqual(
            next(p for p in explore(arm, decision, prior, []) if p["ops"] == top["ops"])["match"], "existing"
        )
        rows[2]["hlo"]["scoped_bytes"] = 15
        self.assertNotEqual(explore(arm, compare(rows), {}, [])[0]["ops"], top["ops"])


class IntegrationTest(unittest.TestCase):
    def test_controller_entry_and_failed_review_are_conservative(self):
        from rsi_kernel_agent.workflow.controller import Controller

        self.assertTrue(callable(Controller.research_tpu))
        from rsi_kernel_agent.workflow.tpu_research import select

        plans = [
            {"id": "bad", "status": "research_refuted"},
            {"id": "good", "status": "research_design_reviewed"},
        ]
        choices = [
            {
                "id": p["id"],
                "match": "unmatched",
                "derivation": {"valid": True},
                "admission": {"review": {"coverage": {"complete": True}}},
            }
            for p in plans
        ]
        self.assertEqual(select(plans, choices), "good")
        choices[1]["match"] = "existing"
        self.assertIsNone(select(plans, choices))

    def test_search_checks_source_aliases(self):
        rows = trials()
        result = explore(rows[1], compare(rows), {}, [("foo", "def feature_stream(): pass")])
        self.assertEqual(next(p for p in result if p["ops"] == ["stripe"])["match"], "possible_overlap")
        self.assertNotEqual(result[0]["ops"], ["stripe"])


class FrozenChecks(unittest.TestCase):
    def test_frozen_transform_handles_negative_logits_and_empty_prefix(self):
        import numpy as np

        from rsi_kernel_agent.profiler.attention_cpu import prefix_diagonal

        q = np.eye(5) * -1000.0
        k = np.eye(5)
        v = np.arange(15).reshape(5, 3)
        scores = q @ k.T
        scores[np.triu_indices(5, 1)] = -np.inf
        w = np.exp(scores - scores.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(prefix_diagonal(q, k, v, 1.0, 3), w @ v)

    def test_native_layout_split_and_strip_replay(self):
        import numpy as np

        from rsi_kernel_agent.profiler.attention_cpu import (
            feature_stripes,
            position_parts,
        )

        rng = np.random.default_rng(3)
        q = rng.normal(size=(3, 7))
        k = rng.normal(size=(8, 7))
        expected = q @ k.T
        p = np.exp(expected)
        p /= p.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(feature_stripes(q, k, 5, 1.0), p @ k[:, :5])
        np.testing.assert_allclose(position_parts(q[:, :4], k[:, :4], q[:, 4:], k[:, 4:]), expected)

    def test_full_check_veto_and_missing_compiler_inputs(self):
        from rsi_kernel_agent.workflow.tpu_research import full_check

        option = {"id": "plan", "ops": ["tree"]}
        with patch("rsi_kernel_agent.profiler.attention_cpu.check_frozen", return_value={"status": "failed"}):
            self.assertIsNone(full_check("plan", [option], {}, None)[0])
        self.assertIsNone(full_check(None, [option], {}, None)[0])

    def test_positional_copy_required(self):
        cfg = {
            "kernel": "mla_fwd",
            "dtype": "bfloat16",
            "params": {"assume_a09_safe": True},
            "tiling": {"block_kv": 1024},
            "shape": {
                "seq_len": 1024,
                "batch": 2,
                "num_heads": 8,
                "q_latent_dim": 1536,
                "kv_latent_dim": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "value_head_dim": 128,
            },
        }
        arm = {
            "config": cfg,
            "hlo": {"copies": [3, 2]},
            "features": {"panel_width": 256},
            "run": "abc",
            "source": "sha",
        }
        self.assertEqual(explore(arm, {"reversals": []}, {}, [])[0]["ops"], ["rope"])
        arm["hlo"]["copies"] = []
        self.assertFalse(any("rope" in p["ops"] for p in explore(arm, {"reversals": []}, {}, [])))


if __name__ == "__main__":
    unittest.main()
