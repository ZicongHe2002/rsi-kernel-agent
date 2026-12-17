import unittest

from rsi_kernel_agent.workflow.controller import Controller
from rsi_kernel_agent.workflow.tpu_offline import generate_variants


class OfflineTest(unittest.TestCase):
    def test_only_reviewed_existing_routes(self):
        self.assertTrue(callable(Controller.prepare_tpu_batch))
        with self.assertRaises(ValueError):
            generate_variants({"status": "research_draft"}, {}, [])

    def test_candidate_geometry_and_replicates(self):
        inputs = [
            {"id": i, "config": {"tiling": {"tile": n}, "shape": {"m": 256}}}
            for i, n in zip("abc", (32, 64, 128))
        ]
        plan = {
            "status": "research_design_reviewed",
            "variants": list("abc"),
            "strategy_id": "s",
            "research": {
                "validation": {
                    "derivation": "reviewed_under_assumptions",
                    "numerics": "passed",
                    "finite_precision": "checked_in_declared_domain",
                    "cost": "modeled",
                }
            },
        }
        verdict = {"route_action": "reuse", "strategy_id": "s", "new_method": False, "limitations": []}
        result = generate_variants(plan, verdict, inputs)
        self.assertEqual([r["parent"] for r in result], list("abcba"))
        self.assertEqual(len({r["id"] for r in result}), 5)
        for invalid in (dict(verdict, route_action="unknown"), dict(verdict, limitations=["stale"])):
            with self.assertRaises(ValueError):
                generate_variants(plan, invalid, inputs)
        inputs[-1]["config"]["shape"]["m"] = 128
        with self.assertRaises(ValueError):
            generate_variants(plan, verdict, inputs)


class BindingTests(unittest.TestCase):
    def test_candidate_must_match_controller_and_reviewed_code(self):
        from copy import deepcopy

        from rsi_kernel_agent.workflow.tpu_offline import check_binding

        cfg = {"tiling": {"b": 4}, "shape": {"n": 16}, "kernel": "attention"}
        source = {"pallas_kernels/kernels/attention.py": "a" * 64}
        candidate = {
            "id": "trial",
            "kernel": "attention",
            "source_files": source,
            "config": cfg,
            "baseline": False,
        }
        detail = {
            "inputs": [{"id": "trial", "origin": "a", "candidate_id": "candidate-job-1-a", "config": cfg}],
            "rows": [{"parent": "a", "id": "trial", "tiling": {"b": 4}}],
        }
        check_binding(detail, [candidate], {"candidate-job-1-a": "a" * 64})
        for key in ("tiling", "shape"):
            changed = deepcopy(candidate)
            changed["config"][key] = {"x": 1}
            with self.assertRaises(ValueError):
                check_binding(detail, [changed], {"candidate-job-1-a": "a" * 64})
        with self.assertRaises(ValueError):
            check_binding(detail, [candidate], {"candidate-job-1-a": "b" * 64})
        with self.assertRaises(ValueError):
            check_binding(detail, [candidate, candidate], {"candidate-job-1-a": "a" * 64})

    def test_invalid_cost_or_tiling_cannot_reuse_a_review(self):
        from rsi_kernel_agent.workflow.tpu_offline import check_geometry

        trial = {
            "config": {
                "kernel": "mla_decode",
                "tiling": {"block_size": 4096},
                "shape": {"num_q_heads": 16, "seq_len": 16384, "lkv_dim": 512, "r_dim": 64},
            }
        }
        model = {
            "model": "tile",
            "inputs": {
                "m": 16,
                "n": 16384,
                "k": 576,
                "tile_m": 16,
                "tile_n": 4096,
                "tile_k": 576,
                "dtype_bytes": 2,
            },
        }
        check_geometry(trial, model)
        trial["config"]["tiling"]["block_size"] = 8192
        with self.assertRaises(ValueError):
            check_geometry(trial, model)


class TrialSelectionTests(unittest.TestCase):
    def setUp(self):
        self.trials = [
            {
                "id": identifier,
                "ms": time,
                "source": "s",
                "config": {
                    "kernel": "mla_decode",
                    "shape": {"seq_len": 16384},
                    "tiling": {"block_size": tile},
                },
            }
            for identifier, time, tile in [
                ("old-b1024", 4, 1024),
                ("old-b1024-repeat", 4.2, 1024),
                ("opt-b2048", 3, 2048),
                ("fast-b4096", 2, 4096),
            ]
        ]

    def test_parameter_choice_depends_on_qualified_history(self):
        from rsi_kernel_agent.workflow.tpu_proposals import propose_tiles

        data = propose_tiles(self.trials[::-1])
        self.assertEqual(
            (data["control"], data["challenger"], data["delta"]),
            ("old-b1024", "fast-b4096", {"block_size": 8192}),
        )
        self.assertEqual(data["control_mean_ms"], 4.1)
        self.trials[2]["ms"] = 1
        self.assertEqual(propose_tiles(self.trials)["challenger"], "opt-b2048")
        self.assertEqual(propose_tiles(self.trials)["delta"], {"block_size": 8192})
        self.trials[-1]["source"] = "other"
        self.assertEqual(propose_tiles(self.trials)["delta"], {"block_size": 4096})

    def test_no_failed_unpaired_or_foreign_data(self):
        from copy import deepcopy

        from rsi_kernel_agent.workflow.tpu_proposals import propose_tiles

        for field, value in [("ms", float("nan")), ("ms", None), ("source", "other"), ("id", "missing")]:
            rows = deepcopy(self.trials)
            rows[1][field] = value
            with self.assertRaises(ValueError):
                propose_tiles(rows)
        self.trials[0]["config"]["shape"]["seq_len"] = 100
        with self.assertRaises(ValueError):
            propose_tiles(self.trials)

    def test_forward_divisibility_and_gqa_merge(self):
        from rsi_kernel_agent.workflow.tpu_proposals import propose_tiles

        for row, block in zip(self.trials, (256, 256, 512, 512)):
            row["config"] = {
                "kernel": "mla_fwd",
                "shape": {"q_latent_dim": 1536},
                "tiling": {"block_rq": block, "block_rkv": block},
            }
        self.trials[2]["config"]["tiling"]["block_rkv"] = 256
        self.assertEqual(propose_tiles(self.trials)["delta"], {"block_rq": 768})
        for row in self.trials:
            row["config"] = {
                "kernel": "gqa_fwd",
                "shape": {"seq_len": 1024},
                "tiling": {"kv_compute_tile": 256, "kv_compute_merge_tile": 4},
            }
        self.trials[2]["config"]["tiling"]["kv_compute_merge_tile"] = 2
        self.trials[-1]["source"] = "other"
        self.assertEqual(propose_tiles(self.trials)["delta"], {"kv_compute_merge_tile": 2})
        self.trials[-1]["config"]["tiling"]["kv_compute_merge_tile"] = 1
        with self.assertRaises(ValueError):
            propose_tiles(self.trials)
