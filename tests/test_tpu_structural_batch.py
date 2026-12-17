import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.tpu_structural_templates import peel_boundaries, rewrite


class GeometryTests(unittest.TestCase):
    def test_peeling_preserves_exact_panel(self):
        for width in [128, 256, 512, 1024]:
            for end in range(128, 1025, 128):
                for cutoff in [0, 512]:
                    stages = peel_boundaries(0, end, width, end - 128, cutoff)
                    self.assertEqual([i for lo, hi in stages for i in range(lo, hi)], list(range(end)))
                    self.assertTrue(all(0 < hi - lo <= width and (hi - lo) % 128 == 0 for lo, hi in stages))
                    if end > cutoff:
                        self.assertEqual(stages[-1], (end - 128, end))

    def test_unsupported_or_changed_source_stops(self):
        for k, op in [
            ("mla_decode", "stripe"),
            ("mla_fwd", "rope"),
            ("gqa_fwd", "peel"),
            ("mla_fwd", "stripe"),
        ]:
            with self.assertRaises(ValueError):
                rewrite(k, op, "B", "data = 1\n")


class CompilerGroupsTests(unittest.TestCase):
    def test_requires_all_four_passes_for_both_decode_calls(self):
        from rsi_kernel_agent.workflow.tpu_llo import PASSES, files_for

        row = {"original_run": "r1", "kernel": "mla_decode"}
        paths = [
            f"runs/r1/dump_jf/100-mla_decode_contiguous_{call}.1-67-{suffix}.txt"
            for call in ("prepare", "attention")
            for suffix in PASSES
        ]
        self.assertEqual(files_for(paths, row), sorted(paths))
        for bad in (
            paths[1:],
            paths + paths[:1],
            [paths[0].replace("100-", "101-")] + paths[1:],
            [p.replace("r1/", "r2/") for p in paths],
        ):
            with self.assertRaises(ValueError):
                files_for(bad, row)

    def test_numerical_rewrites(self):
        from rsi_kernel_agent.profiler.attention import derive, differential

        for op in ["base2", "panel", "normalize"]:
            self.assertTrue(derive([op])["valid"])
            test = differential([op])
            self.assertEqual(
                (test["failures"], test["rounded_failures"], test["negative_controls"]), (0, 0, 80)
            )

    def test_measured_rewrite_is_not_new(self):
        from rsi_kernel_agent.workflow.tpu_research import select

        plans = [{"id": "x", "status": "research_design_reviewed"}]
        options = [
            {
                "id": "x",
                "match": "unmatched",
                "derivation": {"valid": True},
                "admission": {"review": {"coverage": {"complete": True}}},
                "measured_jobs": ["1211"],
            }
        ]
        self.assertIsNone(select(plans, options))

    def test_listing_deltas_compare_matching_units_and_flag_singletons(self):
        from rsi_kernel_agent.workflow.tpu_llo import listing_deltas

        decision = self.sample_decision()
        b, c = listing_deltas(decision)
        self.assertEqual(b["listing_delta"], {"prepare": {"count": 0}, "attention": {"count": -2}})
        self.assertTrue(b["consistent"])
        self.assertEqual(b["n"], 2)
        self.assertAlmostEqual(b["latency_change_pct"], -10)
        self.assertEqual(c["n"], 1)
        self.assertEqual(c["listing_delta"]["attention"]["count"], 3)

    def test_listing_deltas_withhold_drift_and_reject_incomplete_units(self):
        from rsi_kernel_agent.workflow.tpu_llo import listing_deltas

        for index in (1, 3):
            decision = self.sample_decision()
            decision["calls"][index]["llo"]["attention"]["count"] += 1
            b, c = listing_deltas(decision)
            self.assertEqual(b["listing_delta"], {})
            self.assertFalse(b["consistent"])
            self.assertEqual(c["consistent"], index == 3)
        decision = self.sample_decision()
        del decision["calls"][2]["llo"]["prepare"]
        with self.assertRaisesRegex(ValueError, "Static units differ"):
            listing_deltas(decision)

    @staticmethod
    def sample_decision():
        calls = [
            {"run": name, "llo": {"prepare": {"count": 1}, "attention": {"count": value}}}
            for name, value in [("a", 12), ("a2", 12), ("b", 10), ("b2", 10), ("c", 15)]
        ]
        arms = [
            {"first": runs[0], "runs": runs, "n": len(runs), "mean_us": latency}
            for runs, latency in [(["a", "a2"], 10), (["b", "b2"], 9), (["c"], 12)]
        ]
        return {"parent_run": "a", "calls": calls, "arms": arms}

    def test_skip_unsupported_and_already_measured_but_keep_novel_option(self):
        from rsi_kernel_agent.workflow.tpu_research import select

        plans = [{"id": key, "status": "research_design_reviewed"} for key in "abc"]
        options = [
            {
                "id": key,
                "match": "unmatched",
                "derivation": {"valid": True},
                "admission": {"review": {"coverage": {"complete": True}}},
                "template_available": key != "a",
                "measured_jobs": ["1218"] if key == "b" else [],
            }
            for key in "abc"
        ]
        self.assertEqual(select(plans, options), "c")
        self.assertIsNone(select(plans, options[:2]))

    def test_only_gqa_rounds_normalized_probabilities_before_pv(self):
        import numpy as np

        from rsi_kernel_agent.profiler.attention_cpu import normalized

        # Equal scores give a visible row of 1/3. The BF16 nearest value is 171/512.
        q = np.zeros((3, 1), dtype=np.float32)
        v = np.eye(3, dtype=np.float32)
        gqa = normalized(q, q, v, 1, ["normalize"], causal=True)
        forward = normalized(q, q, v, 1, ["normalize"], causal=True, panel=2)
        decode = normalized(q, q, v, 1, ["normalize"])
        for output in (gqa, forward):
            np.testing.assert_array_equal(output[:2], [[1, 0, 0], [0.5, 0.5, 0]])
        np.testing.assert_array_equal(gqa[-1], np.full(3, 171 / 512))
        np.testing.assert_allclose(forward[-1], 1 / 3)
        np.testing.assert_allclose(decode, 1 / 3)


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "WSL script test")
class ResumeTests(unittest.TestCase):
    def run_isolated(self, mode, intent=False, number=8):
        script = Path(__file__).resolve().parents[1] / "tools/tpu_structural_run.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / f".artifacts/tpu-campaign-20261214/round-{number:02}/state"
            state.mkdir(parents=True)
            if intent:
                (state / "intent.json").write_text("{}")
            # No live client or campaign paths. Stop immediately at the first Python call.
            client = root / ".cache/rsi-tpu-campaign-20261211-client/venv/bin/python"
            client.parent.mkdir(parents=True)
            client.write_text('#!/bin/sh\necho "$@"\nexit 65\n')
            client.chmod(0o700)
            return subprocess.run(
                ["bash", str(script), str(number), mode],
                cwd=root,
                env={"PATH": os.defpath, "HOME": tmp},
                check=False,
                capture_output=True,
                text=True,
            )

    def test_web_round_resume_only_watches_and_rejects_missing_intent(self):
        self.assertEqual(self.run_isolated('resume', number=9).returncode, 2)
        run = self.run_isolated('resume', intent=True, number=9)
        self.assertEqual(run.returncode, 65)
        self.assertIn('watch.py', run.stdout)
        self.assertNotIn('--submit', run.stdout)

    def test_resume_or_typo_must_never_fall_through_to_submit(self):
        for mode in ("resume", "resuem"):
            with self.subTest(mode=mode):
                run = self.run_isolated(mode)
                self.assertNotIn("--submit", run.stdout)
                self.assertEqual(run.returncode, 2)

    def test_resume_uses_watch_only_when_intent_exists(self):
        run = self.run_isolated("resume", intent=True)
        self.assertEqual(run.returncode, 65)
        self.assertIn("watch.py", run.stdout)
        self.assertNotIn("--submit", run.stdout)


class EvidenceTests(unittest.TestCase):
    def test_p50_is_recomputed_from_all_raw_windows(self):
        from tools.tpu_structural_verify import device_p50

        windows = [
            {
                "qualified": True,
                "raw_qualified": True,
                "samples_ps": [(i + 1) * 1_000_000 for i in range(start, start + 20)],
            }
            for start in (0, 20, 40)
        ]
        profile = {"qualified": True, "windows": windows, "pooled_us": {"p50": 30.5}}
        self.assertEqual(device_p50(profile), 30.5)
        profile["pooled_us"]["p50"] = 30.0
        with self.assertRaises(AssertionError):
            device_p50(profile)
        profile["pooled_us"]["p50"] = 30.5
        windows[0]["samples_ps"].append(windows[1]["samples_ps"].pop())
        with self.assertRaises(AssertionError):
            device_p50(profile)

    def test_next_step_must_explain_why_no_full_check_was_run(self):
        from tools.tpu_structural_verify import verify_next_choice

        measured = {"id": "a", "template_available": True, "measured_jobs": ["1211"], "match": "unmatched"}
        proposal = {"id": "b", "template_available": False, "measured_jobs": [], "match": "unmatched"}
        r = {"selected": None, "cpu": {"status": "no_reviewed_option"}, "options": [measured, proposal]}
        self.assertEqual(verify_next_choice(r), "no_untried_supported_rewrite")
        proposal["template_available"] = True
        with self.assertRaises(AssertionError):
            verify_next_choice(r)
        r["selected"] = "a"
        r["cpu"] = {"status": "passed", "failed_elements": 0}
        with self.assertRaises(AssertionError):
            verify_next_choice(r)
        r["selected"] = "b"
        self.assertEqual(verify_next_choice(r), "full_shape_passed")
