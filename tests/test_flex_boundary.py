import json
import sys
import unittest
from itertools import pairwise
from pathlib import Path
from statistics import mean, median, quantiles
from unittest.mock import patch

# tools/verify.py runs unittest with -P and only src/ and tests/ on sys.path.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from tools.flex_boundary import (
        check_abi,
        cost,
        metrics,
        paired,
        window_cost,
        window_fits,
    )


class BoundaryTest(unittest.TestCase):
    lengths = (
        257,
        383,
        509,
        641,
        769,
        421,
        557,
        559,
        263,
        389,
        521,
        647,
        773,
        431,
        563,
        509,
    )

    def test_p08(self):
        c = cost(self.lengths, 512, 2048, 512)
        self.assertEqual((c["active"], c["inner_tiles"]), (19, 32))
        self.assertEqual((c["useful"], c["issued"]), (111872507904, 412316860416))
        self.assertAlmostEqual(metrics(c, 3.790250)["useful_pct"], 3.2152, places=4)
        self.assertAlmostEqual(metrics(c, 3.790250)["issued_pct"], 11.8501, places=4)
        other = cost(self.lengths, 512, 512, 512)
        self.assertEqual(c["issued"], other["issued"])
        self.assertGreater(c["kv_bytes"], other["kv_bytes"])
        self.assertLess(cost(self.lengths, 256, 1024, 256)["issued"], c["issued"])
        with self.assertRaises(ValueError):
            cost(self.lengths, 512, 512, 1024)

    def test_abi(self):
        line = 'custom_call_target="tpu_custom_call", operand_layout_constraints={bf16[1,96,8192,128],s32[8192]}, frontend_attributes={}'
        check_abi("ENTRY s32[1,8192]\n" + line)
        for bad in (
            "",
            line + "\n" + line,
            line.replace("s32[8192]", "s32[1,8192,128]"),
            line.replace("s32[8192]", "s32[8192],s32[1,8,8192]"),
        ):
            with self.assertRaises(ValueError):
                check_abi(bad)

    def test_require_both_orders_and_stable_control(self):
        self.assertTrue(paired([4, 4.01], [3.8, 3.9])["promote"])
        for other in ([3.7, 4.03], [4, 4], [4.1, 4.11]):
            self.assertFalse(paired([4, 4.01], other)["promote"])
        self.assertFalse(paired([4, 4.15], [3.1, 3.2])["promote"])
        with self.assertRaises(ValueError):
            paired([4], [3.5])
        with self.assertRaises(ValueError):
            paired([4, 4], [float("nan"), 3.5])


class WindowTest(unittest.TestCase):
    lengths = BoundaryTest.lengths

    def test_coverage(self):
        self.assertTrue(window_fits(self.lengths, 1024, 1408))
        self.assertFalse(window_fits(self.lengths, 1024, 1407))
        self.assertFalse(window_fits([8192], 1024, 1408))
        self.assertFalse(window_fits([128, 31], 128, 128))
        self.assertFalse(window_fits([1024], 512, 2048))
        self.assertFalse(window_fits([1024, 0], 512, 1024))
        self.assertTrue(window_fits([512, 512], 512, 512))
        self.assertEqual(window_cost(self.lengths, 1024, 1408)["inner_tiles"], 8)
        self.assertEqual(
            window_cost(self.lengths, 1024, 1408)["issued"], 4 * 96 * 128 * 8192 * 1408
        )
        with self.assertRaises(ValueError):
            window_cost([8192], 1024, 1408)

    def test_brute_force_small(self):
        for lens in ([8], [1, 1, 2, 4], [3, 2, 3], [2] * 4, [1] * 8):
            ids = [i for i, n in enumerate(lens) for _ in range(n)]
            for q in (1, 2, 4, 8):
                for win in range(q, 9):
                    ok = all(
                        max(0, (i // q + 1) * q - win) <= j
                        for i in range(8)
                        for j in range(i + 1)
                        if ids[i] == ids[j]
                    )
                    self.assertEqual(window_fits(lens, q, win), ok)


class PooledMeasurementsTest(unittest.TestCase):
    def test_replay_tpu_results_without_jax(self):
        path = (
            Path(__file__).resolve().parents[1] / "docs/flex-boundary-rsi-20261216.json"
        )
        if not path.exists():
            self.skipTest('Optional local TPU replay data is absent: ' + path.name)
        data = json.loads(path.read_text(encoding="utf-8"))
        lengths = data["fixture"]["cases"][data["case"]]["lengths"]
        rounds = data["rounds"]
        self.assertEqual([r["job"] for r in rounds], [1300, 1308, 1311])
        for previous, current in pairwise(rounds):
            self.assertEqual(current["prior_snapshot"], previous["memory"]["id"])
            self.assertEqual(current["parent"], previous["selected"])
        for rnd in rounds:
            keys = list(rnd["arms"])
            self.assertEqual([r["arm"] for r in rnd["runs"]], keys + keys[::-1])
            sweeps = {}
            for key, arm in rnd["arms"].items():
                with self.subTest(job=rnd["job"], arm=key):
                    runs = [r for r in rnd["runs"] if r["arm"] == key]
                    self.assertEqual(
                        len({r["correctness"]["output_sha256"] for r in runs}), 1
                    )
                    for run in runs:
                        check = run["correctness"]
                        self.assertTrue(check["passed"])
                        self.assertEqual((check["n"], check["bad"]), (100663296, 0))
                        self.assertGreater(check["cosine"], 0.9999)
                        self.assertEqual(len(run["device_ps"]), 20)
                        self.assertEqual(len(run["host_sync_ns"]), 60)
                    if arm["module"] == "flex_boundary_window":
                        work = window_cost(lengths, arm["q"], arm["major"])
                    else:
                        work = cost(lengths, arm["q"], arm["major"], arm["inner"])
                    self.assertEqual(arm["cost"], work)
                    dev = [t for r in runs for t in r["device_ps"]]
                    host = [t for r in runs for t in r["host_sync_ns"]]
                    sweeps[key] = [median(r["device_ps"]) / 1e9 for r in runs]
                    ms = median(dev) / 1e9
                    self.assertEqual(
                        arm["summary"],
                        {
                            "device_ms": ms,
                            "host_ms": median(host) / 1e6,
                            "p90_ms": quantiles(dev, n=10, method="inclusive")[8] / 1e9,
                            "sweep_ms": sweeps[key],
                            **metrics(work, ms),
                        },
                    )
            eligible = []
            for key in keys:
                decision = paired(sweeps[rnd["parent"]], sweeps[key])
                self.assertEqual(rnd["arms"][key]["vs_parent"], decision)
                self.assertEqual(
                    rnd["arms"][key]["vs_p08"], paired(sweeps["B"], sweeps[key])
                )
                if decision["promote"] and key not in ("B", rnd["parent"]):
                    eligible.append(key)
            self.assertEqual(
                rnd["selected"],
                min(eligible, key=lambda k: mean(sweeps[k]), default=rnd["parent"]),
            )
