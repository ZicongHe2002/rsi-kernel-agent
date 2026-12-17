"""Opt-in JAX CPU numerical tests for the v6e single-window experiment."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    os.environ.get("FLEX_WINDOW_CPU_TEST") == "1",
    "set FLEX_WINDOW_CPU_TEST=1 for the serial Pallas CPU test",
)
class PackedWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import fcntl

        cache = Path.home() / ".cache"
        cache.mkdir(exist_ok=True)
        lock = (cache / "flex-cpu-validation.lock").open("a")
        cls.addClassCleanup(lock.close)
        fcntl.flock(lock, fcntl.LOCK_EX)
        affinity = os.sched_getaffinity(0)
        cls.addClassCleanup(os.sched_setaffinity, 0, affinity)
        os.sched_setaffinity(0, sorted(affinity)[:2])
        import jax
        import jax.numpy as jnp
        import numpy as np

        with patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]
        ):
            from tools.flex_boundary_window import prepare_packed
        if jax.default_backend() != "cpu":
            raise RuntimeError("Set JAX_PLATFORMS=cpu to use interpret mode")
        cls.np = np
        cls.jax = jax
        cls.prepare = staticmethod(prepare_packed)
        rng = np.random.default_rng(5331)
        cls.qkv = [
            jnp.asarray(rng.normal(size=(1, 1, 2048, 128)) * 0.02, jnp.bfloat16)
            for _ in range(3)
        ]

    def check_route(self, lengths, route):
        np = self.np
        ids = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)[None, :]
        call, metadata, actual_route = self.prepare(
            ids, rows=1024, window=1408, interpret=True
        )
        self.assertEqual(actual_route, route)
        result = self.jax.jit(call)(*self.qkv, metadata)
        self.assertEqual(result.shape, self.qkv[0].shape)
        self.assertEqual(result.dtype, self.qkv[0].dtype)
        # Independent reference with direct ID equality and FP32 QK, softmax and PV.
        q, k, v = (np.asarray(x[0, 0], np.float32) for x in self.qkv)
        index = np.arange(len(q))
        visible = (ids.T == ids) & (index[:, None] >= index)
        scores = np.where(visible, (q @ k.T) * np.float32(128**-0.5), -np.inf)
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        expected = (p / p.sum(axis=1, keepdims=True)) @ v
        np.testing.assert_allclose(
            np.asarray(result[0, 0], np.float32), expected, atol=0.001, rtol=0.001
        )

    def test_window_earliest_key_at_left_edge(self):
        self.check_route([640, 385, 1, 1022], "window")

    def test_window_aligned_and_many_short_segments(self):
        self.check_route([1, 511, 1, 510, 1] * 2, "window")

    def test_one_missing_key_requires_original_csr(self):
        self.check_route([639, 1409], "p08")

    def test_disjoint_runs_are_not_contiguous(self):
        ids = self.np.tile(self.np.arange(2, dtype=self.np.int32), 1024)[None, :]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.prepare(ids, rows=1024, window=1408, interpret=True)
