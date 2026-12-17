"""CPU tests for the hardware runner's evidence and correctness contract."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import ml_dtypes
import numpy as np
import pytest


def runner_module():
    path = Path(__file__).parents[1] / "tools" / "tpu_round_runner.py"
    assert path.exists(), "The TPU candidate runner must exist"
    spec = importlib.util.spec_from_file_location("tpu_round_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_output_requires_absolute_descendant_and_preserves_existing(tmp_path):
    runner = runner_module()
    root = tmp_path / "outputs"
    root.mkdir()
    with pytest.raises(ValueError, match="absolute"):
        runner.output_directory(Path("relative"), str(root))
    with pytest.raises(ValueError, match="TPU_OUTPUT_DIR"):
        runner.output_directory(tmp_path / "outside", str(root))
    with pytest.raises(ValueError, match="TPU_OUTPUT_DIR"):
        runner.output_directory(root / "a", None)
    target = runner.output_directory(root / "a", str(root))
    (target / "old.json").write_text("important")
    with pytest.raises(FileExistsError):
        runner.output_directory(target, str(root))
    assert (target / "old.json").read_text() == "important"


def test_tensor_tree_roundtrip_preserves_bf16_bytes_and_none(tmp_path):
    runner = runner_module()
    tree = (np.array([1.25, -2, np.nan], dtype=ml_dtypes.bfloat16), [None, np.array(7, np.int32)])
    description = runner.save_tree(tree, tmp_path, "input")
    loaded = runner.load_tree(description, tmp_path)
    assert isinstance(loaded, tuple) and isinstance(loaded[1], list)
    assert loaded[1][0] is None
    assert loaded[0].dtype == tree[0].dtype
    assert loaded[0].tobytes() == tree[0].tobytes()
    assert loaded[1][1].shape == ()
    data = tmp_path / description["items"][0]["file"]
    data.write_bytes(b"x" * data.stat().st_size)
    with pytest.raises(ValueError, match="hash"):
        runner.load_tree(description, tmp_path)


def test_comparison_requires_same_tree_and_dtype_and_finite_values():
    runner = runner_module()
    expected = np.array([1, 2], np.float32)
    assert runner.compare_outputs(expected + 0.001, expected)["passed"]
    assert not runner.compare_outputs(expected + 0.2, expected)["passed"]
    assert not runner.compare_outputs(expected.astype(np.float64), expected)["passed"]
    assert not runner.compare_outputs((expected,), [expected])["passed"]
    assert not runner.compare_outputs(np.array([np.nan, 2], np.float32), expected)["passed"]


def test_decode_cache_requires_exact_equality():
    runner = runner_module()
    attention = np.zeros(2, np.float32)
    cache = np.ones(2, np.float32)
    result = runner.compare_outputs((attention, cache + 0.001), (attention, cache), exact_paths={(1,)})
    assert not result["passed"]
    assert result["leaves"][1]["exact"]


def config(kernel="gqa_fwd"):
    return {"name": kernel, "kernel": kernel, "shape": {"batch": 1}, "dtype": "bfloat16", "seed": 0,
            "tiling": {"block_q": 128}, "devices": {"num_devices": 1},
            "tolerance": {"atol": 0.01, "rtol": 0.01}, "params": {"algorithm": "resident"}}


def test_fixture_semantics_allow_tiling_but_reject_shape_or_tolerance_changes():
    runner = runner_module()
    original = config()
    candidate = json.loads(json.dumps(original))
    candidate["tiling"]["block_q"] = 256
    candidate["params"]["algorithm"] = "streaming"
    assert runner.semantic_config(candidate) == runner.semantic_config(original)
    candidate["shape"]["batch"] = 2
    assert runner.semantic_config(candidate) != runner.semantic_config(original)
    candidate["tolerance"]["atol"] = 0.1
    with pytest.raises(ValueError, match="tolerance"):
        runner.semantic_config(candidate)


def test_source_and_config_hashes_are_verified(tmp_path):
    runner = runner_module()
    source = tmp_path / "kernel.py"
    source.write_text("kernel = 1\n")
    candidate = {"id": "baseline", "kernel": "gqa_fwd", "source_root": str(tmp_path),
                 "source_commit": "a" * 40, "source_files": {"kernel.py": runner.sha256_file(source)},
                 "config": config(), "config_sha256": runner.json_sha256(config()), "expected_jax": "0.8.1"}
    assert runner.validate_candidate(candidate)["id"] == "baseline"
    source.write_text("kernel = 2\n")
    with pytest.raises(ValueError, match="Source hash"):
        runner.validate_candidate(candidate)
    source.write_text("kernel = 1\n")
    candidate["config"]["shape"]["batch"] = 2
    with pytest.raises(ValueError, match="Config hash"):
        runner.validate_candidate(candidate)


def test_failed_operation_leaves_status_traceback_and_hash_inventory(tmp_path):
    runner = runner_module()
    def failing_operation(record):
        record.stage("fixture")
        assert json.loads((tmp_path / "status.json").read_text())["status"] == "running"
        (tmp_path / "partial.bin").write_bytes(b"evidence")
        raise RuntimeError("intentional failure")
    code = runner.record_operation(tmp_path, {"candidate_id": "example"}, failing_operation)
    status = json.loads((tmp_path / "status.json").read_text())
    assert code == 1 and status["status"] == "failed"
    assert "intentional failure" in (tmp_path / "traceback.txt").read_text()
    inventory = json.loads((tmp_path / "artifacts.json").read_text())
    assert inventory["partial.bin"]["sha256"] == runner.sha256_file(tmp_path / "partial.bin")


def test_benchmark_uses_fresh_inputs_before_every_timed_call():
    runner = runner_module()
    events = []
    counter = 0
    def fresh():
        nonlocal counter
        counter += 1
        events.append(("fresh", counter))
        return (counter,)
    def call(value):
        events.append(("call", value))
        return value
    result = runner.measure_windows(call, fresh, lambda x: x)
    assert len(result["windows"]) == 3
    assert all(len(window["samples_ns"]) == 20 for window in result["windows"])
    assert counter == 75
    assert events == [(kind, i) for i in range(1, 76) for kind in ("fresh", "call")]
    assert result["measurement_kind"] == "synchronous_host_latency"
    assert result["device_latency_ns"] is None


def test_interrupted_benchmark_preserves_completed_samples():
    runner = runner_module()
    count = 0
    saved = []
    def call():
        nonlocal count
        count += 1
        if count == 8:
            raise RuntimeError("device execution failed")
    with pytest.raises(RuntimeError, match="device execution"):
        runner.measure_windows(call, lambda: (), lambda x: x,
                               checkpoint=lambda value: saved.append(json.loads(json.dumps(value))))
    assert saved and len(saved[-1]["windows"][0]["samples_ns"]) == 2


def test_a09_domain_check_uses_projected_frozen_values(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "PallasKernels"))
    import jax
    import jax.numpy as jnp
    runner = runner_module()
    kernel = SimpleNamespace(name="mla_fwd", config=SimpleNamespace(
        params={"assume_a09_safe": True}, tiling={"block_rq": 8, "block_rkv": 8}))
    small = lambda shape: jnp.full(shape, 0.02, dtype=jnp.bfloat16)
    values = (small((1, 8, 16)), small((1, 8, 16)), small((1, 1, 8, 8)), small((1, 8, 8)),
              small((1, 16, 8)), small((1, 16, 8)), small((1, 16, 8)))
    accepted = runner.check_a09(jax, kernel, values)
    assert accepted["passed"] is True and 0 < accepted["max_logit_bound"] < 40
    assert accepted["projection_rank_tiles"] == {"q": 8, "kv": 8}
    rejected = runner.check_a09(jax, kernel, tuple(x * 1000 for x in values))
    assert rejected["passed"] is False
    nonfinite_values = (*values[:6], jnp.full_like(values[6], jnp.inf))
    assert runner.check_a09(jax, kernel, nonfinite_values)["passed"] is False


def test_public_hlo_report_counts_mosaic_and_outer_operations():
    runner = runner_module()
    text = '''HloModule test
ENTRY main {
  p0 = bf16[1,128] parameter(0)
  padded = bf16[1,256] pad(p0), padding=0_0x0_128
  ROOT output = bf16[1,256] custom-call(padded), custom_call_target="tpu_custom_call"
}'''
    report = runner.public_hlo_report(text, "gqa_fwd")
    assert report["mosaic_custom_calls"] == 1
    assert report["opcodes"]["pad"] == 1
    assert report["expected_custom_calls"] == 1


def lower_decode_public_hlo(monkeypatch, *, arithmetic=False, repeat=False):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "PallasKernels"))
    import jax
    from jaxlib import _jax
    from pallas_kernels.kernels.registry import get_kernel
    kernel = get_kernel("mla_decode")
    @jax.jit
    def wrapper(*args):
        attention, cache = kernel(*args, interpret_mode=False)
        if arithmetic:
            attention = attention + attention
        if repeat:
            attention, cache = kernel(args[0], args[1], cache, args[3], interpret_mode=False)
        return attention, cache
    def public_call(*args):
        return wrapper(*args)
    lowered = jax.jit(public_call, donate_argnums=(2,)).trace(
        *kernel._native_avals("contiguous")).lower(lowering_platforms=("tpu",))
    options = _jax.HloPrintOptions()
    options.print_backend_config = True
    return lowered.compiler_ir("hlo").as_hlo_module().to_string(options)


def test_decode_public_hlo_accepts_real_nested_public_calls(monkeypatch):
    runner = runner_module()
    hlo = lower_decode_public_hlo(monkeypatch)
    assert " call(" in hlo
    report = runner.validate_public_decode_hlo(hlo)
    assert report["expanded_mosaic_custom_calls"] == 2
    assert report["entry_parameters"] == 4
    assert report["wrapper_calls"] >= 2


def test_decode_public_hlo_rejects_arithmetic_outside_mosaic(monkeypatch):
    runner = runner_module()
    hlo = lower_decode_public_hlo(monkeypatch, arithmetic=True)
    with pytest.raises(ValueError, match="outside Mosaic.*add"):
        runner.validate_public_decode_hlo(hlo)


def test_decode_public_hlo_counts_repeated_calls_to_same_computation(monkeypatch):
    runner = runner_module()
    hlo = lower_decode_public_hlo(monkeypatch, repeat=True)
    with pytest.raises(ValueError, match="expanded.*4.*expected 2"):
        runner.validate_public_decode_hlo(hlo)


def test_device_timing_requires_twenty_explicit_unique_steps():
    runner = runner_module()
    report = {"errors": [], "groups": [{"kind": "program", "samples": [
        {"step_num": i, "duration_ps": 1_000_000 + i} for i in range(20)]}]}
    measured = runner.device_window(report)
    assert measured["qualified"] and measured["samples_ps"][0] == 1_000_000
    report["groups"][0]["samples"][1]["step_num"] = 0
    assert not runner.device_window(report)["qualified"]


def test_device_validation_accepts_v6e_runtime_name_and_rejects_cpu_or_multiple_devices():
    runner = runner_module()
    for name in ("TPU v6e", "TPU v6 lite"):
        runner.validate_device_identity("tpu", [{"platform": "tpu", "device_kind": name}], 1)
    with pytest.raises(RuntimeError):
        runner.validate_device_identity("cpu", [{"platform": "cpu", "device_kind": "cpu"}], 1)
    with pytest.raises(RuntimeError):
        runner.validate_device_identity("tpu", [{"platform": "tpu", "device_kind": "TPU v6 lite"}] * 2, 1)
    with pytest.raises(RuntimeError):
        runner.validate_device_identity("tpu", [{"platform": "tpu", "device_kind": "TPU v6 lite"}], 2)


@pytest.mark.parametrize("kernel,shape", [
    ("gqa_fwd", {"batch": 1, "num_q_heads": 4, "num_kv_heads": 2, "seq_len": 8, "head_dim": 16}),
    ("mla_fwd", {"batch": 1, "num_heads": 1, "seq_len": 8, "q_latent_dim": 16, "kv_latent_dim": 16,
                 "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "value_head_dim": 8}),
    ("mla_decode", {"batch": 1, "num_q_heads": 16, "seq_len": 1024, "lkv_dim": 512, "r_dim": 64}),
])
def test_cpu_prepare_freezes_real_public_inputs_and_rejects_cpu_execution(tmp_path, kernel, shape):
    import yaml
    runner = runner_module()
    source = Path(__file__).parents[1] / "PallasKernels"
    cfg = yaml.safe_load((source / "pallas_kernels" / "configs" / f"{kernel}.yaml").read_text())
    cfg["shape"] = shape
    if kernel == "mla_fwd":
        cfg["params"]["assume_a09_safe"] = False
    relative = f"pallas_kernels/kernels/registry/{kernel}.py"
    candidate = {"id": "test", "kernel": kernel, "source_root": str(source), "source_commit": "local-test",
                 "source_files": {relative: runner.sha256_file(source / relative)}, "config": cfg,
                 "config_sha256": runner.json_sha256(cfg), "expected_jax": "0.8.1"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"candidates": [candidate]}))
    fixture = tmp_path / "fixture"
    environment = {**os.environ, "TPU_OUTPUT_DIR": str(tmp_path), "JAX_PLATFORMS": "cpu"}
    command = [sys.executable, str(Path(runner.__file__)), "prepare", "--manifest", str(manifest),
               "--candidate", "test", "--output", str(fixture)]
    result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    metadata = json.loads((fixture / "fixture.json").read_text())
    inputs = runner.load_tree(metadata["inputs"], fixture)
    reference = runner.load_tree(metadata["reference"], fixture)
    assert len(inputs) == {"gqa_fwd": 3, "mla_fwd": 7, "mla_decode": 4}[kernel]
    assert inputs[0].dtype == ml_dtypes.bfloat16
    assert json.loads((fixture / "status.json").read_text())["status"] == "succeeded"
    assert reference is not None
    output = tmp_path / "cpu_rejected"
    command[2] = "run"
    command[-1] = str(output)
    command += ["--fixture", str(fixture), "--fixture-sha256", runner.sha256_file(fixture / "fixture.json")]
    result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=90)
    assert result.returncode == 1
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "failed" and "single v6e" in status["error"]
    assert not (output / "timing.json").exists()
