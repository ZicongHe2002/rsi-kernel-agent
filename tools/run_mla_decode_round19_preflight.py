from __future__ import annotations
import hashlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/rsi-kernel-agent")
ROUND = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/mla-decode-method1-v4-round19"
PAY = ROUND / "source/payload"
REPORTS = ROUND / "preflight"
REPORTS.mkdir(parents=True, exist_ok=True)
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.chdir(PAY)
sys.path.insert(0, str(PAY))
import tpu_round_runner as runner  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def obj_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def owner(inputs, updated):
    _, new, cache, lengths = map(np.asarray, inputs)
    expected = cache.copy()
    expected[np.arange(len(lengths)), lengths - 1, :new.shape[1]] = new
    np.testing.assert_array_equal(expected.view(np.uint16), np.asarray(updated).view(np.uint16))


def main(candidate_id: str) -> int:
    descriptor = json.loads((PAY / "round.json").read_text())
    candidate = next(c for c in descriptor["candidates"] if c["id"] == candidate_id)
    out = REPORTS / candidate_id
    out.mkdir(parents=True, exist_ok=True)
    fixture_dir = PAY / "fixtures/mla_decode"
    fixture = json.loads((fixture_dir / "fixture.json").read_text())
    fixture_sha = sha(fixture_dir / "fixture.json")
    report = {
        "id": candidate_id,
        "kernel": candidate["kernel"],
        "candidate_hash": obj_sha(candidate),
        "config_sha256": obj_sha(candidate["config"]),
        "fixture_sha256": fixture_sha,
        "tpu_performance": False,
        "status": "running",
    }
    start = time.perf_counter()
    try:
        runner.validate_candidate(candidate)
        jax, kernel, environment = runner.runtime(candidate, cpu=True)
        report["environment"] = environment
        inputs = runner.load_tree(fixture["inputs"], fixture_dir)
        reference = runner.load_tree(fixture["reference"], fixture_dir)

        def fresh(values):
            return jax.block_until_ready(jax.tree.map(lambda a: jax.device_put(np.array(a, copy=True)), values))

        actual = jax.block_until_ready(kernel(*fresh(inputs), interpret_mode=True))
        owner(inputs, actual[1])
        report["numerics"] = runner.compare_outputs(actual, reference, {(1,)})
        if not report["numerics"]["passed"]:
            raise ValueError(report["numerics"])

        boundary = []
        for length in [1, 2, 127, 128, 4095, 4096, 4097, 16384]:
            values = (inputs[0], inputs[1], inputs[2], np.full((len(inputs[3]),), length, np.int32))
            got = jax.block_until_ready(kernel(*fresh(values), interpret_mode=True))
            owner(values, got[1])
            expected = runner.cpu_reference(jax, kernel, fresh(values))
            compare = runner.compare_outputs(got, expected, {(1,)})
            boundary.append({"length": length, "passed": compare["passed"], "cache_bit_exact": True,
                             "max_abs_error": max((leaf.get("max_abs_error", 0.0) for leaf in compare["leaves"]), default=0.0),
                             "failed_elements": sum(leaf.get("failed_elements", 0) for leaf in compare["leaves"])})
            if not compare["passed"]:
                raise ValueError({"length": length, "compare": compare})
        report["boundary"] = {"lengths": [x["length"] for x in boundary], "passed": all(x["passed"] for x in boundary),
                               "cache_bit_exact": all(x["cache_bit_exact"] for x in boundary), "details": boundary}
        report["cache_bit_exact"] = True

        def public_call(*args):
            return kernel(*args, interpret_mode=False)
        compiled = jax.jit(public_call, donate_argnums=(2,))
        lowered = compiled.trace(*fresh(inputs)).lower(lowering_platforms=("tpu",))
        options = runner._hlo_module_api().HloPrintOptions()
        options.print_backend_config = True
        options.print_large_constants = True
        hlo = lowered.compiler_ir("hlo").as_hlo_module().to_string(options)
        stable = lowered.compiler_ir("stablehlo")
        (out / "public.hlo").write_text(hlo)
        (out / "stable.hlo").write_text(str(stable))
        report["hlo"] = runner.public_hlo_report(hlo, "mla_decode")
        report["strict_decode"] = runner.validate_public_decode_hlo(hlo)
        report["hlo_sha256"] = sha(out / "public.hlo")
        report["stable_sha256"] = sha(out / "stable.hlo")
        report["status"] = "passed"
        report["stage"] = "cpu_interpret_and_tpu_lowering"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
    report["seconds"] = time.perf_counter() - start
    write(out / "report.json", report)
    print(json.dumps({k: report.get(k) for k in ["id", "status", "seconds", "cache_bit_exact", "strict_decode", "hlo", "numerics", "boundary", "error"]}, indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))

