#!/usr/bin/env python3
"""Freeze CPU evidence or execute one public kernel candidate on a v6e TPU.

The caller owns round ordering, candidate selection and durable downloads. Each
invocation writes a new directory below TPU_OUTPUT_DIR, even when it fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import statistics
import sys
import time
import traceback


KERNELS = {"gqa_fwd", "mla_fwd", "mla_decode", "flex_attention"}
IMPLEMENTATION_PARAMS = {
    "gqa_fwd": {"algorithm"},
    "mla_fwd": {"assume_a09_safe"},
    "mla_decode": {"vmem_limit_bytes"},
    "flex_attention": set(),
}


def json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def output_directory(path, root):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("Output must be an explicit absolute path")
    if not root or not Path(root).is_absolute():
        raise ValueError("TPU_OUTPUT_DIR must be an absolute path")
    path, root = path.resolve(), Path(root).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("Output must be a descendant of TPU_OUTPUT_DIR")
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Preserving existing output: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def semantic_config(config):
    value = json.loads(json.dumps(config))
    if value.get("tolerance") != {"atol": 0.01, "rtol": 0.01}:
        raise ValueError("Fixed tolerance must be atol=rtol=0.01")
    if value.get("devices", {}).get("num_devices") != 1:
        raise ValueError("Only single-device configs are supported")
    kernel = value["kernel"]
    if kernel not in KERNELS:
        raise ValueError(f"Unsupported kernel: {kernel}")
    if value.get("params", {}).get("interpret_mode", False):
        raise ValueError("TPU run cannot use interpret_mode")
    value.pop("name", None)
    value.pop("tiling", None)
    for key in IMPLEMENTATION_PARAMS[kernel]:
        value.get("params", {}).pop(key, None)
    return value


def validate_candidate(candidate):
    if candidate["kernel"] != candidate["config"]["kernel"]:
        raise ValueError("Candidate/config kernel mismatch")
    if candidate["config_sha256"] != json_sha256(candidate["config"]):
        raise ValueError("Config hash mismatch")
    semantic_config(candidate["config"])
    root = Path(candidate["source_root"]).resolve()
    if not candidate.get("source_files") or not candidate.get("source_commit"):
        raise ValueError("Source identities are required")
    for name, expected in candidate["source_files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid source path: {name}")
        if sha256_file(path) != expected:
            raise ValueError(f"Source hash mismatch: {name}")
    return candidate


def save_tree(tree, directory, prefix):
    """Save raw bytes with explicit dtype/shape; no pickle or dtype coercion."""
    import numpy as np
    directory = Path(directory)
    counter = 0
    def encode(value):
        nonlocal counter
        if value is None:
            return {"kind": "none"}
        if isinstance(value, (tuple, list)):
            return {"kind": type(value).__name__, "items": [encode(x) for x in value]}
        if isinstance(value, dict):
            return {"kind": "dict", "items": {str(k): encode(v) for k, v in value.items()}}
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError("Object arrays cannot be frozen")
        filename = f"{prefix}_{counter:03d}.bin"
        counter += 1
        path = directory / filename
        with path.open("xb") as stream:
            array.tofile(stream)
        return {"kind": "array", "file": filename, "dtype": str(array.dtype),
                "dtype_str": array.dtype.str, "shape": list(array.shape),
                "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return encode(tree)


def load_tree(description, directory):
    import ml_dtypes  # Registers BF16 and float8 dtypes with NumPy.
    import numpy as np
    del ml_dtypes
    directory = Path(directory).resolve()
    def decode(item):
        kind = item["kind"]
        if kind == "none":
            return None
        if kind in ("tuple", "list"):
            values = [decode(x) for x in item["items"]]
            return tuple(values) if kind == "tuple" else values
        if kind == "dict":
            return {k: decode(v) for k, v in item["items"].items()}
        if kind != "array":
            raise ValueError(f"Unsupported tree kind: {kind}")
        path = (directory / item["file"]).resolve()
        if not path.is_relative_to(directory):
            raise ValueError("Tensor path escapes fixture")
        if path.stat().st_size != item["size_bytes"] or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Tensor hash mismatch: {path.name}")
        dtype = np.dtype(item["dtype"])
        # Preserve endianness for builtin dtypes; named extended dtypes use their registration.
        if dtype.kind != "V":
            dtype = np.dtype(item["dtype_str"])
        array = np.fromfile(path, dtype=dtype).reshape(item["shape"])
        array.flags.writeable = False
        return array
    return decode(description)


def compare_outputs(actual, expected, exact_paths=frozenset()):
    import numpy as np
    leaves = []
    def visit(a, b, path):
        if isinstance(b, (tuple, list)):
            if type(a) is not type(b) or len(a) != len(b):
                leaves.append({"path": list(path), "passed": False, "reason": "tree mismatch"})
                return
            for i, (av, bv) in enumerate(zip(a, b)):
                visit(av, bv, (*path, i))
            return
        if b is None:
            leaves.append({"path": list(path), "passed": a is None})
            return
        a, b = np.asarray(a), np.asarray(b)
        exact = path in exact_paths
        entry = {"path": list(path), "exact": exact, "shape": list(a.shape), "dtype": str(a.dtype)}
        if a.shape != b.shape or a.dtype != b.dtype:
            leaves.append({**entry, "passed": False, "reason": "shape/dtype mismatch"})
            return
        count, max_abs, max_rel = 0, 0.0, 0.0
        af, bf = a.reshape(-1), b.reshape(-1)
        for start in range(0, a.size, 1_000_000):
            aa, bb = af[start:start + 1_000_000], bf[start:start + 1_000_000]
            aa, bb = aa.astype(np.float64), bb.astype(np.float64)
            finite = np.isfinite(aa) & np.isfinite(bb)
            difference = np.abs(aa - bb)
            valid = finite & ((aa == bb) if exact else (difference <= 0.01 + 0.01 * np.abs(bb)))
            count += int(np.count_nonzero(~valid))
            if np.any(finite):
                max_abs = max(max_abs, float(np.max(difference[finite], initial=0)))
                relative = difference[finite] / np.maximum(np.abs(bb[finite]), 1e-30)
                max_rel = max(max_rel, float(np.max(relative, initial=0)))
        leaves.append({**entry, "passed": count == 0, "failed_elements": count,
                       "max_abs_error": max_abs, "max_relative_error": max_rel})
    visit(actual, expected, ())
    return {"passed": bool(leaves) and all(x["passed"] for x in leaves),
            "atol": 0.01, "rtol": 0.01, "leaves": leaves}


class Record:
    def __init__(self, output, identity):
        self.output = output
        self.status = {**identity, "status": "running", "stage": "starting", "started_unix": time.time()}
        write_json(output / "status.json", self.status)

    def stage(self, name):
        self.status.update(stage=name, updated_unix=time.time())
        write_json(self.output / "status.json", self.status)


def portable_dump_name(name):
    """Keep ordinary dump paths and give nonportable compiler names stable aliases."""
    parts = name.split("/")
    if (parts[0] not in {"dump_hlo", "dump_mosaic", "dump_jf"} or len(parts) < 2
            or "\\" in name or any(x in ("", ".", "..") for x in parts)):
        raise ValueError("Invalid compiler dump path")
    if any(re.search(r'[<>:"|?*\x00-\x1f\x7f]|[ .]$', x) or
           re.match(r'(?i)^(con|prn|aux|nul|com[0-9鹿虏鲁]|lpt[0-9鹿虏鲁])(?:\.|$)', x) for x in parts):
        return parts[0] + "/encoded-" + hashlib.sha256(name.encode()).hexdigest()
    return name


def prepare_dump_names(output):
    aliases = {}
    for folder in ("dump_hlo", "dump_mosaic", "dump_jf"):
        root = output / folder
        if root.is_symlink():
            raise ValueError("Symlink in compiler dumps")
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise ValueError("Symlink in compiler dumps")
            if not path.is_file():
                continue
            original = path.relative_to(output).as_posix()
            alias = portable_dump_name(original)
            if alias != original:
                target = output / alias
                if target.exists() or target.is_symlink():
                    raise FileExistsError("Compiler dump alias collision")
                path.rename(target)
                aliases[alias] = original
    if aliases:
        write_json(output / "dump_names.json", aliases)


def record_operation(output, identity, operation):
    record = Record(output, identity)
    code = 1
    try:
        operation(record)
        record.status["status"] = "succeeded"
        code = 0
    except BaseException as error:
        record.status.update(status="failed", error_type=type(error).__name__, error=str(error))
        (output / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(traceback.format_exc(), file=sys.stderr, flush=True)
    finally:
        record.status["finished_unix"] = time.time()
        write_json(output / "status.json", record.status)
        prepare_dump_names(output)
        inventory = {}
        for path in sorted(output.rglob("*")):
            if path.is_file() and path.name != "artifacts.json":
                inventory[path.relative_to(output).as_posix()] = {
                    "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        write_json(output / "artifacts.json", inventory)
    return code


def measure_windows(call, fresh_inputs, synchronize, checkpoint=None):
    result = {"measurement_kind": "synchronous_host_latency", "windows": [],
              "device_latency_ns": None, "hardware_counters": None,
              "unavailable_reason": "Host timer is not a device program timer; inspect saved XPlane separately."}
    for window_index in range(3):
        for _ in range(5):
            synchronize(call(*fresh_inputs()))
        samples = []
        window = {"index": window_index, "warmups": 5, "samples_ns": samples}
        result["windows"].append(window)
        for _ in range(20):
            inputs = fresh_inputs()
            start = time.perf_counter_ns()
            output = call(*inputs)
            synchronize(output)
            samples.append(time.perf_counter_ns() - start)
            window["median_ns"] = statistics.median(samples)
            if checkpoint:
                checkpoint(result)
    result["median_ns"] = statistics.median(x for w in result["windows"] for x in w["samples_ns"])
    return result


def validate_device_identity(backend, devices, process_count):
    if (backend != "tpu" or len(devices) != 1 or process_count != 1 or
            devices[0]["platform"] != "tpu" or
            devices[0]["device_kind"].lower() not in ("tpu v6e", "tpu v6 lite")):
        raise RuntimeError(f"A single v6e TPU and process with TPU default backend are required: {devices}")


def runtime(candidate, *, cpu):
    sys.path.insert(0, str(Path(candidate["source_root"]).resolve()))
    if cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jaxlib
    if jax.__version__ != candidate["expected_jax"] or jaxlib.__version__ != candidate["expected_jax"]:
        raise RuntimeError(f"JAX/jaxlib mismatch: {jax.__version__}/{jaxlib.__version__}; expected {candidate['expected_jax']}")
    from pallas_kernels.kernels.config_loader import KernelSpec
    from pallas_kernels.kernels.registry import get_kernel
    kernel = get_kernel(candidate["kernel"], KernelSpec(**candidate["config"]))
    identities = {"python": platform.python_version(), "jax": jax.__version__, "jaxlib": jaxlib.__version__,
                  "packages": {}, "default_backend": jax.default_backend(), "devices": []}
    for name in ("numpy", "ml_dtypes", "libtpu", "pallas-kernels", "pallasforge"):
        try:
            identities["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            identities["packages"][name] = None
    devices = jax.devices()
    identities["process_count"] = jax.process_count()
    identities["devices"] = [{"id": d.id, "platform": d.platform, "device_kind": d.device_kind,
                               "process_index": d.process_index} for d in devices]
    if not cpu:
        validate_device_identity(jax.default_backend(), identities["devices"], jax.process_count())
    return jax, kernel, identities


def cpu_reference(jax, kernel, inputs):
    if kernel.name != "flex_attention":
        return jax.block_until_ready(kernel.reference_functions()[0](*inputs))
    # Serial head reference bounds temporary logits to one [S,S] matrix.
    import jax.numpy as jnp
    from jax_ops.flex_attention import flex_attention_reference
    q, k, v = inputs
    batch, heads = q.shape[:2]
    group = heads // k.shape[1]
    def head(index):
        b, h = index // heads, index % heads
        return flex_attention_reference(
            q[b, h][None, None], k[b, h // group][None, None], v[b, h // group][None, None],
            causal=bool(kernel.config.params.get("causal", False)),
            sm_scale=kernel.config.params.get("sm_scale"))[0, 0]
    return jax.block_until_ready(jax.jit(lambda: jax.lax.map(head, jnp.arange(batch * heads)))().reshape(q.shape))


def check_a09(jax, kernel, inputs):
    if kernel.name != "mla_fwd" or not kernel.config.params.get("assume_a09_safe", False):
        return {"required": False}
    import jax.numpy as jnp
    import numpy as np
    from pallas_kernels.kernels.mla_fwd import _mla_logit_bound, default_scale
    q, kv, qpe, kpe, wq, wk, wv = inputs
    scale = default_scale(wq.shape[-1], qpe.shape[-1])
    max_bound = 0.0
    max_conservative_bound = 0.0
    all_safe = True
    ranks = {"q": int(kernel.config.tiling["block_rq"]), "kv": int(kernel.config.tiling["block_rkv"])}
    def projection(value, weight, tile):
        if tile <= 0 or value.shape[-1] % tile:
            raise ValueError("A09 projection rank must be divisible by its tile")
        projected = jnp.zeros((*value.shape[:-1], weight.shape[-1]), jnp.float32)
        for start in range(0, value.shape[-1], tile):
            projected = projected + jnp.einsum(
                "bsr,rd->bsd", value[..., start:start + tile], weight[start:start + tile],
                preferred_element_type=jnp.float32)
        # Absolute-product bound avoids assuming CPU and TPU reduction orders agree.
        absolute = jnp.einsum("bsr,rd->bsd", jnp.abs(value), jnp.abs(weight),
                              preferred_element_type=jnp.float32)
        rounding_steps = 2 * value.shape[-1] + value.shape[-1] // tile + 8
        gamma = rounding_steps * 2.0**-24 / (1 - rounding_steps * 2.0**-24)
        upper = np.asarray(absolute, dtype=np.float64) * ((1 + gamma) / (1 - gamma)) * (1 + 2.0**-8)
        return projected.astype(value.dtype), upper
    # Same rank-tile FP32 accumulation and BF16 boundary as the source kernel.
    for h in range(wq.shape[0]):
        qp, qupper = projection(q, wq[h], ranks["q"])
        kp, kupper = projection(kv, wk[h], ranks["kv"])
        vp, vupper = projection(kv, wv[h], ranks["kv"])
        qnorm = jnp.sqrt(jnp.sum(qp.astype(jnp.float32) ** 2, -1) + jnp.sum(qpe[:, h].astype(jnp.float32) ** 2, -1))
        knorm = jnp.sqrt(jnp.max(jnp.sum(kp.astype(jnp.float32) ** 2, -1) + jnp.sum(kpe.astype(jnp.float32) ** 2, -1), axis=-1, keepdims=True))
        safe, shift = _mla_logit_bound(qnorm, knorm, sm_scale=scale)
        safe = bool(np.asarray(safe)) and bool(np.all(np.isfinite(np.asarray(vp))))
        q_bound = np.sqrt(np.sum(qupper**2, -1) + np.sum(np.asarray(qpe[:, h], dtype=np.float64)**2, -1))
        k_bound = np.sqrt(np.max(np.sum(kupper**2, -1) + np.sum(np.asarray(kpe, dtype=np.float64)**2, -1), axis=-1, keepdims=True))
        gamma = 192 * 2.0**-24 / (1 - 192 * 2.0**-24)
        conservative = abs(scale) * q_bound * k_bound * (1 + 8 * gamma) + 2.0**-16
        safe = safe and bool(np.all(np.isfinite(conservative) & (2 * conservative <= 80)))
        safe = safe and bool(np.all(np.isfinite(vupper) & (vupper < float(jnp.finfo(q.dtype).max))))
        all_safe = all_safe and safe
        bound = np.asarray(shift) / np.log2(np.e)
        if np.all(np.isfinite(bound)):
            max_bound = max(max_bound, float(bound.max()))
        if np.all(np.isfinite(conservative)):
            max_conservative_bound = max(max_conservative_bound, float(conservative.max()))
    return {"required": True, "passed": all_safe, "max_logit_bound": max_bound,
            "max_conservative_logit_bound": max_conservative_bound, "projection_rank_tiles": ranks,
            "projection_model": "rank-tiled FP32 accumulation then BF16; absolute-product rounding bound also required",
            "condition": "post-BF16 projection, finite values, finite 2*bound <= 80"}


def public_hlo_report(hlo, kernel):
    from collections import Counter
    counts = Counter()
    mosaic_calls = 0
    for line in hlo.splitlines():
        if not re.match(r"^\s+(?:ROOT\s+)?[\w.%\-]+\s*=", line):
            continue
        match = re.search(r"=\s+.+?\s+([a-z][a-z0-9-]*)\(", line)
        if match:
            counts[match[1]] += 1
            if match[1] == "custom-call" and 'custom_call_target="tpu_custom_call"' in line:
                mosaic_calls += 1
    expected = 2 if kernel == "mla_decode" else 1
    return {"opcodes": dict(counts), "mosaic_custom_calls": mosaic_calls,
            "expected_custom_calls": expected, "call_count_matches": mosaic_calls == expected}


def validate_public_decode_hlo(hlo):
    """Audit all public HLO operations and expand pure call wrappers from ENTRY."""
    import base64
    from jaxlib import _jax
    # Canonical printing expands callee bodies inline and can duplicate their text.
    # Named references retain the actual graph, including repeated invocations.
    options = _jax.HloPrintOptions()
    options.print_backend_config = True
    normalized = _jax.hlo_module_from_text(hlo).to_string(options)
    allowed = {"parameter", "custom-call", "get-tuple-element", "tuple", "call"}
    computations = {}
    current = entry = None
    for line in normalized.splitlines():
        if line.endswith("{") and not line.startswith(" "):
            header = re.match(r"^(ENTRY\s+)?%?([\w.\-]+)(?:\s|\()", line)
            if not header:
                raise ValueError("Cannot classify public HLO computation")
            current = header[2]
            computations[current] = {"calls": [], "mosaic": 0, "parameters": []}
            if header[1]:
                if entry is not None:
                    raise ValueError("Public HLO contains multiple ENTRY computations")
                entry = current
            continue
        if line == "}":
            current = None
            continue
        if not re.match(r"^\s+(?:ROOT\s+)?[\w.%\-]+\s*=", line):
            continue
        if current is None:
            raise ValueError("Instruction is outside an HLO computation")
        match = re.search(r"=\s+.+?\s+([a-z][a-z0-9-]*)\(", line)
        if match is None:
            raise ValueError("Cannot classify public HLO instruction")
        opcode = match[1]
        if opcode not in allowed:
            raise ValueError(f"MLA decode operation outside Mosaic: {opcode}: {line[:250]}")
        interface, separator, backend = line.partition("backend_config=")
        if re.search(r"\b[A-Za-z][A-Za-z0-9_]*\[\]", interface):
            raise ValueError("MLA decode HLO interfaces must not contain rank-zero arrays")
        computation = computations[current]
        if opcode == "parameter":
            computation["parameters"].append(int(re.search(r"parameter\((\d+)\)", line)[1]))
        elif opcode == "call":
            callee = re.search(r"\bto_apply=%?([\w.\-]+)", line)
            if callee is None:
                raise ValueError("Public HLO call has no explicit callee")
            computation["calls"].append(callee[1])
        elif opcode == "custom-call":
            if 'custom_call_target="tpu_custom_call"' not in interface or not separator:
                raise ValueError("MLA decode requires Mosaic custom calls")
            config = json.JSONDecoder().raw_decode(backend)[0]
            body = base64.b64decode(config["custom_call_config"]["body"], validate=True)
            if not body.startswith(b"ML\xefR") or b"stable_mosaic" not in body:
                raise ValueError("MLA decode custom call is missing stable Mosaic bytecode")
            computation["mosaic"] += 1
    if entry is None or sorted(computations[entry]["parameters"]) != [0, 1, 2, 3]:
        raise ValueError("Public MLA decode ENTRY must have exactly four parameters")
    def expand(name, active):
        if name in active or name not in computations:
            raise ValueError("Invalid or recursive public HLO call graph")
        node = computations[name]
        mosaic, wrappers = node["mosaic"], len(node["calls"])
        for callee in node["calls"]:
            child_mosaic, child_wrappers = expand(callee, active | {name})
            mosaic += child_mosaic
            wrappers += child_wrappers
        return mosaic, wrappers
    mosaic, wrappers = expand(entry, set())
    if mosaic != 2:
        raise ValueError(f"Public MLA decode expanded Mosaic count {mosaic}; expected 2")
    return {"expanded_mosaic_custom_calls": mosaic, "entry_parameters": 4,
            "wrapper_calls": wrappers, "all_operations_checked": True,
            "validation_scope": "complete public HLO including every computation and ENTRY call graph"}


def device_window(report):
    rows = [row for row in report.get("groups", []) if row["kind"] == "program"]
    unavailable = {"qualified": False, "samples_ps": None,
                   "reason": "Need one program group with 20 explicit unique steps and no parser errors"}
    if report.get("errors") or len(rows) != 1:
        return unavailable
    samples = rows[0]["samples"]
    invalid = sum(type(sample.get("step_num")) is not int for sample in samples)
    if invalid:
        return {**unavailable, "missing_step_count": invalid,
                "reason": f"{invalid}/{len(samples)} device samples lack an integer step_num"}
    by_step = {sample["step_num"]: sample["duration_ps"] for sample in samples}
    if len(samples) != 20 or set(by_step) != set(range(20)) or any(
            type(value) not in (int, float) or not 0 < value < float("inf") for value in by_step.values()):
        return unavailable
    values = [by_step[i] for i in range(20)]
    return {"qualified": True, "samples_ps": values, "median_us": statistics.median(values) / 1e6}


def capture_profiles(jax, executable, fresh_inputs, candidate, device, output):
    import importlib.util
    profile = {"captured": False, "qualified": False, "windows": [], "xplane_files": [],
               "time_source": "TPU XPlane device_duration_ps", "hardware_counters": None}
    parser_path = Path(candidate["source_root"]) / "tools" / "tpu_duration_profile.py"
    parser = None
    if parser_path.is_file():
        spec = importlib.util.spec_from_file_location("candidate_tpu_duration_profile", parser_path)
        parser = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parser)
    for index in range(3):
        directory = output / "profile" / f"window_{index}"
        directory.mkdir(parents=True)
        window = {"index": index, "warmups": 5, "qualified": False,
                  "step_mapping": [{"step_num": step, "global_sample_index": index * 20 + step} for step in range(20)]}
        profile["windows"].append(window)
        try:
            for _ in range(5):
                jax.block_until_ready(executable(*fresh_inputs()))
            # Each trace has unique step_num 0..19; window + step identifies all 60 samples.
            with jax.profiler.trace(str(directory), create_perfetto_link=False):
                for step in range(20):
                    values = fresh_inputs()
                    with jax.profiler.StepTraceAnnotation("public_call", step_num=step):
                        jax.block_until_ready(executable(*values))
            if parser is None:
                raise RuntimeError("Source bundle has no tools/tpu_duration_profile.py")
            report = parser.read_profile(directory, calls=20, device_ids=[device.id], program_name="public_call")
            write_json(directory / "duration.json", report)
            window.update(device_window(report))
        except Exception:
            window["error"] = traceback.format_exc()
        write_json(output / "profile_status.json", profile)
    profile["xplane_files"] = [p.relative_to(output).as_posix() for p in output.rglob("*.xplane.pb")]
    profile["captured"] = len(profile["xplane_files"]) == 3
    profile["qualified"] = profile["captured"] and all(w["qualified"] for w in profile["windows"])
    if profile["qualified"]:
        profile["median_us"] = statistics.median(value for window in profile["windows"] for value in window["samples_ps"]) / 1e6
    write_json(output / "profile_status.json", profile)
    return profile


def prepare(candidate, output, record):
    record.stage("cpu_runtime")
    jax, kernel, identities = runtime(candidate, cpu=True)
    write_json(output / "environment.json", identities)
    record.stage("freeze_inputs")
    with jax.default_device(jax.devices("cpu")[0]):
        rng = jax.random.key(candidate["config"]["seed"])
        inputs = kernel.make_public_inputs(rng) if kernel.name == "gqa_fwd" else kernel.make_inputs(rng)[0]
        jax.block_until_ready(inputs)
        description = save_tree(inputs, output, "inputs")
        write_json(output / "inputs.json", description)
        a09 = check_a09(jax, kernel, inputs)
        write_json(output / "a09.json", a09)
        if a09.get("passed") is False:
            raise ValueError("Frozen inputs do not satisfy A09 fixed-shift contract")
        record.stage("cpu_reference")
        reference = cpu_reference(jax, kernel, inputs)
        reference_description = save_tree(reference, output, "reference")
        write_json(output / "reference.json", reference_description)
    fixture = {"schema_version": 1, "kernel": kernel.name, "candidate": candidate,
               "semantic_config": semantic_config(candidate["config"]),
               "environment": identities, "inputs": description, "reference": reference_description,
               "a09": a09}
    write_json(output / "fixture.json", fixture)
    record.stage("prepared")


def configure_dumps(output):
    effective = {}
    for key, flags in {
        "XLA_FLAGS": ["--xla_dump_hlo_as_text", f"--xla_dump_to={output / 'dump_hlo'}"],
        "LIBTPU_INIT_ARGS": [f"--xla_mosaic_dump_to={output / 'dump_mosaic'}", f"--xla_jf_dump_to={output / 'dump_jf'}/"],
    }.items():
        incoming = os.environ.get(key, "")
        # Explicitly reject competing dump destinations rather than losing evidence.
        for token in incoming.split():
            if any(token.startswith(flag.split("=", 1)[0] + "=") for flag in flags if "=" in flag):
                raise ValueError(f"Competing compiler dump flag in {key}: {token}")
        os.environ[key] = " ".join([incoming, *flags]).strip()
        effective[key] = {"incoming": incoming, "effective": os.environ[key]}
    write_json(output / "compiler_environment.json", effective)


def execute(candidate, fixture_dir, fixture_sha256, output, record):
    record.stage("fixture_verification")
    fixture_path = fixture_dir / "fixture.json"
    if sha256_file(fixture_path) != fixture_sha256:
        raise ValueError("Fixture manifest hash mismatch")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    if fixture["semantic_config"] != semantic_config(candidate["config"]):
        raise ValueError("Candidate changes frozen shape, dtype, seed, semantics or tolerance")
    inputs = load_tree(fixture["inputs"], fixture_dir)
    reference = load_tree(fixture["reference"], fixture_dir)
    write_json(output / "fixture_identity.json", {"path": str(fixture_path), "sha256": fixture_sha256,
                                                 "inputs": fixture["inputs"], "reference": fixture["reference"]})
    configure_dumps(output)
    record.stage("tpu_runtime")
    jax, kernel, identities = runtime(candidate, cpu=False)
    write_json(output / "environment.json", identities)
    with jax.default_device(jax.devices("cpu")[0]):
        cpu_inputs = jax.tree.map(lambda a: jax.device_put(a, jax.devices("cpu")[0]), inputs)
        a09 = check_a09(jax, kernel, cpu_inputs)
        write_json(output / "a09.json", a09)
        if a09.get("passed") is False:
            raise ValueError("Frozen inputs do not satisfy A09 fixed-shift contract")
    del cpu_inputs
    device = jax.devices("tpu")[0]
    def fresh_inputs():
        # A new host copy prevents donation from aliasing the immutable fixture.
        import numpy as np
        values = jax.tree.map(lambda x: jax.device_put(np.array(x, copy=True), device), inputs)
        return jax.block_until_ready(values)
    def public_call(*args):
        return kernel(*args, interpret_mode=False)
    record.stage("compile_public_call")
    # Donate the whole cache through the outer public-call JIT as well.
    donated = (2,) if kernel.name == "mla_decode" and len(inputs) == 4 else ()
    compiled_call = jax.jit(public_call, donate_argnums=donated)
    lowered = compiled_call.lower(*fresh_inputs())
    from jaxlib import _jax
    options = _jax.HloPrintOptions()
    options.print_backend_config = True
    options.print_large_constants = True
    hlo = lowered.compiler_ir("hlo").as_hlo_module().to_string(options)
    (output / "public_before_opt.hlo").write_text(hlo, encoding="utf-8")
    hlo_report = public_hlo_report(hlo, kernel.name)
    hlo_report["cache_donation_argnums"] = list(donated)
    write_json(output / "public_hlo_report.json", hlo_report)
    if kernel.name == "mla_decode" and candidate["config"]["params"]["algorithm"] == "contiguous":
        hlo_report["strict_decode_validation"] = validate_public_decode_hlo(hlo)
        write_json(output / "public_hlo_report.json", hlo_report)
    executable = lowered.compile()
    (output / "public_optimized.hlo").write_text(executable.as_text(), encoding="utf-8")
    record.stage("correctness")
    actual = jax.block_until_ready(executable(*fresh_inputs()))
    actual_description = save_tree(actual, output, "actual")
    write_json(output / "actual.json", actual_description)
    exact = {(1,)} if kernel.name == "mla_decode" and len(inputs) == 4 else set()
    comparison = compare_outputs(actual, reference, exact_paths=exact)
    write_json(output / "correctness.json", comparison)
    del actual, reference
    if not comparison["passed"]:
        raise ValueError("Correctness failed; timing was not run")
    record.stage("timing")
    timing = measure_windows(executable, fresh_inputs, jax.block_until_ready,
                             checkpoint=lambda result: write_json(output / "timing.json", result))
    write_json(output / "timing.json", timing)
    record.stage("profile")
    profile = capture_profiles(jax, executable, fresh_inputs, candidate, device, output)
    record.status["performance_qualified"] = profile["qualified"]
    record.status["device_windows_qualified"] = sum(w["qualified"] for w in profile["windows"])
    if profile["qualified"]:
        record.status["device_median_us"] = profile["median_us"]
    else:
        record.status["profile_issues"] = [w.get("reason", "trace or parser failure")
                                           for w in profile["windows"] if not w["qualified"]]
    record.stage("complete")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--fixture-sha256")
    args = parser.parse_args(argv)
    output = output_directory(args.output, os.environ.get("TPU_OUTPUT_DIR"))
    def operation(record):
        record.stage("manifest_verification")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        matches = [c for c in manifest["candidates"] if c["id"] == args.candidate]
        if len(matches) != 1:
            raise ValueError("Candidate must occur exactly once in manifest")
        candidate = validate_candidate(matches[0])
        write_json(output / "candidate.json", candidate)
        write_json(output / "round_manifest.json", manifest)
        if args.mode == "prepare":
            prepare(candidate, output, record)
        else:
            if args.fixture is None or not args.fixture.is_absolute() or not args.fixture_sha256:
                raise ValueError("run requires an absolute --fixture and --fixture-sha256")
            execute(candidate, args.fixture, args.fixture_sha256, output, record)
    return record_operation(output, {"mode": args.mode, "candidate_id": args.candidate}, operation)


if __name__ == "__main__":
    raise SystemExit(main())
