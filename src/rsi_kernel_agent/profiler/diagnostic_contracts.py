"""Strict, dependency-free diagnostic payload primitives; hashes are not attestations."""
from hashlib import sha256
import json
import re

from ..contracts import ArtifactRef, ValidationError, canonical_json, validate_record


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def fields(value, names, label='diagnostic'):
    require(type(value) is dict and set(value) == set(names.split()), 'Invalid ' + label + ' fields')


def detached(value):
    return json.loads(canonical_json(value))


def digest(value):
    """sha256(rsi-canonical-json-utf8-v1), not JCS or a raw-file digest."""
    return sha256(canonical_json(value).encode('utf-8')).hexdigest()


def text(value, label='text'):
    require(type(value) is str and bool(value.strip()), 'Nonblank ' + label + ' required')
    return value


def identifier(value):
    require(type(value) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}', value),
            'Invalid diagnostic record ID')
    return value


def strings(value):
    require(type(value) is list and all(type(v) is str and v.strip() for v in value)
            and len(value) == len(set(value)), 'Expected distinct nonblank strings')


def artifact(value):
    fields(value, 'digest size', 'artifact')
    ref = ArtifactRef(**value)
    validate_record(ref)
    return ref


def parse_diagnostic_json(data: bytes) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'Duplicate diagnostic JSON key: ' + key)
            result[key] = value
        return result
    try:
        require(type(data) is bytes, 'Diagnostic JSON requires bytes')
        result = json.loads(data.decode('utf-8-sig'), object_pairs_hook=unique)
        require(type(result) is dict, 'Diagnostic JSON must be an object')
        return detached(result)  # Also rejects NaN, Infinity and overflowed exponents.
    except (UnicodeError, RecursionError) as error:
        raise ValidationError('Malformed diagnostic JSON') from error


def validate_binding_payload(value: dict) -> dict:
    fields(value, 'task_id workload_id context_id parent_id candidate_id candidate_identity '
           'source_ref config_ref build_ref source_bundle_ref case_id specialization_ref input_manifest_ref run_id provenance',
           'diagnostic binding')
    for name in ('task_id', 'workload_id', 'context_id', 'parent_id', 'case_id'):
        identifier(value[name])
    for name in ('candidate_id', 'run_id'):
        if value[name] is not None:
            identifier(value[name])
    require(value['run_id'] is None or value['candidate_id'] is not None, 'Run requires exact candidate')
    fields(value['candidate_identity'], 'source_digest config_digest build_digest', 'candidate identity')
    for name in ('source', 'config', 'build'):
        ref = artifact(value[name + '_ref'])
        require(value['candidate_identity'][name + '_digest'] == ref.digest, 'Diagnostic identity digest differs')
    for name in ('source_bundle_ref', 'specialization_ref', 'input_manifest_ref'):
        if value[name] is not None:
            artifact(value[name])
    require(value['provenance'] in ('real', 'synthetic', 'saved'), 'Invalid diagnostic provenance')
    return detached(value)


def input_descriptors(*values):
    """Merge consistent archived descriptors; aliases cannot shadow known fields."""
    declarations = []
    for value in values:
        for key in ('input_signature', 'input_arrays', 'arrays'):
            if key not in value: continue
            rows = value[key]
            require(type(rows) is list and bool(rows), 'Input descriptors must be a nonempty array')
            normalized = []
            for row in rows:
                require(type(row) is dict, 'Invalid input descriptor')
                text(row.get('name'), 'input name'); text(row.get('dtype'), 'input dtype')
                shape, layout = row.get('shape'), row.get('layout')
                require(type(shape) is list and all(type(n) is int and n >= 0 for n in shape), 'Invalid input shape')
                require(layout is None or type(layout) is str and bool(layout.strip()), 'Invalid input layout')
                item = dict(name=row['name'], shape=shape, dtype=row['dtype'], layout=layout)
                if 'sha256' in row:
                    require(type(row['sha256']) is str and re.fullmatch('[0-9a-f]{64}', row['sha256']), 'Invalid input hash')
                    item['sha256'] = row['sha256']
                if 'storage_dtype' in row: item['storage_dtype'] = text(row['storage_dtype'], 'storage dtype')
                normalized.append(item)
            require(len({r['name'] for r in normalized}) == len(normalized), 'Duplicate input descriptor')
            declarations.append(normalized)
    if not declarations: return []
    merged = detached(declarations[0])
    for rows in declarations[1:]:
        require(len(rows) == len(merged), 'Conflicting input descriptors')
        for old, row in zip(merged, rows):
            for key, item in row.items():
                require(old.get(key) is None or item is None or canonical_json(old[key]) == canonical_json(item),
                        'Conflicting input descriptors: ' + key)
                if item is not None: old[key] = item
    return merged


def validate_scope(value):
    fields(value, 'case_id boundary component input_signature effective_lengths length_basis_refs invocations '
           'included_ops excluded_ops coverage', 'cost scope')
    identifier(value['case_id'])
    text(value['component'], 'component')
    require(value['boundary'] in ('public_call', 'attention_core', 'kernel_unit', 'component'), 'Invalid scope boundary')
    require(type(value['invocations']) is int and value['invocations'] == 1, 'Scope must describe one invocation')
    require(value['coverage'] in ('complete', 'partial', 'unknown'), 'Invalid scope coverage')
    for name in ('included_ops', 'excluded_ops', 'length_basis_refs'):
        strings(value[name])
    require(bool(value['included_ops']), 'Scope requires included operations')
    require(not set(value['included_ops']).intersection(value['excluded_ops']), 'Contradictory scope operations')
    inputs = value['input_signature']
    require(type(inputs) is list and bool(inputs), 'Input signature required')
    names = set()
    for row in inputs:
        fields(row, 'name shape dtype layout', 'input signature')
        text(row['name']); text(row['dtype'])
        require(row['name'] not in names, 'Duplicate input name')
        names.add(row['name'])
        require(type(row['shape']) is list and all(type(n) is int and n >= 0 for n in row['shape']), 'Invalid input shape')
        require(row['layout'] is None or type(row['layout']) is str and row['layout'].strip(), 'Invalid layout')
    lengths = value['effective_lengths']
    require(lengths is None or type(lengths) is list and bool(lengths)
            and all(type(n) is int and n >= 0 for n in lengths) and bool(value['length_basis_refs']),
            'Effective lengths need integer values and evidence')
    require(lengths is not None or not value['length_basis_refs'], 'Unknown lengths cannot have inferred evidence')
    return detached(value)


def scope_digest(scope: dict) -> str:
    return digest(validate_scope(scope))


def validate_compile_context(value):
    fields(value, 'mode compiler target flags basis', 'compile context')
    require(value['mode'] in ('unknown', 'offline_aot', 'runtime_dump'), 'Unknown compile mode')
    fields(value['compiler'], 'jax jaxlib libtpu xla_build', 'compiler')
    fields(value['target'], 'backend topology mesh device_kind', 'compile target')
    fields(value['flags'], 'XLA_FLAGS LIBTPU_INIT_ARGS codegen_flags JAX_ENABLE_X64 JAX_DEFAULT_MATMUL_PRECISION', 'compile flags')
    require(value['target']['backend'] == 'google_tpu', 'Unsupported compile backend')
    require(type(value['basis']) is dict, 'Compile observations need basis mapping')
    for group in ('compiler', 'target', 'flags'):
        for key, item in value[group].items():
            if key == 'backend': continue
            name = group + '.' + key
            if item is not None:
                require(name in value['basis'], 'Observed compile field requires evidence: ' + name)
                basis = value['basis'][name]
                fields(basis, 'artifact_ref path', 'compile basis')
                artifact(basis['artifact_ref'])
                require(type(basis['path']) is list and all(type(p) in (str, int) for p in basis['path']),
                        'Invalid compile evidence path')
    return detached(value)


def validate_compile_payload(value: dict) -> dict:
    fields(value, 'schema_version binding dump_inventory compile_context producer analysis source_link runtime_link issues', 'compile payload')
    require(type(value['schema_version']) is int and value['schema_version'] == 1, 'Unknown compile payload version')
    validate_binding_payload(value['binding']); validate_compile_context(value['compile_context'])
    require(value['source_link']['status'] == 'declared_unverified', 'External dump is not source attestation')
    require(value['runtime_link']['status'] in ('unverified', 'separate_compilation'), 'External dump cannot attest executable')
    return detached(value)


def validate_comparison_payload(value: dict) -> dict:
    fields(value, 'schema_version task_id before_attempt_id after_attempt_id before_payload_ref after_payload_ref '
           'options raw_comparison_ref rows coverage issues', 'comparison payload')
    require(type(value['schema_version']) is int and value['schema_version'] == 1, 'Unknown comparison payload version')
    for name in ('task_id', 'before_attempt_id', 'after_attempt_id'): identifier(value[name])
    for name in ('before_payload_ref', 'after_payload_ref', 'raw_comparison_ref'): artifact(value[name])
    return detached(value)


def validate_bundle_payload(value: dict) -> dict:
    fields(value, 'schema_version binding anchor_parent_id control_runs snapshot record_digests runtime costs llo coverage issues', 'baseline diagnostic')
    require(type(value['schema_version']) is int and value['schema_version'] == 1, 'Unknown diagnostic version')
    validate_binding_payload(value['binding']); identifier(value['anchor_parent_id'])
    return detached(value)
