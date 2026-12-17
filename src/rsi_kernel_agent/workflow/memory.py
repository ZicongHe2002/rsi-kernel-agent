"""Opt-in complete Kernel Memory snapshots. No scheduling or experimental writes."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys
import time
import uuid

from ..memory_projection import (ADAPTER_VERSION, KM_REVISION, KM_SCHEMA_SHA256, MemoryProjection,
    MemoryProjectionError, _canonical_order, _kernel_memory_call, _public_runs, coverage, detached, digest, json_bytes,
    load_kernel_memory, merge_memory, require, safe_path, strict_json, validate_projection_index)


def _read(path):
    return strict_json(safe_path(path).read_bytes())


def _managed_root(root):
    root = safe_path(root)
    if root.exists():
        require(root.is_dir(), 'View root must be a directory', 'UNSAFE_PATH')
        allowed = {'current.json', 'generations', 'publish.lock'}
        require(all(p.name in allowed or p.name.startswith('.current-') and p.name.endswith('.tmp') for p in root.iterdir()),
                'View root has foreign files', 'UNMANAGED_OUTPUT')
        for p in root.rglob('*'): safe_path(p)
        generations = root / 'generations'
        if generations.exists():
            require(generations.is_dir(), 'Generations must be a directory')
            for child in generations.iterdir():
                if child.name.startswith('.staging-') and not child.exists():
                    continue  # A normal publisher may have atomically renamed this staging tree.
                directory = child.is_dir()
                if child.name.startswith('.staging-') and not directory and not child.exists():
                    continue
                require(directory and (child.name.startswith('.staging-') or
                        len(child.name) == 66 and child.name.startswith('g-') and all(c in '0123456789abcdef' for c in child.name[2:])),
                        'Unmanaged generation', 'UNMANAGED_OUTPUT')
    return root


def _validate_links(document, index, documents):
    """Use the public builder's returned refs, never reimplement its private hashes."""
    public = dict(_public_runs(document))
    expected = {}
    for path, config in documents.items():
        if config.get('document_type') != 'config': continue
        directory = path.rsplit('/', 1)[0]
        method = documents[directory.rsplit('/', 1)[0] + '/method_summary.json']
        attempts = documents[directory + '/trajectory/attempt.json']['attempts']
        results = {r['run_ref']: r for r in documents[directory + '/trajectory/result.json']['runs']}
        for attempt in attempts:
            for run in attempt['runs']:
                key = (config['kernel_id'], method['algorithm_id'], config['shape_id'], attempt['attempt_id'], run['run_id'])
                require(key not in expected, 'Duplicate generated run')
                expected[key] = {'run_ref': run['run_ref'], 'subject_ref': attempt['subject_ref'],
                                 'source_config_ref': attempt['source_config_ref'],
                                 'public_path': directory + '/trajectory/result.json', 'output': results[run['run_ref']]}
    require(set(expected) == set(public), 'Generated coverage differs from full input')
    covered = set()
    for row in index['rows']:
        if row['projection_status'] == 'unprojected':
            row.update(run_ref=None, subject_ref=None, source_config_ref=None)
            row.pop('public_path', None)
            continue
        key = tuple(row[k] for k in ('kernel_id', 'algorithm_id', 'shape_id', 'attempt_id', 'run_id'))
        require(key in expected and key not in covered and row['result'] == public[key]['result'],
                'Projection rows disagree with full public input')
        covered.add(key)
        row.update({k: v for k, v in expected[key].items() if k != 'output'})
    require(covered == set(public), 'Missing public provenance row')


def read_generation(root: Path, generation_id=None):
    """Verify one immutable generation; no filesystem writes or live RSI lookups."""
    root = _managed_root(root)
    current = _read(root / 'current.json') if generation_id is None and (root / 'current.json').exists() else None
    if generation_id is None:
        if current is None: return None
        generation_id = current['generation_id']
    require(type(generation_id) is str and len(generation_id) == 66 and generation_id.startswith('g-')
            and all(c in '0123456789abcdef' for c in generation_id[2:]), 'Invalid generation ID')
    base = root / 'generations' / generation_id
    require(base.is_dir() and {p.name for p in base.iterdir()} == {'input.json', 'projection.json', 'memory'},
            'Incomplete/unmanaged generation', 'INVALID_GENERATION')
    raw_index = (base / 'projection.json').read_bytes()
    index, data = strict_json(raw_index), _read(base / 'input.json')
    require(index.get('format') == 'rsi-kernel-memory-projection' and index.get('schema_version') == 1
            and index.get('adapter_version') == ADAPTER_VERSION and index.get('kernel_memory_revision') == KM_REVISION
            and index.get('input_schema_digest') == KM_SCHEMA_SHA256 and index.get('output_version') == '2.0.0',
            'Unknown projection version', 'INVALID_GENERATION')
    require('g-' + digest(index) == generation_id and sha256((base / 'input.json').read_bytes()).hexdigest() == index['input_sha256'],
            'Generation digest mismatch', 'INVALID_GENERATION')
    if current and current['generation_id'] == generation_id:
        require(set(current) == {'revision', 'generation_id', 'projection_sha256'} and type(current['revision']) is int
                and current['revision'] > 0 and current['projection_sha256'] == sha256(raw_index).hexdigest(),
                'Current pointer digest/revision mismatch', 'INVALID_GENERATION')
    km, output, _ = load_kernel_memory()
    require(_kernel_memory_call(output.verify_output_memory, base / 'memory')['ok'], 'Public output is corrupt', 'INVALID_GENERATION')
    manifest = _read(base / 'memory' / 'manifest.json')
    require(manifest['content_hash'] == index['output_content_hash'], 'Public output differs from projection')
    docs = _kernel_memory_call(km.build_memory_input_documents, data)
    require(set(docs) == set(manifest['files']), 'Public file coverage differs from input')
    for path, expected in docs.items():
        require(_read(base / 'memory' / path) == expected, 'Public document differs from full input')
    expected = detached(index)
    _validate_links(data, expected, docs)
    require(expected['rows'] == index['rows'] and coverage(index['rows']) == index['coverage'], 'Projection links/coverage mismatch')
    validate_projection_index(index)
    return {'generation_id': generation_id, 'current': current, 'input': data, 'projection': index, 'manifest': manifest}


@contextmanager
def _publish_lock(root):
    # Persistent inode: unlinking lock files can permit concurrent lock owners.
    with (root / 'publish.lock').open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'\0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise MemoryProjectionError('PUBLISH_BUSY', 'Another publisher holds the view lock') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt': msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _write_new(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _replace_pointer(temporary, target):
    deadline = time.monotonic() + 2.0
    while True:
        try:
            os.replace(temporary, target)
            return
        except PermissionError as exc:
            if os.name != 'nt' or getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise
            if time.monotonic() >= deadline:
                raise MemoryProjectionError('POINTER_BUSY', 'A reader holds current.json; retry the same expected revision') from exc
            time.sleep(0.02)


def _content(index):
    return {k: v for k, v in index.items() if k not in ('previous_generation', 'input_sha256', 'output_content_hash')}


def publish_memory(projection: MemoryProjection, output_root: Path, *, expect_revision: int, dry_run=False) -> dict:
    require(type(expect_revision) is int and expect_revision >= 0 and type(dry_run) is bool, 'Invalid revision/dry-run')
    root = _managed_root(output_root)
    prior = read_generation(root)
    revision = prior['current']['revision'] if prior else 0
    require(revision == expect_revision, 'View changed; reread and merge', 'REVISION_CONFLICT')
    merged = merge_memory(prior['input'] if prior else None, prior['projection'] if prior else None, projection)
    data, index = merged.input, merged.projection
    require(data['kernels'], 'No publicly representable results; RSI history is unchanged', 'NO_EXPORTABLE_RESULTS')
    km, output, _ = load_kernel_memory()
    docs = _kernel_memory_call(km.build_memory_input_documents, data)
    _validate_links(data, index, docs)
    if prior and data == prior['input'] and _content(index) == _content(prior['projection']):
        return {'written': False, 'revision': revision, 'generation_id': prior['generation_id'],
                'counts': prior['manifest']['counts'], 'coverage': index['coverage']}
    counts = {'kernels': len(data['kernels']), 'algorithms': sum(len(k['algorithms']) for k in data['kernels']),
              'shapes': sum(len(a['shapes']) for k in data['kernels'] for a in k['algorithms']),
              'runs': len(list(_public_runs(data)))}
    if dry_run:
        return {'written': False, 'revision': revision, 'generation_id': None, 'counts': counts, 'coverage': index['coverage']}
    root.mkdir(parents=True, exist_ok=True)
    _managed_root(root)
    with _publish_lock(root):
        actual = _read(root / 'current.json') if (root / 'current.json').exists() else None
        require(actual == (prior['current'] if prior else None), 'View changed; reread and merge', 'REVISION_CONFLICT')
        generations = root / 'generations'
        generations.mkdir(exist_ok=True)
        staging = generations / ('.staging-' + uuid.uuid4().hex)
        staging.mkdir()
        _write_new(staging / 'input.json', json_bytes(data))
        _kernel_memory_call(km.import_memory_input, staging / 'input.json', staging / 'memory')
        verified = _kernel_memory_call(output.verify_output_memory, staging / 'memory')
        require(verified['ok'], 'Generated output failed verification')
        index.update(previous_generation=prior['generation_id'] if prior else None,
                     input_sha256=sha256((staging / 'input.json').read_bytes()).hexdigest(), output_content_hash=verified['content_hash'])
        _canonical_order(data, index)
        index_raw = json_bytes(index)
        gid = 'g-' + digest(index)
        _write_new(staging / 'projection.json', index_raw)
        target = generations / gid
        if target.exists():
            # Recovery after a prior interruption can reuse only identical complete bytes.
            old = read_generation(root, gid)
            require(old['input'] == data and old['projection'] == index, 'Generation ID conflict')
            import shutil
            # Only this invocation's private staging tree, never a prior failed one.
            for path in staging.rglob('*'): safe_path(path)
            shutil.rmtree(staging)
        else:
            os.replace(staging, target)
        # Validate the same complete generation the history reader will consume before
        # exposing it. A failure here never invalidates the old current pointer.
        read_generation(root, gid)
        pointer = {'revision': revision + 1, 'generation_id': gid, 'projection_sha256': sha256(index_raw).hexdigest()}
        temporary = root / ('.current-' + uuid.uuid4().hex + '.tmp')
        _write_new(temporary, json_bytes(pointer))
        _replace_pointer(temporary, root / 'current.json')
        return {'written': True, **pointer, 'counts': counts, 'coverage': index['coverage']}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Project archived RSI results into complete Kernel Memory snapshots; no execution.')
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export', help='Validate and publish a complete derived snapshot')
    for name in ('db', 'artifacts', 'catalog', 'output-root'):
        export.add_argument('--' + name, required=True, type=Path)
    export.add_argument('--snapshot', required=True, action='append')
    export.add_argument('--expect-revision', required=True, type=int)
    export.add_argument('--base-input', type=Path)
    export.add_argument('--dry-run', action='store_true')
    query = commands.add_parser('query', help='Read exact method/shape/Context history without opening RSI')
    query.add_argument('--root', required=True, type=Path)
    for name in ('kernel', 'method', 'shape', 'context'):
        query.add_argument('--' + name, required=True)
    query.add_argument('--generation')
    query.add_argument('--offset', type=int, default=0)
    query.add_argument('--limit', type=int, default=30)
    query.add_argument('--include-context-hints', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'query':
            from ..memory_history import query_kernel_memory
            result = query_kernel_memory(args.root, kernel_id=args.kernel, algorithm_id=args.method,
                shape_id=args.shape, context_id=args.context, generation_id=args.generation,
                offset=args.offset, limit=args.limit, include_context_hints=args.include_context_hints)
        else:
            from ..memory_projection import open_memory_source, freeze_memory_source, project_memory
            root = _managed_root(args.output_root)
            source = open_memory_source(args.db, args.artifacts)
            # No output may overlap a fact/artifact source, even if that source is empty.
            artifact_root = safe_path(args.artifacts)
            db = safe_path(args.db)
            require(root != artifact_root and artifact_root not in root.parents and root not in artifact_root.parents
                    and root != db and root not in db.parents, 'View overlaps RSI sources', 'UNSAFE_PATH')
            catalog = _read(args.catalog)
            require(type(catalog) is dict and 'source_namespace' in catalog, 'Catalog namespace is required')
            frozen = freeze_memory_source(source, tuple(args.snapshot), source_namespace=catalog['source_namespace'])
            projection = project_memory(frozen, catalog)
            if args.base_input is not None:
                require(args.expect_revision == 0 and not (root / 'current.json').exists(),
                        'Base input is accepted only for a new view')
                path = safe_path(args.base_input)
                require(path != root and root not in path.parents, 'Base input must be outside the output root')
                projection = merge_memory(_read(path), None, projection)
            result = publish_memory(projection, root, expect_revision=args.expect_revision, dry_run=args.dry_run)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
        return 0
    except (MemoryProjectionError, ValueError, OSError, KeyError, TypeError) as exc:
        error = exc.to_dict() if isinstance(exc, MemoryProjectionError) else {'code': 'MEMORY_IO_OR_INPUT_ERROR', 'message': str(exc)}
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
