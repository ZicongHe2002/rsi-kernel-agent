"""Optional result-only Kernel Memory projection of frozen RSI facts.

This module never executes kernels, imports a controller, or mutates RSI facts.
The public Kernel Memory tree is not its internal MemoryStore. Provenance and
unrepresentable RSI states stay in a separately checksummed projection index.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Protocol

from .contracts import (ArtifactRef, Candidate, Decision, EvaluationBundle, EvaluationContext,
                        Evidence, ParentCandidate, Plan, ProfileBundle, Run, RunEvent, Strategy,
                        Workload, SCHEMA_VERSION, canonical_json, record_from_dict, record_to_dict,
                        validate_record)
from .memory import MemoryReader

ADAPTER_VERSION = 'rsi-kmem-v1'
KM_REVISION = '6071505b4387b5cfc2c778595edfabde7dc5f8f2'
KM_SCHEMA_SHA256 = '8daec647ce38dc01d53f75ec162d7a91f26df8e049595b1474b96547484aad30'
KM_CODE = {
    'services/memory_input.py': 'c4a92e6fe7ff5cf80c86f7c5d0098110207e240fe33fe5fc39ee2e655591d270',
    'services/output_memory.py': '950d869bb59d0134c3eff949273ffd7b3526fc24dc5f85af8781b69f8f8f1c14',
    'domain/hashing.py': 'c93c6495df5dfb6e5c2ca587a67820523718f509ea107d4a5aa8148fc78e6b7c',
    'domain/jcs.py': '5e5d5ee1a63e216682a59db402d9e187480b2eb3c3dad4e6e9ca87ff1a82f187',
}
PUBLIC_METRICS = ('mfu', 'mfu_executed_estimate', 'mxu', 'attention_mxu_static',
                  'roofline_efficiency', 'logical_bandwidth_gbps', 'logical_bandwidth_utilization',
                  'hbm_bandwidth_gbps', 'hbm_bandwidth_utilization')


class MemoryProjectionError(ValueError):
    def __init__(self, code, message, *, path=None):
        super().__init__(f'{code}: {message}')
        self.code, self.path = code, path

    def to_dict(self):
        return {'code': self.code, 'message': str(self), 'path': self.path}


def require(ok, message, code='INVALID_MEMORY_PROJECTION'):
    if not ok:
        raise MemoryProjectionError(code, message)


def digest(value):
    return sha256(canonical_json(value).encode('utf-8')).hexdigest()


def detached(value):
    return json.loads(canonical_json(value))


def json_bytes(value):
    return (canonical_json(value) + '\n').encode('utf-8')


def strict_json(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, 'Duplicate JSON key: ' + k)
            result[k] = v
        return result
    def invalid(value):
        raise MemoryProjectionError('INVALID_JSON', 'Nonfinite number: ' + value)
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
        canonical_json(value)
        return value
    except (ValueError, TypeError, RecursionError) as exc:
        raise MemoryProjectionError('INVALID_JSON', str(exc)) from exc


def safe_path(path):
    raw = str(Path(path).absolute())
    if os.name == 'nt' and raw.startswith('\\\\?\\UNC\\'):
        raw = '\\\\' + raw[8:]
    elif os.name == 'nt' and raw.startswith('\\\\?\\'):
        raw = raw[4:]
    original = Path(raw)
    # Check each lexical component before collapsing '..': otherwise a link
    # followed by a parent segment could disappear from the safety check.
    current = Path(original.anchor)
    for part in original.parts[1:]:
        if part == '..':
            current = current.parent
        elif part != '.':
            current = current / part
        require(not current.is_symlink() and not current.is_junction(),
                'Links/junctions are not allowed: ' + str(current), 'UNSAFE_PATH')
    raw = os.path.abspath(str(original))
    if os.name == 'nt':
        raw = '\\\\?\\UNC\\' + raw[2:] if raw.startswith('\\\\') else '\\\\?\\' + raw
    return Path(raw)


def public_id(value):
    reserved = {'con', 'prn', 'aux', 'nul', *(f'com{i}' for i in range(1, 10)), *(f'lpt{i}' for i in range(1, 10))}
    require(type(value) is str and re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', value)
            and value not in reserved, 'Invalid public ID: ' + str(value))
    return value


def load_kernel_memory():
    """Lazy, pinned optional dependency; never installs or changes sys.path."""
    try:
        from kernel_memory.services import memory_input, output_memory
        from kernel_memory.domain.hashing import jcs_digest
    except ImportError as exc:
        raise MemoryProjectionError('KERNEL_MEMORY_UNAVAILABLE',
                                    'Install the approved Kernel Memory package explicitly before export') from exc
    root = Path(memory_input.__file__).parents[1]
    require(sha256(memory_input.SCHEMA_PATH.read_bytes()).hexdigest() == KM_SCHEMA_SHA256
            and memory_input.INPUT_VERSION == '1.0.0' and output_memory.OUTPUT_VERSION == '2.0.0',
            'Kernel Memory schema/output differs from approved contract', 'KERNEL_MEMORY_VERSION')
    for name, expected in KM_CODE.items():
        require(sha256((root / name).read_bytes()).hexdigest() == expected,
                'Kernel Memory implementation differs: ' + name, 'KERNEL_MEMORY_VERSION')
    return memory_input, output_memory, jcs_digest


def _kernel_memory_call(operation, *args, error_code=None, **kwargs):
    """Translate the optional package's public errors without eager imports."""
    from kernel_memory.domain.errors import KernelMemoryError
    try:
        return operation(*args, **kwargs)
    except KernelMemoryError as exc:
        raise MemoryProjectionError(error_code or exc.code, str(exc)) from exc


class MemorySource(Protocol):
    artifacts: object
    def snapshot_page(self, snapshot_id, offset=0, limit=100): ...


class _ReadArtifacts:
    def __init__(self, root):
        self.root = safe_path(root)
        require(self.root.is_dir(), 'Artifact root does not exist', 'MISSING_SOURCE')

    def read(self, ref):
        validate_record(ref)
        require(type(ref) is ArtifactRef, 'Expected ArtifactRef')
        path = safe_path(self.root / 'sha256' / ref.digest[:2] / ref.digest)
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise MemoryProjectionError('MISSING_ARTIFACT', ref.digest) from exc
        require(len(raw) == ref.size and sha256(raw).hexdigest() == ref.digest,
                'Artifact digest/size mismatch: ' + ref.digest, 'CORRUPT_ARTIFACT')
        return raw

    def verify(self, ref):
        self.read(ref)


class _ReadSource:
    def __init__(self, db_path, artifact_root):
        self.db_path = safe_path(db_path)
        require(self.db_path.is_file(), 'Database does not exist', 'MISSING_SOURCE')
        self.artifacts = _ReadArtifacts(artifact_root)
        # Even mode=ro may create WAL/SHM files. Read a stable checkpointed image
        # into memory instead; a live WAL must be consumed through an already-open
        # host Store/snapshot_page API, never ignored with immutable=1.
        def checkpointed():
            for suffix in ('-wal', '-journal'):
                sidecar = safe_path(str(self.db_path) + suffix)
                require(not sidecar.exists() or sidecar.stat().st_size == 0,
                        'Source has an active WAL/journal; use the host snapshot API or a checkpointed copy', 'SOURCE_BUSY')
        checkpointed()
        before = self.db_path.stat()
        image = self.db_path.read_bytes()
        checkpointed()
        after = self.db_path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
                and image == self.db_path.read_bytes(), 'Source changed while copying', 'SOURCE_BUSY')
        checkpointed()
        require(len(image) >= 100 and image[:16] == b'SQLite format 3\x00', 'Not a SQLite database', 'INVALID_SOURCE')
        # deserialize cannot open an in-memory WAL. A checkpointed DB is complete;
        # normalize journal mode in the detached copy only, not in the user's file.
        self._image = image[:18] + bytes((1, 1)) + image[20:]
        try:
            with closing(self._connect()) as con:
                require(con.execute('PRAGMA user_version').fetchone()[0] == SCHEMA_VERSION,
                        'Unsupported RSI database version')
                from .store import ExperimentStore
                ExperimentStore._check_schema(con)
        except (sqlite3.Error, ValueError) as exc:
            raise MemoryProjectionError('INVALID_SOURCE', str(exc)) from exc

    def _connect(self):
        connection = sqlite3.connect(':memory:')
        try:
            connection.deserialize(self._image)
            connection.execute('PRAGMA query_only=ON')
            return connection
        except sqlite3.Error as exc:
            connection.close()
            raise MemoryProjectionError('INVALID_SOURCE', str(exc)) from exc

    def snapshot_page(self, snapshot_id, offset=0, limit=100):
        require(type(offset) is int and offset >= 0 and type(limit) is int and limit > 0, 'Invalid pagination')
        with closing(self._connect()) as con:
            row = con.execute('SELECT body,digest FROM snapshots WHERE id=?', (snapshot_id,)).fetchone()
        require(row is not None, 'Unknown snapshot: ' + str(snapshot_id))
        require(sha256(row[0].encode()).hexdigest() == row[1], 'Snapshot digest mismatch')
        body = strict_json(row[0])
        meta, records = body['metadata'], body['records']
        total = len(records)
        require(meta['id'] == snapshot_id and meta['schema_version'] == SCHEMA_VERSION
                and meta['record_count'] == total and offset <= total, 'Snapshot metadata mismatch')
        seqs = [r['seq'] for r in records]
        require(seqs and seqs == sorted(set(seqs)) and seqs[-1] == meta['high_watermark'],
                'Snapshot order/high watermark mismatch')
        end = min(offset + limit, total)
        return {'snapshot': {**meta, 'digest': row[1]}, 'records': [record_from_dict(r['kind'], r['payload'])
            for r in records[offset:end]], 'offset': offset, 'total': total, 'next_offset': end if end < total else None,
            'complete': offset == 0 and end == total, 'projections': body['projections']}


def open_memory_source(db_path: Path, artifact_root: Path) -> MemorySource:
    return _ReadSource(db_path, artifact_root)


class FrozenMemorySource:
    def __init__(self, namespace, records, snapshots, artifacts):
        self.namespace = namespace
        self._records = canonical_json(records)
        self._snapshots = canonical_json(snapshots)
        self.artifacts = artifacts

    @property
    def snapshots(self):
        return json.loads(self._snapshots)

    def get(self, rid):
        rows = json.loads(self._records)
        require(rid in rows, 'Reference outside frozen snapshots: ' + str(rid), 'MISSING_FROZEN_RECORD')
        row = rows[rid]
        return record_from_dict(row['kind'], row['payload'])

    def history(self, task_id=None):
        rows = json.loads(self._records)
        ids = [r['record_id'] for s in self.snapshots if task_id is None or s['task_id'] == task_id
               for r in s['records']]
        return [record_from_dict(rows[i]['kind'], rows[i]['payload']) for i in ids]

    def run_state(self, rid):
        require(type(self.get(rid)) is Run, 'Expected Run')
        events = [r for r in self.history() if type(r) is RunEvent and r.run_id == rid]
        if not events:
            return {'execution_status': 'not_run', 'scheduling_status': 'ready', 'event_id': None}
        event = events[-1]
        return {'execution_status': event.execution_status, 'scheduling_status': event.scheduling_status, 'event_id': event.id}


def freeze_memory_source(store, snapshot_ids: tuple[str, ...], *, source_namespace: str) -> FrozenMemorySource:
    public_id(source_namespace)
    require(type(snapshot_ids) is tuple and snapshot_ids and len(set(snapshot_ids)) == len(snapshot_ids),
            'Specify unique snapshots')
    records, snapshots, tasks = {}, [], set()
    for sid in snapshot_ids:
        captured = []
        class Capture:
            def snapshot_page(self, *args, **kwargs):
                page = store.snapshot_page(*args, **kwargs)
                # Capture the exact detached contents that MemoryReader validates, not a second traversal.
                copied = {**page, 'snapshot': detached(page['snapshot']), 'projections': detached(page['projections']),
                          'records': [record_from_dict(type(r).__name__, record_to_dict(r)) for r in page['records']]}
                captured.extend(copied['records'])
                return copied
        try:
            view = MemoryReader(Capture()).open_snapshot(sid)
        except ValueError as exc:
            raise MemoryProjectionError('INVALID_SNAPSHOT', str(exc)) from exc
        meta = view.snapshot
        require(meta['task_id'] not in tasks, 'Exactly one snapshot per Task')
        tasks.add(meta['task_id'])
        inventory = []
        for record in captured:
            payload = record_to_dict(record)
            require(record.id not in records, 'Duplicate record across Task snapshots')
            records[record.id] = {'kind': type(record).__name__, 'payload': payload}
            inventory.append({'record_id': record.id, 'kind': type(record).__name__, 'digest': digest(payload)})
        require(len(inventory) == meta['record_count'], 'Snapshot extraction is incomplete')
        snapshots.append({**meta, 'records': inventory})
    return FrozenMemorySource(source_namespace, records, sorted(snapshots, key=lambda s: s['task_id']), store.artifacts)


def validate_projection_index(index):
    """Global namespace identities and coverage, checked before publication and on read."""
    record_index, task_ids = {}, set()
    for snapshot in index['snapshots']:
        require(snapshot['task_id'] not in task_ids, 'Duplicate Task snapshot', 'HISTORY_CONFLICT')
        task_ids.add(snapshot['task_id'])
        require(len(snapshot['records']) == snapshot['record_count'], 'Snapshot coverage differs from declared count')
        for record in snapshot['records']:
            rid = record['record_id']
            require(rid not in record_index, 'Record ID reused across Task snapshots: ' + rid, 'HISTORY_CONFLICT')
            record_index[rid] = record
    seen = set()
    for row in index['rows']:
        key = _row_key(row)
        require(key not in seen, 'Duplicate provenance row')
        seen.add(key)
        if row['projection_status'] == 'external_unverified':
            require(row['source_context'] is None and not row['rsi_refs'], 'External row has fabricated RSI identity')
            continue
        refs = row['rsi_refs']
        for name in ('task_id', 'workload_id', 'strategy_id', 'plan_id', 'parent_id', 'candidate_id',
                     'run_id', 'result_id', 'evaluation_id', 'profile_id'):
            if refs.get(name) is not None: require(refs[name] in record_index, 'Row cites absent record: ' + name)
        context = row['source_context']
        if context is not None:
            recorded = record_index.get(context['id'])
            require(recorded is not None and recorded['kind'] == 'EvaluationContext'
                    and recorded['digest'] == context['digest'] == digest(context['record'])
                    and context['record']['id'] == context['id'] and context['record']['provenance'] == context['provenance']
                    and context['record']['task_id'] == refs['task_id'] and context['record']['workload_id'] == refs['workload_id'],
                    'Source Context digest/ownership mismatch', 'HISTORY_CONFLICT')
        event = row['source_status'].get('event_id')
        require(event is None or event in record_index and record_index[event]['kind'] == 'RunEvent',
                'Run state has no frozen event')
    require(coverage(index['rows']) == index['coverage'], 'Projection coverage mismatch')


@dataclass(frozen=True, init=False)
class MemoryProjection:
    _input: str
    _projection: str
    _diagnostics: str

    def __init__(self, input, projection, diagnostics=()):
        object.__setattr__(self, '_input', canonical_json(input))
        object.__setattr__(self, '_projection', canonical_json(projection))
        object.__setattr__(self, '_diagnostics', canonical_json(diagnostics))

    @property
    def input(self): return json.loads(self._input)
    @property
    def projection(self): return json.loads(self._projection)
    @property
    def diagnostics(self): return tuple(json.loads(self._diagnostics))


def _get(source, rid, kind):
    record = source.get(rid)
    require(type(record) is kind, f'Expected {kind.__name__}: {rid}')
    return record


def _artifact_refs(value):
    if type(value) is dict:
        if set(value) == {'digest', 'size'}:
            ref = ArtifactRef(**value)
            validate_record(ref)
            yield value
        else:
            for item in value.values(): yield from _artifact_refs(item)
    elif type(value) is list:
        for item in value: yield from _artifact_refs(item)


def _pointer(value, pointer):
    require(type(pointer) is str and (pointer == '' or pointer.startswith('/')), 'Invalid JSON pointer')
    for token in pointer.split('/')[1:]:
        require(not re.search(r'~(?![01])', token), 'Invalid JSON pointer escape')
        token = token.replace('~1', '/').replace('~0', '~')
        try:
            if type(value) is list:
                require(bool(re.fullmatch(r'0|[1-9][0-9]*', token)), 'Invalid array index')
                value = value[int(token)]
            else:
                value = value[token]
        except (KeyError, IndexError, TypeError) as exc:
            raise MemoryProjectionError('MISSING_CATALOG_FACT', pointer) from exc
    return detached(value)


def _materialize(source, refs, allowed_records, allowed_artifacts, *, case_id=None, strict_case=False):
    result = {}
    assigned = []
    for ref in refs:
        require(type(ref) is dict and set(ref) in ({'record_id', 'json_pointer', 'target_pointer'},
                {'artifact_ref', 'json_pointer', 'target_pointer'}), 'Invalid source reference')
        if 'record_id' in ref:
            require(ref['record_id'] in allowed_records, 'Catalog record is unrelated to binding')
            record = source.get(ref['record_id'])
            if type(record) is Workload and case_id is not None:
                cases = record.spec.get('cases', [])
                position = next((i for i, c in enumerate(cases) if c.get('id') == case_id), None)
                require(position is not None, 'Case not present in source Workload')
                prefix = f'/spec/cases/{position}/'
                require(ref['json_pointer'].startswith(prefix), 'Problem/tuning source points outside selected case')
            value = record_to_dict(record)
        else:
            key = canonical_json(ref['artifact_ref'])
            require(key in allowed_artifacts, 'Catalog artifact is not archived for this binding')
            value = strict_json(source.artifacts.read(ArtifactRef(**ref['artifact_ref'])))
            if case_id is not None:
                require(type(value) is dict, 'Case artifact must be an object')
                if 'case_id' in value:
                    require(value['case_id'] == case_id, 'Artifact belongs to another case')
                elif type(value.get('cases')) is list:
                    found = [i for i, c in enumerate(value['cases']) if c.get('case_id', c.get('id')) == case_id]
                    require(len(found) == 1 and ref['json_pointer'].startswith(f'/cases/{found[0]}/'),
                            'Artifact pointer is outside selected case')
                elif strict_case:
                    require(False, 'Fixed-problem artifact has no explicit case binding')
        value = _pointer(value, ref['json_pointer'])
        target = ref['target_pointer']
        require(type(target) is str and (not target or target.startswith('/')), 'Invalid target pointer')
        require(not any(target == old or target.startswith(old + '/') or old.startswith(target + '/')
                        for old in assigned), 'Overlapping catalog target pointers')
        assigned.append(target)
        if target == '':
            require(type(value) is dict, 'Root source must be an object')
            result = value
        else:
            tokens = target.split('/')[1:]
            current = result
            for token in tokens[:-1]:
                require(token and '~' not in token, 'Use unescaped field names for target pointers')
                current = current.setdefault(token, {})
                require(type(current) is dict, 'Conflicting target pointer')
            require(tokens[-1] and '~' not in tokens[-1], 'Invalid target field')
            current[tokens[-1]] = value
    return result


def _no_raw(value):
    forbidden = {'raw_llo', 'raw_hlo', 'source', 'source_code', 'source_text', 'content', 'artifacts', 'artifact_refs',
                 'evidence_refs', 'attachments', 'logs', 'traceback', 'context', 'context_id', 'build_digest',
                 'source_digest', 'config_digest', 'runtime_session_id', 'seed', 'input_hash'}
    if type(value) is dict:
        require(not (set(value) & forbidden), 'Raw material or identity cannot enter public parameters')
        for v in value.values(): _no_raw(v)
    elif type(value) is list:
        for v in value: _no_raw(v)
    elif type(value) is str:
        require(len(value) <= 256 and '\n' not in value and '\r' not in value,
                'Parameters must be compact values, not file content')


def _catalog(source, catalog, jcs):
    require(type(catalog) is dict and set(catalog) <= {'format', 'schema_version', 'source_namespace', 'kernels',
            'methods', 'bindings', 'measurement_bindings', 'baselines'} and catalog.get('format') ==
            'rsi-kernel-memory-catalog' and type(catalog.get('schema_version')) is int and catalog['schema_version'] == 1
            and catalog.get('source_namespace') == source.namespace, 'Invalid catalog header')
    kernels, methods, bindings, scopes = {}, {}, {}, {}
    for item in catalog['kernels']:
        require(set(item) == {'kernel_id', 'description'}, 'Invalid kernel catalog fields')
        kid = public_id(item['kernel_id'])
        require(kid not in kernels, 'Duplicate kernel')
        kernels[kid] = detached(item)
    for item in catalog['methods']:
        require(set(item) == {'kernel_id', 'algorithm_id', 'method_summary', 'summary_author'}, 'Invalid method catalog fields')
        key = (item['kernel_id'], public_id(item['algorithm_id']))
        require(key[0] in kernels and key not in methods, 'Unknown kernel/duplicate method')
        require(item['summary_author'] in ('human', 'agent', 'unknown') and type(item['method_summary']) is str
                and 1 <= len(item['method_summary']) <= 4000 and any(c.isalnum() for c in item['method_summary']),
                'Method needs an authored summary')
        methods[key] = detached(item)
    for b in catalog['bindings']:
        required = {'task_id', 'workload_id', 'case_id', 'candidate_id', 'kernel_id', 'algorithm_id',
                    'problem', 'problem_sources', 'tuning_sources'}
        require(required <= set(b) <= required | {'code', 'commit', 'pr_url', 'code_sources'}, 'Invalid binding fields')
        key = (b['candidate_id'], b['workload_id'], b['case_id'])
        require(key not in bindings and (b['kernel_id'], b['algorithm_id']) in methods, 'Duplicate binding/unknown method')
        candidate = _get(source, b['candidate_id'], Candidate)
        plan = _get(source, candidate.plan_id, Plan)
        strategy = _get(source, plan.strategy_id, Strategy)
        workload = _get(source, b['workload_id'], Workload)
        require(workload.task_id == strategy.task_id == b['task_id'], 'Binding crosses Task')
        cases = workload.spec.get('cases', [])
        require(sum(c.get('id') == b['case_id'] for c in cases) == 1, 'Case missing/duplicate in frozen workload')
        records = {b['task_id'], workload.id, strategy.id, plan.id, candidate.id, candidate.parent_id}
        for r in source.history(b['task_id']):
            if type(r) is Decision and r.target_id == candidate.id and r.details.get('type') == 'workflow_candidate.v1':
                records.add(r.id)
        artifacts = {canonical_json(a) for rid in records for a in _artifact_refs(record_to_dict(source.get(rid)))}
        problem_records = {workload.id}
        problem = _materialize(source, b['problem_sources'], problem_records, artifacts,
                               case_id=b['case_id'], strict_case=True)
        require(canonical_json(problem) == canonical_json(b['problem']), 'Declared problem differs from archived facts')
        _no_raw(problem.get('parameters', {}))
        tuning = _materialize(source, b['tuning_sources'], records, artifacts, case_id=b['case_id'])
        _no_raw(tuning)
        code_fields = {k: b[k] for k in ('code', 'commit', 'pr_url') if k in b}
        if code_fields:
            require(canonical_json(_materialize(source, b.get('code_sources', []), records, artifacts)) == canonical_json(code_fields),
                    'Source location/commit lacks exact archived provenance')
            if b.get('commit') is not None:
                require(b['commit'] not in (candidate.identity.source_digest, candidate.identity.config_digest,
                                             candidate.identity.build_digest), 'Content digest is not a Git commit')
                commit_refs = [ref for ref in b.get('code_sources', []) if ref['target_pointer'] == '/commit']
                require(len(commit_refs) == 1 and commit_refs[0]['json_pointer'].split('/')[-1] in ('commit', 'git_commit', 'commit_oid'),
                        'Commit source must be an explicit archived Git-revision field')
        # Validate every declaration, including attempts that have never run. This is a
        # private validator specimen, never an invented result in input/output history.
        km, _, _ = load_kernel_memory()
        specimen = {'format': 'kernel-memory-input', 'schema_version': '1.0.0', 'kernels': [{**kernels[b['kernel_id']],
            'algorithms': [{k: v for k, v in methods[(b['kernel_id'], b['algorithm_id'])].items() if k != 'kernel_id'}]}]}
        specimen['kernels'][0]['algorithms'][0]['shapes'] = [{'shape_id': 'validation', 'problem': problem,
            'attempts': [{'attempt_id': 'validation', 'candidate': candidate.id, 'parameters': tuning, **code_fields,
                          'runs': [{'run_id': 'validation', 'result': {'execution_status': 'not_run', 'correctness': 'not_run', 'latency_us': None}}]}]}]
        _kernel_memory_call(km.validate_memory_input, specimen, error_code='INVALID_CATALOG')
        bindings[key] = {**detached(b), 'problem': problem, 'shape_id': 's-' + jcs(problem)[7:], 'parameters': tuning}
    attempt_declarations = {}
    for binding in bindings.values():
        key = (binding['candidate_id'], binding['kernel_id'], binding['algorithm_id'], binding['shape_id'])
        value = {name: binding.get(name) for name in ('parameters', 'code', 'commit', 'pr_url')}
        require(key not in attempt_declarations or canonical_json(attempt_declarations[key]) == canonical_json(value),
                'Same Candidate/problem has conflicting attempt parameters')
        attempt_declarations[key] = value
    for item in catalog.get('measurement_bindings', []):
        require(set(item) == {'context_id', 'scope_kind', 'protocol_digest', 'source_refs'}, 'Invalid measurement binding')
        context = _get(source, item['context_id'], EvaluationContext)
        require(context.id not in scopes and item['scope_kind'] in ('public_call', 'trace', 'unknown')
                and item['protocol_digest'] == digest(context.protocol) and item['source_refs'], 'Invalid measurement context')
        for ref in item['source_refs']:
            require(set(ref) == {'record_id', 'json_pointer'} and ref['record_id'] == context.id
                    and ref['json_pointer'].startswith('/protocol/'), 'Measurement declaration must cite its frozen protocol')
            _pointer(record_to_dict(context), ref['json_pointer'])
        scopes[context.id] = detached(item)
    return kernels, methods, bindings, scopes


def _verify_result(source, run, records):
    from .workflow.execution import make_request, stable_id, stages_for
    markers = [r for r in records if type(r) is Decision and r.details.get('type') == 'workflow_result.v1'
               and r.target_id == run.id]
    if not markers:
        return None
    require(len(markers) == 1, 'Duplicate workflow result')
    marker = source.get(markers[0].id)
    require(marker.kind == 'note' and set(marker.details) == {'type', 'job_id', 'result', 'cancelled'}, 'Invalid result marker')
    result = marker.details['result']
    candidate = _get(source, run.candidate_id, Candidate)
    context = _get(source, run.context_id, EvaluationContext)
    evaluation = _get(source, result['evaluation_id'], EvaluationBundle)
    profile = _get(source, result['profile_id'], ProfileBundle)
    require(marker.task_id == context.task_id and result['run_id'] == run.id and result['candidate_id'] == candidate.id
            and result['provenance'] == context.provenance and evaluation.run_id == profile.run_id == run.id,
            'Result identity/Context mismatch')
    for name in ('correctness', 'timing_validity', 'latency_ms', 'confirmed'):
        require(result[name] == getattr(evaluation, name) and type(result[name]) is type(getattr(evaluation, name)),
                'Result differs from Evaluation: ' + name)
    state = source.run_state(run.id)
    require(state['scheduling_status'] == 'finished', 'Archived result lacks terminal RunEvent')
    expected_state = {'cancelled': 'incomplete', 'generation_failed': 'failed', 'compile_failed': 'failed',
                      'execution_failed': 'failed', 'incorrect': 'failed', 'profile_failed': 'incomplete',
                      'incomplete': 'incomplete', 'invalid_measurement': 'invalid',
                      'correct_faster': 'succeeded', 'correct_slower': 'succeeded', 'correct_inconclusive': 'succeeded'}
    require(expected_state.get(result['classification']) == state['execution_status'], 'Classification/Run state mismatch')
    intent = _get(source, stable_id('workflow-evaluation-intent', run.id), Decision)
    require(intent.kind == 'note' and intent.target_id == run.id and intent.task_id == marker.task_id
            and intent.details.get('type') == 'workflow_evaluation_intent.v1'
            and intent.details['job_id'] == marker.details['job_id']
            and intent.details['receipt_refs'] == result['receipt_refs']
            and type(intent.details['cancelled']) is bool and intent.details['cancelled'] == marker.details['cancelled'],
            'Evaluation intent/result mismatch')
    verified, request_refs, bound_job = {}, [], None
    stages = stages_for(context.provenance)
    require(list(result['receipt_refs']) or result['classification'] == 'cancelled', 'No archived receipts')
    for stage in stages:
        if stage not in result['receipt_refs']:
            break
        operation_id = stable_id('operation', run.id, stage)
        operation = _get(source, stable_id('execution-request', operation_id), Decision)
        require(operation.kind == 'note' and operation.target_id == run.id and operation.task_id == marker.task_id
                and operation.details.get('type') in ('execution_request.v1', 'colab_execution_request.v1'),
                'Missing original execution request')
        original = operation.details['request']
        job = original['job']
        require(job['run_id'] == run.id and job['candidate_id'] == candidate.id and job['context_id'] == context.id
                and job['task_id'] == marker.task_id and job['plan_id'] == candidate.plan_id
                and job['parent_id'] == candidate.parent_id, 'Archived request belongs to a different Run/lineage/Context')
        request = make_request(source, job, stage)
        require(canonical_json(request) == canonical_json(original) and request['operation_id'] == operation_id
                and job['id'] == marker.details['job_id'], 'Archived request differs')
        require(bound_job is None or canonical_json(bound_job) == canonical_json(job), 'Stages use different archived jobs')
        bound_job = job
        if stage == 'generate':
            require(intent.details['request_digest'] == request['request_digest'], 'Intent request digest mismatch')
        ref = result['receipt_refs'][stage]
        receipt = strict_json(source.artifacts.read(ArtifactRef(**ref)))
        verified[stage] = {**receipt, 'artifact_ref': ref}
        request_refs.append(operation.id)
        if receipt['status'] != 'succeeded':
            break
    require(set(verified) == set(result['receipt_refs']), 'Receipts are not a contiguous terminal prefix')
    if bound_job is None:
        # Cancelled before the first receipt: no success or benchmark may be inferred.
        require(result['classification'] == 'cancelled' and marker.details['cancelled'] is True
                and evaluation.correctness == 'unknown' and evaluation.timing_validity == 'unknown'
                and evaluation.latency_ms is None and not evaluation.confirmed, 'Empty cancellation carries result claims')
    else:
        from .workflow.evaluation import _verified_prefix, _parent_latency
        # Both are read-only evaluator routines; this module never calls integrate_result.
        verified = _verified_prefix(source, bound_job, verified, marker.details['cancelled'])
        parent_latency = _parent_latency(source, bound_job)
        require(canonical_json(result.get('parent_latency_ms')) == canonical_json(parent_latency),
                'Parent comparison is not supported by the exact archived parent')
        _verify_evaluation_claims(source, bound_job, verified, marker.details['cancelled'], result, evaluation, profile)

    pending = list(evaluation.evidence_ids) + list(profile.evidence_ids)
    seen, artifacts = set(), {}
    while pending:
        eid = pending.pop()
        if eid in seen: continue
        seen.add(eid)
        evidence = _get(source, eid, Evidence)
        require(evidence.run_id == run.id and evidence.source.get('provenance') == context.provenance,
                'Evidence identity/provenance differs')
        for ref in evidence.artifacts:
            source.artifacts.verify(ref)
            artifacts[ref.digest] = record_to_dict(ref)
        pending.extend(evidence.input_ids)
    # Raw result numbers need a same-run measured root, not just an Evaluation claim.
    if evaluation.timing_validity == 'valid':
        timing_roots = [source.get(eid) for eid in evaluation.evidence_ids if source.get(eid).evidence_kind in
                        ('measured_timing', 'trace_derived', 'derived_measurement') and source.get(eid).unit == 'ms'
                        and source.get(eid).value == evaluation.latency_ms]
        require(timing_roots, 'Missing bound formal timing evidence')
        def check_timing(evidence, stack):
            require(evidence.id not in stack, 'Cyclic timing evidence')
            require(evidence.evidence_kind not in ('model_predicted', 'compiler_estimated', 'source_claim', 'historical_claim')
                    and evidence.run_id == run.id and evidence.availability == 'available'
                    and evidence.request_status == 'completed' and evidence.claim_status == 'supported'
                    and evidence.artifacts, 'Timing has an unsupported/nonmeasurement ancestor')
            for child in evidence.input_ids:
                check_timing(_get(source, child, Evidence), stack | {evidence.id})
        for evidence in timing_roots: check_timing(evidence, set())
    return {'marker': marker, 'result': result, 'evaluation': evaluation, 'profile': profile, 'receipts': verified,
            'request_refs': request_refs, 'evidence_ids': sorted(seen), 'artifacts': sorted(artifacts.values(), key=lambda r: r['digest']),
            'job': job if verified else None}


def _verify_evaluation_claims(source, job, receipts, cancelled, result, evaluation, profile):
    """Replay only the evaluator's claim derivation, with no publication or promotion."""
    from .workflow.execution import stages_for
    from .workflow.real_protocol import timing_statistics
    from .profiler.profiles import normalize_duration_report
    provenance = job['contract']['context']['provenance']
    real = provenance == 'real'
    last_stage = next(reversed(receipts))
    last = receipts[last_stage]
    cancel_prefix = cancelled and last['status'] == 'succeeded' and last_stage != stages_for(provenance)[-1]
    correctness = receipts.get('correctness', {}).get('outputs', {}).get('correctness', 'unknown')
    classification, validity, latency, confirmed = 'correct_inconclusive', 'unknown', None, False
    if cancel_prefix:
        classification = 'cancelled'
    elif last['status'] == 'failed':
        classification = {'generate': 'generation_failed', 'compile': 'compile_failed', 'correctness': 'incorrect',
                          'benchmark': 'execution_failed', 'profile': 'profile_failed'}[last_stage]
    elif last['status'] == 'incomplete':
        classification = 'incomplete'
    elif last['status'] == 'invalid':
        classification, validity = 'invalid_measurement', 'invalid'
    measured = receipts.get('benchmark')
    profile_ref = None
    normalized = None
    if real:
        if measured and measured['status'] == 'succeeded':
            statistics = timing_statistics(measured['outputs']['samples_ms'])
            require(canonical_json(result.get('statistics')) == canonical_json(statistics), 'Recorded statistics differ from samples')
            latency, validity = statistics['median_ms'], 'valid'
        else:
            require(result.get('statistics') is None, 'No benchmark can support statistics')
        observed = receipts.get('profile')
        if observed and observed['status'] == 'succeeded': profile_ref = observed['outputs']['report_ref']
    elif last['status'] == 'succeeded' and not cancel_prefix:
        output = measured['outputs']
        require(set(output) == {'latency_ms', 'unit', 'timing_validity', 'confirmed', 'reason', 'profile_ref'}
                and output['unit'] == 'ms' and output['timing_validity'] in ('valid', 'unknown')
                and type(output['confirmed']) is bool, 'Invalid synthetic benchmark output')
        validity = output['timing_validity']
        if validity == 'valid':
            latency, confirmed, profile_ref = output['latency_ms'], output['confirmed'], output['profile_ref']
            require(correctness == 'passed' and confirmed and type(latency) in (int, float)
                    and math.isfinite(latency) and latency > 0 and profile_ref is not None, 'Unconfirmed synthetic benchmark')
        else:
            require(output['latency_ms'] is None and output['confirmed'] is False and output['profile_ref'] is None,
                    'Unknown benchmark carries measurements')
    if profile_ref is not None:
        raw = strict_json(source.artifacts.read(ArtifactRef(**profile_ref)))
        binding = {name: job[name] for name in ('strategy_id', 'parent_id', 'candidate_id', 'run_id', 'context_id')}
        binding.update(provenance=provenance, declared_identity=record_to_dict(source.get(job['candidate_id']).identity))
        normalized = normalize_duration_report(raw, binding=binding, artifact_refs=[profile_ref])
        require(normalized['quality']['availability'] == 'available' and profile.availability == 'available',
                'Profile cannot support the archived confirmation')
        require(any(profile_ref in [record_to_dict(ref) for ref in _get(source, eid, Evidence).artifacts]
                    for eid in profile.evidence_ids), 'Profile bundle omits the verified report')
        if not real:
            require(raw.get('provenance') == 'synthetic' and raw.get('candidate_identity') == binding['declared_identity']
                    and all(raw.get(name) == job[name] for name in ('run_id', 'candidate_id', 'context_id', 'contract_digest')),
                    'Synthetic profile identity differs')
            require(len(raw['groups']) == 1 and len(raw['groups'][0]['samples']) == 1 and
                    raw['groups'][0]['samples'][0]['duration_ps'] == latency * 1_000_000_000, 'Synthetic profile timing differs')
    else:
        require(profile.availability == 'unavailable', 'Profile bundle claims unavailable measurements')
    if real:
        confirmed = (correctness == 'passed' and validity == 'valid' and normalized is not None
                     and classification == 'correct_inconclusive' and not cancel_prefix)
    if confirmed and result.get('parent_latency_ms') is not None and latency != result['parent_latency_ms']:
        classification = 'correct_faster' if latency < result['parent_latency_ms'] else 'correct_slower'
    expected = {'classification': classification, 'correctness': correctness, 'timing_validity': validity,
                'latency_ms': latency, 'confirmed': confirmed}
    require(canonical_json({name: result[name] for name in expected}) == canonical_json(expected),
            'Archived result contradicts verified evaluator inputs')


def _convert(source, run, binding, scope, verified):
    if verified is None:
        state = source.run_state(run.id)
        return None, 'not_run' if state['execution_status'] == 'not_run' else 'missing_archived_result'
    result, receipts = verified['result'], verified['receipts']
    classification = result['classification']
    last_stage = next((s for s in reversed(('generate', 'compile', 'correctness', 'benchmark', 'profile')) if s in receipts), None)
    last = receipts.get(last_stage, {})
    correct = receipts.get('correctness', {})
    output = correct.get('outputs', {})
    case_verdict = None
    cases = output.get('cases')
    if type(cases) is list:
        case = next((c for c in cases if c['id'] == binding['case_id']), None)
        if case is not None:
            case_verdict = 'passed' if case['passed'] else 'failed'
    elif type(cases) is int and cases == 1:
        workload = _get(source, binding['workload_id'], Workload)
        if len(workload.spec['cases']) == 1:
            case_verdict = output.get('correctness')
    status, correctness, latency, reason = None, 'not_run', None, classification
    job = verified['job']
    timeout = (last.get('status') != 'succeeded' and (last.get('outputs', {}).get('error_type') == 'TimeoutError'
               or job and job['contract']['context']['provenance'] == 'synthetic'
               and job['variant']['scenario'] == 'timeout' and last_stage == 'benchmark'))
    if classification == 'cancelled':
        status = 'cancelled'
    elif timeout:
        status = 'timeout'
    elif classification == 'compile_failed' and last_stage == 'compile' and last.get('status') == 'failed':
        status = 'compile_error'
    elif classification == 'execution_failed' and last_stage == 'benchmark' and last.get('status') == 'failed':
        status = 'runtime_error'
    elif classification == 'incorrect' and correct.get('status') == 'failed' and case_verdict == 'failed':
        status, correctness = 'succeeded', 'fail'
    elif classification in ('correct_inconclusive', 'correct_faster', 'correct_slower'):
        if correct.get('status') == 'succeeded' and case_verdict == 'passed':
            status, correctness = 'succeeded', 'pass'
            context = _get(source, run.context_id, EvaluationContext)
            benchmark_case = context.protocol.get('benchmark_case_id')
            reason = 'timing_scope_unknown'
            if result['timing_validity'] == 'valid' and benchmark_case == binding['case_id'] and scope['scope_kind'] == 'public_call':
                measured = receipts.get('benchmark', {})
                value = result['latency_ms']
                require(measured.get('status') == 'succeeded' and measured['outputs'].get('latency_ms') == value,
                        'Benchmark/Evaluation timing mismatch')
                require(type(value) in (int, float) and math.isfinite(value) and value > 0, 'Invalid formal latency')
                # Exact decimal exponent shift avoids every ambient context setting,
                # including precision, exponent limits, rounding and traps.
                parts = Decimal(str(value)).as_tuple()
                latency = float(Decimal((parts.sign, parts.digits, parts.exponent + 3)))
                require(math.isfinite(latency), 'Microsecond conversion overflow')
                reason = 'formal_benchmark'
            elif benchmark_case != binding['case_id']:
                reason = 'not_benchmark_case'
            elif result['timing_validity'] != 'valid':
                reason = 'timing_unknown'
    if status is None:
        return None, classification
    samples = None
    raw_samples = receipts.get('benchmark', {}).get('outputs', {}).get('samples_ms')
    if latency is not None and raw_samples is not None:
        require(type(raw_samples) is list and raw_samples and all(type(v) in (int, float) and math.isfinite(v) and v > 0
                                                                for v in raw_samples), 'Invalid benchmark samples')
        samples = len(raw_samples)
        require(result.get('statistics', {}).get('count') == samples, 'Sample count differs from fixed statistics')
    return {'execution_status': status, 'correctness': correctness, 'latency_us': latency,
            'p90_latency_us': None, 'samples': samples, **{m: None for m in PUBLIC_METRICS},
            'hlo': 'not_collected', 'llo': 'not_collected',
            'failure_reason': None if status == 'succeeded' and correctness != 'fail' else classification}, reason


def _compiler_information(source, verified, run, binding, records):
    links, refs = [], {}
    statuses = {'hlo': 'not_collected', 'llo': 'not_collected'}
    if verified is None:
        return statuses, links, []
    # These are public replay readers; neither requires the optional SDK nor executes a compiler.
    from .workflow.llo_results import read_result_llo
    from .workflow.diagnostics import read_compile_attempt
    for marker in records:
        if type(marker) is not Decision or marker.details.get('type') != 'result_llo.v1': continue
        raw = strict_json(source.artifacts.read(ArtifactRef(**marker.details['payload_ref'])))
        if raw.get('result_id') != verified['marker'].id: continue
        payload = read_result_llo(source, marker.id)
        bound = payload['binding']
        require(bound['run_id'] == run.id and bound['candidate_id'] == run.candidate_id
                and bound['context_id'] == run.context_id, 'Compiler link identity differs')
        if bound['case_id'] != binding['case_id']: continue
        attempt = read_compile_attempt(source, payload['compile_attempt_id'])
        for value in (marker.details, payload, attempt):
            for ref in _artifact_refs(value):
                source.artifacts.verify(ArtifactRef(**ref))
                refs[ref['digest']] = ref
        inventory = attempt['dump_inventory']
        roles = {item['role'] for item in inventory['files']}
        if roles & {'bundles', 'schedule', 'allocations', 'resources'}:
            statuses['llo'] = 'recorded'
        if 'hlo' in roles:
            statuses['hlo'] = 'recorded'
        links.append({'link_id': marker.id, 'link_digest': digest(record_to_dict(marker)),
                      'compile_attempt_id': payload['compile_attempt_id'], 'payload_ref': marker.details['payload_ref'],
                      'source_link': attempt['source_link'], 'runtime_link': attempt['runtime_link']})
    return statuses, sorted(links, key=lambda v: v['link_id']), sorted(refs.values(), key=lambda v: v['digest'])


def coverage(rows):
    runids = {r['rsi_refs']['run_id'] for r in rows if r['rsi_refs'].get('run_id')}
    return {'runs': len(runids), 'projected_run_cases': sum(r['projection_status'] == 'projected' for r in rows),
            'unprojected_run_cases': sum(r['projection_status'] == 'unprojected' and r['rsi_refs'].get('run_id') is not None for r in rows),
            'unrun_candidates': len({r['rsi_refs']['candidate_id'] for r in rows if r['projection_status'] == 'unprojected'
                                    and r['rsi_refs'].get('run_id') is None}),
            'external_rows': sum(r['projection_status'] == 'external_unverified' for r in rows)}


def project_memory(source: FrozenMemorySource, catalog: dict) -> MemoryProjection:
    try:
        return _project_memory(source, detached(catalog))
    except MemoryProjectionError:
        raise
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        raise MemoryProjectionError('INVALID_MEMORY_PROJECTION', str(exc)) from exc


def _project_memory(source, catalog):
    km, _, jcs = load_kernel_memory()
    kernels, methods, bindings, scopes = _catalog(source, catalog, jcs)
    records, rows, output = source.history(), [], {}
    candidates = [r for r in records if type(r) is Candidate]
    require({c.id for c in candidates} <= {k[0] for k in bindings}, 'Catalog omits an archived Candidate')
    for candidate in candidates:
        plan = _get(source, candidate.plan_id, Plan)
        strategy = _get(source, plan.strategy_id, Strategy)
        parent = _get(source, candidate.parent_id, ParentCandidate)
        require(parent.task_id == strategy.task_id, 'Candidate parent crosses Task')
        branch_runs = [r for r in records if type(r) is Run and r.candidate_id == candidate.id]
        candidate_bindings = [b for key, b in sorted(bindings.items()) if key[0] == candidate.id]
        for run in branch_runs:
            context = _get(source, run.context_id, EvaluationContext)
            require(any(b['workload_id'] == context.workload_id for b in candidate_bindings),
                    'Catalog omits a Run workload binding')
        for binding in candidate_bindings:
            kid, aid, sid = binding['kernel_id'], binding['algorithm_id'], binding['shape_id']
            attempt_id = 'a-' + digest([ADAPTER_VERSION, source.namespace, candidate.id])
            matched_runs = [r for r in branch_runs if _get(source, r.context_id, EvaluationContext).workload_id == binding['workload_id']]
            for run in matched_runs or ([None] if not branch_runs else []):
                context = _get(source, run.context_id, EvaluationContext) if run else None
                if context:
                    require(context.task_id == strategy.task_id and context.workload_id == binding['workload_id'],
                            'Binding workload differs from Run Context')
                verified = _verify_result(source, run, records) if run else None
                scope = scopes.get(context.id, {'scope_kind': 'unknown'}) if context else {'scope_kind': 'unknown'}
                public, reason = _convert(source, run, binding, scope, verified) if run else (None, 'no_run_recorded')
                rid = 'r-' + digest([ADAPTER_VERSION, source.namespace, run.id, binding['case_id']]) if run else None
                rsi_refs = {'task_id': strategy.task_id, 'workload_id': binding['workload_id'], 'strategy_id': strategy.id,
                    'plan_id': plan.id, 'parent_id': parent.id, 'candidate_id': candidate.id, 'run_id': run.id if run else None,
                    'result_id': verified['marker'].id if verified else None,
                    'evaluation_id': verified['evaluation'].id if verified else None,
                    'profile_id': verified['profile'].id if verified else None,
                    'request_ids': verified['request_refs'] if verified else [],
                    'evidence_ids': verified['evidence_ids'] if verified else [],
                    'receipt_refs': verified['result']['receipt_refs'] if verified else {}}
                state = source.run_state(run.id) if run else {'execution_status': 'not_run', 'scheduling_status': 'ready', 'event_id': None}
                status = {**state, **({k: verified['result'][k] for k in ('classification', 'correctness', 'timing_validity',
                                    'latency_ms', 'confirmed')} if verified else {'classification': None, 'correctness': 'unknown',
                                    'timing_validity': 'unknown', 'latency_ms': None, 'confirmed': False})}
                ctx = {'id': context.id, 'digest': digest(record_to_dict(context)), 'provenance': context.provenance,
                       'record': record_to_dict(context)} if context else None
                benchmark = context.protocol.get('benchmark', {}) if context else {}
                measurement = {k: v for k, v in {'scope': benchmark.get('scope'), 'timing_method': benchmark.get('timer'),
                                                'warmup': benchmark.get('warmup')}.items() if v is not None}
                row = {'kernel_id': kid, 'algorithm_id': aid, 'shape_id': sid, 'problem_digest': jcs(binding['problem']),
                    'attempt_id': attempt_id, 'run_id': rid, 'case_id': binding['case_id'], 'run_ref': None,
                    'source_config_ref': None, 'subject_ref': None, 'result': public,
                    'projection_status': 'projected' if public else 'unprojected', 'projection_reason': reason,
                    'rsi_refs': rsi_refs, 'identity': record_to_dict(candidate.identity), 'source_context': ctx,
                    'source_status': status, 'measurement_scope': {'scope_kind': scope['scope_kind'], **measurement},
                    'field_sources': {k: binding.get(k, []) for k in ('problem_sources', 'tuning_sources', 'code_sources')},
                    'evidence_refs': verified['artifacts'] if verified else [], 'compiler_links': []}
                compiler, compiler_links, compiler_refs = _compiler_information(source, verified, run, binding, records)
                row['compiler_links'] = compiler_links
                row['evidence_refs'] = sorted({ref['digest']: ref for ref in row['evidence_refs'] + compiler_refs}.values(),
                                              key=lambda ref: ref['digest'])
                if public is not None: public.update(compiler)
                rows.append(row)
                if public is None: continue
                kernel = output.setdefault(kid, {**kernels[kid], 'algorithms': {}})
                method = kernel['algorithms'].setdefault(aid, {k: v for k, v in methods[(kid, aid)].items() if k != 'kernel_id'})
                target = method.setdefault('shapes', {}).setdefault(sid, {'shape_id': sid, 'problem': binding['problem'], 'attempts': {}})
                attempt = target['attempts'].setdefault(attempt_id, {'attempt_id': attempt_id, 'candidate': candidate.id,
                    'parameters': binding['parameters'], **{k: binding[k] for k in ('code', 'commit', 'pr_url') if k in binding}, 'runs': []})
                env = context.environment
                environment = {}
                device = env.get('device', env.get('tpu_model'))
                if type(device) is str: environment['device'] = device
                software = {k: v for k, v in env.items() if k in ('jax', 'jaxlib', 'python', 'libtpu') and type(v) is str}
                if software: environment['software'] = software
                attempt['runs'].append({'run_id': rid, 'recorded_at': None, 'environment': environment,
                                        'measurement': measurement, 'result': public})
    public_input = {'format': 'kernel-memory-input', 'schema_version': '1.0.0', 'kernels': []}
    for kernel in output.values():
        kernel['algorithms'] = list(kernel['algorithms'].values())
        for method in kernel['algorithms']:
            method['shapes'] = list(method['shapes'].values())
            for s in method['shapes']: s['attempts'] = list(s['attempts'].values())
        public_input['kernels'].append(kernel)
    index = {'format': 'rsi-kernel-memory-projection', 'schema_version': 1, 'source_namespace': source.namespace,
        'adapter_version': ADAPTER_VERSION, 'catalog_digest': digest(catalog), 'catalog_digests': [digest(catalog)],
        'kernel_memory_revision': KM_REVISION, 'input_schema_digest': KM_SCHEMA_SHA256, 'output_version': '2.0.0',
        'previous_generation': None, 'snapshots': source.snapshots, 'rows': rows, 'coverage': coverage(rows),
        'enrichments': [], 'baselines': detached(catalog.get('baselines', []))}
    _canonical_order(public_input, index)
    if public_input['kernels']: _kernel_memory_call(km.validate_memory_input, public_input)
    return MemoryProjection(public_input, index)


def _public_runs(document):
    for kernel in document['kernels']:
        for method in kernel['algorithms']:
            for shape in method['shapes']:
                for attempt in shape['attempts']:
                    for run in attempt['runs']:
                        yield (kernel['kernel_id'], method['algorithm_id'], shape['shape_id'], attempt['attempt_id'], run['run_id']), run


def _external_rows(document, jcs):
    rows = []
    for kernel in document['kernels']:
        for method in kernel['algorithms']:
            for s in method['shapes']:
                for attempt in s['attempts']:
                    for run in attempt['runs']:
                        rows.append({'kernel_id': kernel['kernel_id'], 'algorithm_id': method['algorithm_id'],
                            'shape_id': s['shape_id'], 'problem_digest': jcs(s['problem']), 'attempt_id': attempt['attempt_id'],
                            'run_id': run['run_id'], 'case_id': '', 'run_ref': None, 'source_config_ref': None,
                            'subject_ref': None, 'result': run['result'], 'projection_status': 'external_unverified',
                            'projection_reason': 'external_input_without_rsi_context', 'rsi_refs': {}, 'identity': None,
                            'source_context': None, 'source_status': None, 'measurement_scope': {'scope_kind': 'unknown'},
                            'field_sources': {}, 'evidence_refs': [], 'compiler_links': []})
    return rows


def _row_key(row):
    if row['projection_status'] == 'external_unverified':
        return ('external', row['kernel_id'], row['algorithm_id'], row['shape_id'], row['attempt_id'], row['run_id'])
    refs = row['rsi_refs']
    return ('rsi', refs['candidate_id'], refs['workload_id'] if refs['run_id'] is None else None, refs['run_id'], row['case_id'])


def _without_generated(row):
    return {k: v for k, v in row.items() if k not in ('run_ref', 'source_config_ref', 'subject_ref', 'public_path')}


def _check_run_enrichment(old, new):
    """Only monotone compiler availability may change an already projected result."""
    require(set(old) == set(new), 'Run fields changed', 'HISTORY_CONFLICT')
    require({k: v for k, v in old.items() if k != 'result'} == {k: v for k, v in new.items() if k != 'result'},
            'Immutable run metadata changed', 'HISTORY_CONFLICT')
    before, after = old['result'], new['result']
    require({k: v for k, v in before.items() if k not in ('hlo', 'llo')} ==
            {k: v for k, v in after.items() if k not in ('hlo', 'llo')}, 'Result metrics/status changed', 'HISTORY_CONFLICT')
    for name in ('hlo', 'llo'):
        require(after.get(name, 'not_collected') == before.get(name, 'not_collected') or
                before.get(name, 'not_collected') in ('not_collected', 'unavailable') and after.get(name) == 'recorded',
                'Compiler information was removed', 'HISTORY_CONFLICT')


def merge_memory(previous_input: dict | None, previous_projection: dict | None,
                 incoming: MemoryProjection) -> MemoryProjection:
    km, _, jcs = load_kernel_memory()
    data, index = incoming.input, incoming.projection
    require(index['source_namespace'] and index['adapter_version'] == ADAPTER_VERSION, 'Invalid incoming projection')
    if data['kernels']: _kernel_memory_call(km.validate_memory_input, data)
    public_rows = dict(_public_runs(data))
    indexed = {}
    for row in index['rows']:
        if row['projection_status'] == 'unprojected':
            require(row['result'] is None, 'Unprojected result must be null')
            continue
        key = tuple(row[k] for k in ('kernel_id', 'algorithm_id', 'shape_id', 'attempt_id', 'run_id'))
        require(key not in indexed and key in public_rows and public_rows[key]['result'] == row['result'],
                'Public input and provenance rows disagree')
        indexed[key] = row
    require(set(indexed) == set(public_rows), 'Public result lacks exactly one provenance row')
    prior = detached(previous_projection) if previous_projection is not None else None
    merged = detached(previous_input) if previous_input is not None else {'format': 'kernel-memory-input', 'schema_version': '1.0.0', 'kernels': []}
    if previous_input is not None and (prior is None or merged['kernels']):
        _kernel_memory_call(km.validate_memory_input, merged)
    require(prior is None or previous_input is not None, 'Prior projection is missing its full input')
    old_rows = prior['rows'] if prior is not None else _external_rows(merged, jcs)
    if prior:
        for name in ('source_namespace', 'adapter_version', 'kernel_memory_revision', 'input_schema_digest', 'output_version'):
            require(prior[name] == index[name], 'Projection identity/version changed: ' + name, 'HISTORY_CONFLICT')
        old_snapshots = {s['task_id']: s for s in prior['snapshots']}
        for snap in index['snapshots']:
            old = old_snapshots.get(snap['task_id'])
            if old:
                require(snap['high_watermark'] >= old['high_watermark'], 'Backward snapshot', 'STALE_SNAPSHOT')
                current = {r['record_id']: r for r in snap['records']}
                require(all(current.get(r['record_id']) == r for r in old['records']),
                        'Snapshot omits/changes immutable history', 'HISTORY_CONFLICT')
            old_snapshots[snap['task_id']] = snap
        index['snapshots'] = sorted(old_snapshots.values(), key=lambda s: s['task_id'])
        index['catalog_digests'] = sorted(set(prior.get('catalog_digests', []) + index['catalog_digests']))
        index['enrichments'] = prior['enrichments']
    # Merge by the fixed problem, retaining old public shape names and references.
    for kernel in data['kernels']:
        old_kernel = next((k for k in merged['kernels'] if k['kernel_id'] == kernel['kernel_id']), None)
        if old_kernel is None:
            merged['kernels'].append(detached(kernel))
            continue
        require(old_kernel['description'] == kernel['description'], 'Kernel declaration changed', 'HISTORY_CONFLICT')
        for method in kernel['algorithms']:
            old_method = next((a for a in old_kernel['algorithms'] if a['algorithm_id'] == method['algorithm_id']), None)
            if old_method is None:
                old_kernel['algorithms'].append(detached(method))
                continue
            require(canonical_json({k: v for k, v in old_method.items() if k not in ('shapes', 'display_name')}) ==
                    canonical_json({k: v for k, v in method.items() if k not in ('shapes', 'display_name')}),
                    'Method declaration changed', 'HISTORY_CONFLICT')
            if 'display_name' in method:
                require('display_name' not in old_method or old_method['display_name'] == method['display_name'],
                        'Method display name changed', 'HISTORY_CONFLICT')
                old_method['display_name'] = method['display_name']
            for s in method['shapes']:
                old_shape = next((x for x in old_method['shapes'] if jcs(x['problem']) == jcs(s['problem'])), None)
                if old_shape is None:
                    require(not any(x['shape_id'] == s['shape_id'] for x in old_method['shapes']), 'Shape ID changed problem', 'HISTORY_CONFLICT')
                    old_method['shapes'].append(detached(s))
                    continue
                for attempt in s['attempts']:
                    old_attempt = next((t for t in old_shape['attempts'] if t['attempt_id'] == attempt['attempt_id']), None)
                    if old_attempt is None:
                        old_shape['attempts'].append(detached(attempt))
                        continue
                    require({k: v for k, v in old_attempt.items() if k != 'runs'} == {k: v for k, v in attempt.items() if k != 'runs'},
                            'Attempt identity/config changed', 'HISTORY_CONFLICT')
                    for run in attempt['runs']:
                        previous = next((r for r in old_attempt['runs'] if r['run_id'] == run['run_id']), None)
                        if previous is None:
                            old_attempt['runs'].append(detached(run))
                        else:
                            _check_run_enrichment(previous, run)
                            previous.update(detached(run))
    problem_aliases = {(k['kernel_id'], a['algorithm_id'], jcs(s['problem'])): s['shape_id']
                       for k in merged['kernels'] for a in k['algorithms'] for s in a['shapes']}
    rows = {_row_key(r): detached(r) for r in old_rows}
    for row in index['rows']:
        row['shape_id'] = problem_aliases.get((row['kernel_id'], row['algorithm_id'], row['problem_digest']), row['shape_id'])
        key, old = _row_key(row), rows.get(_row_key(row))
        if old is not None and _without_generated(old) != _without_generated(row):
            for name in ('kernel_id', 'algorithm_id', 'shape_id', 'problem_digest', 'attempt_id', 'run_id', 'case_id',
                         'identity', 'source_context', 'field_sources', 'measurement_scope'):
                require(old[name] == row[name], 'Immutable provenance changed: ' + name, 'HISTORY_CONFLICT')
            if old['projection_status'] != 'unprojected':
                require(row['projection_status'] == old['projection_status'] and old['rsi_refs'] == row['rsi_refs']
                        and old['source_status'] == row['source_status'], 'Published result was removed or changed', 'HISTORY_CONFLICT')
                _check_run_enrichment({'result': old['result']}, {'result': row['result']})
                for field in ('evidence_refs', 'compiler_links'):
                    require(all(v in row[field] for v in old[field]), 'Evidence was removed', 'HISTORY_CONFLICT')
                index['enrichments'].append({'kind': 'compiler_information_added', 'run_id': row['run_id']})
            else:
                old_result, new_result = old['rsi_refs'].get('result_id'), row['rsi_refs'].get('result_id')
                if old_result is None:
                    if old['source_status']['execution_status'] not in ('not_run', 'running'):
                        # integrate_result records the terminal event before its final
                        # marker. Later marker verification may fill unknown claims,
                        # never replace that already frozen terminal event/state.
                        require(new_result is not None and old['projection_reason'] == 'missing_archived_result'
                                and old['source_status']['scheduling_status'] == 'finished'
                                and old['source_status']['event_id'] is not None
                                and all(old['source_status'][name] == row['source_status'][name]
                                        for name in ('execution_status', 'scheduling_status', 'event_id')),
                                'An immutable terminal result changed', 'HISTORY_CONFLICT')
                    for name in ('task_id', 'workload_id', 'strategy_id', 'plan_id', 'parent_id', 'candidate_id', 'run_id'):
                        require(old['rsi_refs'][name] == row['rsi_refs'][name], 'Pending Run lineage changed', 'HISTORY_CONFLICT')
                    if new_result is None:
                        require(row['projection_status'] == 'unprojected' and row['result'] is None
                                and old['source_status']['event_id'] != row['source_status']['event_id']
                                and row['source_status']['event_id'] is not None, 'Pending state has no new event', 'HISTORY_CONFLICT')
                        require(not (old['source_status']['execution_status'] == 'running'
                                    and row['source_status']['execution_status'] == 'not_run'), 'Run state regressed', 'HISTORY_CONFLICT')
                        event = {'kind': 'run_state_advanced', 'run_id': row['run_id'],
                                 'previous': old['source_status'], 'current': row['source_status']}
                    else:
                        event = {'kind': 'archived_completion_added', 'run_id': row['run_id']}
                else:
                    require(new_result == old_result and row['projection_status'] == 'unprojected'
                            and canonical_json(old['source_status']) == canonical_json(row['source_status'])
                            and canonical_json(old['rsi_refs']) == canonical_json(row['rsi_refs'])
                            and row['projection_reason'] == old['projection_reason'],
                            'An immutable unprojected result changed', 'HISTORY_CONFLICT')
                    for field in ('evidence_refs', 'compiler_links'):
                        require(all(v in row[field] for v in old[field]), 'Evidence was removed', 'HISTORY_CONFLICT')
                    event = {'kind': 'compiler_information_added', 'run_id': row['run_id']}
                index['enrichments'].append(event)
        rows[key] = row
    candidates_with_runs = {r['rsi_refs'].get('candidate_id') for r in rows.values() if r['rsi_refs'].get('run_id') is not None}
    for key, row in list(rows.items()):
        if row['projection_status'] == 'unprojected' and row['rsi_refs'].get('run_id') is None and row['rsi_refs'].get('candidate_id') in candidates_with_runs:
            index['enrichments'].append({'kind': 'unrun_placeholder_superseded', 'candidate_id': row['rsi_refs']['candidate_id'],
                                        'case_id': row['case_id'], 'previous': row['source_status']})
            del rows[key]
    index['rows'] = list(rows.values())
    index['coverage'] = coverage(index['rows'])
    validate_projection_index(index)
    old_baselines = prior.get('baselines', []) if prior else []
    declarations = {canonical_json(b): b for b in old_baselines + index['baselines']}
    index['baselines'] = sorted(declarations.values(), key=canonical_json)
    _apply_baselines(merged, index, old_baselines)
    index['enrichments'] = sorted({canonical_json(e): e for e in index['enrichments']}.values(), key=canonical_json)
    _canonical_order(merged, index)
    if merged['kernels']: _kernel_memory_call(km.validate_memory_input, merged)
    return MemoryProjection(merged, index, incoming.diagnostics)


def _apply_baselines(data, index, old_baselines):
    for declaration in index['baselines']:
        require(set(declaration) == {'kernel_id', 'algorithm_id', 'shape_id', 'context_id', 'result_id'}
                and type(declaration['context_id']) is str and bool(declaration['context_id'])
                and type(declaration['result_id']) is str and bool(declaration['result_id']), 'Invalid baseline declaration')
        matching = [r for r in index['rows'] if all(r[k] == declaration[k] for k in ('kernel_id', 'algorithm_id', 'shape_id'))]
        target = next((s for k in data['kernels'] if k['kernel_id'] == declaration['kernel_id']
                       for a in k['algorithms'] if a['algorithm_id'] == declaration['algorithm_id']
                       for s in a['shapes'] if s['shape_id'] == declaration['shape_id']), None)
        require(target is not None, 'Baseline shape is absent')
        projected = [r for r in matching if r['projection_status'] != 'unprojected']
        contexts = {r['source_context']['id'] if r['source_context'] else None for r in projected}
        selected = [r for r in projected if r['projection_status'] == 'projected'
                    and r['rsi_refs'].get('result_id') == declaration['result_id']
                    and r['source_context']['id'] == declaration['context_id']
                    and r['result']['execution_status'] == 'succeeded' and r['result']['correctness'] == 'pass'
                    and r['result']['latency_us'] is not None]
        good = contexts == {declaration['context_id']} and len(selected) == 1
        if good:
            require(target.get('baseline_run_id') in (None, selected[0]['run_id']), 'Conflicting baseline declarations', 'HISTORY_CONFLICT')
            target['baseline_run_id'] = selected[0]['run_id']
        else:
            require(declaration in old_baselines and len(contexts) > 1,
                    'Baseline needs one exact Context and a successful valid measurement', 'INVALID_BASELINE')
            target.pop('baseline_run_id', None)
            event = {'kind': 'baseline_withdrawn', 'reason': 'multi_context', 'declaration': declaration}
            if event not in index['enrichments']: index['enrichments'].append(event)


def _canonical_order(public_input, index):
    public_input['kernels'].sort(key=lambda k: k['kernel_id'])
    for k in public_input['kernels']:
        k['algorithms'].sort(key=lambda a: a['algorithm_id'])
        for a in k['algorithms']:
            a['shapes'].sort(key=lambda s: s['shape_id'])
            for s in a['shapes']:
                s['attempts'].sort(key=lambda t: t['attempt_id'])
                for t in s['attempts']: t['runs'].sort(key=lambda r: r['run_id'])
    index['rows'].sort(key=lambda r: (r['kernel_id'], r['algorithm_id'], r['shape_id'], r['attempt_id'], r['run_id'] or '', r['case_id']))
