"""Metadata-only PallasKernels ingress. No runner, JAX, execution or Store writes.

Only trusted PK checkouts may be parsed: the import guard is dependency isolation,
not a sandbox for arbitrary Python. The selected loader runs in a fresh explicit
interpreter against a private byte snapshot; the RSI host needs only stdlib.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from functools import wraps
import importlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout

from ..artifacts import ArtifactStore
from ..contracts import ValidationError, canonical_json


_PACKAGES = ('kernels', 'presilicon_ops')
_SPEC_FIELDS = frozenset('name kernel shape dtype seed tiling devices tolerance params'.split())
_UNRESOLVED = ['trace_contract', 'input_bytes', 'output_contract', 'execution_context', 'runtime_build']
_LOCAL_MODULES = frozenset((
    'pallas_kernels', 'pallas_kernels._version', 'pallas_kernels.kernels',
    'pallas_kernels.kernels.config_loader', 'pallas_kernels.kernels.utils',
    'pallas_kernels.kernels.utils.config', 'pallas_kernels.kernels.utils.merge_config',
))


def _fail(message, status='invalid'):
    raise ValidationError(status + ': ' + message)


def _require(condition, message):
    if not condition:
        _fail(message)


def _fields(value, names, label):
    _require(type(value) is dict and set(value) == set(names.split()), 'Invalid ' + label + ' fields')


def _hash(value):
    return sha256(canonical_json(value).encode('utf-8')).hexdigest()


def _detached(value):
    try:
        return json.loads(canonical_json(value))
    except (ValueError, TypeError, RecursionError) as error:
        _fail('Metadata must be finite JSON: ' + str(error))


def _no_links(path):
    for part in (path, *path.parents):
        _require(not part.is_symlink() and not part.is_junction(), 'Linked path is not allowed: ' + str(part))


def _repo(path):
    path = Path(path).absolute()
    _no_links(path)
    _require(path.is_dir(), 'PK checkout is missing')
    return path.resolve()


def _enumeration_error(error):
    raise ValidationError('blocked: Cannot enumerate required directory: ' + str(error)) from error


def _config_ids(directory):
    _no_links(directory)
    _require(directory.is_dir(), 'Config directory is missing')
    try:
        with os.scandir(directory) as entries:
            return sorted(Path(entry.name).stem for entry in entries if entry.name.endswith('.yaml'))
    except OSError as error:
        _enumeration_error(error)


def _snapshot(repo, config_ids):
    paths = [repo / 'pyproject.toml']
    for name in ('pallas_kernels', 'jax_ops'):
        root = repo / name
        _require(root.is_dir(), 'Missing source directory: ' + name)
        _no_links(root)
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=_enumeration_error):
            dirs[:] = sorted(d for d in dirs if d not in {'__pycache__', '.git', '.pytest_cache', 'out', 'ir_dumps', 'build', 'dist'})
            for sub in dirs:
                _no_links(Path(directory) / sub)
            paths.extend(Path(directory) / name for name in files if name.endswith('.py'))
    paths.extend(repo / 'pallas_kernels' / 'configs' / (name + '.yaml') for name in config_ids)
    blobs, folded = {}, set()
    for path in sorted(paths):
        _no_links(path)
        name = path.relative_to(repo).as_posix()
        _require(name.casefold() not in folded, 'Duplicate source path: ' + name)
        folded.add(name.casefold())
        try:
            blobs[name] = path.read_bytes()
        except OSError as error:
            _fail('Cannot read ' + name + ': ' + str(error))
    return {'files': [dict(path=name, digest=sha256(raw).hexdigest(), size=len(raw))
                      for name, raw in sorted(blobs.items())]}, blobs


def _registries(blobs):
    registries, errors, issues = {}, {}, []
    for package in _PACKAGES:
        try:
            path = 'pallas_kernels/' + package + '/registry/lookup.py'
            tree = ast.parse(blobs[path], filename=path)
            tables = [node for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
                      and any(isinstance(target, ast.Name) and target.id == '_RUNNERS'
                              for target in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
            if len(tables) != 1 or not isinstance(tables[0].value, ast.Dict):
                _fail('Registry is not a single literal mapping: ' + package, 'unsupported')
            table = tables[0]
            targets = table.targets if isinstance(table, ast.Assign) else [table.target]
            if len(targets) != 1 or not isinstance(targets[0], ast.Name) or targets[0].id != '_RUNNERS':
                _fail('Registry mapping cannot have assignment aliases: ' + package, 'unsupported')
            runner_names = {value.id for value in table.value.values if isinstance(value, ast.Name)}
            for node in tree.body:
                if node is table:
                    continue
                parents = {child: parent for parent in ast.walk(node) for child in ast.iter_child_nodes(parent)}
                for item in ast.walk(node):
                    if isinstance(item, ast.Name) and item.id in runner_names:
                        _fail('Dynamic runner binding: ' + package, 'unsupported')
                    if not isinstance(item, ast.Name) or item.id != '_RUNNERS':
                        continue
                    parent = parents.get(item)
                    outer = parents.get(parent)
                    in_function = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    read_method = (isinstance(parent, ast.Attribute) and parent.attr in {'get', 'keys', 'values', 'items', 'copy'}
                                   and isinstance(outer, ast.Call) and outer.func is parent)
                    read_builtin = (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name)
                                    and parent.func.id in {'sorted', 'len'} and parent.args == [item] and not parent.keywords)
                    membership = (isinstance(parent, ast.Compare) and parent.comparators == [item]
                                  and len(parent.ops) == 1 and isinstance(parent.ops[0], (ast.In, ast.NotIn)))
                    if not (in_function and isinstance(item.ctx, ast.Load) and (read_method or read_builtin or membership)):
                        _fail('Unsupported registry reference: ' + package, 'unsupported')
            imports = {alias.asname or alias.name: (node.module, alias.name)
                       for node in tree.body if isinstance(node, ast.ImportFrom) and not node.level
                       for alias in node.names}
            found = {}
            for key, value in zip(table.value.keys, table.value.values):
                if not (isinstance(key, ast.Attribute) and key.attr == 'name'
                        and isinstance(key.value, ast.Name) and isinstance(value, ast.Name)
                        and key.value.id == value.id and value.id in imports):
                    _fail('Unsupported registry entry: ' + package, 'unsupported')
                module, symbol = imports[value.id]
                if not module or not module.startswith('pallas_kernels.' + package + '.registry.'):
                    _fail('Runner is outside the selected registry', 'unsupported')
                runner_path = module.replace('.', '/') + '.py'
                runner_tree = ast.parse(blobs[runner_path], filename=runner_path)
                classes = [node for node in runner_tree.body if isinstance(node, ast.ClassDef) and node.name == symbol]
                if len(classes) != 1:
                    _fail('Runner class is not statically available', 'unsupported')
                names = [node.value for node in classes[0].body if isinstance(node, (ast.Assign, ast.AnnAssign))
                         and any(isinstance(target, ast.Name) and target.id == 'name'
                                 for target in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
                if len(names) != 1 or not isinstance(names[0], ast.Constant) or type(names[0].value) is not str:
                    _fail('Runner name is not a literal string', 'unsupported')
                name = names[0].value
                _require(bool(name.strip()), 'Empty runner name')
                row = dict(package=package, implementation=name, runner_path=runner_path, runner_symbol=symbol)
                if name in found:
                    _require(found[name] == row, 'Conflicting runner mapping: ' + name)
                    issues.append(dict(package=package, code='duplicate_mapping', reason='Identical mapping: ' + name))
                found[name] = row
            registries[package] = found
        except (SyntaxError, KeyError) as error:
            errors[package] = 'unsupported: Cannot statically resolve registry: ' + str(error)
        except ValidationError as error:
            errors[package] = str(error)
    return registries, errors, issues


def _resolve(kernel, package, registries, errors):
    choices = _PACKAGES if package == 'auto' else (package,)
    for name in choices:
        if name in errors:
            raise ValidationError(errors[name])
    matches = [registries[name][kernel] for name in choices if kernel in registries[name]]
    _require(len(matches) == 1, 'Unknown or ambiguous implementation: ' + kernel)
    return matches[0]


def _request(value):
    value = _detached(value)
    _fields(value, 'schema_version kind config_id package overrides scope tuning', 'selection request')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1
             and value['kind'] == 'pallaskernels.selection_request.v1', 'Unknown selection request version')
    name = value['config_id']
    _require(type(name) is str and bool(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name)), 'Invalid config_id')
    _require(value['package'] in ('auto', *_PACKAGES), 'Unknown package')
    _fields(value['scope'], 'kind traces', 'scope')
    kind, traces = value['scope']['kind'], value['scope']['traces']
    _require(kind in ('registry_trace', 'public_call'), 'Unknown scope')
    if kind == 'public_call':
        _require(traces is None, 'Public scope cannot select traces')
    else:
        _require(traces == 'all' or (type(traces) is list and bool(traces)
                 and all(type(name) is str and name.strip() for name in traces)
                 and len(set(traces)) == len(traces)), 'Invalid trace request')
    _fields(value['tuning'], 'allowed_paths', 'tuning')
    allowed = value['tuning']['allowed_paths']
    _require(type(allowed) is list and all(type(path) is str for path in allowed)
             and len(set(allowed)) == len(allowed), 'Invalid allowed_paths')
    value['tuning']['allowed_paths'] = sorted(allowed)
    _require(type(value['overrides']) is dict and not (set(value['overrides']) - {'tiling'}),
             'Only explicitly allowed tiling overrides are accepted')
    return value


def _schema(raw):
    _require(type(raw) is dict and _SPEC_FIELDS - {'params'} <= set(raw) <= _SPEC_FIELDS,
             'Missing or unknown config fields')
    _detached(raw)
    for name in ('name', 'kernel', 'dtype'):
        _require(type(raw[name]) is str and bool(raw[name].strip()), 'Invalid ' + name)
    for name in ('shape', 'tiling', 'devices', 'tolerance'):
        _require(type(raw[name]) is dict, name + ' must be an object')
    _require(bool(raw['shape']) and bool(raw['tiling']), 'Shape and tiling cannot be empty')
    _require(type(raw.get('params', {})) is dict, 'Params must be an object')
    _require(type(raw['seed']) is int and raw['seed'] >= 0, 'Seed must be a nonnegative integer')
    devices = raw['devices']
    count = devices.get('num_devices')
    _require(type(count) is int and count > 0, 'Invalid device count')
    if 'mesh_shape' in devices or 'mesh_axes' in devices:
        shape, axes = devices.get('mesh_shape'), devices.get('mesh_axes')
        _require(type(shape) is list and bool(shape) and all(type(n) is int and n > 0 for n in shape), 'Invalid mesh shape')
        _require(type(axes) is list and len(axes) == len(shape)
                 and all(type(a) is str and a.strip() for a in axes) and len(set(axes)) == len(axes), 'Invalid mesh axes')
        _require(math.prod(shape) == count, 'Mesh size differs from device count')


def _same_value_types(original, update):
    if type(original) is not type(update):
        return False
    if type(original) is dict:
        return set(original) == set(update) and all(_same_value_types(value, update[key]) for key, value in original.items())
    if type(original) is list:
        if not original:
            return not update
        if all(_same_value_types(original[0], value) for value in original[1:]):
            return all(_same_value_types(original[0], value) for value in update)
        return len(original) == len(update) and all(_same_value_types(a, b) for a, b in zip(original, update))
    return True


def _tiling_overrides(base, overrides, allowed):
    leaves = {}
    def collect(value, path):
        if type(value) is dict:
            for key, item in value.items():
                collect(item, path + '/' + key.replace('~', '~0').replace('/', '~1'))
        else:
            leaves[path] = value
    collect(base, '/tiling')
    _require(all(path in leaves for path in allowed), 'Allowed paths must be existing tiling leaves')
    def check(original, update, path):
        _require(type(original) is type(update), 'Tiling override changes value type: ' + path)
        if type(update) is dict:
            _require(not (set(update) - set(original)), 'Unknown tiling override')
            for key, value in update.items():
                check(original[key], value, path + '/' + key.replace('~', '~0').replace('/', '~1'))
        else:
            _require(path in allowed, 'Tiling path is not allowed: ' + path)
            _require(_same_value_types(original, update), 'Tiling override changes nested value types: ' + path)
    check(base, overrides.get('tiling', {}), '/tiling')


class _MetadataImports:
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in {'jax', 'jaxlib', 'libtpu', 'jax_ops'}
                or (fullname.startswith('pallas_kernels') and fullname not in _LOCAL_MODULES)):
            _fail('Metadata import is forbidden: ' + fullname, 'blocked')
        return None


def _metadata_main():
    """Private child protocol; receives only paths to a trusted private snapshot."""
    try:
        payload = json.loads(sys.stdin.read())
        sys.meta_path.insert(0, _MetadataImports())
        try:
            import yaml
        except ImportError:
            _fail('Selected metadata interpreter does not provide PyYAML', 'blocked')
        class UniqueLoader(yaml.SafeLoader):
            def __init__(self, stream):
                super().__init__(stream)
                self.checked_mappings = set()

            def flatten_mapping(self, node):
                # Validate explicit keys before merge expansion. A merged value
                # may legitimately be overridden, but duplicate source keys may not.
                if id(node) not in self.checked_mappings:
                    self.checked_mappings.add(id(node))
                    keys = set()
                    for key_node, _ in node.value:
                        key = '<<' if key_node.tag == 'tag:yaml.org,2002:merge' else self.construct_object(key_node)
                        _require(type(key) is str and key not in keys, 'Non-string or duplicate YAML key')
                        keys.add(key)
                super().flatten_mapping(node)
        root = Path(payload['repo'])
        sys.path.insert(0, str(root))
        with redirect_stdout(io.StringIO()):
            module = importlib.import_module('pallas_kernels.kernels.config_loader')
        rows = []
        for query in payload['queries']:
            try:
                path = root / 'pallas_kernels/configs' / (query['config_id'] + '.yaml')
                raw = yaml.load(path.read_bytes(), Loader=UniqueLoader)
                _schema(raw)
                with redirect_stdout(io.StringIO()):
                    base = module.load_kernel_config(query['config_id'], config_dir=path.parent)
                    base_value = asdict(base)
                    _schema(base_value)
                    _tiling_overrides(base_value['tiling'], query['overrides'], query['allowed_paths'])
                    cfg = module.load_kernel_config(query['config_id'], overrides=query['overrides'], config_dir=path.parent)
                    loaded = asdict(cfg)
                    _schema(loaded)
                    _require(set(loaded) == _SPEC_FIELDS, 'Unexpected KernelSpec fields')
                    effective = deepcopy(loaded)
                    effective['tolerance'] = cfg.get_tolerance(cfg.dtype)
                _fields(effective['tolerance'], 'atol rtol', 'effective tolerance')
                for value in effective['tolerance'].values():
                    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                             'Invalid effective tolerance')
                rows.append(dict(loaded_spec=_detached(loaded), effective_config=_detached(effective)))
            except (ValueError, TypeError, KeyError, RecursionError, OSError, yaml.YAMLError) as error:
                message = str(error)
                rows.append(dict(error=message if isinstance(error, ValidationError) else 'invalid: ' + message))
        origins = []
        for name, loaded_module in list(sys.modules.items()):
            if name == 'pallas_kernels' or name.startswith('pallas_kernels.'):
                path = Path(loaded_module.__file__).resolve()
                _require(path.is_relative_to(root) and path.suffix == '.py', 'Wrong installed PK module: ' + name)
                origins.append(dict(module=name, path=path.relative_to(root).as_posix(), digest=sha256(path.read_bytes()).hexdigest()))
        response = dict(rows=rows, origins=origins, versions={'python': sys.version.split()[0], 'pyyaml': yaml.__version__})
    except Exception as error:
        response = dict(error=str(error) if isinstance(error, ValidationError) else 'blocked: Metadata loader failed: ' + str(error))
    sys.stdout.write(canonical_json(response))


def _metadata(blobs, queries, metadata_python):
    python = Path(metadata_python).absolute()
    if not python.is_file():
        _fail('Selected metadata interpreter is missing: ' + str(python), 'blocked')
    source_root = str(Path(__file__).resolve().parents[2])
    bootstrap = ('import sys; sys.path.insert(0, ' + repr(source_root) + '); '
                 'from rsi_kernel_agent.workflow.pallaskernels_input import _metadata_main; _metadata_main()')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    for name in ('PYTHONPATH', 'PYTHONHOME', 'PALLAS_KERNELS_CONFIG_DIR'):
        env.pop(name, None)
    with tempfile.TemporaryDirectory(prefix='rsi-pk-metadata-') as directory:
        root = Path(directory)
        for path, raw in blobs.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        # Preserve source/YAML bytes; query insertion order matters only to output.
        payload = json.dumps(dict(repo=str(root), queries=queries), ensure_ascii=False, allow_nan=False)
        try:
            process = subprocess.run([str(python), '-I', '-B', '-X', 'utf8', '-c', bootstrap],
                                     input=payload, capture_output=True, text=True, encoding='utf-8',
                                     cwd=root, env=env, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as error:
            _fail('Cannot run metadata interpreter: ' + str(error), 'blocked')
        if process.returncode:
            _fail('Metadata process failed: ' + process.stderr[-2000:], 'blocked')
        try:
            result = json.loads(process.stdout)
        except ValueError:
            _fail('Metadata process did not return JSON', 'blocked')
        if 'error' in result:
            raise ValidationError(result['error'])
        _require(len(result['rows']) == len(queries), 'Metadata response lost a config')
        for origin in result['origins']:
            _require(origin['module'] in _LOCAL_MODULES and origin['path'] in blobs
                     and origin['digest'] == sha256(blobs[origin['path']]).hexdigest(), 'Imported loader bytes differ')
        return result


def _query(config_id, request=None):
    return dict(config_id=config_id, overrides={} if request is None else request['overrides'],
                allowed_paths=[] if request is None else request['tuning']['allowed_paths'])


def _public_errors(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except ValidationError as error:
            if str(error).startswith(('invalid:', 'blocked:', 'unsupported:')):
                raise
            raise ValidationError('invalid: ' + str(error)) from error
        except (OSError, subprocess.SubprocessError) as error:
            raise ValidationError('blocked: ' + str(error)) from error
    return wrapped


@_public_errors
def list_pk_configs(repo: Path, *, metadata_python: Path) -> dict:
    """List bundled YAML metadata; unresolved or bad rows never vanish."""
    repo = _repo(repo)
    directory = repo / 'pallas_kernels/configs'
    ids = _config_ids(directory)
    snapshot, blobs = _snapshot(repo, ids)
    registries, errors, issues = _registries(blobs)
    try:
        response = _metadata(blobs, [_query(name) for name in ids], metadata_python)
        results = response['rows']
        blocked_rows = [(name, row['error']) for name, row in zip(ids, results)
                        if row.get('error', '').startswith('blocked:')]
        blocked = bool(blocked_rows)
        issues.extend(dict(code='metadata_blocked', config_id=name, reason=reason) for name, reason in blocked_rows)
    except ValidationError as error:
        if not str(error).startswith('blocked:'):
            raise
        results, blocked = [dict(error=str(error)) for _ in ids], True
        issues.append(dict(code='metadata_blocked', reason=str(error)))
    _require(_config_ids(directory) == ids
             and _snapshot(repo, ids)[0] == snapshot, 'Checkout changed during metadata discovery')
    entries = []
    for name, result in zip(ids, results):
        path = 'pallas_kernels/configs/' + name + '.yaml'
        row = dict(config_id=name, config_path=path, raw_yaml_digest=sha256(blobs[path]).hexdigest(),
                   spec_name=None, kernel=None, package=None, registry_entry=None, status='resolved', reason=None)
        try:
            _require(bool(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name)), 'Invalid config_id')
            if 'error' in result:
                raise ValidationError(result['error'])
            spec = result['loaded_spec']
            row.update(spec_name=spec['name'], kernel=spec['kernel'])
            registry = _resolve(spec['kernel'], 'auto', registries, errors)
            row.update(package=registry['package'], registry_entry=registry)
        except ValidationError as error:
            message = str(error)
            row.update(status='invalid' if message.startswith('invalid:') else 'unsupported', reason=message)
        entries.append(row)
    status = 'blocked' if blocked else ('complete' if all(r['status'] == 'resolved' for r in entries) else 'partial')
    return dict(schema_version=1, kind='pallaskernels.catalog.v1', status=status, entries=entries, issues=issues)


def _selection(repo, request, metadata_python):
    request = _request(request)
    repo = _repo(repo)
    snapshot, blobs = _snapshot(repo, [request['config_id']])
    registries, errors, _ = _registries(blobs)
    response = _metadata(blobs, [_query(request['config_id'], request)], metadata_python)
    _require(_snapshot(repo, [request['config_id']])[0] == snapshot, 'Checkout changed during metadata selection')
    result = response['rows'][0]
    if 'error' in result:
        raise ValidationError(result['error'])
    cfg = result['effective_config']
    registry = _resolve(cfg['kernel'], request['package'], registries, errors)
    raw = blobs['pallas_kernels/configs/' + request['config_id'] + '.yaml']
    fixed = {name: cfg[name] for name in ('kernel', 'shape', 'dtype', 'seed', 'devices', 'params', 'tolerance')}
    fixed['scope'] = request['scope']
    value = dict(schema_version=1, kind='pallaskernels.selection.v1', request=request, registry=registry,
                 loaded_spec=result['loaded_spec'], effective_config=cfg,
                 comparison=dict(fixed_fields=fixed, allowed_paths=request['tuning']['allowed_paths']),
                 snapshot=snapshot, identity=dict(raw_yaml_digest=sha256(raw).hexdigest(),
                 config_digest=_hash(cfg), source_snapshot_digest=_hash(snapshot)), unresolved=list(_UNRESOLVED))
    value['identity']['selection_digest'] = _hash(value)
    commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10)
    value['provenance'] = dict(repo_commit=commit.stdout.strip() if commit.returncode == 0 else None,
                              metadata_python=str(Path(metadata_python).absolute()),
                              loader_path=str(repo / 'pallas_kernels/kernels/config_loader.py'),
                              metadata_versions=response['versions'])
    return _detached(value), blobs


@_public_errors
def select_pk_config(repo: Path, request: dict, *, metadata_python: Path) -> dict:
    """Select and pin metadata, retaining all five unresolved execution contracts."""
    return _selection(repo, request, metadata_python)[0]


@_public_errors
def freeze_pk_selection(artifacts: ArtifactStore, repo: Path, selection: dict,
                        *, metadata_python: Path) -> dict:
    """Archive verified metadata bytes in the existing ArtifactStore, never a Run.

    The supplied selection is re-derived, not treated as permission to change a
    frozen policy. Its original location provenance is retained across relocation;
    a new parsing environment version requires a new explicit selection.
    """
    selected = _detached(selection)
    _fields(selected, 'schema_version kind request registry loaded_spec effective_config comparison '
            'snapshot identity provenance unresolved', 'selection')
    _fields(selected['provenance'], 'repo_commit metadata_python loader_path metadata_versions', 'provenance')
    provenance = selected['provenance']
    _require(provenance['repo_commit'] is None or (type(provenance['repo_commit']) is str
             and bool(re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', provenance['repo_commit']))), 'Invalid commit provenance')
    for key in ('metadata_python', 'loader_path'):
        _require(type(provenance[key]) is str and bool(provenance[key].strip()), 'Invalid provenance ' + key)
    current, blobs = _selection(repo, selected['request'], metadata_python)
    expected, supplied = deepcopy(current), deepcopy(selected)
    expected.pop('provenance')
    supplied.pop('provenance')
    _require(canonical_json(expected) == canonical_json(supplied), 'Selection or checkout changed before freezing')
    _require(current['provenance']['metadata_versions'] == provenance['metadata_versions'],
             'Metadata environment changed; select again explicitly')
    # All validation completes before any artifact is published. Files are the
    # same captured bytes parsed above, not another read of the active checkout.
    for raw in blobs.values():
        artifacts.put(raw)
    def put(value):
        return asdict(artifacts.put(canonical_json(value).encode('utf-8')))
    raw = blobs['pallas_kernels/configs/' + selected['request']['config_id'] + '.yaml']
    return dict(schema_version=1, kind='pallaskernels.frozen_input.v1',
                selection_ref=put(selected), raw_yaml_ref=asdict(artifacts.put(raw)),
                loaded_spec_ref=put(selected['loaded_spec']), config_ref=put(selected['effective_config']),
                source_snapshot_ref=put(selected['snapshot']), unresolved=list(_UNRESOLVED))
