"""Offline LLOscope boundary. Dumps are data; no compiler, shell or network tools."""
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module, metadata
from pathlib import Path
import math
import os
import re
import stat
import sys
import tempfile

from .diagnostic_contracts import (artifact, detached, digest, fields, parse_diagnostic_json,
                                   require, text)
from ..contracts import canonical_json
from ..workflow.real_protocol import relative_path

MAX_FILES = 4096
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
SDK_VERSION = '0.3.4'
SUPPORTED_SDK_VERSIONS = ('0.2.0', '0.3.1', '0.3.4')
SDK_SCHEMA = 3
ADAPTER_REVISION = '3'
DIFF_OPTIONS = dict(allow_cross_backend=False, axes=None, review_pair=None, unit=None)


def _path(value):
    relative_path(value)
    parts = value.split('/')
    require(len(parts) <= 32, 'Dump path exceeds depth limit')
    for part in parts:
        require(not re.search(r'[<>"|?*\x00-\x1f]', part) and part.rstrip(' .') == part
                and not re.fullmatch(r'(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?', part),
                'Nonportable dump path')
    return value


def _stat(path):
    info = path.lstat()
    require(not path.is_symlink() and not (hasattr(path, 'is_junction') and path.is_junction())
            and not (getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)),
            'Dump paths cannot contain links or reparse points')
    require(stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode), 'Dump contains a nonregular file')
    return info


def _scan(root):
    rows, keys = {}, set()
    for folder, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(folder) / name
            rel = _path(path.relative_to(root).as_posix())
            require(rel.casefold() not in keys, 'Dump path case collision')
            keys.add(rel.casefold())
            info = _stat(path)
            if stat.S_ISREG(info.st_mode):
                require(info.st_size <= MAX_FILE_BYTES, 'Dump file exceeds size limit')
                rows[rel] = (info.st_size, info.st_mtime_ns, info.st_ino)
                require(len(rows) <= MAX_FILES, 'Dump exceeds file count limit')
    require(sum(row[0] for row in rows.values()) <= MAX_TOTAL_BYTES, 'Dump exceeds total size limit')
    return rows


def _manifest(manifest, files, *, revision=ADAPTER_REVISION):
    """Validate known artifact-bearing fields, not source attribution text."""
    def reference(value, expected=None):
        name = _path(value)
        require(name in files, 'Manifest references absent dump file: ' + name)
        if expected is not None:
            require(files[name]['digest'] == expected, 'Manifest file hash differs: ' + name)
    if manifest.get('entry_inventory_file') is not None:
        reference(manifest['entry_inventory_file'])
    roles = {'allocations': 'post-delay-converter', 'bundles': 'final_bundles',
             'resources': 'final_hlo-static-per-bundle-utilization', 'schedule': 'schedule-analysis_final_bundles'}
    for module in manifest.get('modules', {}).values():
        require(type(module) is dict, 'Invalid manifest module')
        if revision in ('2', '3') and 'cycle_tool' in module:
            model = module['cycle_tool']
            require(type(model) is dict, 'Invalid cycle model record')
            if 'jaxpr' in model or 'sha256' in model:
                require(type(model.get('sha256')) is str and re.fullmatch('[0-9a-f]{64}', model['sha256']),
                        'Cycle JAXPR requires a full content hash')
                reference(model.get('jaxpr'), model['sha256'])
        for key in ('opt_hlo_file',):
            if module.get(key) is not None:
                reference(module[key], module.get('hlo_sha256'))
        for listing, hashes in module.get('companion_sha256', {}).items():
            reference(listing)
            match = re.fullmatch(r'(\d+-.+)-\d+-final_bundles\.txt', Path(listing).name)
            require(match is not None, 'Companion hash lacks a final listing')
            for role, expected in hashes.items():
                require(role in roles, 'Unknown companion pass role')
                candidates = [name for name in files if Path(name).parent == Path(listing).parent
                              and re.fullmatch(re.escape(match[1]) + r'-\d+-' + re.escape(roles[role]) + r'\.txt', Path(name).name)]
                require(len(candidates) == 1, 'Missing or ambiguous companion hash target')
                reference(candidates[0], expected)
        for key in ('mosaic_ir',):
            for value in module.get(key, {}).values(): reference(value)
        for value in module.get('emitted_listings', []): reference(value)
        for path, expected in module.get('listing_sha256', {}).items(): reference(path, expected)
        for call, expected in module.get('mosaic_sha256', {}).items():
            require(call in module.get('mosaic_ir', {}), 'Unbound Mosaic hash')
            reference(module['mosaic_ir'][call], expected)
        for entries in module.get('inlined_without_dump', {}).values():
            if type(entries) is list:
                for entry in entries:
                    if type(entry) is dict and 'file' in entry: reference(entry['file'])
    for paths in manifest.get('traces', {}).values():
        for value in paths: reference(value)
    for entries in manifest.get('diagnostics', {}).values():
        for entry in entries:
            for value in entry.get('passes', {}).values(): reference(value)
            if entry.get('opt_hlo_file') is not None: reference(entry['opt_hlo_file'])
            for path, expected in entry.get('pass_sha256', {}).items(): reference(path, expected)


def _role(path):
    if path == 'manifest.json': return 'manifest'
    if path.endswith('.mlir'): return 'mlir'
    if 'hlo' in Path(path).name and 'utilization' not in path: return 'hlo'
    for suffix, role in (('schedule-analysis_final_bundles.txt', 'schedule'), ('final_bundles.txt', 'bundles'),
                         ('post-delay-converter.txt', 'allocations'), ('utilization.txt', 'resources')):
        if path.endswith(suffix): return role
    return 'other'


def snapshot_dump(artifacts, dump_dir: Path, *, revision=ADAPTER_REVISION) -> dict:
    require(revision in ('1', '2', '3'), 'Unsupported LLO adapter revision')
    root = Path(dump_dir).absolute()
    for path in (root, *root.parents): _stat(path)
    require(root.is_dir(), 'Dump root must be a directory')
    initial = _scan(root)
    require(bool(initial), 'Empty dump')
    rows, data, total = [], {}, 0
    for path in sorted(initial):
        raw = (root / path).read_bytes()
        total += len(raw)
        require(len(raw) <= MAX_FILE_BYTES and total <= MAX_TOTAL_BYTES, 'Dump changed beyond size limits')
        data[path] = raw
        rows.append(dict(path=path, role=_role(path), artifact_ref=asdict(artifacts.put(raw))))
    files = {r['path']: r['artifact_ref'] for r in rows}
    if 'manifest.json' in data:
        try:
            _manifest(parse_diagnostic_json(data['manifest.json']), files, revision=revision)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError('Malformed dump manifest') from error
    require(_scan(root) == initial, 'Dump changed while importing')
    for path, raw in data.items():
        _stat(root / path)
        require((root / path).read_bytes() == raw, 'Dump bytes changed while importing')
    body = dict(manifest_ref=files.get('manifest.json'), files=rows)
    return {**body, 'inventory_digest': digest(body)}


def validate_inventory(artifacts, inventory, *, revision=ADAPTER_REVISION):
    fields(inventory, 'manifest_ref files inventory_digest', 'dump inventory')
    require(inventory['inventory_digest'] == digest({k: inventory[k] for k in ('manifest_ref', 'files')}),
            'Dump inventory digest differs')
    require(type(inventory['files']) is list and 0 < len(inventory['files']) <= MAX_FILES, 'Invalid dump file count')
    found, keys, total = {}, set(), 0
    for row in inventory['files']:
        fields(row, 'path role artifact_ref', 'dump file')
        path = _path(row['path'])
        require(path.casefold() not in keys and row['role'] == _role(path), 'Conflicting dump inventory path or role')
        keys.add(path.casefold())
        ref = artifact(row['artifact_ref'])
        require(ref.size <= MAX_FILE_BYTES, 'Dump file exceeds size limit')
        total += ref.size
        found[path] = artifacts.read(ref)
    require(total <= MAX_TOTAL_BYTES, 'Dump exceeds total size limit')
    refs = {r['path']: r['artifact_ref'] for r in inventory['files']}
    require(inventory['manifest_ref'] == refs.get('manifest.json'), 'Manifest reference differs')
    if 'manifest.json' in found:
        _manifest(parse_diagnostic_json(found['manifest.json']), refs, revision=revision)
    return found


@contextmanager
def _mirror(artifacts, inventory):
    files = validate_inventory(artifacts, inventory)
    with tempfile.TemporaryDirectory(prefix='rsi-llo-') as directory:
        root = Path(directory)
        for relative, raw in files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        yield root


def sdk_json(value):
    if type(value) is dict:
        result = {}
        for key, item in value.items():
            require(type(key) in (int, str), 'Unsupported SDK JSON key')
            name = str(key)
            require(name not in result, 'SDK JSON key conversion collision')
            result[name] = sdk_json(item)
        return result
    if type(value) in (list, tuple): return [sdk_json(v) for v in value]
    canonical_json(value)
    return value


def _sdk():
    version = metadata.version('lloscope')
    require(version in SUPPORTED_SDK_VERSIONS, 'Unsupported LLOscope version')
    require(all(ep.name == 'google_tpu' for ep in metadata.entry_points(group='lloscope.backends')),
            'Additional LLOscope backend plugins are not allowed')
    sdk = import_module('lloscope')
    require(import_module('lloscope.ir.schema').SCHEMA_VERSION == SDK_SCHEMA, 'Unsupported LLOscope schema')
    root = Path(sdk.__file__).parent
    files = [{'path': p.relative_to(root).as_posix(), 'sha256': sha256(p.read_bytes()).hexdigest()}
             for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py', '.html', '.js', '.css', '.json')]
    return sdk, dict(kind='external_offline_dump', sdk_version=version, sdk_schema=SDK_SCHEMA,
                     adapter_revision=ADAPTER_REVISION, sdk_files=files, sdk_fingerprint=digest(files),
                     python=sys.version.split()[0])


def _profile(sdk, value):
    if value is None:
        return sdk.HardwareProfile('unspecified')
    fields(value, 'name vmem_bytes peak_bf16_tflops hbm_bw_gbps basis_ref', 'hardware profile')
    text(value['name']); artifact(value['basis_ref'])
    for name in ('vmem_bytes', 'peak_bf16_tflops', 'hbm_bw_gbps'):
        item = value[name]
        require(item is None or type(item) in (int, float) and math.isfinite(item) and item > 0, 'Invalid hardware value')
    require(value['vmem_bytes'] is None or type(value['vmem_bytes']) is int, 'VMEM bytes must be integer')
    return sdk.HardwareProfile(**{k: v for k, v in value.items() if k != 'basis_ref'})


def _metric(value, unit, kind, scope, refs, reason='No supported static value for this pass'):
    require(value is None or type(value) in (int, float) and math.isfinite(value) and value >= 0,
            'Invalid static numeric value')
    return dict(value=value, unit=unit, evidence_kind=kind, scope=scope, basis_refs=refs,
                availability='available' if value is not None else 'unavailable',
                reason=None if value is not None else reason)


def normalize_sdk_report(raw: dict, *, inventory: dict, revision='1', cycle_records=None) -> dict:
    require(revision in ('1', '2', '3'), 'Unsupported LLO adapter revision')
    raw = sdk_json(raw)
    require(type(raw.get('schema_version')) is int and raw['schema_version'] == SDK_SCHEMA
            and raw.get('backend') == 'google_tpu' and type(raw.get('units')) is list, 'Unsupported SDK report')
    files = {row['path']: row['artifact_ref'] for row in inventory['files']}
    units = []
    for index, unit in enumerate(raw['units']):
        require(type(unit) is dict, 'Invalid SDK unit')
        evidence = unit.get('evidence_files', {})
        require(type(evidence) is dict and all(_path(p) in files for p in evidence.values()), 'Unit has unarchived evidence path')
        refs = [files[evidence[key]] for key in sorted(evidence)]
        scope = {k: unit.get(k) for k in ('name', 'compilation_id', 'trace', 'call_site')}
        scope.update(kind='static_listing', unit_index=index, loop_multiplicity='unknown')
        metrics = {}
        for key, units_name, kind in (
            ('listed_bundles', 'bundle', 'code_fact'), ('scheduled_bundles', 'bundle', 'code_fact'),
            ('resource_rows', 'row', 'code_fact'), ('listed_vmem_spills', 'count', 'code_fact'),
            ('listed_vmem_fills', 'count', 'code_fact'), ('scoped_vmem_bytes', 'byte', 'code_fact'),
            ('estimated_cycles', 'cycle_estimate', 'compiler_estimated'),
            ('flops', 'FLOP', 'compiler_estimated'), ('hbm_bytes', 'byte', 'compiler_estimated')):
            metrics[key] = _metric(unit.get(key), units_name, kind, scope, refs)
        roof = unit.get('roofline_vliw') or {}
        metrics['schedule_floor'] = _metric(roof.get('ideal_onchip_cycles') if roof.get('status') == 'available' else None,
                                           'bundle_lower_bound', 'model_predicted', scope, refs)
        units.append(dict(unit_id=str(index), locator=scope, metrics=metrics, evidence_files=evidence,
                          comparison_issue=unit.get('comparison_issue'), warnings=unit.get('warnings', []),
                          cost_source=unit.get('cost_source'), cost_model=unit.get('cost_model'),
                          tracks=unit.get('tracks', {}), roofline_vliw=unit.get('roofline_vliw'),
                          coverage='partial' if unit.get('comparison_issue') or any(
                              name not in evidence for name in ('bundles', 'schedule', 'resources', 'allocations')) else 'available'))
    summary = dict(schema_version=1 if revision == '1' else 2, sdk_schema=SDK_SCHEMA, evidence_kind='compiler_estimated',
                   dump_directory='artifact-tree:' + inventory['inventory_digest'], units=units,
                   compiler=raw.get('compiler', {}), topology=raw.get('topology'),
                   provenance=raw.get('provenance', {}), warnings=raw.get('warnings', []),
                   coverage='partial' if not units or any(u['coverage'] != 'available' for u in units) else 'available')
    if revision in ('2', '3'):
        summary['entry_cycle_models'] = _cycle_models(
            raw.get('provenance', {}).get('cycle_tool', {}) if cycle_records is None else cycle_records, inventory)
    return detached(summary)


def validate_cycle_provenance(raw, artifacts, inventory, *, sdk_version=None):
    manifest = (parse_diagnostic_json(artifacts.read(artifact(inventory['manifest_ref'])))
                if inventory['manifest_ref'] else {})
    expected = {name: module['cycle_tool'] for name, module in manifest.get('modules', {}).items()
                if type(module.get('cycle_tool')) is dict}
    provenance = raw.get('provenance', {})
    # 0.2.0 predates cycle_tool propagation. Keep its raw SDK report unchanged;
    # the RSI summary may still consume the separately verified manifest records.
    if sdk_version != '0.2.0' or 'cycle_tool' in provenance:
        require(canonical_json(provenance.get('cycle_tool', {})) == canonical_json(expected),
                'Cycle models differ from archived manifest')
    return expected


def _cycle_models(models, inventory):
    require(type(models) is dict, 'Invalid entry cycle models')
    files = {row['path']: row['artifact_ref'] for row in inventory['files']}
    result = {}
    for entry, record in models.items():
        text(entry, 'cycle model entry')
        require(type(record) is dict, 'Invalid cycle model record')
        refs = [inventory['manifest_ref']] if inventory['manifest_ref'] else []
        if 'jaxpr' in record:
            path = _path(record['jaxpr'])
            require(path in files and files[path]['digest'] == record.get('sha256'), 'Cycle JAXPR identity differs')
            refs.append(files[path])
        value = record.get('cycles')
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        reason = record.get('reason') or ('No valid archived cycle estimate' if not valid else None)
        scope = dict(kind='whole_entry', trace=entry, model_scope=record.get('scope'))
        metric = _metric(value if valid and not reason else None, 'cycle_estimate', 'model_predicted', scope, refs,
                         reason or 'No archived cycle estimate')
        categories = record.get('category_cycles', {})
        require(type(categories) is dict, 'Invalid cycle resource categories')
        result[entry] = dict(cycles=metric, category_cycles={k: v for k, v in categories.items()
            if type(v) in (int, float) and math.isfinite(v) and v >= 0},
            metadata={k: record.get(k) for k in ('profile', 'version', 'model', 'hardware', 'source',
                                               'bound_controls', 'kernel_type', 'overlap_alpha', 'jaxpr', 'sha256')},
            category_semantics='May overlap; do not sum or interpret as device timing')
    return result


def _html_report(artifacts, report, version):
    try:
        # An arbitrary local Viewer override is not covered by the installed SDK fingerprint.
        require(not os.environ.get('LLOSCOPE_TPU_VIEWER'), 'Custom Viewer overrides are not supported by this adapter')
        from lloscope.render.html import render_scan_html
        reason = None
        viewer = 'unsupported'
        if version in ('0.3.1', '0.3.4'):
            from lloscope.render.tpu_viewer import offline_viewer
            embedded = offline_viewer()
            reason = embedded.issue or None
            viewer = 'available' if embedded.document and not reason else 'unavailable'
        document = render_scan_html(report).encode('utf-8')
        require(len(document) <= MAX_FILE_BYTES, 'HTML report exceeds artifact size limit')
        return dict(status='partial' if reason else 'available', artifact_ref=asdict(artifacts.put(document)),
                    reason=reason, viewer=viewer)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as error:
        return dict(status='failed', artifact_ref=None, reason=type(error).__name__ + ': ' + str(error)[:500],
                    viewer='unavailable')


def _put(artifacts, value):
    return asdict(artifacts.put(canonical_json(value).encode('utf-8')))


def analyze_dump(artifacts, inventory: dict, *, hardware_profile=None) -> dict:
    validate_inventory(artifacts, inventory)
    if hardware_profile is not None:
        artifacts.read(artifact(hardware_profile['basis_ref']))
    producer = dict(kind='external_offline_dump', sdk_version=None, sdk_schema=None, adapter_revision=ADAPTER_REVISION,
                    sdk_files=[], sdk_fingerprint=None, python=sys.version.split()[0], hardware_profile=hardware_profile)

    def unavailable(status, reason):
        return dict(producer=producer, analysis=dict(status=status, raw_report_ref=None, summary_ref=None,
            cache_key=None, reason=reason, html=dict(status='unavailable', artifact_ref=None,
                                                    reason='LLO analysis is not available', viewer='unavailable')))

    try:
        sdk, identity = _sdk()
    except (ModuleNotFoundError, metadata.PackageNotFoundError):
        return unavailable('unavailable', 'Optional LLOscope package is not installed')
    except ValueError as error:
        return unavailable('unsupported', str(error)[:500])
    producer.update(identity)
    profile = _profile(sdk, hardware_profile)
    try:
        with _mirror(artifacts, inventory) as root:
            report = sdk.load(root, profile=profile, backend='google_tpu', jobs=1)
            raw = sdk_json(report.to_dict())
            require(any(
                any(role in unit.get('evidence_files', {}) and _count(unit.get(metric)) is not None
                    for role, metric in (('bundles', 'listed_bundles'), ('schedule', 'scheduled_bundles'),
                                         ('resources', 'resource_rows')))
                or ('allocations' in unit.get('evidence_files', {}) and type(unit.get('memory_spaces')) is dict)
                for unit in raw.get('units', [])), 'No parsed LLO pass evidence; HLO or manifest declarations alone are insufficient')
            cycles = validate_cycle_provenance(raw, artifacts, inventory, sdk_version=producer['sdk_version'])
            summary = normalize_sdk_report(raw, inventory=inventory, revision=ADAPTER_REVISION, cycle_records=cycles)
            html = _html_report(artifacts, report, producer['sdk_version'])
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        return unavailable('failed', type(error).__name__ + ': ' + str(error)[:500])
    return dict(producer=producer, analysis=dict(status='parsed', raw_report_ref=_put(artifacts, raw),
                summary_ref=_put(artifacts, summary), cache_key=digest([inventory['inventory_digest'], producer]),
                reason=None, html=html))


_DIFF_METRICS = ('bundles', 'spills', 'loop_spills', 'vmem', 'stretch')


def _folder(unit):
    paths = [unit.get('evidence_files', {})[role] for role in ('bundles', 'schedule', 'resources', 'allocations')
             if role in unit.get('evidence_files', {})]
    parents = {Path(_path(path)).parent.as_posix() for path in paths}
    return next(iter(parents)) if len(parents) == 1 else None


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _diff_values(unit):
    """Verify the SDK v3 scalar projection from the frozen unit, without SDK imports."""
    values = dict.fromkeys(_DIFF_METRICS)
    if unit is None: return values
    counts = [unit.get(k) for k in ('scheduled_bundles', 'resource_rows', 'listed_bundles') if unit.get(k) is not None]
    aligned = len(counts) >= 2 and all(_count(n) is not None for n in counts) and len(set(counts)) == 1
    if aligned: values['bundles'] = _count(unit.get('scheduled_bundles'))
    values['vmem'] = _count(unit.get('scoped_vmem_bytes'))
    roof = unit.get('roofline_vliw') or {}
    if not aligned or _folder(unit) is None or roof.get('status') == 'unaligned': return values
    tracks = unit.get('tracks', {})
    valid = True
    for child, parent, listed in (('VSTORE:SPILL', 'VSTORE', 'listed_vmem_spills'),
                                  ('VLOAD:FILL', 'VLOAD', 'listed_vmem_fills')):
        track, total = tracks.get(child), tracks.get(parent)
        count = _count(unit.get(listed))
        if not track or count is None or _count(track.get('capacity')) is None or track.get('used_slots') != count:
            valid = False
            break
        if unit.get('resource_rows') is not None and count > unit['resource_rows'] * track['capacity']: valid = False
        if total and (_count(total.get('used_slots')) is None or count > total['used_slots']): valid = False
    if valid:
        values['spills'] = unit['listed_vmem_spills'] + unit['listed_vmem_fills']
        loop = (unit.get('bundle_details') or {}).get('in_loop') or {}
        rows, listed = _count(loop.get('listed_bundles')), _count(unit.get('listed_bundles'))
        loop_valid = rows is not None and listed is not None and rows <= listed
        for child, parent, key, total_key in (('VSTORE:SPILL', 'VSTORE', 'vmem_spills', 'listed_vmem_spills'),
                                              ('VLOAD:FILL', 'VLOAD', 'vmem_fills', 'listed_vmem_fills')):
            inside = _count(loop.get(key))
            capacity = tracks[child]['capacity']
            if parent in tracks: capacity = min(capacity, tracks[parent]['capacity'])
            if not loop_valid or inside is None or inside > capacity * rows or not 0 <= unit[total_key] - inside <= capacity * (listed - rows):
                loop_valid = False
        if loop_valid: values['loop_spills'] = loop['vmem_spills'] + loop['vmem_fills']
    if roof.get('status') == 'available':
        stretch = _count(roof.get('schedule_stretch_bundles'))
        if stretch is not None and (values['bundles'] is None or stretch <= values['bundles']): values['stretch'] = stretch
    return values


def _row_units(report, row, side):
    name = (row.get('candidate_name') or row['name']) if side == 'after' else row['name']
    trace = (row.get('candidate_trace') or row.get('trace')) if side == 'after' else row.get('trace')
    folder = (row.get('candidate_folder') or row['folder']) if side == 'after' else row['folder']
    candidates = [(i, u) for i, u in enumerate(report['units'])
                  if u['name'] == name and u.get('trace') == trace]
    if row.get('call_site'):
        candidates = [(i, u) for i, u in candidates if u.get('call_site') == row['call_site']]
    if row['status'] != 'ambiguous':
        candidates = [(i, u) for i, u in candidates if (_folder(u) or '.') == folder]
    ids = row[side + '_ids']
    require(type(ids) is list and all(type(v) is str for v in ids), 'Invalid comparison unit IDs')
    selected = [(i, u) for i, u in candidates if u.get('compilation_id') in ids or not u.get('compilation_id') and not ids]
    require(sorted(u['compilation_id'] for _, u in selected if u['compilation_id']) == sorted(ids),
            'Comparison names unknown or ambiguous frozen units')
    if not ids and candidates and row['status'] in ('added', 'removed'):
        # Empty-ID XLA units still have a name/trace locator; only the missing side is empty.
        absent = side == 'before' and row['status'] == 'added' or side == 'after' and row['status'] == 'removed'
        if absent: selected = []
    if row['status'] == 'matched':
        require(len(selected) == len(candidates) == 1, 'Matched row must cover a unique frozen unit')
        if row.get('call_site'):
            require(sum(u.get('trace') == trace and u.get('call_site') == row['call_site']
                        for u in report['units']) == 1, 'Matched call site is ambiguous in frozen report')
    return selected


def _pair_provenance(left, right, a, b, *, model_diagnostics=False):
    """Conservative static pairing proof, independent of the asserted diff status."""
    for report, unit in ((left, a), (right, b)):
        p = report.get('provenance', {})
        if p.get('version') != 2 or not p.get('manifest_sha256') or unit.get('comparison_issue'): return False
        if not all(report.get('compiler', {}).get(k) for k in ('jax', 'jaxlib', 'libtpu')) or not report.get('topology'): return False
        trace = unit.get('trace')
        work = p.get('workload') or {}
        inputs = p.get('inputs', {}).get(trace)
        if not work.get('provider') or not work.get('kernel') or not p.get('mesh'): return False
        if not inputs or not all(type(row.get('shape')) is list and all(type(n) is int and n >= 0 for n in row['shape'])
                                 and row.get('dtype') and row.get('sharding') for row in inputs): return False
        if p.get('hlo_inputs', {}).get(trace) is None or p.get('trace_settings', {}).get(trace) is None: return False
        if unit.get('call_kind') in (None, 'unknown') or unit.get('compiler_flags') is None: return False
        if not unit.get('source', {}).get('op_name') or not unit.get('call_site'): return False
        if p.get('native') and not p.get('provider_version'): return False
        if work.get('provider') == 'jax':
            params, requested = work.get('params'), p.get('requested_static')
            if type(params) is not dict or type(requested) is not dict: return False
            if any(key in params and canonical_json(params[key]) != canonical_json(value) for key, value in requested.items()): return False
        if not all(type(p.get('compile_settings', {}).get(k)) is list for k in ('XLA_FLAGS', 'LIBTPU_INIT_ARGS')): return False
    if any(canonical_json(left.get(k)) != canonical_json(right.get(k)) for k in ('backend', 'compiler', 'topology')): return False
    # Ignore only artifact navigation/content identities. New/unknown context keys
    # remain significant: a forged status must not erase implementation or seed changes.
    content_keys = {'manifest_sha256', 'compiled_entries', 'module_listings'}
    if model_diagnostics:
        # Separately verified model output is not a static compilation context axis.
        content_keys.add('cycle_tool')
    contexts = [{k:v for k,v in report['provenance'].items() if k not in content_keys} for report in (left,right)]
    if canonical_json(contexts[0]) != canonical_json(contexts[1]): return False
    for key in ('call_kind', 'compiler_flags'):
        if canonical_json(a.get(key)) != canonical_json(b.get(key)): return False
    if a['source'].get('op_name') != b['source'].get('op_name'): return False
    stable = a.get('trace') and a.get('trace') == b.get('trace') and a.get('call_site') and a.get('call_site') == b.get('call_site')
    identical = a.get('verified_artifact_hashes') and a.get('verified_artifact_hashes') == b.get('verified_artifact_hashes')
    return bool(stable or identical)


def normalize_sdk_comparison(raw: dict, *, before: dict, after: dict) -> dict:
    raw = sdk_json(raw)
    require(type(raw.get('rows')) is list, 'Invalid SDK comparison')
    required_context = (('compiler', 'jax'), ('compiler', 'jaxlib'), ('compiler', 'libtpu'),
                        ('target', 'topology'), ('flags', 'codegen_flags'))
    complete_context = all(before['compile_context'].get(group, {}).get(key) is not None
                           for group, key in required_context)
    same_context = (complete_context and before['binding']['context_id'] == after['binding']['context_id']
                    and canonical_json({k: v for k, v in before['compile_context'].items() if k != 'basis'})
                        == canonical_json({k: v for k, v in after['compile_context'].items() if k != 'basis'})
                    and before['producer']['sdk_fingerprint'] == after['producer']['sdk_fingerprint'])
    input_scopes = before.get('input_scope'), after.get('input_scope')
    same_inputs = (all(type(scope) is dict and scope.get('complete') is True for scope in input_scopes)
                   and canonical_json(input_scopes[0]) == canonical_json(input_scopes[1]))
    rows = []
    reports = before.get('report'), after.get('report')
    used = (set(), set())
    for index, row in enumerate(raw['rows']):
        status = row['status']
        require(status in ('matched', 'exploratory', 'ambiguous', 'incompatible', 'added', 'removed'), 'Invalid diff status')
        proof, complete = False, False
        if all(report is not None for report in reports):
            sides = [_row_units(report, row, side) for report, side in zip(reports, ('before', 'after'))]
            for position, (side, selected) in enumerate(zip(('before', 'after'), sides)):
                require(not used[position].intersection(i for i, _ in selected), 'Comparison repeats a frozen unit')
                used[position].update(i for i, _ in selected)
                expected = _diff_values(selected[0][1] if len(selected) == 1 else None)
                require(canonical_json(expected) == canonical_json(row[side]), 'Comparison values differ from frozen unit report')
            require(set(row['deltas']) == set(_DIFF_METRICS), 'Comparison metric coverage differs')
            for name in _DIFF_METRICS:
                x, y = row['before'][name], row['after'][name]
                expected = y - x if status in ('matched', 'exploratory') and x is not None and y is not None else None
                require(canonical_json(expected) == canonical_json(row['deltas'][name]), 'Comparison delta arithmetic differs')
            if len(sides[0]) == len(sides[1]) == 1:
                a, b = sides[0][0][1], sides[1][0][1]
                proof = _pair_provenance(*reports, a, b, model_diagnostics=all(
                    p['producer'].get('adapter_revision') in ('2', '3') for p in (before, after)))
                complete = all(all(role in unit.get('evidence_files', {}) for role in ('bundles', 'schedule', 'resources', 'allocations'))
                               and not unit.get('comparison_issue') and not unit.get('warnings')
                               and len({unit.get(k) for k in ('scheduled_bundles', 'resource_rows', 'listed_bundles')}) == 1
                               and unit.get('resource_rows') is not None for unit in (a, b))
            if status == 'matched':
                require(proof, 'Matched comparison has no corroborated frozen call/provenance')
        eligible = status == 'matched' and not row.get('context_conflict', False) and same_context and same_inputs and proof and complete
        metrics = {name: dict(before=row['before'].get(name), after=row['after'].get(name),
                   trusted_delta=value if eligible else None, unit='byte' if name == 'vmem' else 'static_count',
                   scope='static_unit_listing', evidence_kind='compiler_estimated')
                   for name, value in row['deltas'].items()}
        rows.append(dict(sdk_row_index=index, status=status, reason=row.get('reason'),
                         context_conflict=bool(row.get('context_conflict')) or not same_context,
                         strict_static_eligible=eligible, before_ids=row['before_ids'], after_ids=row['after_ids'], metrics=metrics))
    if all(report is not None for report in reports):
        for report, covered in zip(reports, used):
            expected = {i for i,u in enumerate(report['units']) if not report.get('provenance', {}).get('native')
                        or u.get('trace') or u.get('call_kind') == 'tpu_custom_call' or u.get('comparison_issue')}
            require(covered == expected, 'Comparison omitted or added frozen report units')
    return detached(dict(rows=rows, coverage='available' if rows and all(r['strict_static_eligible'] for r in rows) else 'partial',
                         issues=([{'code': 'compile_context_differs', 'reference': 'comparison',
                                   'reason': 'RSI Context/compiler/target/flags or SDK differs'}] if not same_context else [])
                         + ([{'code': 'input_scope_unverified', 'reference': 'comparison',
                              'reason': 'Effective input signatures/lengths differ or are not fully known'}] if not same_inputs else [])))


def compare_dumps(artifacts, before: dict, after: dict) -> dict:
    sdk, producer = _sdk()
    require(before['producer']['sdk_fingerprint'] == after['producer']['sdk_fingerprint'] == producer['sdk_fingerprint'],
            'SDK changed; reanalyze both dumps with new keys')
    profile = before['producer']['hardware_profile']
    require(canonical_json(profile) == canonical_json(after['producer']['hardware_profile']), 'Hardware profiles differ')
    with _mirror(artifacts, before['dump_inventory']) as left, _mirror(artifacts, after['dump_inventory']) as right:
        reports = [sdk.load(path, profile=_profile(sdk, profile), backend='google_tpu', jobs=1) for path in (left, right)]
        raw = sdk_json(sdk.diff(*reports, **DIFF_OPTIONS).to_dict())
    for label, attempt in (('before', before), ('after', after)):
        require(attempt['analysis']['raw_report_ref'] is not None, 'Comparison needs a frozen SDK report')
    frozen = [{**attempt, 'report': parse_diagnostic_json(artifacts.read(artifact(attempt['analysis']['raw_report_ref'])))}
              for attempt in (before, after)]
    return dict(raw_comparison_ref=_put(artifacts, raw), **normalize_sdk_comparison(raw, before=frozen[0], after=frozen[1]))
