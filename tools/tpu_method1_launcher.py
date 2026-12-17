"""Run the frozen round on private task disk and publish one verified ZIP."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
import zipfile

BLOCK = 8 << 20


def identity(path):
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(BLOCK), b''):
            digest.update(data)
            size += len(data)
    return {'sha256': digest.hexdigest(), 'size_bytes': size}


def check_evidence(local, files, round_id, payload):
    """Keep a partial failure ZIP, but only declare complete evidence recoverable."""
    status = 'unknown'
    try:
        def read(name):
            return json.loads((local / name).read_bytes())
        state = read('round_status.json')
        status = state['status']
        manifest = read('download-manifest.json')
        descriptor = read('input-archive.json')
        persisted = read('input-persistence-state.json')
        physical = {k: v for k, v in manifest.items() if not k.startswith('input/')}
        members = {k: v for k, v in manifest.items() if k.startswith('input/')}
        if (state['round_id'] != round_id or status not in ('completed', 'completed_with_failures', 'failed')
                or physical.keys() != files - {'download-manifest.json'}
                or descriptor['round_id'] != round_id or descriptor['status'] != 'verified'
                or descriptor['members'] != members or members['input/payload-manifest.json']['sha256'] != payload
                or descriptor['archive'] != {'path': 'input.tar', **physical['input.tar']}
                or persisted['status'] != 'ready' or persisted['descriptor_identity'] != physical['input-archive.json']
                or any(identity(local / name) != value for name, value in physical.items())):
            raise ValueError('Incomplete or inconsistent local results')
        return status, True
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print('INCOMPLETE_EVIDENCE', str(error), flush=True)
        return status, False


def compiler_subset(files, limit=256 << 20):
    """Keep complete LLOscope groups for relevant calls, bounded before compression."""
    suffixes = {'post-delay-converter', 'final_hlo-static-per-bundle-utilization',
                'schedule-analysis_final_bundles', 'final_bundles'}
    groups = {}
    for name in sorted(files):
        match = re.fullmatch(r'(runs/[^/]+/dump_jf/[0-9]+-(?:gqa_fwd|mla_fwd_single_call|'
                             r'mla_decode_contiguous_(?:prepare|attention))\.[0-9]+)-[0-9]+-(.+)\.txt', name)
        if match and match[2] in suffixes:
            groups.setdefault(match[1], []).append((match[2], name))
    keep = set()
    for group in groups.values():
        if len(group) != len(suffixes) or {suffix for suffix, _ in group} != suffixes:
            continue
        size = sum(files[name]['size_bytes'] for _, name in group)
        if size <= limit:
            keep.update(name for _, name in group)
            limit -= size
    return keep


def audit_bundle(local, remote, part_size=BLOCK):
    """Publish the audit subset, deduplicating tensor bytes by verified identity."""
    inventory = local / 'download-manifest.json'
    files = json.loads(inventory.read_bytes())
    passes = compiler_subset(files)
    known = {meta['sha256'] for name, meta in files.items()
             if name.startswith('input/fixtures/') and name.endswith('.bin')}
    archive = local.parent / 'audit.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        z.write(inventory, inventory.name)
        for name, meta in sorted(files.items()):
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or path.as_posix() != name:
                raise ValueError('Unexpected evidence path')
            if name in passes:
                z.write(local / name, name)
                continue
            if name.startswith('runs/'):
                if len(path.parts) < 3 or path.parts[2].startswith('dump_') and len(path.parts) > 3:
                    continue
                if path.name.startswith('actual_') and name.endswith('.bin'):
                    if meta['sha256'] in known:
                        continue
                    known.add(meta['sha256'])
                elif not name.endswith(('.json', '.xplane.pb', '.hlo', '/traceback.txt')):
                    continue
            elif name not in ('round_status.json', 'input-archive.json', 'input-persistence-state.json'):
                continue
            z.write(local / name, name)
    parts = []
    with archive.open('rb') as stream:
        for data in iter(lambda: stream.read(part_size), b''):
            target = remote / f'audit-{len(parts):04}.bin'
            expected = {'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)}
            with target.open('xb') as dst:
                dst.write(data)
            if identity(target) != expected:
                raise ValueError('Audit part readback mismatch')
            parts.append({'path': target.name, **expected})
    return {'parts': parts, **identity(archive)}


def publish(local, remote, code, round_id, payload):
    if not local.is_dir() or not remote.is_dir() or local.is_symlink() or remote.is_symlink():
        raise ValueError('Private and shared round directories are required')
    archive = local.parent / 'results.zip'
    shared = remote / archive.name
    receipt = remote / 'publication_manifest.json'
    if shared.exists() or receipt.exists():
        raise FileExistsError('Refusing to replace existing published results')
    # Keep the original download manifest and its input.tar intact, even on failure.
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for path in sorted(local.rglob('*')):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError('Unexpected output type: ' + str(path))
            if path.is_file():
                z.write(path, path.relative_to(local).as_posix())
    status, complete = check_evidence(local, set(z.namelist()), round_id, payload)
    bundle = None
    if complete:
        try:
            bundle = audit_bundle(local, remote)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            print('Optional audit bundle failed:', type(exc).__name__, flush=True)
    expected = identity(archive)
    print('PUBLISHING', json.dumps(expected), flush=True)
    with archive.open('rb') as src, shared.open('xb') as dst:
        shutil.copyfileobj(src, dst, BLOCK)
    if identity(shared) != expected:
        raise ValueError('Shared ZIP readback mismatch')
    inventory = local / 'download-manifest.json'
    record = {
        'schema_version': 1, 'round_id': round_id, 'measurement_exit_code': code,
        'published_utc': datetime.now(timezone.utc).isoformat(),
        'round_status': status, 'archive': expected, 'audit_bundle': bundle,
        'payload_manifest_sha256': payload,
        'input_zip_sha256': os.environ.get('RSI_INPUT_SHA256'),
        'download_manifest_sha256': identity(inventory)['sha256'] if inventory.is_file() else None,
        'artifacts': [{'path': shared.name, **expected, 'destination_sha256_verified': True}],
        'status': 'complete' if complete else 'incomplete', 'publication_complete': complete,
    }
    with receipt.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, sort_keys=True, indent=2)
        stream.write('\n')
    if json.loads(receipt.read_bytes()) != record:
        raise ValueError('Publication receipt readback mismatch')
    print('PUBLISHED', json.dumps(record, sort_keys=True), flush=True)
    return record


def mirror(local, remote):
    try:
        pending = remote / 'round_status.json.partial'
        shutil.copyfile(local / 'round_status.json', pending)
        pending.replace(remote / 'round_status.json')
    except FileNotFoundError:
        pass
    except OSError as exc:
        print('Progress copy failed:', exc, flush=True)


def run(work, shared):
    source, output = work / 'payload', work / 'results'
    if not shared.is_absolute() or not shared.is_dir() or (
            work.resolve().is_relative_to(shared.resolve()) or shared.resolve().is_relative_to(work.resolve())):
        raise ValueError('Separate private and shared roots required')
    # Bootstrap already checked the entire ZIP against the submitted SHA-256.
    round_id = os.environ['ROUND_ID']
    payload = identity(source / 'payload-manifest.json')['sha256']
    if json.loads((source / 'round.json').read_bytes())['round_id'] != round_id:
        raise ValueError('Round differs from sealed ZIP')
    remote = shared / round_id
    remote.mkdir(exist_ok=False)
    output.mkdir(mode=0o700)
    env = os.environ.copy()
    for key in ('VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONPATH', 'PYTHONHOME'):
        env.pop(key, None)
    for key, folder in [('HOME', 'home'), ('TMPDIR', 'temp'), ('XDG_CACHE_HOME', 'cache'),
                        ('UV_CACHE_DIR', 'uv-cache'), ('UV_PYTHON_INSTALL_DIR', 'uv-python')]:
        path = work / folder
        path.mkdir(mode=0o700)
        env[key] = str(path)
    env.update(TPU_OUTPUT_DIR=str(output), TPU_INPUT_ARCHIVE_WORK_DIR=str(work / 'packing'))
    proc = subprocess.Popen([sys.executable, '-B', '-u', str(source / 'run_batch.py')],
                            cwd=source, env=env)
    def stop(signum, frame):
        if proc.poll() is None:
            proc.send_signal(signum)
    signal.signal(signal.SIGTERM, stop)
    while True:
        try:
            code = proc.wait(timeout=30)
            break
        except subprocess.TimeoutExpired:
            mirror(output / round_id, remote)
    if not (output / round_id).is_dir():
        raise RuntimeError('Batch exited before creating local evidence, code ' + str(code))
    mirror(output / round_id, remote)
    record = publish(output / round_id, remote, code, round_id, payload)
    if code == 0 and (record['round_status'] != 'completed'
                      or not record['publication_complete'] or not record['download_manifest_sha256']):
        raise RuntimeError('No complete round receipt')
    return code


if __name__ == '__main__':
    sys.exit(run(Path(__file__).resolve().parent, Path(os.environ['TPU_OUTPUT_DIR'])))
