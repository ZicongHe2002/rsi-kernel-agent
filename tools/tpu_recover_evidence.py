"""Read-only recovery of a SHA-pinned results ZIP with a missing final manifest.

Keep the original archive and per-run inventories. Only extracted copies of
nonportable compiler filenames receive aliases. Never import downloaded code.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import unicodedata
import zipfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unpack(source, target):
    target.mkdir(parents=True, exist_ok=True)
    require(not target.is_symlink() and not any(target.iterdir()), 'Require empty private recovery directory')
    files, aliases, seen = {}, {}, set()
    with zipfile.ZipFile(source) as z:
        require(0 < len(z.infolist()) <= 100000 and sum(m.file_size for m in z.infolist()) <= 64 << 30,
                'Evidence ZIP exceeds limits')
        for m in z.infolist():
            name = m.filename
            path = PurePosixPath(name)
            require(m.orig_filename == name == path.as_posix() == unicodedata.normalize('NFC', name)
                    and stat.S_ISREG(m.external_attr >> 16) and m.file_size < 8 << 30
                    and not path.is_absolute() and '..' not in path.parts and not re.search(r'[\\:\x00-\x1f\x7f]', name)
                    and not name.startswith('input/') and name not in {'input', 'download-manifest.json'}
                    and name not in files, 'Invalid or duplicate evidence member')
            physical = name
            if re.search(r'[<>"|?*]', name):
                require(re.fullmatch(r'runs/[\w.-]+/dump_(hlo|jf|mosaic)/.+', name), 'Unexpected nonportable name')
                physical = 'recovered-dumps/' + hashlib.sha256(name.encode()).hexdigest()
                aliases[name] = physical
            require(all(p[-1] not in ' .' and not re.fullmatch(r'(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?',p)
                        for p in physical.split('/')) and physical.casefold() not in seen, 'Unsafe or colliding evidence path')
            seen.add(physical.casefold())
            dest = target / physical
            dest.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with z.open(m) as src, dest.open('xb') as dst:
                for data in iter(lambda: src.read(4 << 20), b''):
                    digest.update(data)
                    dst.write(data)
            require(dest.stat().st_size == m.file_size, 'Incomplete evidence member')
            files[name] = {'size_bytes': m.file_size, 'sha256': digest.hexdigest()}
    return files, aliases


def check_run(run_id, inventory, files):
    prefix = 'runs/' + run_id + '/'
    measured = {k[len(prefix):]: v for k, v in files.items() if k.startswith(prefix) and k != prefix + 'artifacts.json'}
    require(inventory and measured == inventory, 'Run inventory mismatch: ' + run_id)


def recover(source, root, contract, audit, publication, worker):
    arc = audit.archive
    require(publication['round_id'] == contract.round_id and publication['payload_manifest_sha256'] == contract.payload_sha
            and publication['round_status'] == worker['status'] == 'completed'
            and publication['status'] == 'incomplete' and publication['publication_complete'] is False
            and publication['download_manifest_sha256'] is None, 'Unexpected recovery contract')
    identity = arc.check_identity(publication['archive'])
    require(publication['artifacts'] == [dict(path='results.zip', destination_sha256_verified=True, **identity)]
            and arc.file_identity(source) == identity, 'Original archive identity mismatch')
    dest = root / contract.round_id
    files, aliases = unpack(source, dest)
    require(arc.read_json(dest / 'round_status.json') == worker, 'Published worker state mismatch')
    require([r['run_id'] for r in worker['runs']] == [rid for rid, _ in contract.sequence], 'Run order mismatch')
    for rid, _ in contract.sequence:
        check_run(rid, arc.read_json(dest / 'runs' / rid / 'artifacts.json'), files)
    desc = arc.validate_descriptor(arc.read_json(dest / 'input-archive.json'), None, contract.round_id)
    require(desc['payload_manifest_sha256'] == contract.payload_sha and
            desc['packer']['source_sha256'] == contract.payload['input_archive.py'], 'Untrusted archived input')
    files.update(desc['members'])
    arc.validate_descriptor(desc, files, contract.round_id)
    arc.validate_entries({aliases.get(k,k): v for k,v in files.items()})
    arc.restore_archive(dest / 'input.tar', desc, dest)
    for name, expected in files.items():
        require(arc.file_identity(dest / aliases.get(name,name)) == expected, 'Installed identity mismatch')
    manifest = arc.write_json(dest / 'download-manifest.json', files)
    provenance = dict(origin='reconstructed_from_verified_zip', original_publication_complete=False,
                      job_id=contract.job_id, round_id=contract.round_id, archive=identity,
                      original_paths_to_local_aliases=aliases, verified_runs=len(contract.sequence),
                      manifest_sha256=manifest['sha256'], input_files=len(desc['members']), verified_files=len(files))
    arc.write_json(root / 'reconstruction.json', provenance)
    arc.write_json(root / 'download-receipt.json', dict(status='verified', job_id=contract.job_id,
                   remote_prefix=contract.round_id, storage_format=arc.FORMAT, input_restored=True,
                   origin=provenance['origin'], original_publication_complete=False,
                   manifest_sha256=manifest['sha256'], expected_files=len(files), verified_files=len(files), files=files))
    return provenance
