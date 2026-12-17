"""Standard-library bootstrap for a shared-input method1 round."""
import hashlib
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import stat
import runpy
import tempfile
import zipfile


def input_path(value):
    path = Path(value)
    root = Path('/models/skypilot-inputs')
    if (not isinstance(value, str) or not value.startswith(root.as_posix() + '/')
            or path.as_posix() != value or '..' in path.parts
            or 'REPLACE_WITH_UPLOAD_ID' in value or path.suffix.lower() != '.zip'
            or '\\' in value or any(ord(c) < 32 for c in value)):
        raise ValueError('Invalid shared input ZIP path')
    return path


def _is_regular_zip_member(entry):
    mode = entry.external_attr >> 16
    return not mode or stat.S_ISREG(mode)


def unpack(source, work, expected, count, size):
    work.mkdir(mode=0o700, parents=True, exist_ok=False)
    staged = work / 'input.zip'
    digest = hashlib.sha256()
    with source.open('rb') as src, staged.open('xb') as dst:
        for data in iter(lambda: src.read(8 << 20), b''):
            digest.update(data)
            dst.write(data)
    if digest.hexdigest() != expected:
        raise ValueError('Shared ZIP SHA-256 mismatch')
    with zipfile.ZipFile(staged) as archive:
        entries = archive.infolist()
        if len(entries) != count or sum(i.file_size for i in entries) != size:
            raise ValueError('Unexpected ZIP inventory')
        seen = set()
        for entry in entries:
            name = entry.filename
            p = PurePosixPath(name)
            if (entry.orig_filename != name or not name or name != p.as_posix()
                    or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name
                    or name.casefold() in seen or not _is_regular_zip_member(entry)
                    or not (name.startswith('payload/') or name == 'launch_round.py')):
                raise ValueError('Unsafe ZIP member: ' + name)
            seen.add(name.casefold())
        for entry in entries:
            dest = work / entry.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, dest.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if dest.stat().st_size != entry.file_size:
                raise ValueError('Truncated member')
    staged.unlink()
    uv = work / 'payload/tooling/uv'
    if uv.is_file():
        uv.chmod(0o755)
    print(f'Verified shared ZIP and extracted {count} files', flush=True)


def start(expected, count, size):
    round_id = os.environ['ROUND_ID']
    if not re.fullmatch(r'round-[0-9]{2}', round_id):
        raise ValueError('Invalid round selection')
    source = input_path(os.environ['INPUT_ZIP'])
    if not source.is_file() or not source.resolve().is_relative_to(Path('/models/skypilot-inputs')):
        raise ValueError('Missing or invalid shared input')
    dest = Path(os.environ['TPU_OUTPUT_DIR'])
    if not dest.is_absolute() or not dest.is_dir() or (dest / round_id).exists():
        raise ValueError('A fresh task output directory is required')
    with tempfile.TemporaryDirectory(dir='/tmp', prefix='.rsi-' + round_id + '-') as tmp:
        work = Path(tmp) / 'staged'
        unpack(source, work, expected, count, size)
        os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', RSI_INPUT_SHA256=expected)
        for key in ('PYTHONPATH', 'PYTHONHOME', 'PALLAS_KERNELS_CONFIG_DIR'):
            os.environ.pop(key, None)
        # Run the verified launcher in this process so SIGTERM reaches its handler.
        runpy.run_path(str(work / 'launch_round.py'), run_name='__main__')
        raise RuntimeError('Launcher returned without reporting its exit status')


if __name__ == '__main__':
    size = int(os.environ['ZIP_UNCOMPRESSED_BYTES'])
    count = int(os.environ['ZIP_MEMBERS'])
    raise SystemExit(start(os.environ['ZIP_SHA256'], count, size))
