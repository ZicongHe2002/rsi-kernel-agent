"""Rebuild a sealed method1 ZIP from a retained shared archive and changed records."""
import hashlib
import inspect
import itertools
import json
import re
import tempfile
import textwrap
import zipfile
from pathlib import Path

import tpu_method1 as m


def _blocks(path):
    # Preserve the compressed records verbatim, independent of the remote zlib version.
    with zipfile.ZipFile(path) as z, path.open('rb') as stream:
        offsets = [info.header_offset for info in z.infolist()] + [z.start_dir, path.stat().st_size]
        m.require(offsets[0] == 0 and offsets == sorted(offsets), 'Invalid ZIP layout')
        for start, end in itertools.pairwise(offsets):
            digest = hashlib.sha256()
            while stream.tell() < end:
                chunk = stream.read(min(4 << 20, end - stream.tell()))
                m.require(chunk, 'Short ZIP record')
                digest.update(chunk)
            yield (end - start, digest.digest()), start


def make_delta(base, target, patch):
    known = dict(_blocks(base))
    recipe = []
    with zipfile.ZipFile(patch, 'x') as z, target.open('rb') as stream:
        literal = zipfile.ZipInfo('literal.bin')
        literal.compress_type = zipfile.ZIP_DEFLATED
        with z.open(literal, 'w', force_zip64=True) as data:
            for key, offset in _blocks(target):
                length = key[0]
                source = known.get(key)
                if source is None:
                    stream.seek(offset)
                    remaining = length
                    while remaining:
                        chunk = stream.read(min(4 << 20, remaining))
                        m.require(chunk, 'Short input')
                        data.write(chunk)
                        remaining -= len(chunk)
                recipe.append([source, length])
        index = zipfile.ZipInfo('ranges.json')
        z.writestr(index, json.dumps(recipe).encode(), compress_type=zipfile.ZIP_DEFLATED)


def restore_delta(base, patch, out, base_sha, patch_sha, target_sha, size):
    """Self-contained bootstrap. Work exclusively from locally verified bytes."""
    import hashlib
    import json
    import tempfile
    import zipfile
    from pathlib import Path

    def check(condition):
        if not condition:
            raise ValueError('Delta archive or input identity mismatch')

    def copy(src, dest, count, digest):
        while count:
            data = src.read(min(count, 4 << 20))
            check(data)
            digest.update(data)
            dest.write(data)
            count -= len(data)

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        cache, changes = Path(tmp) / 'base', Path(tmp) / 'patch'
        for p, local, expected in ((base, cache, base_sha), (patch, changes, patch_sha)):
            digest = hashlib.sha256()
            with p.open('rb') as src, local.open('xb') as dest:
                copy(src, dest, p.stat().st_size, digest)
                check(not src.read(1) and digest.hexdigest() == expected)
        with zipfile.ZipFile(changes) as z, cache.open('rb') as prev:
            check(z.namelist() == ['literal.bin', 'ranges.json'])
            check(z.getinfo('ranges.json').file_size <= 16 << 20 and z.getinfo('literal.bin').file_size <= size)
            recipe = json.loads(z.read('ranges.json'))
            digest = hashlib.sha256()
            with z.open('literal.bin') as literal, out.open('xb') as dest:
                for pos, count in recipe:
                    check(type(count) is int and 0 < count <= size - dest.tell())
                    if pos is not None:
                        check(type(pos) is int and 0 <= pos <= cache.stat().st_size - count)
                        prev.seek(pos)
                    copy(literal if pos is None else prev, dest, count, digest)
                check(dest.tell() == size and not literal.read(1) and digest.hexdigest() == target_sha)


class SharedBase:
    def __init__(self, base, receipt):
        self.base = Path(base)
        self.remote = receipt['path']
        self.digest = receipt['sha256']
        m.require(re.fullmatch(r'/models/skypilot-inputs/[a-f0-9]{32}/[a-zA-Z0-9._-]+[.]zip', self.remote)
                  and Path(self.remote).name == self.base.name and re.fullmatch('[a-f0-9]{64}', self.digest),
                  'Bad shared base receipt')

    @classmethod
    def from_state(cls, state):
        plan, seal = m.read(state / 'plan.json'), m.read(state / 'seal.json')
        upload = m.read(state / 'upload.json')
        m.require(re.fullmatch(r'rsi-[a-z0-9-]{1,40}', plan['name']) and
                  m.sha(state / 'plan.json') == seal['plan_sha256'] and seal['sha256'] == upload['sha256'],
                  'Base plan, seal and upload disagree')
        return cls(state / (plan['name'] + '.zip'), upload)

    def prepare(self, archive, seal):
        m.require(m.sha(self.base) == self.digest and m.sha(archive) == seal['sha256'], 'Changed input ZIP')
        patch = archive.with_name(archive.stem + '-delta.zip')
        if not patch.exists():
            with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
                temp = Path(tmp) / patch.name
                make_delta(self.base, archive, temp)
                temp.replace(patch)
        sha = m.sha(patch)
        with tempfile.TemporaryDirectory() as tmp:
            restore_delta(self.base, patch, Path(tmp) / 'full.zip', self.digest, sha,
                          seal['sha256'], seal['size_bytes'])
        return patch, {'sha256': sha, 'size_bytes': patch.stat().st_size, 'base_sha256': self.digest,
                           'base_path': self.remote, 'target_sha256': seal['sha256']}

    def task(self, plan, patch, seal, upload):
        yaml = m.task_yaml(plan, patch, upload['path'], seal)
        hook = '          unpack(source, work, expected, count, size)'
        m.require(yaml.count(hook) == 1 and yaml.count('def start(') == 1, 'Bootstrap hook changed')
        code = inspect.getsource(restore_delta)
        replacement = f'''        base = input_path({self.remote!r})
        if not base.is_file() or not base.resolve().is_relative_to(Path('/models/skypilot-inputs')):
            raise ValueError('Missing or invalid shared base')
        full = Path(tmp) / 'reconstructed.zip'
        restore_delta(base, source, full, {self.digest!r}, {upload['sha256']!r}, expected, {seal['size_bytes']})
        unpack(full, work, expected, count, size)'''
        return yaml.replace('  def start(', textwrap.indent(code, '  ') + '\n  def start(').replace(
            hook, textwrap.indent(replacement, '  '))

    def transfer(self, plan, archive, seal, state, api):
        m.require(not (state / 'upload.json').exists(), 'Full transfer already exists')
        patch, meta = self.prepare(archive, seal)
        path = state / 'delta-upload.json'
        if path.exists():
            upload = m.read(path)
            m.require(upload == dict(meta, path=upload['path']), 'Different delta identity')
        else:
            upload = dict(meta, path=api.upload(patch))
            m.require(m.sha(patch) == meta['sha256'] and m.sha(archive) == seal['sha256'], 'ZIP changed during upload')
            self.task(plan, patch, seal, upload)
            m.write(path, upload, exclusive=True)
        return self.task(plan, patch, seal, upload)
