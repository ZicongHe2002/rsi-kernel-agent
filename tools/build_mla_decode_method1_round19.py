from __future__ import annotations
import copy, hashlib, json, shutil
from pathlib import Path

ROOT = Path('/mnt/d/rsi-kernel-agent')
R18 = ROOT / '.artifacts/rsi-loop/20261221-v2/S1/implementation/mla-decode-method1-v3-round18'
CURRENT = ROOT / '.artifacts/rsi-loop/20261221-v2/live/paired/payload/sources/r10-mla-decode-fold-b'
CAND = ROOT / '.artifacts/rsi-loop/20261221-v2/S1/implementation/sources/mla-decode-tree-v4-fused'
OUT = ROOT / '.artifacts/rsi-loop/20261221-v2/S1/implementation/mla-decode-method1-v4-round19'
PAY = OUT / 'source/payload'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()}


def config_hash(config: dict) -> str:
    data = json.dumps(config, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def copy_clean_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, symlinks=False)
    for p in sorted(dst.rglob('__pycache__'), reverse=True):
        if p.is_dir():
            shutil.rmtree(p)


def main() -> None:
    if OUT.exists():
        raise RuntimeError(f'round already exists: {OUT}')
    if not R18.is_dir() or not CURRENT.is_dir() or not CAND.is_dir():
        raise RuntimeError('missing frozen round, historical current source, or candidate source')

    OUT.mkdir(parents=True)
    (OUT / 'source').mkdir()
    shutil.copy2(R18 / 'source/launch_round.py', OUT / 'source/launch_round.py')
    copy_clean_tree(R18 / 'source/payload', PAY)
    shutil.rmtree(PAY / 'sources')
    (PAY / 'sources').mkdir()
    copy_clean_tree(CURRENT, PAY / 'sources/mla-decode-current')
    copy_clean_tree(CAND, PAY / 'sources/mla-decode-tree-v4-fused')

    fixture = json.loads((PAY / 'fixtures/mla_decode/fixture.json').read_text())
    base = copy.deepcopy(fixture['candidate'])
    parent_config = copy.deepcopy(base['config'])
    parent_config['name'] = 'mla_decode_current_r19'
    parent_config['tiling']['block_size'] = 4096
    parent = {
        'id': 'mla-decode-current-r19',
        'kernel': 'mla_decode',
        'baseline': True,
        'method_label': 'Historical current MLA Decode block=4096 parent from Job 1466 lineage',
        'parent_candidate_id': None,
        'source_commit': 'historical-current-job1466-block4096',
        'source_root': 'sources/mla-decode-current',
        'expected_jax': base['expected_jax'],
        'config': parent_config,
    }
    parent['config_sha256'] = config_hash(parent_config)
    parent['source_files'] = tree_hashes(PAY / parent['source_root'])

    candidate_config = copy.deepcopy(parent_config)
    candidate_config['name'] = 'mla_decode_tree_v4_fused_r19'
    candidate = {
        'id': 'mla-decode-tree-v4-fused-r19',
        'kernel': 'mla_decode',
        'baseline': False,
        'method_label': 'Static four-block fused value/normalizer tree with unchanged 4096-token tiling',
        'parent_candidate_id': parent['id'],
        'source_commit': 'rsi-synthesis-mla-decode-tree-v4-fused',
        'source_root': 'sources/mla-decode-tree-v4-fused',
        'expected_jax': base['expected_jax'],
        'config': candidate_config,
    }
    candidate['config_sha256'] = config_hash(candidate_config)
    candidate['source_files'] = tree_hashes(PAY / candidate['source_root'])

    descriptor = {
        'schema_version': 1,
        'round_id': 'round-19',
        'run_order': ['mla_decode'],
        'candidate_timeout_seconds': 5400,
        'candidates': [parent, candidate],
    }
    (PAY / 'round.json').write_text(json.dumps(descriptor, indent=2, sort_keys=True) + '\n')

    manifest = {
        p.relative_to(PAY).as_posix(): sha(p)
        for p in sorted(PAY.rglob('*'))
        if p.is_file() and not p.is_symlink() and p.name != 'payload-manifest.json'
    }
    (PAY / 'payload-manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')

    summary = {
        'round': str(OUT.relative_to(ROOT)),
        'round_id': descriptor['round_id'],
        'parent': {
            'id': parent['id'],
            'block_size': 4096,
            'source_kernel_sha256': parent['source_files'].get('pallas_kernels/kernels/mla_decode.py'),
        },
        'candidate': {
            'id': candidate['id'],
            'block_size': 4096,
            'source_kernel_sha256': candidate['source_files'].get('pallas_kernels/kernels/mla_decode.py'),
        },
        'payload_files': len(manifest),
        'payload_manifest_sha256': sha(PAY / 'payload-manifest.json'),
        'round_sha256': sha(PAY / 'round.json'),
    }
    (OUT / 'build-summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
