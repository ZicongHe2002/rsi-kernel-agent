"""Metadata-only PK ingress tests: no JAX, compiler, runner or device access."""
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from rsi_kernel_agent.contracts import ValidationError


# A small, trusted checkout fixture. Registry modules must never be imported;
# the config loader really parses YAML in the explicitly selected interpreter.
_LOADER = '''\
from dataclasses import dataclass, field
from pathlib import Path
import yaml

@dataclass(frozen=True)
class KernelSpec:
    name: str
    kernel: str
    shape: dict
    dtype: str
    seed: int
    tiling: dict
    devices: dict
    tolerance: dict
    params: dict = field(default_factory=dict)

    def get_tolerance(self, dtype):
        if 'atol' in self.tolerance and 'rtol' in self.tolerance:
            return {k: self.tolerance[k] for k in ('atol', 'rtol')}
        if dtype in self.tolerance:
            return self.tolerance[dtype]
        return next(iter(self.tolerance.values()), {'atol': 1e-5, 'rtol': 1e-5})

def merge(base, overrides):
    result = dict(base)
    for key, value in overrides.items():
        result[key] = (merge(result[key], value)
                      if isinstance(result.get(key), dict) and isinstance(value, dict)
                      else value)
    return result

def load_kernel_config(name, overrides=None, *, config_dir=None):
    raw = yaml.safe_load((Path(config_dir) / (name + '.yaml')).read_text(encoding='utf-8'))
    raw = merge(raw, overrides or {})
    raw.setdefault('params', {})
    return KernelSpec(**raw)
'''


def config(name='alias', kernel='matmul'):
    return dict(name=name, kernel=kernel, shape={'m': 256, 'k': 512, 'n': 512},
                dtype='bfloat16', seed=0,
                tiling={'block_m': 128, 'block_n': 128, 'block_k': 128},
                devices={'num_devices': 1}, tolerance={'atol': 0.01, 'rtol': 0.01})


def request(config_id='alias', **changes):
    value = dict(schema_version=1, kind='pallaskernels.selection_request.v1',
                 config_id=config_id, package='auto', overrides={},
                 scope={'kind': 'registry_trace', 'traces': ['matmul']},
                 tuning={'allowed_paths': []})
    value.update(changes)
    return value


def write(root, path, text):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8')


def make_checkout(root):
    for name in ('pallas_kernels', 'pallas_kernels/kernels',
                 'pallas_kernels/kernels/utils', 'pallas_kernels/presilicon_ops', 'jax_ops'):
        write(root, name + '/__init__.py', '')
    write(root, 'pyproject.toml', '[project]\nname = "pallas-kernels"\nversion = "0.0.0"\n')
    write(root, 'pallas_kernels/kernels/utils/config.py', _LOADER)
    write(root, 'pallas_kernels/kernels/config_loader.py',
          'from pallas_kernels.kernels.utils.config import KernelSpec, load_kernel_config\n')
    for package, symbol, kernel in (('kernels', 'MatmulKernel', 'matmul'),
                                    ('presilicon_ops', 'RopeKernel', 'rope')):
        directory = 'pallas_kernels/' + package + '/registry/'
        write(root, directory + '__init__.py', 'raise AssertionError("registry import forbidden")\n')
        write(root, directory + kernel + '.py',
              f'raise AssertionError("runner import forbidden")\nclass {symbol}:\n    name = {kernel!r}\n')
        write(root, directory + 'lookup.py',
              f'from pallas_kernels.{package}.registry.{kernel} import {symbol}\n'
              f'_RUNNERS = {{{symbol}.name: {symbol}}}\n')
    write(root, 'pallas_kernels/configs/alias.yaml', json.dumps(config()))
    write(root, 'pallas_kernels/configs/rope_h4096.yaml', json.dumps(config('rope_h4096', 'rope')))
    return root


class PkCatalogTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('rsi_kernel_agent.workflow.pallaskernels_input')
        except ModuleNotFoundError as error:
            if error.name != 'rsi_kernel_agent.workflow.pallaskernels_input':
                raise
            self.fail('PallasKernels metadata ingress has not been implemented')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = make_checkout(Path(self.temp.name) / 'pk')
        self.python = Path(os.environ.get('RSI_PK_METADATA_PYTHON', sys.executable))

    def select(self, value=None):
        return self.api.select_pk_config(self.repo, value or request(), metadata_python=self.python)

    def test_catalog_alias_and_both_registries(self):
        result = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        self.assertEqual(result['status'], 'complete', result)
        rows = {row['config_id']: row for row in result['entries']}
        self.assertEqual(set(rows), {'alias', 'rope_h4096'})
        self.assertEqual((rows['alias']['package'], rows['alias']['kernel']), ('kernels', 'matmul'))
        self.assertEqual((rows['rope_h4096']['package'], rows['rope_h4096']['kernel']),
                         ('presilicon_ops', 'rope'))
        write(self.repo, 'pallas_kernels/configs/new_alias.yaml', json.dumps(config('new_alias')))
        again = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        self.assertEqual([row['config_id'] for row in again['entries']],
                         ['alias', 'new_alias', 'rope_h4096'])
        self.assertEqual(self.select()['registry']['runner_symbol'], 'MatmulKernel')
        self.assertNotIn('jax', sys.modules)

    def test_registry_identical_duplicate_is_reported(self):
        path = self.repo / 'pallas_kernels/presilicon_ops/registry/lookup.py'
        path.write_text(path.read_text().replace('{RopeKernel.name: RopeKernel}',
                        '{RopeKernel.name: RopeKernel, RopeKernel.name: RopeKernel}'))
        result = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        self.assertEqual(result['status'], 'complete', result)
        self.assertTrue(result['issues'])
        self.assertEqual(len(result['entries']), 2)

    def test_registry_unknown_syntax_does_not_execute(self):
        write(self.repo, 'pallas_kernels/kernels/registry/lookup.py',
              'raise AssertionError("do not execute registry")\n_RUNNERS = make_registry()\n')
        result = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        self.assertNotEqual(result['status'], 'complete')
        self.assertEqual(len(result['entries']), 2)
        with self.assertRaisesRegex(ValidationError, '^unsupported:'):
            self.select()

    def test_ambient_config_directory_does_not_choose_inputs(self):
        with patch.dict(os.environ, {'PALLAS_KERNELS_CONFIG_DIR': str(self.repo / 'missing')}):
            result = self.select()
        self.assertEqual(result['loaded_spec']['shape'], {'m': 256, 'k': 512, 'n': 512})
        self.assertEqual(result['loaded_spec']['params'], {})

    def test_invalid_yaml_rows_stay_visible(self):
        invalid = config('bad')
        invalid['seed'] = True
        write(self.repo, 'pallas_kernels/configs/bad.yaml', json.dumps(invalid))
        write(self.repo, 'pallas_kernels/configs/duplicate.yaml', 'name: a\nname: b\n')
        result = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        self.assertEqual(result['status'], 'partial', result)
        rows = {row['config_id']: row for row in result['entries']}
        self.assertEqual(rows['alias']['status'], 'resolved')
        for key in ('bad', 'duplicate'):
            self.assertEqual(rows[key]['status'], 'invalid')
            self.assertTrue(rows[key]['reason'])
        with self.assertRaisesRegex(ValidationError, '^invalid:'):
            self.select(request('bad'))

    def test_scope_and_paths_are_strict(self):
        for value in (request('../alias'), request(package='other'),
                      request(scope={'kind': 'registry_trace', 'traces': []}),
                      request(scope={'kind': 'public_call', 'traces': ['matmul']}),
                      {**request(), 'unexpected': True}):
            with self.subTest(value=value), self.assertRaisesRegex(ValidationError, '^invalid:'):
                self.select(value)

    def test_loader_ordered_tolerance_and_allowed_tiling(self):
        value = config()
        value['tolerance'] = {'z_dtype': {'atol': 0.02, 'rtol': 0.03},
                              'a_dtype': {'atol': 0.9, 'rtol': 0.8}}
        write(self.repo, 'pallas_kernels/configs/alias.yaml', json.dumps(value))
        selected = self.select(request(overrides={'tiling': {'block_m': 256}},
                                       tuning={'allowed_paths': ['/tiling/block_m']}))
        self.assertEqual(selected['effective_config']['tolerance'], {'atol': 0.02, 'rtol': 0.03})
        self.assertEqual(selected['loaded_spec']['tiling'],
                         {'block_m': 256, 'block_n': 128, 'block_k': 128})
        self.assertEqual(selected['comparison']['allowed_paths'], ['/tiling/block_m'])
        self.assertEqual(selected['loaded_spec']['tolerance'], value['tolerance'])

    def test_loader_cannot_import_jax(self):
        self.assertEqual(self.select()['registry']['implementation'], 'matmul')
        write(self.repo, 'pallas_kernels/kernels/config_loader.py', 'import jax\n')
        with self.assertRaisesRegex(ValidationError, '^blocked: Metadata import is forbidden: jax'):
            self.select()

    def test_missing_interpreter_is_explicitly_blocked(self):
        python = self.repo / 'missing-python.exe'
        result = self.api.list_pk_configs(self.repo, metadata_python=python)
        self.assertEqual(result['status'], 'blocked')
        self.assertTrue(result['issues'])
        with self.assertRaisesRegex(ValidationError, '^blocked:'):
            self.api.select_pk_config(self.repo, request(), metadata_python=python)

    def test_missing_pyyaml_is_not_reported_as_success(self):
        import venv
        root = Path(self.temp.name) / 'no-dependencies'
        builder = venv.EnvBuilder(with_pip=False)
        context = builder.ensure_directories(str(root))
        builder.create_configuration(context)
        builder.setup_python(context)
        python = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        result = self.api.list_pk_configs(self.repo, metadata_python=python)
        self.assertEqual(result['status'], 'blocked', result)
        self.assertEqual(len(result['entries']), 2)
        self.assertIn('PyYAML', result['issues'][-1]['reason'])
        with self.assertRaisesRegex(ValidationError, '^blocked:.*PyYAML'):
            self.api.select_pk_config(self.repo, request(), metadata_python=python)

    def test_conflicting_registry_mapping_is_rejected(self):
        directory = 'pallas_kernels/kernels/registry/'
        write(self.repo, directory + 'other.py', 'class OtherKernel:\n    name = "matmul"\n')
        write(self.repo, directory + 'lookup.py',
              'from pallas_kernels.kernels.registry.matmul import MatmulKernel\n'
              'from pallas_kernels.kernels.registry.other import OtherKernel\n'
              '_RUNNERS = {MatmulKernel.name: MatmulKernel, OtherKernel.name: OtherKernel}\n')
        with self.assertRaisesRegex(ValidationError, '^invalid:.*Conflicting'):
            self.select()

    def test_auto_ambiguity_requires_explicit_package(self):
        path = self.repo / 'pallas_kernels/presilicon_ops/registry/rope.py'
        path.write_text(path.read_text().replace('name = \'rope\'', 'name = \'matmul\''))
        with self.assertRaisesRegex(ValidationError, '^invalid:.*ambiguous'):
            self.select()
        self.assertEqual(self.select(request(package='kernels'))['registry']['package'], 'kernels')
        self.assertEqual(self.select(request(package='presilicon_ops'))['registry']['runner_symbol'], 'RopeKernel')

    def test_registry_function_mutation_is_not_silently_ignored(self):
        path = self.repo / 'pallas_kernels/kernels/registry/lookup.py'
        path.write_text(path.read_text() + '\ndef populate():\n    _RUNNERS.clear()\npopulate()\n')
        with self.assertRaisesRegex(ValidationError, '^unsupported:'):
            self.select()

    def test_invalid_config_id_stays_in_catalog(self):
        write(self.repo, 'pallas_kernels/configs/name with spaces.yaml', json.dumps(config()))
        result = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        self.assertEqual(result['status'], 'partial')
        bad = next(row for row in result['entries'] if row['config_id'] == 'name with spaces')
        self.assertEqual(bad['status'], 'invalid')
        self.assertTrue(bad['reason'])

    def test_catalog_detects_new_yaml_during_parse(self):
        parse = self.api._metadata
        def changing_checkout(*args, **kwargs):
            result = parse(*args, **kwargs)
            write(self.repo, 'pallas_kernels/configs/added.yaml', json.dumps(config('added')))
            return result
        with patch.object(self.api, '_metadata', side_effect=changing_checkout):
            with self.assertRaisesRegex(ValidationError, '^invalid:.*changed'):
                self.api.list_pk_configs(self.repo, metadata_python=self.python)

    def test_schema_errors_do_not_hide_valid_configs(self):
        mutations = [('extra', dict(config(), unexpected=1)), ('infinite', dict(config(), seed=float('inf'))),
                     ('devices', dict(config(), devices={'num_devices': True})),
                     ('mesh', dict(config(), devices={'num_devices': 2, 'mesh_shape': [2, 2], 'mesh_axes': ['x', 'y']})),
                     ('negative_tol', dict(config(), tolerance={'atol': -1, 'rtol': 0.01}))]
        for name, value in mutations:
            write(self.repo, 'pallas_kernels/configs/' + name + '.yaml', json.dumps(value))
        result = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        rows = {row['config_id']: row for row in result['entries']}
        self.assertEqual(rows['alias']['status'], 'resolved')
        for name, _ in mutations:
            self.assertEqual(rows[name]['status'], 'invalid', name)
        self.assertEqual(result['status'], 'partial')

    def test_tuning_rejects_fixed_and_unapproved_changes(self):
        for changes in ({'shape': {'m': 128}}, {'seed': 1}, {'dtype': 'float32'},
                        {'params': {'algorithm': 'other'}}, {'tolerance': {'rtol': 1}},
                        {'devices': {'num_devices': 2}}, {'tiling': {'block_k': 256}},
                        {'tiling': {'block_m': True}}, {'tiling': {'new': 1}}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValidationError, '^invalid:'):
                self.select(request(overrides=changes, tuning={'allowed_paths': ['/tiling/block_m']}))
        for allowed in (['/tiling'], ['/tiling/*'], ['/tiling/unknown'], ['/tiling/block_m', '/tiling/block_m']):
            with self.subTest(allowed=allowed), self.assertRaisesRegex(ValidationError, '^invalid:'):
                self.select(request(tuning={'allowed_paths': allowed}))

    def test_nested_tiling_and_list_replacement_follow_loader(self):
        value = config()
        value['tiling']['nested'] = {'tiles': [1, 2], 'keep': 3}
        write(self.repo, 'pallas_kernels/configs/alias.yaml', json.dumps(value))
        selected = self.select(request(overrides={'tiling': {'nested': {'tiles': [4]}}},
                                       tuning={'allowed_paths': ['/tiling/nested/tiles']}))
        self.assertEqual(selected['loaded_spec']['tiling']['nested'], {'tiles': [4], 'keep': 3})

    def test_pythonpath_cannot_load_another_checkout(self):
        other = Path(self.temp.name) / 'other'
        write(other, 'pallas_kernels/__init__.py', 'raise RuntimeError("wrong package")\n')
        with patch.dict(os.environ, {'PYTHONPATH': str(other), 'PALLAS_KERNELS_CONFIG_DIR': str(other)}):
            self.assertEqual(self.select()['effective_config']['kernel'], 'matmul')


    def test_review_indirect_registry_mutation_is_unsupported(self):
        path = self.repo / 'pallas_kernels/kernels/registry/lookup.py'
        original = path.read_text()
        suffixes = ('\ndef clear_entries(table):\n    table.clear()\n'
                    'def populate():\n    clear_entries(_RUNNERS)\npopulate()\n',
                    '\ndef populate():\n    alias = _RUNNERS\n    alias.clear()\npopulate()\n',
                    '\nMatmulKernel.name = "other"\n',
                    '\ndef rename():\n    MatmulKernel.name = "other"\nrename()\n')
        for suffix in suffixes:
            path.write_text(original + suffix)
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValidationError, '^unsupported:'):
                self.select()
        path.write_text(original)
        self.assertEqual(self.select()['registry']['implementation'], 'matmul')

    def test_review_chained_registry_assignment_is_unsupported(self):
        path = self.repo / 'pallas_kernels/kernels/registry/lookup.py'
        path.write_text(path.read_text().replace('_RUNNERS = {', '_RUNNERS = registry_alias = {')
                        + '\nregistry_alias.clear()\n')
        with self.assertRaisesRegex(ValidationError, '^unsupported:'):
            self.select()
        result = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        self.assertNotEqual(result['status'], 'complete')

    def test_review_directory_read_failures_never_certify_empty(self):
        scan = os.scandir
        for directory in ('jax_ops', 'pallas_kernels/configs'):
            target = self.repo / directory
            def denied(path, *, _target=target):
                if Path(path) == _target:
                    raise PermissionError('denied directory enumeration')
                return scan(path)
            with patch('os.scandir', side_effect=denied):
                with self.subTest(directory=directory), self.assertRaisesRegex(ValidationError, '^(blocked|invalid):'):
                    self.api.list_pk_configs(self.repo, metadata_python=self.python)
                with self.assertRaisesRegex(ValidationError, '^(blocked|invalid):'):
                    self.select()

    def test_review_yaml_merge_precedence_is_preserved(self):
        raw = textwrap.dedent('''\
            name: alias
            kernel: matmul
            shape: {m: 256, k: 512, n: 512}
            dtype: bfloat16
            seed: 0
            tiling:
              <<: [{block_m: 128, block_n: 128}, {block_m: 64, block_k: 128}]
              block_m: 256
            devices: {num_devices: 1}
            tolerance: {atol: 0.01, rtol: 0.01}
            ''')
        write(self.repo, 'pallas_kernels/configs/alias.yaml', raw)
        self.assertEqual(self.select()['loaded_spec']['tiling'],
                         {'block_m': 256, 'block_n': 128, 'block_k': 128})
        for invalid in (raw.replace('block_m: 256', 'block_m: 256\n  block_m: 64'),
                        raw.replace('block_m: 64, block_k', 'block_m: 64, block_m: 32, block_k')):
            write(self.repo, 'pallas_kernels/configs/alias.yaml', invalid)
            with self.assertRaisesRegex(ValidationError, '^invalid:.*duplicate'):
                self.select()

    def test_review_list_overrides_preserve_nested_types(self):
        value = config()
        value['tiling']['tiles'] = [128, 256]
        value['tiling']['nested'] = [[128], [256]]
        write(self.repo, 'pallas_kernels/configs/alias.yaml', json.dumps(value))
        for name, replacement in [('tiles', [True, False]), ('tiles', [128, True]),
                                   ('tiles', [1.0]), ('nested', [[True]])]:
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValidationError, '^invalid:'):
                self.select(request(overrides={'tiling': {name: replacement}},
                                    tuning={'allowed_paths': ['/tiling/' + name]}))
        selected = self.select(request(overrides={'tiling': {'tiles': [64]}},
                                       tuning={'allowed_paths': ['/tiling/tiles']}))
        self.assertEqual(selected['loaded_spec']['tiling']['tiles'], [64])

    def test_review_lazy_forbidden_import_keeps_blocked_classification(self):
        path = self.repo / 'pallas_kernels/kernels/utils/config.py'
        original = path.read_text()
        path.write_text(original.replace("    raw = yaml.safe_load", "    if name == 'alias':\n        import jax\n    raw = yaml.safe_load"))
        result = self.api.list_pk_configs(self.repo, metadata_python=self.python)
        self.assertEqual(result['status'], 'blocked', result)
        self.assertTrue(any(row['code'] == 'metadata_blocked' for row in result['issues']))
        rows = {row['config_id']: row for row in result['entries']}
        self.assertEqual(rows['rope_h4096']['status'], 'resolved')
        self.assertTrue(rows['alias']['reason'].startswith('blocked:'))
        with self.assertRaisesRegex(ValidationError, '^blocked:'):
            self.select()

    def test_review_git_failure_uses_public_error_contract(self):
        run = self.api.subprocess.run
        def failing_git(command, **kwargs):
            if command[0] == 'git':
                raise FileNotFoundError('git unavailable')
            return run(command, **kwargs)
        with patch.object(self.api.subprocess, 'run', side_effect=failing_git):
            with self.assertRaisesRegex(ValidationError, '^blocked:'):
                self.select()


class PkFreezeTests(unittest.TestCase):
    def setUp(self):
        self.api = importlib.import_module('rsi_kernel_agent.workflow.pallaskernels_input')
        self.assertTrue(callable(getattr(self.api, 'freeze_pk_selection', None)),
                        'Metadata freezing has not been implemented')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = make_checkout(self.root / 'pk')
        self.python = Path(os.environ.get('RSI_PK_METADATA_PYTHON', sys.executable))
        from rsi_kernel_agent.artifacts import ArtifactStore
        self.artifacts = ArtifactStore(self.root / 'artifacts')

    def select(self, value=None):
        return self.api.select_pk_config(self.repo, value or request(), metadata_python=self.python)

    def freeze(self, selected):
        return self.api.freeze_pk_selection(self.artifacts, self.repo, selected, metadata_python=self.python)

    def read(self, ref):
        from rsi_kernel_agent.contracts import ArtifactRef
        return self.artifacts.read(ArtifactRef(**ref))

    def test_freeze_archives_exact_bytes_and_full_hashes(self):
        from hashlib import sha256
        from rsi_kernel_agent.contracts import canonical_json
        selected = self.select()
        frozen = self.freeze(selected)
        self.assertEqual(set(frozen), {'schema_version', 'kind', 'selection_ref', 'raw_yaml_ref',
                                      'loaded_spec_ref', 'config_ref', 'source_snapshot_ref', 'unresolved'})
        self.assertEqual(json.loads(self.read(frozen['selection_ref'])), selected)
        self.assertEqual(self.read(frozen['raw_yaml_ref']),
                         (self.repo / 'pallas_kernels/configs/alias.yaml').read_bytes())
        self.assertEqual(self.read(frozen['loaded_spec_ref']), canonical_json(selected['loaded_spec']).encode())
        self.assertEqual(self.read(frozen['config_ref']), canonical_json(selected['effective_config']).encode())
        self.assertEqual(frozen['config_ref']['digest'], selected['identity']['config_digest'])
        snapshot = json.loads(self.read(frozen['source_snapshot_ref']))
        self.assertEqual(snapshot, selected['snapshot'])
        for row in snapshot['files']:
            raw = self.read({key: row[key] for key in ('digest', 'size')})
            self.assertEqual(raw, (self.repo / row['path']).read_bytes())
            self.assertEqual(row['digest'], sha256(raw).hexdigest())
        for digest in selected['identity'].values():
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
        basis = deepcopy(selected)
        basis.pop('provenance')
        basis['identity'].pop('selection_digest')
        self.assertEqual(selected['identity']['selection_digest'], sha256(canonical_json(basis).encode()).hexdigest())

    def test_comment_changes_raw_identity_not_effective_config(self):
        before = self.select()
        path = self.repo / 'pallas_kernels/configs/alias.yaml'
        path.write_text(path.read_text() + '\n# metadata comment only\n')
        after = self.select()
        self.assertEqual(before['identity']['config_digest'], after['identity']['config_digest'])
        self.assertNotEqual(before['identity']['raw_yaml_digest'], after['identity']['raw_yaml_digest'])
        self.assertNotEqual(before['identity']['selection_digest'], after['identity']['selection_digest'])
        with self.assertRaisesRegex(ValidationError, '^invalid:'):
            self.freeze(before)

    def test_relocation_does_not_change_content_identity(self):
        selected = self.select()
        relocated = self.root / 'relocated'
        self.repo.rename(relocated)
        self.repo = relocated
        other = self.select()
        self.assertEqual(selected['identity'], other['identity'])
        self.assertNotEqual(selected['provenance']['loader_path'], other['provenance']['loader_path'])
        frozen = self.freeze(selected)
        self.assertEqual(json.loads(self.read(frozen['selection_ref'])), selected)

    def test_source_add_edit_and_delete_reject_stale_selection(self):
        path = self.repo / 'jax_ops/__init__.py'
        for change in ('edit', 'delete', 'add'):
            path.write_text('')
            added = self.repo / 'jax_ops/helper.py'
            added.unlink(missing_ok=True)
            selected = self.select()
            if change == 'edit':
                path.write_text('# changed source\n')
            elif change == 'delete':
                path.unlink()
            else:
                added.write_text('# new dependency\n')
            with self.subTest(change=change), self.assertRaisesRegex(ValidationError, '^invalid:'):
                self.freeze(selected)
        self.assertEqual(list(self.artifacts.root.glob('sha256/*/*')), [])

    def test_forged_policy_digest_and_readiness_are_rejected_before_writes(self):
        original = self.select()
        changes = [lambda s: s['request']['tuning']['allowed_paths'].append('/tiling/block_m'),
                   lambda s: s['effective_config']['shape'].update(m=1),
                   lambda s: s['identity'].update(config_digest='0' * 64),
                   lambda s: s.update(unresolved=[]), lambda s: s.update(ready=True)]
        for change in changes:
            selected = deepcopy(original)
            change(selected)
            with self.subTest(change=change), self.assertRaisesRegex(ValidationError, '^invalid:'):
                self.freeze(selected)
        self.assertEqual(list(self.artifacts.root.glob('sha256/*/*')), [])

    def test_replay_survives_checkout_removal_and_caller_mutation(self):
        import shutil
        selected = self.select()
        frozen = self.freeze(selected)
        self.assertEqual(self.freeze(selected), frozen)
        original = deepcopy(selected)
        selected['effective_config']['shape']['m'] = 1
        shutil.rmtree(self.repo)
        self.assertEqual(json.loads(self.read(frozen['selection_ref'])), original)
        snapshot = json.loads(self.read(frozen['source_snapshot_ref']))
        for row in snapshot['files']:
            self.read({key: row[key] for key in ('digest', 'size')})

    def test_scopes_preserve_unknown_execution_contracts(self):
        for scope in ({'kind': 'registry_trace', 'traces': 'all'},
                      {'kind': 'registry_trace', 'traces': ['first', 'second']},
                      {'kind': 'public_call', 'traces': None}):
            selected = self.select(request(scope=scope))
            frozen = self.freeze(selected)
            self.assertEqual(selected['request']['scope'], scope)
            self.assertEqual(frozen['unresolved'], ['trace_contract', 'input_bytes', 'output_contract',
                                                    'execution_context', 'runtime_build'])
            self.assertFalse({'candidate_identity', 'context_id', 'run_id', 'result', 'latency_ms', 'confirmed'} & set(frozen))

    def test_config_and_source_directory_links_are_rejected(self):
        target = self.repo / 'jax_ops'
        linked = self.repo / 'pallas_kernels' / 'linked'
        try:
            linked.symlink_to(target, target_is_directory=True)
        except OSError:
            if os.name != 'nt':
                raise
            import subprocess
            result = subprocess.run(['cmd', '/c', 'mklink', '/J', str(linked), str(target)],
                                    capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        try:
            with self.assertRaisesRegex(ValidationError, '^invalid:.*Linked'):
                self.select()
        finally:
            if linked.is_junction():
                linked.rmdir()
            else:
                linked.unlink()

    def test_ingress_does_not_mutate_experiment_state(self):
        import sqlite3
        from contextlib import closing
        from diagnostic_fixtures import stored_fixture
        store, spec = stored_fixture(self.root / 'store')
        def state():
            with closing(sqlite3.connect(store.db_path)) as con:
                return {table: con.execute('SELECT * FROM ' + table).fetchall()
                        for table in ('records', 'links', 'requests', 'best', 'frontier', 'snapshots')}
        before = state()
        selected = self.select()
        frozen = self.api.freeze_pk_selection(store.artifacts, self.repo, selected, metadata_python=self.python)
        self.assertEqual(state(), before)
        self.assertEqual(store.run_state('run')['execution_status'], 'succeeded')
        self.assertIsNone(store.best('task', 'context'))
        self.assertEqual(frozen['kind'], 'pallaskernels.frozen_input.v1')
        self.assertEqual(sorted(path.name for path in (self.root / 'store').glob('*.sqlite3')), ['store.sqlite3'])

    def test_existing_diagnostic_binding_is_exact(self):
        before_modules = set(sys.modules)
        from diagnostic_fixtures import stored_fixture
        from rsi_kernel_agent.contracts import EvaluationContext
        from rsi_kernel_agent.workflow.diagnostics import _binding
        store, spec = stored_fixture(self.root / 'store')
        bound = spec['binding']
        self.assertEqual(_binding(store, bound)[0], bound)
        selected = self.select()
        frozen = self.api.freeze_pk_selection(store.artifacts, self.repo, selected, metadata_python=self.python)
        # Ingress config is archived JSON, but cannot silently replace the config
        # pinned to an already existing candidate/Run.
        changed = deepcopy(bound)
        changed['config_ref'] = frozen['config_ref']
        with self.assertRaises(ValueError):
            _binding(store, changed)
        changed['candidate_identity']['config_digest'] = frozen['config_ref']['digest']
        with self.assertRaises(ValueError):
            _binding(store, changed)
        store.append(EvaluationContext('other-context', 'task', 'workload', {'device': 'other'},
                                       {'benchmark': {'scope': 'public_call'}}, 'synthetic'), 'other-context')
        for name, value in [('case_id', 'other'), ('context_id', 'other-context'),
                            ('candidate_id', None), ('parent_id', 'anchor'), ('trace', 'matmul')]:
            changed = deepcopy(bound)
            changed[name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                _binding(store, changed)
        for name in ('source', 'config', 'build'):
            changed = deepcopy(bound)
            ref = store.artifacts.put(('different-' + name).encode())
            changed[name + '_ref'] = {'digest': ref.digest, 'size': ref.size}
            with self.subTest(name=name), self.assertRaises(ValueError):
                _binding(store, changed)
        self.assertEqual(_binding(store, bound)[0], bound)
        self.assertFalse(any(key.startswith('lloscope') or key.startswith('jax')
                             for key in set(sys.modules) - before_modules))

    def test_review_obstructed_artifact_store_uses_public_error_contract(self):
        selected = self.select()
        (self.artifacts.root / 'sha256').write_bytes(b'blocked by regular file')
        with self.assertRaisesRegex(ValidationError, '^blocked:'):
            self.freeze(selected)
        self.assertEqual((self.artifacts.root / 'sha256').read_bytes(), b'blocked by regular file')

    def test_review_freeze_requires_complete_source_inventory(self):
        selected = self.select()
        scan = os.scandir
        target = self.repo / 'jax_ops'
        def denied(path):
            if Path(path) == target:
                raise PermissionError('denied directory enumeration')
            return scan(path)
        with patch('os.scandir', side_effect=denied):
            with self.assertRaisesRegex(ValidationError, '^(blocked|invalid):'):
                self.freeze(selected)
        self.assertEqual(list(self.artifacts.root.glob('sha256/*/*')), [])
