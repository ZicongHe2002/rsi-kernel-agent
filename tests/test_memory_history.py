"""Exact Context retrieval, immutable pagination, CLI and opt-in boundaries."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_fixtures import Fixture, require_adapter, runs, shape


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        if os.name == 'nt': self.temp.name = chr(92) * 2 + '?' + chr(92) + self.temp.name
        self.addCleanup(self.temp.cleanup)
        self.f = Fixture(Path(self.temp.name) / 'facts')
        self.target = Path(self.temp.name) / 'view'
        self.api = require_adapter(self)
        self.assertIsNotNone(importlib.util.find_spec('rsi_kernel_agent.memory_history'), 'Missing history facade')
        from rsi_kernel_agent.memory_history import query_kernel_memory
        from rsi_kernel_agent.workflow.memory import publish_memory
        self.query, self.publish = query_kernel_memory, publish_memory

    def seed(self):
        self.f.run()
        self.f.run('Run:failed', scenario='compile_failure')
        self.f.run('Run:unknown', scenario='invalid_measurement')
        self.f.context('Context:B', scope='trace')
        self.f.run('Run:B', context='Context:B')
        p = self.f.project()
        self.filters = {'kernel_id': 'vector', 'algorithm_id': 'elementwise',
                        'shape_id': shape(p.input)['shape_id'], 'context_id': 'Context:A'}
        return self.publish(p, self.target, expect_revision=0)

    def test_pinned_generation_remains_readable_if_current_pointer_is_corrupt(self):
        first = self.seed()
        (self.target / 'current.json').write_bytes(b'{invalid')
        result = self.query(self.target, **self.filters, generation_id=first['generation_id'])
        self.assertEqual(result['total'], 3)
        with self.assertRaises(self.api.MemoryProjectionError): self.query(self.target, **self.filters)

    def test_invalid_database_returns_structured_error_without_files(self):
        path = Path(self.temp.name) / 'not-a-db.sqlite'
        path.write_bytes(b'not a SQLite file')
        from rsi_kernel_agent.workflow.memory import main
        catalog = Path(self.temp.name) / 'catalog.json'
        catalog.write_text(json.dumps(self.f.catalog), encoding='utf-8')
        args = ['export', '--db', str(path), '--artifacts', str(self.f.store.artifacts.root), '--snapshot', 'snapshot:any',
                '--catalog', str(catalog), '--output-root', str(self.target), '--expect-revision', '0']
        with redirect_stderr(capture := io.StringIO()): self.assertEqual(main(args), 2)
        self.assertIn('INVALID_SOURCE', capture.getvalue())
        self.assertFalse(self.target.exists())

    def test_invalid_kernel_schema_returns_structured_cli_error(self):
        self.f.run()
        self.f.catalog['kernels'][0]['description'] = ''
        path = Path(self.temp.name) / 'catalog.json'
        path.write_text(json.dumps(self.f.catalog), encoding='utf-8')
        from rsi_kernel_agent.workflow.memory import main
        args = ['export', '--db', str(self.f.store.db_path), '--artifacts', str(self.f.store.artifacts.root),
                '--snapshot', self.f.snapshot(), '--catalog', str(path), '--output-root', str(self.target), '--expect-revision', '0']
        with redirect_stderr(capture := io.StringIO()): self.assertEqual(main(args), 2)
        self.assertEqual(json.loads(capture.getvalue())['code'], 'INVALID_CATALOG')
        self.assertFalse(self.target.exists())

    def test_invalid_base_input_returns_structured_error_without_writes(self):
        self.f.run()
        sid = self.f.snapshot()
        projection = self.f.project()
        path = Path(self.temp.name) / 'catalog.json'
        path.write_text(json.dumps(self.f.catalog), encoding='utf-8')
        base_path = Path(self.temp.name) / 'base.json'
        bad_schema = projection.input
        bad_schema['kernels'][0]['description'] = ''
        bad_empty = {**projection.input, 'kernels': []}
        from rsi_kernel_agent.workflow.memory import main
        args = ['export', '--db', str(self.f.store.db_path), '--artifacts', str(self.f.store.artifacts.root),
                '--snapshot', sid, '--catalog', str(path), '--output-root', str(self.target), '--expect-revision', '0',
                '--base-input', str(base_path), '--dry-run']
        before = {p.relative_to(self.f.root): p.read_bytes() for p in self.f.root.rglob('*') if p.is_file()}
        for invalid in (bad_schema, bad_empty):
            with self.subTest(kernels=bool(invalid['kernels'])):
                base_path.write_text(json.dumps(invalid), encoding='utf-8')
                with redirect_stderr(stderr := io.StringIO()), redirect_stdout(stdout := io.StringIO()):
                    self.assertEqual(main(args), 2)
                self.assertEqual(json.loads(stderr.getvalue())['code'], 'INVALID_MEMORY_INPUT')
                self.assertEqual(stdout.getvalue(), '')
                with self.assertRaises(self.api.MemoryProjectionError): self.api.merge_memory(invalid, None, projection)
                self.assertFalse(self.target.exists())
        self.assertEqual(before, {p.relative_to(self.f.root): p.read_bytes() for p in self.f.root.rglob('*') if p.is_file()})

    def test_exact_context_history_and_separate_hints(self):
        self.seed()
        result = self.query(self.target, **self.filters, include_context_hints=True)
        self.assertEqual(result['total'], 3)
        self.assertEqual({r['rsi_refs']['run_id'] for r in result['items']}, {'Run:A', 'Run:failed', 'Run:unknown'})
        self.assertEqual(result['hints']['total'], 1)
        self.assertEqual(result['hints']['items'][0]['rsi_refs']['run_id'], 'Run:B')
        self.assertTrue(result['hints']['items'][0]['context_mismatch'])
        unknown = next(r for r in result['items'] if r['rsi_refs']['run_id'] == 'Run:unknown')
        self.assertEqual(unknown['projection_status'], 'unprojected')
        self.assertIsNone(unknown['result'])
        self.assertEqual(unknown['source_status']['execution_status'], 'invalid')
        self.assertTrue(all(r['rsi_refs']['result_id'] for r in result['items']))
        self.assertEqual(self.query(self.target, **{**self.filters, 'algorithm_id': 'other'})['total'], 0)

    def test_pagination_pins_generation_across_new_publication(self):
        old = self.seed()
        first = self.query(self.target, **self.filters, limit=1)
        self.assertTrue(first['truncated'])
        self.assertEqual(first['total'], 3)
        self.f.run('Run:later')
        self.publish(self.f.project(), self.target, expect_revision=1)
        with self.assertRaises(self.api.MemoryProjectionError):
            self.query(self.target, **self.filters, offset=1, limit=2)
        rest = self.query(self.target, **self.filters, offset=1, limit=2, generation_id=old['generation_id'])
        self.assertEqual(rest['total'], 3)
        self.assertIsNone(rest['next_offset'])
        ids = [r['run_id'] for r in first['items'] + rest['items']]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(self.query(self.target, **self.filters)['total'], 4)

    def test_query_rejects_corrupt_index_and_writes_nothing(self):
        self.seed()
        before = {p.relative_to(self.target).as_posix(): p.read_bytes() for p in self.target.rglob('*') if p.is_file()}
        with patch('socket.socket', side_effect=AssertionError('No network')), \
             patch('subprocess.Popen', side_effect=AssertionError('No execution')), \
             patch('sqlite3.connect', side_effect=AssertionError('No fact database on history read')):
            result = self.query(self.target, **self.filters)
        self.assertEqual(result['total'], 3)
        self.assertEqual(before, {p.relative_to(self.target).as_posix(): p.read_bytes() for p in self.target.rglob('*') if p.is_file()})
        current = json.loads((self.target / 'current.json').read_bytes())
        path = self.target / 'generations' / current['generation_id'] / 'projection.json'
        index = json.loads(path.read_bytes())
        index['rows'][0]['source_context']['id'] = 'forged'
        path.write_text(json.dumps(index), encoding='utf-8')
        with self.assertRaises(self.api.MemoryProjectionError):
            self.query(self.target, **self.filters)

    def test_unknown_generation_version_and_foreign_public_file_are_rejected(self):
        self.seed()
        current = json.loads((self.target / 'current.json').read_bytes())
        base = self.target / 'generations' / current['generation_id']
        extra = base / 'memory' / 'notes.txt'
        extra.write_text('foreign', encoding='utf-8')
        with self.assertRaises(self.api.MemoryProjectionError): self.query(self.target, **self.filters)
        extra.unlink()
        index_path = base / 'projection.json'
        old = index_path.read_bytes()
        data = json.loads(old)
        data['schema_version'] = 999
        index_path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(self.api.MemoryProjectionError): self.query(self.target, **self.filters)
        index_path.write_bytes(old)
        with self.assertRaises(self.api.MemoryProjectionError):
            self.query(self.target, **self.filters, generation_id='../escape')

    def test_cli_dry_run_export_query_and_missing_source(self):
        self.f.run()
        sid = self.f.snapshot()
        catalog_path = Path(self.temp.name) / 'catalog.json'
        catalog_path.write_text(json.dumps(self.f.catalog), encoding='utf-8')
        from rsi_kernel_agent.workflow import memory
        self.assertTrue(callable(getattr(memory, 'main', None)), 'Missing CLI main')
        args = ['export', '--db', str(self.f.store.db_path), '--artifacts', str(self.f.store.artifacts.root),
                '--snapshot', sid, '--catalog', str(catalog_path), '--output-root', str(self.target), '--expect-revision', '0']
        capture = io.StringIO()
        with redirect_stdout(capture):
            self.assertEqual(memory.main(args + ['--dry-run']), 0)
        self.assertFalse(self.target.exists())
        with redirect_stdout(io.StringIO()): self.assertEqual(memory.main(args), 0)
        p = self.f.project()
        with redirect_stdout(capture := io.StringIO()):
            self.assertEqual(memory.main(['query', '--root', str(self.target), '--kernel', 'vector', '--method', 'elementwise',
                                         '--shape', shape(p.input)['shape_id'], '--context', 'Context:A']), 0)
        self.assertEqual(json.loads(capture.getvalue())['total'], 1)
        missing = Path(self.temp.name) / 'missing'
        args[args.index('--db') + 1] = str(missing / 'no.sqlite')
        with redirect_stderr(capture := io.StringIO()): self.assertEqual(memory.main(args), 2)
        self.assertFalse(missing.exists())
        self.assertIn('MISSING_SOURCE', capture.getvalue())

    def test_export_does_not_mutate_rsi_records_snapshots_or_projections(self):
        self.f.run()
        sid = self.f.snapshot()
        import sqlite3
        from contextlib import closing
        def state():
            with closing(sqlite3.connect(self.f.store.db_path)) as con:
                return {table: con.execute('SELECT * FROM ' + table).fetchall()
                        for table in ('records', 'links', 'requests', 'best', 'frontier', 'snapshots')}
        before = state()
        frozen = self.api.freeze_memory_source(self.api.open_memory_source(self.f.store.db_path, self.f.store.artifacts.root),
                                              (sid,), source_namespace=self.f.catalog['source_namespace'])
        projection = self.api.project_memory(frozen, self.f.catalog)
        self.publish(projection, self.target, expect_revision=0)
        self.assertEqual(state(), before)

    def test_catalog_rejects_duplicate_json_and_unknown_version(self):
        self.f.run()
        from rsi_kernel_agent.workflow import memory
        self.assertTrue(callable(getattr(memory, 'main', None)))
        p = Path(self.temp.name) / 'bad.json'
        p.write_text('{"schema_version":1,"schema_version":2}', encoding='utf-8')
        args = ['export', '--db', str(self.f.store.db_path), '--artifacts', str(self.f.store.artifacts.root),
                '--snapshot', self.f.snapshot(), '--catalog', str(p), '--output-root', str(self.target), '--expect-revision', '0']
        with redirect_stderr(io.StringIO()): self.assertEqual(memory.main(args), 2)
        self.assertFalse(self.target.exists())


class OptionalDependencyTests(unittest.TestCase):
    def test_production_module_help_and_missing_package_error_are_clear(self):
        root = Path(__file__).resolve().parents[1]
        prefix = [sys.executable, '-I', '-B', '-X', 'utf8', '-c',
                  "import sys,runpy; sys.path.insert(0,sys.argv[1]); sys.argv=['memory']+sys.argv[2:]; runpy.run_module('rsi_kernel_agent.workflow.memory',run_name='__main__')",
                  str(root / 'src')]
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run(prefix + ['--help'], cwd=temp, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('export', result.stdout)
            self.assertIn('query', result.stdout)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_old_memory_and_cli_import_without_kernel_memory(self):
        root = Path(__file__).resolve().parents[1]
        script = '''import sys, importlib.abc
sys.path.insert(0, sys.argv[1])
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname == "kernel_memory" or fullname.startswith("kernel_memory."):
   raise ModuleNotFoundError("optional package deliberately unavailable")
sys.meta_path.insert(0, Block())
from rsi_kernel_agent.memory import MemoryReader
from rsi_kernel_agent.workflow import __main__
from rsi_kernel_agent.memory_projection import load_kernel_memory, MemoryProjectionError
try: load_kernel_memory()
except MemoryProjectionError as e:
 assert e.code == "KERNEL_MEMORY_UNAVAILABLE"
else: raise AssertionError("Missing package must not be silently loaded")
print("old imports available; optional dependency unavailable explicitly")
'''
        result = subprocess.run([sys.executable, '-I', '-B', '-X', 'utf8', '-c', script, str(root / 'src')],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('old imports available', result.stdout)


if __name__ == '__main__':
    unittest.main()
