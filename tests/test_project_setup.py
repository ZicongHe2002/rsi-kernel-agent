"""Exercise the verification entrypoint in disposable miniature checkouts."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SMOKE_MODULES = (
    'test_contracts', 'test_artifacts', 'test_store', 'test_knowledge',
    'test_models', 'test_profiles', 'test_workflow_scheduling',
    'test_workflow_cli', 'test_project_setup',
)


class VerificationEntrypointTests(unittest.TestCase):
    def setUp(self):
        script = ROOT / 'tools' / 'verify.py'
        self.assertTrue(script.is_file(), 'The repository needs tools/verify.py')
        self.temp = tempfile.TemporaryDirectory(prefix='rsi setup ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'checkout with spaces'
        self.tools = self.root / 'tools'
        self.tools.mkdir(parents=True)
        self.script = self.tools / 'verify.py'
        shutil.copyfile(script, self.script)
        self.tests = self.root / 'tests'
        self.tests.mkdir()
        self.site = self.root / 'knowledge-site'
        self.site.mkdir()
        self.auxiliary = self.root / '.artifacts' / 'phase3-2026-11-12'
        self.auxiliary.mkdir(parents=True)
        for name in SMOKE_MODULES:
            self.write_case(self.tests / (name + '.py'), name)
        self.write_case(self.site / 'test_site_fixture.py', 'site-fixture')
        self.write_case(self.auxiliary / 'test_aux_fixture.py', 'auxiliary-fixture')

    def write_case(self, path, label, fail=False):
        path.write_text(
            'import os, pathlib, sys, unittest\n'
            'class Fixture(unittest.TestCase):\n'
            '    def test_environment(self):\n'
            f'        self.assertEqual(pathlib.Path.cwd(), pathlib.Path({str(self.root)!r}))\n'
            f'        self.assertEqual(sys.executable, {sys.executable!r})\n'
            '        self.assertEqual(os.environ["PYTHONDONTWRITEBYTECODE"], "1")\n'
            '        self.assertEqual(os.environ["PYTHONUTF8"], "1")\n'
            f'        print({label!r}, flush=True)\n'
            + ('        self.fail("fixture failure")\n' if fail else ''),
            encoding='utf-8',
        )

    def run_entrypoint(self, *args, with_mcp=False):
        # -S excludes installed packages. A local stub supplies only the optional
        # dependency's availability for tests of the runner, never MCP behavior.
        if with_mcp:
            (self.tools / 'mcp.py').write_text('"""Dependency availability fixture."""\n', encoding='utf-8')
        env = {key: value for key, value in os.environ.items()
               if key not in ('PYTHONPATH', 'PYTHONHOME')}
        return subprocess.run(
            [sys.executable, '-B', '-S', '-X', 'utf8', str(self.script), *args],
            cwd=self.temp.name, env=env, capture_output=True, text=True,
            encoding='utf-8', timeout=30,
        )

    def test_default_smoke_uses_checkout_and_current_interpreter_without_dependencies(self):
        result = self.run_entrypoint()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('test_contracts', result.stdout)
        self.assertIn('test_workflow_cli', result.stdout)
        self.assertNotIn('site-fixture', result.stdout)
        self.assertNotIn('auxiliary-fixture', result.stdout)
        self.assertFalse(list(self.root.rglob('__pycache__')))
        self.assertFalse(list(self.root.rglob('*.sqlite3')))

    def test_smoke_does_not_load_same_named_module_from_checkout_root(self):
        self.write_case(self.tests / 'test_contracts.py', 'selected-failure', fail=True)
        self.write_case(self.root / 'test_contracts.py', 'root-shadow')
        result = self.run_entrypoint('smoke')
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn('selected-failure', result.stdout)
        self.assertNotIn('root-shadow', result.stdout)
        self.assertIn('fixture failure', result.stderr)

    def test_test_failure_returns_nonzero_and_keeps_unittest_diagnostics(self):
        self.write_case(self.tests / 'test_contracts.py', 'failing-smoke', fail=True)
        result = self.run_entrypoint('smoke')
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn('fixture failure', result.stderr)
        self.assertIn('FAIL', result.stderr)

    def test_all_runs_every_suite_even_when_core_fails(self):
        self.write_case(self.tests / 'test_contracts.py', 'failing-core', fail=True)
        result = self.run_entrypoint('all', with_mcp=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn('site-fixture', result.stdout)
        self.assertIn('auxiliary-fixture', result.stdout)

    def test_full_suites_fail_before_tests_when_mcp_is_missing(self):
        for suite in ('core', 'site', 'auxiliary', 'all'):
            with self.subTest(suite=suite):
                result = self.run_entrypoint(suite)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn('mcp', result.stderr.lower())
                self.assertIn('docs/development.md', result.stderr)
                self.assertNotIn('Ran ', result.stderr)

    def test_missing_auxiliary_suite_is_not_silently_successful(self):
        shutil.rmtree(self.auxiliary)
        result = self.run_entrypoint('auxiliary', with_mcp=True)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('phase3-2026-11-12', result.stderr)

    def test_empty_discovery_directory_is_rejected(self):
        (self.site / 'test_site_fixture.py').unlink()
        result = self.run_entrypoint('site', with_mcp=True)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('knowledge-site', result.stderr)

    def test_missing_smoke_module_is_reported_before_partial_execution(self):
        (self.tests / 'test_workflow_cli.py').unlink()
        result = self.run_entrypoint('smoke')
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('test_workflow_cli', result.stderr)
        self.assertNotIn('Ran ', result.stderr)

    def test_unknown_suite_is_rejected_without_running_tests(self):
        result = self.run_entrypoint('tpu')
        self.assertEqual(result.returncode, 2)
        self.assertNotIn('Ran ', result.stderr)


if __name__ == '__main__':
    unittest.main()
