"""Run existing local unittest suites; never install packages or submit TPU work."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SMOKE_MODULES = (
    'test_contracts', 'test_artifacts', 'test_store', 'test_knowledge',
    'test_models', 'test_profiles', 'test_workflow_scheduling',
    'test_workflow_cli', 'test_project_setup',
)
SUITES = {
    'core': ROOT / 'tests',
    'site': ROOT / 'knowledge-site',
    'auxiliary': ROOT / '.artifacts' / 'phase3-2026-11-12',
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', nargs='?', default='smoke',
                        choices=('smoke', *SUITES, 'all'),
                        help='smoke needs only Python; full suites also need MCP')
    args = parser.parse_args(argv)
    selected = list(SUITES) if args.suite == 'all' else [args.suite]
    for name in selected:
        if name == 'smoke':
            missing = [module for module in SMOKE_MODULES
                       if not (ROOT / 'tests' / (module + '.py')).is_file()]
            if missing:
                parser.error('Missing smoke tests: ' + ', '.join(missing))
        elif not any(SUITES[name].glob('test_*.py')):
            parser.error('Missing or empty test suite: ' + str(SUITES[name]))
    if args.suite != 'smoke' and importlib.util.find_spec('mcp') is None:
        parser.error("Missing optional dependency 'mcp'; see docs/development.md for setup.")

    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
               PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join((str(ROOT / 'src'), str(ROOT / 'tests'))))
    env.pop('PYTHONHOME', None)
    results = []
    for name in selected:
        command = [sys.executable, '-B', '-P', '-X', 'utf8', '-m', 'unittest']
        command += (['-v', *SMOKE_MODULES] if name == 'smoke' else
                    ['discover', '-s', str(SUITES[name]), '-v'])
        print(f'\n=== {name} | {sys.executable} ===', flush=True)
        result = subprocess.run(command, cwd=ROOT, env=env)
        results.append((name, result.returncode))
    print('\nSuite exit codes: ' + ', '.join(f'{name}={code}' for name, code in results), flush=True)
    print('Local software checks only; no TPU correctness or performance claim.', flush=True)
    return 0 if all(code == 0 for _, code in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
