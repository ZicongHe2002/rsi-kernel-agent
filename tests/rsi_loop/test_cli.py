import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).parents[2]
PY = sys.executable


def run(*args):
    return subprocess.run([PY, *args], cwd=ROOT, text=True, capture_output=True)


def test_loop_cli_plan_fixture_execute_and_report(tmp_path):
    plan_dir = tmp_path / 'plan'
    result = run('tools/rsi_loop.py', 'plan', '--profile', 'flex-smoke', '--out', str(plan_dir))
    assert result.returncode == 0
    plan = json.loads((plan_dir / 'manifest.json').read_text())
    assert any(a['family'] == 'mla_decode' for a in plan['arms'])
    run_dir = tmp_path / 'run'
    result = run('tools/rsi_loop.py', 'execute', '--plan', str(plan_dir / 'manifest.json'), '--backend', 'fixture', '--out', str(run_dir))
    assert result.returncode == 0
    receipt = json.loads((run_dir / 'receipt.json').read_text())
    assert receipt['device_submitted'] is False
    result = run('tools/rsi_loop.py', 'report', '--root', str(tmp_path))
    assert result.returncode == 0


def test_eval_cli_dry_run_has_exact_budget(tmp_path):
    out = tmp_path / 'eval'
    result = run('tools/rsi_eval.py', 'dry-run', '--config', str(ROOT / 'configs/rsi_loop/pilot.json'),
                 '--out', str(out), '--backend', 'fixture')
    assert result.returncode == 0
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['counts']['total_events'] == 16640
