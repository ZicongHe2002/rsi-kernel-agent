import json
from pathlib import Path
from rsi_kernel_agent.loop.inventory import build_inventory, replay_history


def test_inventory_writes_repo_map_without_secrets(tmp_path):
    root = tmp_path / 'repo'
    (root / 'src').mkdir(parents=True)
    (root / 'src' / 'x.py').write_text('print(1)')
    (root / 'AGENTS.md').write_text('local rules')
    result = build_inventory(root, tmp_path / 'out')
    assert result['status'] == 'passed'
    assert (tmp_path / 'out' / 'inventory.json').is_file()
    assert (tmp_path / 'out' / 'repo-map.md').is_file()
    payload = json.loads((tmp_path / 'out' / 'inventory.json').read_text())
    assert 'secrets' not in json.dumps(payload).lower()


def test_replay_marks_missing_archives_and_require_mode_fails(tmp_path):
    result = replay_history(tmp_path, 'history', actual_if_present=True)
    assert result['status'] == 'blocked'
    assert result['missing_archives']
    strict = replay_history(tmp_path, 'history', actual_if_present=True, require_archives=True)
    assert strict['exit_code'] == 3
    assert strict['status'] == 'blocked'


def test_replay_does_not_claim_synthetic_data_as_archived(tmp_path):
    result = replay_history(tmp_path, 'history', actual_if_present=False)
    assert result['evidence_kind'] == 'synthetic'
    assert result['archived_replay'] == 'blocked'


def test_present_archive_requires_parsed_statistics(tmp_path):
    root = tmp_path / 'repo'; path = root / '.artifacts/tpu-campaign-20261214/round-10/evidence'
    path.mkdir(parents=True)
    (path / 'report.json').write_text('{}')
    (root / '.artifacts/tpu-campaign-20261214/round-10/controller-variants.json').write_text('{}')
    result = replay_history(root, 'r10', actual_if_present=True)
    assert result['status'] == 'blocked'
    assert result['details']['r10']['reasons']


def test_memory_manifest_presence_is_not_replay(tmp_path):
    path = tmp_path / ".artifacts/flex-kmem-1451/memory/manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    result = replay_history(tmp_path, "memory-v2", require_archives=True)
    assert result["archived_replay"] == "blocked" and result["exit_code"] != 0


def test_strict_archive_replay_always_parses_json(tmp_path):
    path = tmp_path / ".artifacts/tpu-campaign-20261214/round-10"
    (path / "evidence").mkdir(parents=True)
    (path / "controller-variants.json").write_text("{}")
    (path / "evidence/report.json").write_text("{}")
    result = replay_history(tmp_path, "r10", require_archives=True)
    assert result["archived_replay"] == "blocked" and result["details"]["r10"]["reasons"]
