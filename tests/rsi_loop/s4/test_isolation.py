import pytest
from rsi_kernel_agent.loop.isolation import IsolationGuard


def test_isolation_hides_future_and_protected_paths(tmp_path):
    guard = IsolationGuard(root=tmp_path, forbidden_prefixes=('private', 'future', 'tests/hidden'))
    assert guard.check_read('public/task.json')['status'] == 'passed'
    for path in ('private/answer.json', 'future/run.json', 'tests/hidden/input.json'):
        with pytest.raises(PermissionError):
            guard.check_read(path)


def test_isolation_rejects_symlink_escape(tmp_path):
    outside = tmp_path.parent / 'outside-rsi'
    outside.mkdir(exist_ok=True)
    link = tmp_path / 'link'
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip('symlink unavailable')
    guard = IsolationGuard(root=tmp_path, forbidden_prefixes=())
    with pytest.raises(PermissionError):
        guard.check_read('link/answer.json')
