"""Offline tests for a single frozen TPU request. No SkyPilot login required."""
import importlib.util
import json
import netrc
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / 'tools' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_server_pin_is_local_and_required_only_for_the_client(tmp_path, monkeypatch):
    m = load('tpu_method1')
    monkeypatch.setattr(m, '__file__', str(tmp_path / 'tpu_method1.py'))
    with pytest.raises(ValueError, match='Configure'):
        m.check_server('https://example.org:1234')
    (tmp_path / '.env.skypilot-endpoint').write_text('example.org:1234\n')
    m.check_server('https://example.org:1234')
    for url in ['https://other.example.org:1234', 'https://example.org:5678',
                'https://example.org', 'https://user@example.org:1234']:
        with pytest.raises(ValueError, match='Unexpected'):
            m.check_server(url)


@pytest.fixture
def logged_client(tmp_path, monkeypatch):
    m = load('tpu_method1')
    monkeypatch.setattr(m, '__file__', str(tmp_path / 'tpu_method1.py'))
    (tmp_path / '.env.skypilot-endpoint').write_text('example.org:1234\n')
    for key in ('SKYPILOT_DISABLE_USAGE_COLLECTION', 'SKYPILOT_SKIP_LOCAL_API_SERVER', 'NETRC'):
        monkeypatch.delenv(key, raising=False)

    def create(url):
        monkeypatch.setenv('SKYPILOT_API_SERVER_ENDPOINT', url)
        server = SimpleNamespace(get_server_url=lambda: url,
                                 make_authenticated_request=lambda method, path, **kwargs: kwargs)
        monkeypatch.setitem(sys.modules, 'sky.server', SimpleNamespace(common=server))
        return m.Method1(tmp_path / 'job_client.py')
    return m, create


def test_tools_login_pins_origin_and_separates_auth_for_status(logged_client):
    m, create = logged_client
    url = 'http://skypilot-job:fixture%40only@example.org:1234'
    with pytest.raises(ValueError, match='Unexpected'):
        m.check_server(url)
    api = create(url)
    args = api.common.make_authenticated_request('GET', '/tpu/jobs/12', allow_redirects=False)
    assert args['server_url'] == 'http://example.org:1234'
    assert args['auth'] == ('skypilot-job', 'fixture@only') and args['allow_redirects'] is False
    assert 'fixture' not in repr(api.env) and os.environ['SKYPILOT_API_SERVER_ENDPOINT'] == url


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='WSL authentication uses procfs')
def test_tools_cli_auth_is_host_scoped_and_closed_on_error(logged_client, monkeypatch):
    m, create = logged_client
    api = create('https://skypilot-job:fixture%40only@example.org:1234')
    monkeypatch.setattr(api, 'command', lambda *args: ['job_client.py', *args])
    paths = []

    def inspect_command(args, *, env, **kwargs):
        assert env['SKYPILOT_API_SERVER_ENDPOINT'] == 'https://example.org:1234'
        assert 'fixture' not in repr((args, env))
        path = Path(env['NETRC'])
        paths.append(path)
        assert path.stat().st_nlink == 0 and path.stat().st_mode & 0o077 == 0
        auth = netrc.netrc(str(path))
        assert auth.authenticators('example.org') == ('skypilot-job', '', 'fixture@only')
        assert auth.authenticators('storage.example.org') is None
        raise OSError('simulated interruption')

    monkeypatch.setattr(m.subprocess, 'run', inspect_command)
    with pytest.raises(OSError, match='interruption'):
        api.queue()
    assert len(paths) == 1 and not paths[0].exists() and 'NETRC' not in os.environ


def test_tools_clean_endpoint_preserves_existing_auth(logged_client):
    _, create = logged_client
    api = create('https://example.org:1234')
    args = api.common.make_authenticated_request('GET', '/tpu/jobs/12', allow_redirects=False)
    assert 'auth' not in args and 'NETRC' not in api.env


@pytest.mark.parametrize('authority', [
    'skypilot-job:fixture@other.org:1234', 'skypilot-job:fixture@example.org:1235',
    'other:fixture@example.org:1234', 'skypilot-job:@example.org:1234',
    'skypilot-job:fixture@example.org:1234/path', 'skypilot-job:fixture@example.org:1234?query',
    'skypilot-job:fixture@example.org:1234#fragment', 'skypilot-job:fixture%0A@example.org:1234',
    'skypilot-job:fixture@other.org@example.org:1234', 'skypilot-job:fixture%xx@example.org:1234',
])
def test_tools_rejects_unexpected_logins_without_echo(logged_client, authority):
    _, create = logged_client
    with pytest.raises(ValueError, match='Unexpected') as err:
        create('http://' + authority)
    assert 'fixture' not in str(err.value)


@pytest.fixture
def flow(tmp_path):
    m = load('tpu_method1')
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'launch_round.py').write_text('raise SystemExit(0)')
    plan = dict(round_id='round-01', name='rsi-four-1214-test', checks=['baseline'],
                files={'launch_round.py': m.sha(src / 'launch_round.py')})
    state = tmp_path / 'run'
    events = []
    def gate(p, root):
        events.append('cpu')
        return {'baseline': True}
    def upload(zip_path):
        events.append('upload')
        assert ZipFile(zip_path).namelist() == ['launch_round.py']
        return '/models/skypilot-inputs/' + 'a' * 32 + '/' + zip_path.name
    def submit(task, confirm):
        events.append('submit')
        assert 'tpu-v6e-1' in task.read_text() and 'use_spot: false' in task.read_text()
        confirm('tester-' + task.stem + '-1234abcd')
        assert (state / 'intent.json').exists()
    api = SimpleNamespace(upload=upload, submit=submit, queue=lambda: [])
    def run():
        return m.execute(plan, src, state, gate, api)
    return SimpleNamespace(**locals())


def test_gate_upload_submit_order_and_ambiguous_confirmation(flow):
    f = flow
    with pytest.raises(RuntimeError, match='unconfirmed'):
        f.run()
    assert f.events == ['cpu', 'upload', 'submit']
    assert 'round_skills_sha256' not in f.m.read(f.state / 'intent.json')
    row = dict(job_id=999, job_name='tester-rsi-four-1214-test-1234abcd',
               task_name='tester-rsi-four-1214-test-1234abcd', pool='shared-v6e',
               resources='1x[tpu-v6e-1:1]', status='RUNNING')
    f.api.queue = lambda: [row]
    assert f.run()['job_id'] == 999
    assert f.events == ['cpu', 'upload', 'submit']
    assert f.run()['job_id'] == 999
    assert f.events == ['cpu', 'upload', 'submit']


def test_gate_failure_prevents_packaging_and_network(flow):
    f = flow
    with pytest.raises(ValueError, match='CPU'):
        f.m.execute(f.plan, f.src, f.state, lambda *_: {'baseline': False}, f.api)
    assert f.events == [] and not list(f.state.glob('*.zip'))


@pytest.mark.parametrize('record', [None, '', 'TODO', '{"round_id":"round-99","skills":{}}'])
def test_skill_records_do_not_affect_submission_after_offline_seal(flow, monkeypatch, record):
    f = flow
    monkeypatch.setenv('RSI_CODEX_SKILLS_DIR', str(f.tmp_path / 'missing-skills'))
    f.m.execute(f.plan, f.src, f.state, f.gate)
    review = f.state / 'round-skills.json'
    if record is not None:
        review.write_text(record)
    f.events.clear()
    with pytest.raises(RuntimeError, match='unconfirmed'):
        f.run()
    assert f.events == ['cpu', 'upload', 'submit']
    assert (f.state / 'intent.json').exists()
    assert (review.read_text() if review.exists() else None) == record


def test_input_corruption_and_wrong_upload_name_fail_closed(flow):
    f = flow
    f.api.upload = lambda path: '/models/skypilot-inputs/' + 'b'*32 + '/other.zip'
    with pytest.raises(ValueError, match='upload'):
        f.run()
    assert 'submit' not in f.events
    (f.src / 'launch_round.py').write_text('different')
    with pytest.raises(ValueError, match='identity'):
        f.run()


def test_uploaded_archive_reused_after_preconfirmation_failure(flow):
    f = flow
    def lost(task, confirm):
        raise TimeoutError
    f.api.submit = lost
    with pytest.raises(TimeoutError):
        f.run()
    f.api.submit = f.submit
    with pytest.raises(RuntimeError, match='unconfirmed'):
        f.run()
    assert f.events.count('upload') == 1


def test_conflicting_job_prevents_submit(flow):
    f = flow
    f.api.queue = lambda: [dict(job_name='tester-rsi-four-1214-test-98765432', status='SUCCEEDED')]
    with pytest.raises(RuntimeError, match='existing'):
        f.run()
    assert 'submit' not in f.events


def test_dump_portability_before_evidence_is_hashed(tmp_path):
    runner = load('tpu_round_runner')
    def emit(_):
        directory = tmp_path / 'dump_hlo'
        directory.mkdir()
        (directory / 'mod<1>*.txt').write_bytes(b'dump') if __import__('os').name != 'nt' else None
    assert runner.record_operation(tmp_path, {}, emit) == 0
    inventory = json.loads((tmp_path / 'artifacts.json').read_bytes())
    safe = runner.portable_dump_name('dump_hlo/mod<1>*.txt')
    assert not set('<>*').intersection(safe)
    assert safe != runner.portable_dump_name('dump_hlo/mod<2>*.txt')
    if __import__('os').name != 'nt':
        assert (tmp_path / safe).read_bytes() == b'dump' and safe in inventory
        assert json.loads((tmp_path/'dump_names.json').read_bytes())[safe] == 'dump_hlo/mod<1>*.txt'
    assert runner.portable_dump_name('dump_hlo/valid.txt') == 'dump_hlo/valid.txt'
    with pytest.raises(ValueError):
        runner.portable_dump_name('dump_hlo/../untrusted')


def test_private_recovery_binds_original_names_and_rejects_links(tmp_path):
    import stat
    from zipfile import ZipInfo
    m = load('tpu_recover_evidence')
    target = tmp_path / 'recovered'
    target.mkdir()
    source = tmp_path / 'raw.zip'
    with ZipFile(source, 'w') as z:
        for name in ('runs/a/dump_hlo/x<0>?.txt', 'runs/a/status.json'):
            info = ZipInfo(name)
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            z.writestr(info, b'payload')
    files, aliases = m.unpack(source, target)
    logical = 'runs/a/dump_hlo/x<0>?.txt'
    assert set(files) == {logical, 'runs/a/status.json'} and set(aliases) == {logical}
    assert (target / aliases[logical]).read_bytes() == b'payload'
    assert files[logical]['size_bytes'] == 7
    for idx, (name, mode) in enumerate([('../escape', stat.S_IFREG), ('runs/a/status.json',stat.S_IFLNK),
                                      ('runs/a/../../escape',stat.S_IFREG), ('input/code',stat.S_IFREG)]):
        with ZipFile(source, 'w') as z:
            info = ZipInfo(name)
            info.external_attr = (mode | 0o644) << 16
            z.writestr(info, b'bad')
        with pytest.raises(ValueError):
            m.unpack(source, target / str(idx))


def test_local_artifact_inventory_is_independent_of_transmitted_hashes():
    m = load('tpu_recover_evidence')
    with pytest.raises(ValueError, match='inventory'):
        m.check_run('a', {'status.json': {'sha256': 'different'}}, {'runs/a/status.json': {'sha256': 'real'}})


def test_confirmation_then_queue_timeout_uses_verified_exact_id(flow):
    f = flow
    def submit(task, confirm):
        f.submit(task, confirm)
        return 1097
    def status(receipt):
        assert receipt['job_id'] == 1097
        assert receipt['job_name'] == 'tester-rsi-four-1214-test-1234abcd'
        return {'name': receipt['job_name'], 'id': 1097, 'pool': 'shared-v6e', 'resources': '1x[tpu-v6e-1:1]'}
    f.api.status = status
    f.api.submit = submit
    assert f.run()['job_id'] == 1097
    assert f.events == ['cpu', 'upload', 'submit']


def test_cli_cannot_bind_a_different_job_to_intent(flow):
    f = flow
    def submit(task, confirm):
        f.submit(task, confirm)
        return 9876
    f.api.submit = submit
    f.api.status = lambda receipt: dict(id=9876, name='someone-else', pool='shared-v6e', resources='1x[tpu-v6e-1:1]')
    with pytest.raises(ValueError, match='identity'):
        f.run()
    assert (f.state/'intent.json').exists() and not (f.state/'submission.json').exists()


def test_numerical_and_lowering_gate_is_bound_to_inputs_and_config(tmp_path):
    m = load('tpu_method1')
    config = {'kernel':'mla_decode','params':{}, 'tolerance':{'atol':0.01,'rtol':0.01},'devices':{'num_devices':1}}
    c = dict(id='decode', kernel='mla_decode',config=config,config_sha256=m.object_sha(config),
             source_root='sources/main',source_files={'kernel.py':'a'*64},baseline=True)
    report = dict(id='decode', kernel='mla_decode', status='passed', stage='cpu_interpret_and_tpu_lowering',
                  candidate_hash=m.object_sha(c),fixture_sha256='b'*64, numerics={'passed':True,'atol':.01,'rtol':.01},
                  hlo={'call_count_matches':True},a09={'required':False},cache_bit_exact=True,
                  strict_decode={'all_operations_checked':True},environment={'default_backend':'cpu'})
    files = {'sources/main/kernel.py':'a'*64,'fixtures/mla_decode/fixture.json':'b'*64}
    assert m.admitted(c, report, files)
    for key, value in [('candidate_hash','a'*64),('fixture_sha256','c'*64),('numerics',{'passed':False}),
                       ('hlo',{}),('strict_decode',{}),('cache_bit_exact',False)]:
        assert not m.admitted(c, dict(report,**{key:value}), files)
    assert not m.admitted(c, report, {**files, 'sources/main/kernel.py':'c'*64})


def test_preplanned_sequence_rejects_missing_or_duplicate_baselines():
    m = load('tpu_method1')
    spec = dict(run_order=['gqa'],candidates=[dict(id='base',kernel='gqa',baseline=True),dict(id='q',kernel='gqa',baseline=False)])
    assert m.execution_order(spec) == ['base','q','base']
    spec['candidates'][1]['baseline'] = True
    with pytest.raises(ValueError):
        m.execution_order(spec)


def test_flex_missing_steps_are_diagnosed_without_guessing_order():
    runner = load('tpu_round_runner')
    samples = [dict(duration_ps=10815753750, run_id=82+i, step_num=None) for i in range(20)]
    report = dict(errors=[], groups=[dict(kind='program', samples=samples)])
    result = runner.device_window(report)
    assert not result['qualified'] and result['samples_ps'] is None
    assert result['missing_step_count'] == 20 and 'step_num' in result['reason']
    for i, sample in enumerate(samples):
        sample['step_num'] = i
    samples[0]['step_num'] = False
    assert not runner.device_window(report)['qualified']


def test_real_job_1074_jf_dump_name():
    runner = load('tpu_round_runner')
    name = 'dump_jf/1797238693205922931-<late-finalization>-00-fingerprints.txt'
    alias = runner.portable_dump_name(name)
    assert alias.startswith('dump_jf/') and '<' not in alias and '>' not in alias
    assert alias == runner.portable_dump_name(alias)


def test_next_round_publishes_small_status_before_bulk_zip(tmp_path, monkeypatch):
    m = load('tpu_method1_launcher')
    monkeypatch.setenv('ROUND_ID', 'round-02')
    local = tmp_path/'private'/'round-02'
    remote = tmp_path/'shared'/'round-02'
    local.mkdir(parents=True)
    remote.mkdir(parents=True)
    state = {'round_id':'round-02','status':'completed','runs':[]}
    (local/'round_status.json').write_text(json.dumps(state))
    m.mirror(local, remote)
    assert json.loads((remote/'round_status.json').read_bytes()) == state
    out = m.publish(local, remote, 1, 'round-02', 'b'*64)
    assert out['round_id'] == 'round-02' and out['payload_manifest_sha256'] == 'b'*64
    assert not out['publication_complete'] and out['measurement_exit_code'] == 1
    with pytest.raises(FileExistsError):
        m.publish(local, remote, 1, 'round-02', 'b'*64)


def test_only_verified_terminal_publication_can_be_collected(tmp_path):
    import hashlib
    import io
    from contextlib import contextmanager
    m = load('tpu_method1')
    state = tmp_path
    m.write(state/'plan.json', {'files':{'payload/payload-manifest.json':'c'*64}})
    receipt = dict(job_id=97, round_id='round-02', zip_sha256='b'*64)
    raw = io.BytesIO()
    with ZipFile(raw, 'w') as z:
        z.writestr('download-manifest.json', b'{}')
    archive = raw.getvalue()
    identity = dict(size_bytes=len(archive), sha256=hashlib.sha256(archive).hexdigest())
    publication = dict(round_id='round-02', input_zip_sha256='b'*64,payload_manifest_sha256='c'*64,
                       archive=identity,artifacts=[dict(path='results.zip',destination_sha256_verified=True,**identity)],
                       publication_complete=True,status='complete',measurement_exit_code=0,round_status='completed',
                       download_manifest_sha256=hashlib.sha256(b'{}').hexdigest())
    @contextmanager
    def request(method, path, **kwargs):
        assert method == 'GET' and path.startswith('/tpu/jobs/97/files/round-02/')
        yield SimpleNamespace(status_code=200,json=lambda:publication,iter_content=lambda _:iter([archive]))
    api = SimpleNamespace(status=lambda r:dict(status='SUCCEEDED'),common=SimpleNamespace(make_authenticated_request=request))
    result = m.collect_round(api,receipt,state)
    assert result['transport_verified'] and not result['performance_verified']
    publication['publication_complete'] = False
    with pytest.raises(ValueError,match='Incomplete'):
        m.collect_round(api,receipt,state)
    assert (state/'results.zip').read_bytes() == archive
    publication['input_zip_sha256'] = 'f'*64
    with pytest.raises(ValueError,match='another input'):
        m.collect_round(api,receipt,state)


def test_yaml_lock_preserves_full_baseline_and_limits_sweeps_to_declared_tiles():
    m = load('tpu_method1')
    cfg = dict(name='gqa_fwd_seq_len_1024', kernel='gqa_fwd', shape={'head_dim':256},
               dtype='bfloat16', seed=0, params={'algorithm':'resident'}, tiling={'heads':2,'merge':4})
    lock = dict(config=cfg, tiling_keys=['merge'])
    base = dict(config=cfg, baseline=True)
    fx = dict(semantic_config=dict(kernel='gqa_fwd',shape=cfg['shape'],dtype=cfg['dtype'],seed=0,params={}))
    m.check_yaml_lock(base, fx, lock)
    variant = dict(config=dict(cfg,tiling={'heads':2,'merge':2}), baseline=False)
    m.check_yaml_lock(variant, fx, lock)
    for change in (dict(shape={'head_dim':128}),dict(seed=1),dict(params={'algorithm':'streaming'}),
                   dict(tiling={'heads':4,'merge':2}), dict(tiling={'heads':2})):
        with pytest.raises(ValueError):
            m.check_yaml_lock(dict(variant,config=dict(variant['config'],**change)), fx, lock)
    with pytest.raises(ValueError):
        m.check_yaml_lock(dict(variant,baseline=True), fx, lock)
    with pytest.raises(ValueError):
        m.check_yaml_lock(base, dict(semantic_config=dict(fx['semantic_config'],shape={'head_dim':128})),lock)


def test_audit_bundle_retains_raw_events_and_distinct_outputs_without_dump_or_repeated_cache(tmp_path):
    m = load('tpu_method1_launcher')
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    local.mkdir()
    remote.mkdir()
    paths = {'runs/a/actual_000.bin':b'output', 'runs/b/actual_000.bin':b'output',
             'runs/a/actual_001.bin':b'cache', 'runs/a/public_optimized.hlo':b'code',
             'runs/a/profile/window_0/test.xplane.pb':b'events', 'runs/a/dump_hlo/raw.txt':b'big',
             'round_status.json':b'{}', 'runs/a/artifacts.json':b'{}', 'input.tar':b'large'}
    manifest = {}
    for name, data in paths.items():
        (local/name).parent.mkdir(parents=True, exist_ok=True)
        (local/name).write_bytes(data)
        manifest[name] = m.identity(local/name)
    manifest['input/fixtures/mla_decode/reference_001.bin'] = manifest['runs/a/actual_001.bin']
    (local/'download-manifest.json').write_text(json.dumps(manifest))
    result = m.audit_bundle(local, remote, part_size=128)
    assert len(result['parts']) > 1
    import io
    raw = b''.join((remote/x['path']).read_bytes() for x in result['parts'])
    with ZipFile(io.BytesIO(raw)) as z:
        assert set(z.namelist()) == {'download-manifest.json','round_status.json','runs/a/actual_000.bin',
                                     'runs/a/artifacts.json','runs/a/public_optimized.hlo',
                                     'runs/a/profile/window_0/test.xplane.pb'}
        for name in set(z.namelist()) - {'download-manifest.json'}:
            assert z.read(name) == paths[name]
    for part in result['parts']:
        assert part == {'path':part['path'], **m.identity(remote/part['path'])}
    with pytest.raises(FileExistsError):
        m.audit_bundle(local, remote)


def test_compact_download_resumes_by_identity_and_refuses_wrong_parts(tmp_path):
    import hashlib
    import io
    from contextlib import contextmanager
    m = load('tpu_method1')
    raw = io.BytesIO()
    with ZipFile(raw,'w') as z:
        z.writestr('download-manifest.json', b'{}')
    data = raw.getvalue()
    def digest(b):
        return dict(size_bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
    chunks = {'audit-0000.bin':data[:50], 'audit-0001.bin':data[50:]}
    pub = {'audit_bundle':dict(**digest(data),parts=[dict(path=n,**digest(b)) for n,b in chunks.items()]),
           'download_manifest_sha256':digest(b'{}')['sha256']}
    requested = []
    @contextmanager
    def request(method,path,**kwargs):
        assert method=='GET' and path.startswith('/tpu/jobs/99/files/round-02/')
        name=path.split('/')[-1]
        requested.append(name)
        yield SimpleNamespace(status_code=200,iter_content=lambda _:iter([chunks[name]]))
    api=SimpleNamespace(common=SimpleNamespace(make_authenticated_request=request))
    (tmp_path/'audit-0000.bin').write_bytes(chunks['audit-0000.bin'])
    def fetch():
        return m.download_audit(api, '/tpu/jobs/99/files/round-02/', pub, tmp_path)
    assert fetch().read_bytes()==data and requested==['audit-0001.bin']
    assert fetch().read_bytes()==data and requested==['audit-0001.bin']
    pub['audit_bundle']['parts'][1]['path']='../audit-0001.bin'
    with pytest.raises(ValueError):
        fetch()
    pub['audit_bundle']['parts'][1]['path']='audit-0001.bin'
    pub['audit_bundle']['parts'][1]['sha256']='b'*64
    with pytest.raises(ValueError):
        fetch()


def test_restore_audit_outputs_only_reuses_verified_bytes(tmp_path):
    import hashlib
    m = load('tpu_method1')
    reference = tmp_path/'input/fixtures/mla_decode/reference_001.bin'
    reference.parent.mkdir(parents=True)
    reference.write_bytes(b'cache')
    identity = dict(sha256=hashlib.sha256(b'cache').hexdigest(), size_bytes=5)
    entries = {name:identity for name in ('input/fixtures/mla_decode/reference_001.bin',
                                         'runs/a/actual_001.bin','runs/b/actual_001.bin')}
    assert m.restore_outputs(tmp_path,entries) == 2
    assert (tmp_path/'runs/b/actual_001.bin').read_bytes()==b'cache'
    (tmp_path/'runs/a/actual_001.bin').write_bytes(b'other')
    with pytest.raises(ValueError):
        m.restore_outputs(tmp_path,entries)
    with pytest.raises(ValueError):
        m.restore_outputs(tmp_path,{'runs/c/actual_000.bin':identity})


def test_yaml_lock_rejects_unplanned_tile_combinations_and_incomplete_semantics():
    m = load('tpu_method1')
    cfg = dict(kernel='gqa_fwd',shape={'head_dim':256},params={'algorithm':'resident','causal':True},
               tiling={'heads':2,'q':256})
    fx = dict(semantic_config=dict(kernel='gqa_fwd',shape=cfg['shape'],params={'causal':True}))
    lock = dict(config=cfg,tiling_keys=['heads','q'],expected_deltas={'heads4':{'heads':4}})
    c = dict(id='heads4',baseline=False,config=dict(cfg,tiling={'heads':4,'q':256}))
    m.check_yaml_lock(c,fx,lock)
    with pytest.raises(ValueError):
        m.check_yaml_lock(c,dict(semantic_config=dict(fx['semantic_config'],params={})),lock)
    for tiles in ({'heads':4,'q':128},{'heads':1,'q':256}):
        with pytest.raises(ValueError):
            m.check_yaml_lock(dict(c,config=dict(cfg,tiling=tiles)),fx,lock)


def test_performance_requires_both_terminal_success_and_worker_success():
    m = load('tpu_method1')
    pub = dict(status='complete',publication_complete=True,measurement_exit_code=0,round_status='completed')
    m.require_success({'status':'SUCCEEDED'},pub)
    for status,change in [('FAILED_CONTROLLER',{}),('SUCCEEDED',{'measurement_exit_code':1}),
                          ('SUCCEEDED',{'round_status':'completed_with_failures'})]:
        with pytest.raises(ValueError):
            m.require_success({'status':status},dict(pub,**change))


def test_audit_preserves_only_complete_bounded_kernel_pass_sets(tmp_path):
    m = load('tpu_method1_launcher')
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    local.mkdir()
    remote.mkdir()
    passes = ['post-delay-converter','final_hlo-static-per-bundle-utilization',
              'schedule-analysis_final_bundles','final_bundles']
    files = {}
    for run, module, suffixes in [('a','gqa_fwd',passes),('b','mla_decode_contiguous_attention',passes[:-1]),
                                   ('c','TLP',passes)]:
        for i, suffix in enumerate(suffixes):
            name = f'runs/{run}/dump_jf/123-{module}.1-{65+i}-{suffix}.txt'
            file = local / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text('pass')
            files[name] = m.identity(file)
    (local/'download-manifest.json').write_text(json.dumps(files))
    m.audit_bundle(local,remote)
    with ZipFile(tmp_path/'audit.zip') as z:
        assert set(z.namelist()) == {'download-manifest.json'} | {f for f in files if 'runs/a/' in f}
    assert not m.compiler_subset(files,limit=12)


def test_queue_preserves_jobs_after_allocator_diagnostics():
    m = load('tpu_method1')
    line = "python(78328) MallocStackLogging: can't turn off malloc stack logging because it was not enabled.\n"
    row = {'job_name': 'tester-rsi-four-1216-r09-yaml-1234abcd', 'status': 'RUNNING'}
    client = SimpleNamespace(call=lambda *args: line + line + json.dumps([row], indent=2))
    assert m.Method1.queue(client) == [row]


@pytest.mark.parametrize('text', ['warning\n[]', '[]\n[]', '[]\nlogin failed', '', 'partial [', '[{}]'])
def test_queue_never_treats_broken_output_as_empty(text):
    m = load('tpu_method1')
    client = SimpleNamespace(call=lambda *args: text)
    with pytest.raises((ValueError, RuntimeError)):
        m.Method1.queue(client)


def test_failed_terminal_without_publication_preserves_failure_evidence(tmp_path):
    from contextlib import contextmanager
    m = load("tpu_method1")
    receipt = dict(job_id=98, round_id="round-02", zip_sha256="b" * 64)
    status = dict(id=98, status="FAILED_CONTROLLER", name="job-98", pool="shared-v6e",
                  resources="1x[tpu-v6e-1:1]", runtime_seconds=0,
                  end_at="2026-12-23T00:00:00Z")

    @contextmanager
    def request(method, path, **kwargs):
        assert method == "GET"
        assert path == "/tpu/jobs/98/files/round-02/publication_manifest.json"
        yield SimpleNamespace(status_code=404)

    api = SimpleNamespace(status=lambda ignored: status,
                          common=SimpleNamespace(make_authenticated_request=request))

    result = m.collect_round(api, receipt, tmp_path)

    assert result["status"] == "FAILED_CONTROLLER"
    assert result["publication_missing"] is True
    assert result["performance_verified"] is False
    assert json.loads((tmp_path / "job-status.json").read_text())["status"] == "FAILED_CONTROLLER"
    assert json.loads((tmp_path / "publication-missing.json").read_text()) == {
        "job_id": 98,
        "round_id": "round-02",
        "job_status": "FAILED_CONTROLLER",
        "status_code": 404,
        "path": "/tpu/jobs/98/files/round-02/publication_manifest.json",
    }


def test_validate_rejects_root_run_batch_that_bootstrap_cannot_extract(tmp_path):
    m = load("tpu_method1")
    source = tmp_path / "source"
    source.mkdir()
    (source / "launch_round.py").write_text("pass")
    (source / "run_batch.py").write_text("pass")
    plan = {
        "name": "rsi-paired-method1",
        "round_id": "round-02",
        "files": {
            "launch_round.py": m.sha(source / "launch_round.py"),
            "run_batch.py": m.sha(source / "run_batch.py"),
        },
    }

    with pytest.raises(ValueError, match="Invalid package path"):
        m.validate(plan, source)




def test_failed_same_plan_name_allows_recovery(flow):
    f = flow
    f.api.queue = lambda: [{"job_name": "old-" + f.plan["name"] + "-deadbeef", "status": "FAILED"}]
    f.api.submit = lambda task, confirm: (confirm("tester-" + task.stem + "-aabbccdd") or 123)
    f.api.status = lambda receipt: {"id": 123, "name": "tester-" + f.plan["name"] + "-aabbccdd", "pool": "shared-v6e", "resources": "1x[tpu-v6e-1:1" + "]"}
    assert f.run()["job_id"] == 123


@pytest.mark.parametrize("status", ["FAILED_CONTROLLER", "FAILED", "CANCELLED", "FAILED_SETUP", "FAILED_DRIVER", "SUCCEEDED"])
def test_wait_returns_job_exit_status(flow, monkeypatch, capsys, status):
    m = flow.m
    path = flow.tmp_path / "plan.json"
    m.write(path, flow.plan)
    monkeypatch.setattr(sys, "argv", ["method1", "--submit", "--wait", "--client", "test", "--state", str(flow.state),
                                      "--source", str(flow.src), "--reports", "reports", "--plan", str(path)])
    monkeypatch.setattr(m, "Method1", lambda _: flow.api)
    monkeypatch.setattr(m, "execute", lambda *a, **kw: {"job_id": 55})
    monkeypatch.setattr(m, "collect_round", lambda *a, **kw: {"status": status, "performance_verified": False})
    assert m.main() == (0 if status == "SUCCEEDED" else 1)
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["status"] == status


@pytest.mark.parametrize("state", ["RUNNING", "STARTING", "RECOVERING", "PENDING", "UNKNOWN", None])
def test_other_active_paired_version_is_not_a_retry(flow, state):
    flow.plan["name"] = "rsi-flex-mla-new"
    flow.api.queue = lambda: [dict(job_name="tester-rsi-flex-mla-old-1234abcd", status=state)]
    with pytest.raises(RuntimeError, match="existing"):
        flow.run()
    assert "submit" not in flow.events


@pytest.mark.parametrize("state", ["FAILED_CONTROLLER", "FAILED_DRIVER", "CANCELLED", "FAILED_SETUP"])
def test_failed_paired_attempts_can_use_new_state(flow, state):
    flow.plan["name"] = "rsi-flex-mla-current"
    flow.api.queue = lambda: [dict(job_name="tester-rsi-flex-mla-current-bbbbbbbb", status=state)]
    with pytest.raises(RuntimeError, match="unconfirmed"):
        flow.run()
    assert flow.events.count("submit") == 1


def test_no_reusing_other_wrapper_or_incomplete_flex_report():
    m = load("tpu_method1")
    spec = {"flex": {"A": {"static_flags": {"full_fast_path": True}}},
            "manifest": {"selected_layouts": ["M", "X"]}}
    good = dict(reference_sha256="a"*64, numerics=dict(n=100663296, passed=True, atol=0.001,
                                                        rtol=0.001, bad=0, output_sha256="b"*64))
    report = dict(measure_sha256="d"*64, round_sha256="e"*64, config=spec["flex"]["A"],
                  layouts_checked=["M", "X"], layout_results={"M": good, "X": good})
    def check(row):
        m.check_cpu_binding(row, "A", spec, {"measure.py":"d"*64, "round.json":"e"*64})
    check(report)
    for bad in [dict(measure_sha256="c"*64), dict(round_sha256="0"*64), dict(config={}),
                dict(layout_results={"X":good}), dict(layout_results={"M":good, "X":dict(good, numerics={})})]:
        with pytest.raises(ValueError):
            check({**report, **bad})
