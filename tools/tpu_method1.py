"""Execute one explicit, CPU-gated method1 plan. No implicit retries or login."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
from urllib.parse import unquote, urlsplit
import zipfile


CLIENT_SHA = '58ab598aeacf056d1c0e8d94bd342492267bbd038e86b6aa30415707629e9af5'
BOOTSTRAP = Path(__file__).with_name('tpu_method1_bootstrap.py')
RESOURCE = '1x[tpu-v6e-1:1]'
POOL = 'shared-v6e'
TERMINAL = {'SUCCEEDED', 'FAILED', 'FAILED_CONTROLLER', 'FAILED_DRIVER', 'CANCELLED', 'FAILED_SETUP'}

def accepted_resource(value):
    return value in (RESOURCE, RESOURCE + chr(91) + "Spot" + chr(93))



def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value, *, exclusive=False):
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    dest = path if exclusive else path.with_suffix(path.suffix + '.tmp')
    with dest.open('xb' if exclusive else 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if not exclusive:
        dest.replace(path)


@contextmanager
def locked(state):
    state.mkdir(parents=True, exist_ok=True)
    with (state / '.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def valid_execution_window_id(value):
    fields = value.split(":") if isinstance(value, str) else []
    return (len(fields) == 4 and all(re.fullmatch(r"[A-Za-z0-9_-]+", field) for field in fields[:3])
            and fields[3] in {"forward", "reverse"})


def validate(plan, source):
    require(re.fullmatch(r'rsi-[a-z0-9-]{1,40}', plan['name']) and
            re.fullmatch(r'round-[0-9]{2}', plan['round_id']), 'Invalid plan name or round')
    files = plan['files']
    require('launch_round.py' in files and len({n.casefold() for n in files}) == len(files), 'Invalid package inventory')
    for name, digest in files.items():
        rel = PurePosixPath(name)
        require(name == rel.as_posix() and not rel.is_absolute() and '..' not in rel.parts
                and not re.search(r'[:\\\x00-\x1f]', name)
                and (name == "launch_round.py" or name.startswith('payload/')), 'Invalid package path')
        path = source / name
        require(path.resolve().is_relative_to(source.resolve()) and not path.is_symlink()
                and path.is_file() and sha(path) == digest, 'Source identity mismatch: ' + name)


def package(plan, source, path):
    # Fixed ZIP metadata permits identical seals on resume, including after a crash.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with zipfile.ZipFile(staged, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for name in sorted(plan['files']):
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                info.file_size = (source / name).stat().st_size
                with (source / name).open('rb') as src, z.open(info, 'w') as dst:
                    shutil.copyfileobj(src, dst, 4 << 20)
        require(staged.stat().st_size <= 100 * 1024**3, 'Upload exceeds 100 GiB')
        with zipfile.ZipFile(staged) as z:
            size = sum(i.file_size for i in z.infolist())
            require(z.namelist() == sorted(plan['files']), 'ZIP inventory mismatch')
            for name in z.namelist():
                h = hashlib.sha256()
                with z.open(name) as stream:
                    for block in iter(lambda: stream.read(4 << 20), b''):
                        h.update(block)
                require(h.hexdigest() == plan['files'][name], 'ZIP member identity mismatch')
        staged.replace(path)
    return dict(sha256=sha(path), size_bytes=path.stat().st_size, members=len(plan['files']), uncompressed=size)


def task_yaml(plan, archive, remote, seal):
    require(re.fullmatch(r'/models/skypilot-inputs/[a-f0-9]{32}/' + re.escape(archive.name), remote),
            'Invalid upload path or filename')
    env = dict(INPUT_ZIP=remote, ROUND_ID=plan['round_id'], ZIP_SHA256=seal['sha256'],
               ZIP_MEMBERS=seal['members'], ZIP_UNCOMPRESSED_BYTES=seal['uncompressed'])
    entry = "set -euo pipefail\numask 077\nexec timeout --kill-after=90s 7200s python3 -I -B -u - <<'RSI_BOOTSTRAP'\n"
    run = entry + BOOTSTRAP.read_text(encoding='utf-8').rstrip() + '\nRSI_BOOTSTRAP\n'
    return (f"name: {plan['name']}\nresources:\n  accelerators: tpu-v6e-1\n  use_spot: false\nenvs:\n"
            + ''.join(f"  {k}: '{v}'\n" for k, v in env.items()) + 'run: |\n' + textwrap.indent(run, '  '))


def reconcile(state, api):
    intent = read(state / 'intent.json')
    if (state / 'managed-id.json').exists():
        jid = read(state / 'managed-id.json')['job_id']
        receipt = dict(intent, job_id=jid, pool=POOL, resources=RESOURCE)
        detail = api.status(receipt)
        require((detail['id'], detail['name'], detail['pool'], detail['resources']) ==
                (jid, intent['job_name'], POOL, RESOURCE), 'Managed job identity mismatch')
        write(state / 'submission.json', receipt, exclusive=True)
        return receipt
    rows = [row for row in api.queue() if row['job_name'] == intent['job_name']]
    if len(rows) != 1:
        raise RuntimeError('Submission unconfirmed. Reconcile this intent again without relaunching.')
    row, = rows
    require(row['task_name'] == row['job_name'] and row['pool'] == POOL and row['resources'] == RESOURCE
            and type(row['job_id']) is int and row['job_id'] > 0, 'Managed job identity mismatch')
    receipt = dict(intent, job_id=row['job_id'], pool=POOL, resources=RESOURCE)
    write(state / 'submission.json', receipt, exclusive=True)
    return receipt


def execute(plan, source, state, gate, api=None, *, reuse=None):
    """Pack offline by default. Supplying an authenticated client enables one submission."""
    with locked(state):
        frozen = state / 'plan.json'
        if frozen.exists():
            require(read(frozen) == plan, 'State belongs to a different plan')
        else:
            write(frozen, plan, exclusive=True)
        if (state / 'submission.json').exists():
            return read(state / 'submission.json')
        if (state / 'intent.json').exists():
            require(api is not None, 'Pending intent, use the authenticated client to reconcile')
            return reconcile(state, api)
        validate(plan, source)
        checks = gate(plan, source)
        require(plan == read(frozen) and checks and len(checks) == len(plan['checks'])
                and set(checks) == set(plan['checks']) and all(x is True for x in checks.values()),
                'CPU validation incomplete')
        write(state / 'cpu.json', dict(plan_sha256=sha(frozen), checks=checks))
        archive = state / (plan['name'] + '.zip')
        if (state / 'seal.json').exists():
            seal = read(state / 'seal.json')
            require(seal['plan_sha256'] == sha(frozen) and seal['sha256'] == sha(archive)
                    and seal['bootstrap_sha256'] == sha(BOOTSTRAP), 'Sealed identity mismatch')
        else:
            seal = dict(package(plan, source, archive), plan_sha256=sha(frozen), bootstrap_sha256=sha(BOOTSTRAP))
            write(state / 'seal.json', seal)
        if api is None:
            if reuse is not None:
                _, meta = reuse.prepare(archive, seal)
                return dict(seal, delta=meta)
            return seal
        if reuse is not None:
            yaml = reuse.transfer(plan, archive, seal, state, api)
        else:
            require(not (state / 'delta-upload.json').exists(), 'Resume with the original shared base')
            uploaded = state / 'upload.json'
            if uploaded.exists():
                remote = read(uploaded)['path']
                require(read(uploaded)['sha256'] == seal['sha256'], 'Different upload identity')
            else:
                remote = api.upload(archive)
                task_yaml(plan, archive, remote, seal)
                require(sha(archive) == seal['sha256'], 'ZIP changed during upload')
                write(uploaded, dict(path=remote, sha256=seal['sha256']), exclusive=True)
            yaml = task_yaml(plan, archive, remote, seal)
        task = state / (plan['name'] + '.yaml')
        task.write_bytes(yaml.encode())
        task_hash = sha(task)
        for row in api.queue():
            name = row['job_name']
            same_plan = f"-{plan['name']}-" in name
            managed = "-rsi-four-" in name or "-rsi-flex-mla-" in name
            if ((same_plan or managed) and row["status"] not in TERMINAL
                    or same_plan and row["status"] == "SUCCEEDED"):
                raise RuntimeError('Refusing an existing or concurrent RSI job')

        def confirm(name):
            require(re.fullmatch(r'[\w.-]+-' + re.escape(task.stem) + r'-[a-f0-9]{8}', name)
                    and sha(task) == task_hash, 'Unexpected job prompt or task hash')
            write(state / 'intent.json', dict(job_name=name, task_sha256=task_hash, zip_sha256=seal['sha256'],
                                             round_id=plan['round_id'], plan_sha256=sha(frozen)), exclusive=True)

        try:
            jid = api.submit(task, confirm)
            if jid is not None:
                require(type(jid) is int and jid > 0, 'Invalid managed ID')
                write(state / 'managed-id.json', {'job_id': jid}, exclusive=True)
        except (TimeoutError, subprocess.TimeoutExpired, OSError):
            if not (state / 'intent.json').is_file():
                raise
        return reconcile(state, api)


def check_server(url):
    pin = Path(__file__).with_name('.env.skypilot-endpoint')
    require(pin.is_file(), 'Configure the approved host:port in tools/.env.skypilot-endpoint')
    expected = pin.read_text(encoding='ascii').strip()
    endpoint = urlsplit(url)
    require(endpoint.scheme in ('http', 'https') and endpoint.hostname and endpoint.port
            and endpoint.username is None and endpoint.password is None
            and url in (f'{endpoint.scheme}://{expected}', f'{endpoint.scheme}://{expected}/')
            and f'{endpoint.hostname}:{endpoint.port}' == expected, 'Unexpected SkyPilot server')


class _ToolsLogin:
    """Split the local skypilot-job login before using either HTTP or the audited CLI."""
    def __init__(self, common):
        self._common = common
        url = common.get_server_url()
        self._password = None
        # Only accept the account and URL encoding used by Tools' login command.
        login = re.fullmatch(r'(https?://)skypilot-job:((?:[\w.~-]|%[0-9a-fA-F]{2})+)@([\w.-]+:[0-9]+)/?',
                             url, re.ASCII)
        if login:
            scheme, encoded, address = login.groups()
            url = scheme + address
            password = unquote(encoded)
            require(password.isascii() and password.isprintable(), 'Unexpected SkyPilot server')
            self._password = password
        check_server(url)
        self.origin = url.rstrip('/')

    def make_authenticated_request(self, method, path, **kwargs):
        if self._password is not None:
            kwargs['auth'] = ('skypilot-job', self._password)
        kwargs['allow_redirects'] = False
        return self._common.make_authenticated_request(method, path, server_url=self.origin, **kwargs)

    @contextmanager
    def cli_env(self, env):
        if self._password is None:
            yield env
            return
        # Requests in Tools and its sky subprocess both use NETRC. Keep it anonymous
        # and alive only while this command runs. Never put the secret in argv or env.
        require(sys.platform.startswith('linux'), 'Tools login requires WSL or Linux')
        with tempfile.TemporaryFile(dir='/dev/shm') as stream:
            info = os.fstat(stream.fileno())
            require(info.st_nlink == 0 and not info.st_mode & 0o077, 'Private login file unavailable')
            host = urlsplit(self.origin).hostname
            quoted = json.dumps(self._password)
            stream.write(f'machine {host} login skypilot-job password {quoted}\n'.encode('ascii'))
            stream.flush()
            path = f'/proc/{os.getpid()}/fd/{stream.fileno()}'
            require(os.path.isfile(path), 'Private login file unavailable')
            yield dict(env, NETRC=path)


class Method1:
    """Use the audited Tools CLI and the user's pre-existing WSL SkyPilot login."""
    def __init__(self, client):
        os.environ.update(SKYPILOT_DISABLE_USAGE_COLLECTION='1', SKYPILOT_SKIP_LOCAL_API_SERVER='1')
        from sky.server import common
        self.common = _ToolsLogin(common)
        self.client = client.resolve()
        self.env = dict(os.environ, NO_COLOR='1', PYTHONUNBUFFERED='1', COLUMNS='240',
                        SKYPILOT_API_SERVER_ENDPOINT=self.common.origin,
                        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
        self.env.pop('SKYPILOT_PASSWORD', None)

    def command(self, *args):
        require(sha(self.client) == CLIENT_SHA, 'Unreviewed Tools client')
        return [sys.executable, '-B', '-u', str(self.client), *args]

    def call(self, *args, timeout=120):
        with self.common.cli_env(self.env) as env:
            proc = subprocess.run(self.command(*args), capture_output=True, env=env, timeout=timeout)
        if proc.returncode:
            # Never log raw CLI output or signed session URLs.
            http = re.search(rb'HTTP [0-9]{3}', proc.stderr)
            kind = next((s for s in ('GCS', '涓婁紶浼氳瘽', '涓婁紶鏈嶅姟') if s.encode() in proc.stderr), '')
            raise RuntimeError(f"Tools {args[0]} failed {kind} {http[0].decode() if http else proc.returncode}")
        return proc.stdout.decode().strip()

    def upload(self, archive):
        return self.call('upload', str(archive.absolute()), timeout=7200)

    def queue(self):
        raw = self.call('queue', '--output', 'json', '--limit', '100')
        # SkyPilot sometimes forwards these worker diagnostics ahead of the JSON array.
        # Only drop this exact prefix. Unknown output must stop duplicate checking.
        diagnostic = re.compile(r"python\([0-9]+\) MallocStackLogging: can't turn off malloc stack logging "
                                r"because it was not enabled\.\r?\n")
        while match := diagnostic.match(raw):
            raw = raw[match.end():]
        rows = json.loads(raw)
        require(isinstance(rows, list) and all(isinstance(r, dict) and isinstance(r.get('job_name'), str)
                                               for r in rows), 'Invalid queue')
        return rows

    def submit(self, task, confirm):
        import sky
        spec = sky.Task.from_yaml(str(task))
        resource, = spec.resources
        require(not spec.workdir and not spec.file_mounts and not spec.setup and not resource.use_spot
                and resource.accelerators == {'tpu-v6e-1': 1}, 'Unexpected task configuration')
        subprocess.run(['bash', '-n'], input=spec.run.encode(), check=True)
        with self.common.cli_env(self.env) as env, subprocess.Popen(
                self.command('run', task.name, '--detach-run'), cwd=task.parent, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            try:
                deadline = time.monotonic() + 100
                data = b''
                while time.monotonic() < deadline:
                    if not select.select([proc.stdout], [], [], 2)[0]:
                        continue
                    block = os.read(proc.stdout.fileno(), 8192)
                    if not block:
                        raise RuntimeError('Tools exited before confirmation')
                    data = (data + block)[-4096:]
                    prompt = re.sub(rb'\x1b\[[0-9;]*[A-Za-z]', b'', data).decode(errors='replace')
                    match = re.search(r"Launching a managed job '([^']+)' on shared-v6e\. Proceed\? \[Y/n\]:\s*$", prompt)
                    if match:
                        confirm(match[1])
                        print('Confirming', match[1], POOL, flush=True)
                        output, _ = proc.communicate(b'y\n', timeout=180)
                        # The pinned CLI may suppress the ID line while printing its results link.
                        ids = set(re.findall(rb'(?:Managed Job ID:\s*|/dashboard/jobs/)([0-9]+)\b', output))
                        return int(ids.pop()) if len(ids) == 1 else None
                raise TimeoutError('No single-v6e confirmation prompt')
            finally:
                if proc.poll() is None:
                    proc.kill()

    def status(self, receipt):
        with self.common.make_authenticated_request('GET', f"/tpu/jobs/{receipt['job_id']}",
                                                    timeout=(7, 35), allow_redirects=False) as response:
            require(response.status_code == 200, 'Job status unavailable')
            detail = response.json()
        detail["resources"] = detail["resources"].removesuffix(chr(91) + "Spot" + chr(93))
        require((detail['id'], detail['name'], detail['pool'], detail['resources']) ==
                (receipt['job_id'], receipt['job_name'], POOL, RESOURCE), 'Unexpected job identity')
        return {k: detail[k] for k in ('id', 'name', 'pool', 'resources', 'status', 'runtime_seconds', 'end_at')}


def object_sha(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def admitted(candidate, report, files):
    """Require the CPU run and TPU lowering for this exact candidate and fixture."""
    kernel, config = candidate['kernel'], candidate['config']
    source = candidate['source_root'] + '/'
    numeric = report['numerics']
    return (report['id'] == candidate['id'] and report['kernel'] == kernel == config['kernel']
            and config['devices']['num_devices'] == 1 and config['tolerance'] == {'atol': .01, 'rtol': .01}
            and report['environment']['default_backend'] == 'cpu'
            and report['stage'] == 'cpu_interpret_and_tpu_lowering' and report['status'] == 'passed'
            and report['candidate_hash'] == object_sha(candidate) and candidate['config_sha256'] == object_sha(config)
            and report['fixture_sha256'] == files[f'fixtures/{kernel}/fixture.json']
            and bool(candidate['source_files']) and all(files.get(source + k) == v for k, v in candidate['source_files'].items())
            and numeric.get('passed') is True and numeric.get('atol') == numeric.get('rtol') == .01
            and report['hlo'].get('call_count_matches') is True
            and (not config['params'].get('assume_a09_safe') or
                 (report['a09'].get('required') is True and report['a09'].get('passed') is True
                  and 0 <= report['a09']['max_conservative_logit_bound'] <= 40))
            and (kernel != 'mla_decode' or (report.get('cache_bit_exact') is True and
                 report['strict_decode'].get('all_operations_checked') is True)))


def execution_order(spec):
    rows = spec['candidates']
    require(rows and len({c['id'] for c in rows}) == len(rows) and
            set(spec['run_order']) == {c['kernel'] for c in rows} and
            len(set(spec['run_order'])) == len(spec['run_order']), 'Invalid round coverage')
    order = []
    for kernel in spec['run_order']:
        group = [c for c in rows if c['kernel'] == kernel]
        base, = [c['id'] for c in group if c['baseline'] is True]
        order.append(base)
        for c in group:
            if c['id'] != base:
                order.extend([c['id'], base])
    return order


def check_yaml_lock(candidate, fixture, lock):
    """Only explicitly listed tile values may differ from the registry config."""
    config, base = candidate['config'], lock['config']
    tiles = config['tiling']
    require(tiles.keys() == base['tiling'].keys() and dict(config, tiling=base['tiling']) == base,
            'Candidate changes the YAML workload')
    changed = {k for k in tiles if tiles[k] != base['tiling'][k]}
    require(not changed or (not candidate['baseline'] and changed <= set(lock['tiling_keys'])),
            'Unexpected baseline or tile change')
    if 'expected_deltas' in lock:
        require(lock['expected_deltas'].get(candidate['id']) == {k: tiles[k] for k in changed},
                'Unexpected candidate tiling values')
    implementation = {'gqa_fwd': {'algorithm'}, 'mla_fwd': {'assume_a09_safe'},
                      'mla_decode': {'vmem_limit_bytes'}, 'flex_attention': set()}
    semantic = {k: v for k, v in base.items() if k not in ('name', 'tiling', 'params')}
    semantic['params'] = {k: v for k, v in base['params'].items() if k not in implementation[base['kernel']]}
    require(fixture['semantic_config'] == semantic, 'Fixture does not match YAML workload')


def check_cpu_binding(report, arm, spec, files):
    require(report.get("round_sha256") == files["round.json"] and
            report.get("measure_sha256") == files["measure.py"], "Stale preflight wrapper or descriptor")
    if arm in spec["flex"]:
        layouts = spec["manifest"]["selected_layouts"]
        results = report.get("layout_results", {})
        require(report.get("config") == spec["flex"][arm] and report.get("layouts_checked") == layouts
                and len(layouts) == len(set(layouts)) and set(results) == set(layouts), "Flex preflight coverage")
        for key, item in results.items():
            metrics = item.get("numerics", {})
            require(metrics.get("passed") is True and metrics.get("n") == 100663296 and metrics.get("bad") == 0
                    and metrics.get("atol") == metrics.get("rtol") == 0.001
                    and re.fullmatch("[0-9a-f]{64}", metrics.get("output_sha256", ""))
                    and re.fullmatch("[0-9a-f]{64}", item.get("reference_sha256", "")),
                    "Invalid preflight numerics for " + key)
    else:
        digest = hashlib.sha256(json.dumps(spec["decode"][arm], sort_keys=True).encode()).hexdigest()
        require(report.get("config_sha256") == digest, "MLA configuration changed")


def _check_paired_round(plan, source, reports):
    payload = source / 'payload'
    files = read(payload / 'payload-manifest.json')
    expected = {'payload/' + name: digest for name, digest in files.items()}
    expected['payload/payload-manifest.json'] = sha(payload / 'payload-manifest.json')
    expected['launch_round.py'] = sha(source / 'launch_round.py')
    require(expected == plan['files'], 'Unplanned paired input files')
    spec = read(payload / 'round.json')
    require(spec.get('schema_version') == 'rsi.paired.v1' and
            spec.get('round_id') == plan['round_id'], 'Invalid paired round descriptor')
    loop = spec.get('manifest')
    require(isinstance(loop, dict) and plan.get('loop_manifest_sha256') == object_sha(loop),
            'Loop manifest identity mismatch')
    require(plan.get('round_descriptor_sha256') == sha(payload / 'round.json'),
            'Round descriptor identity mismatch')
    require(loop.get('budget') == plan.get('budget'), 'Budget mismatch')
    windows = loop.get("windows")
    require(isinstance(windows, list) and windows, "Missing execution windows")
    sequence = [row["id"] for row in windows]
    require(plan.get("execution_sequence") == spec.get("execution_sequence") == sequence
            and len(set(sequence)) == len(sequence), "Execution sequence mismatch")
    total = 0
    for row in windows:
        require(valid_execution_window_id(row.get("id")) and
                row["id"].split(":") == [row.get(k) for k in ("family", "layout", "arm", "direction")],
                "Invalid execution window ID")
        arm = next((a for a in loop['arms'] if a['name'] == row['arm'] and a['family'] == row['family']), None)
        require(arm is not None and row['scope'] == arm['scope'] and
                row.get('locator') in (None, arm['locator']), 'Window arm identity mismatch')
        require(type(row['events']) is int and row['events'] > 0, 'Invalid window event count')
        total += row['events']
    require(total == loop['budget']['total_events'], 'Window budget total mismatch')
    require(plan.get('source_identity') == loop.get('source_identity'), 'Source identity mismatch')
    require(set(plan.get('preflight_sha256', {})) == set(plan.get('checks', [])),
            'Incomplete preflight map')
    checks = {}
    flex_names = {a['name'] for a in loop['arms'] if a['family'] == 'flex_packed'}
    decode_names = {a['name'] for a in loop['arms'] if a['family'] == 'mla_decode'}
    require(set(spec.get('flex', {})) == flex_names and set(spec.get('decode', {})) == decode_names,
            'Paired arm coverage mismatch')
    for arm in sorted(flex_names | decode_names):
        report_path = reports / arm / 'report.json'
        require(report_path.is_file() and sha(report_path) == plan['preflight_sha256'][arm],
                'Preflight report identity mismatch: ' + arm)
        report = read(report_path)
        check_cpu_binding(report, arm, spec, files)
        fixture = "fixture.json" if arm in flex_names else "fixtures/mla_decode/fixture.json"
        require(report.get("status") == "passed" and report.get("arm") == arm and
                report.get("backend") == "cpu" and report.get("fixture_sha256") == files[fixture] and
                report.get("round_sha256") == plan.get("preflight_round_sha256"),
                "Preflight status, descriptor or fixture mismatch: " + arm)
        for key, filename in (("hlo_sha256", "public.hlo"), ("stable_sha256", "stable.hlo")):
            require(report.get(key) == sha(report_path.parent / filename), "Lowering changed: " + arm)
        if arm in flex_names:
            require(report.get('scope') == 'main_kernel' and report.get('custom_calls') == 1 and
                    report.get('layouts_checked') == loop.get('selected_layouts') and
                    report.get('numerics', {}).get('passed') is True and
                    report.get('numerics', {}).get('n') == 100663296,
                    'Flex preflight contract mismatch: ' + arm)
        else:
            require(report.get('scope') == 'public_call' and report.get('custom_calls') == 2 and
                    report.get('cache_bit_exact') is True and
                    report.get('graph', {}).get('expanded_mosaic_custom_calls') == 2 and
                    report.get('numerics', {}).get('passed') is True and
                    report.get('boundary', {}).get('passed') is True,
                    'MLA Decode preflight contract mismatch: ' + arm)
        checks[arm] = True
    return checks


def check_round(plan, source, reports):
    payload = source / 'payload'
    if read(payload / 'round.json').get('schema_version') == 'rsi.paired.v1':
        return _check_paired_round(plan, source, reports)
    files = read(payload / 'payload-manifest.json')
    expected = {'payload/' + name: digest for name, digest in files.items()}
    expected['payload/payload-manifest.json'] = sha(payload / 'payload-manifest.json')
    expected['launch_round.py'] = sha(source / 'launch_round.py')
    require(expected == plan['files'], 'Unplanned input files')
    spec = read(payload / 'round.json')
    require(spec['round_id'] == plan['round_id'] and execution_order(spec) == plan['execution_sequence'],
            'Unexpected round or execution order')
    locks = plan.get('yaml_locks')
    if locks is not None:
        require(set(locks) == set(spec['run_order']), 'Incomplete YAML coverage')
    checks = {}
    for c in spec['candidates']:
        cid = c['id']
        require(re.fullmatch('[a-zA-Z0-9_-]+', cid), 'Invalid candidate ID')
        report = reports / cid / 'report.json'
        require(sha(report) == plan['preflight_sha256'][cid], 'CPU report identity mismatch')
        checks[cid] = admitted(c, read(report), files)
        fx = read(payload / 'fixtures' / c['kernel'] / 'fixture.json')
        if locks is not None:
            lock = locks[c['kernel']]
            require(c['source_files'].get(lock['path']) == lock['sha256'] and
                    lock['fixture_sha256'] == files[f"fixtures/{c['kernel']}/fixture.json"],
                    'Different YAML or frozen fixture')
            check_yaml_lock(c, fx, lock)
        for tree in (fx['inputs'], fx['reference']):
            pending = [tree]
            while pending:
                node = pending.pop()
                if node['kind'] == 'array':
                    key = f"fixtures/{c['kernel']}/{node['file']}"
                    require(files.get(key) == node['sha256'], 'Frozen fixture bytes changed')
                elif node['kind'] in ('tuple', 'list'):
                    pending.extend(node['items'])
                else:
                    require(node['kind'] == 'none', 'Unsupported fixture tree')
    return checks


def restore_outputs(root, manifest):
    """Materialize only missing actual tensors with a byte-identical local copy."""
    sources = {}
    missing = []
    for name, meta in manifest.items():
        output = re.fullmatch(r'runs/[a-zA-Z0-9_-]+/actual_[0-9]+\.bin', name)
        if not output and not re.fullmatch(r'input/fixtures/[a-zA-Z0-9_-]+/(inputs|reference)_[0-9]+\.bin', name):
            continue
        path = root / name
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), 'Invalid tensor path')
        if output and not path.exists():
            missing.append((path, meta))
            continue
        require(path.is_file() and path.stat().st_size == meta['size_bytes'] and sha(path) == meta['sha256'],
                'Incorrect tensor identity')
        sources[meta['sha256']] = path
    for target, meta in missing:
        src = sources.get(meta['sha256'])
        require(src is not None and src.stat().st_size == meta['size_bytes'], 'Missing distinct output')
        target.parent.mkdir(parents=True, exist_ok=True)
        with src.open('rb') as stream, target.open('xb') as dst:
            shutil.copyfileobj(stream, dst, 4 << 20)
        require(sha(target) == meta['sha256'], 'Restored tensor mismatch')
    return len(missing)


def download_audit(api, prefix, pub, state):
    """Resume a compact audit download without marking the full ZIP downloaded."""
    from concurrent.futures import ThreadPoolExecutor
    bundle = pub['audit_bundle']
    parts = bundle['parts']
    require(re.fullmatch(r'/tpu/jobs/[1-9][0-9]*/files/round-[0-9]{2}/', prefix) and
            0 < len(parts) <= 4096 and sum(x['size_bytes'] for x in parts) == bundle['size_bytes'],
            'Invalid audit inventory')
    for i, part in enumerate(parts):
        require(part['path'] == f'audit-{i:04}.bin' and 0 < part['size_bytes'] <= 8 << 20 and
                re.fullmatch('[0-9a-f]{64}', part['sha256']), 'Invalid audit part')

    def fetch(part):
        dest = state / part['path']
        if not dest.exists():
            temp = dest.with_suffix('.partial')
            with api.common.make_authenticated_request('GET', prefix + dest.name, stream=True,
                                                        timeout=(7, 120), allow_redirects=False) as r:
                require(r.status_code == 200, 'Audit download unavailable')
                with temp.open('wb') as out:
                    for block in r.iter_content(256 << 10):
                        require(out.tell() + len(block) <= part['size_bytes'], 'Oversized audit part')
                        out.write(block)
            require(temp.stat().st_size == part['size_bytes'] and sha(temp) == part['sha256'], 'Audit SHA mismatch')
            temp.replace(dest)
        require(dest.stat().st_size == part['size_bytes'] and sha(dest) == part['sha256'], 'Cached audit mismatch')
        return dest

    temp = state / 'audit.zip.partial'
    with ThreadPoolExecutor(max_workers=4) as pool, temp.open('wb') as out:
        for path in pool.map(fetch, parts):
            with path.open('rb') as src:
                shutil.copyfileobj(src, out)
    require(sha(temp) == bundle['sha256'] and temp.stat().st_size == bundle['size_bytes'], 'Audit ZIP mismatch')
    with zipfile.ZipFile(temp) as z:
        require(len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None and
                hashlib.sha256(z.read('download-manifest.json')).hexdigest() == pub['download_manifest_sha256'],
                'Audit manifest or CRC mismatch')
    dest = state / 'audit.zip'
    temp.replace(dest)
    return dest


def require_success(status, pub):
    require(status['status'] == 'SUCCEEDED' and pub['publication_complete'] is True and pub['status'] == 'complete'
            and pub['measurement_exit_code'] == 0 and pub['round_status'] == 'completed',
            'Incomplete result preserved for diagnosis')


def collect_round(api, receipt, state, *, compact=False):
    """Download only this exact terminal job. Retain failed publications as evidence."""
    status = api.status(receipt)
    write(state / 'job-status.json', status)
    if status['status'] not in TERMINAL:
        return status
    prefix = f"/tpu/jobs/{receipt['job_id']}/files/{receipt['round_id']}/"
    with api.common.make_authenticated_request('GET', prefix + 'publication_manifest.json',
                                                timeout=(7, 60), allow_redirects=False) as r:
        if r.status_code == 404 and status["status"] != "SUCCEEDED":
            missing = dict(job_id=receipt["job_id"], round_id=receipt["round_id"],
                               job_status=status["status"], status_code=r.status_code,
                               path=prefix + "publication_manifest.json")
            write(state / "publication-missing.json", missing)
            return dict(status, publication_missing=True, performance_verified=False)
        require(r.status_code == 200, "Missing publication receipt")
        pub = r.json()
    require(pub['round_id'] == receipt['round_id'] and pub['input_zip_sha256'] == receipt['zip_sha256']
            and pub['payload_manifest_sha256'] == read(state / 'plan.json')['files']['payload/payload-manifest.json'],
            'Publication belongs to another input')
    identity = pub['archive']
    require(pub['artifacts'] == [dict(path='results.zip', destination_sha256_verified=True, **identity)]
            and 0 < identity['size_bytes'] <= 100 * 1024**3 and re.fullmatch('[a-f0-9]{64}', identity['sha256']),
            'Bad publication inventory')
    write(state / 'publication_manifest.json', pub)
    if compact:
        require(pub.get('audit_bundle') and pub['publication_complete'] is True and pub['status'] == 'complete',
                'No verified compact audit available')
        download_audit(api, prefix, pub, state)
        require_success(status, pub)
        return dict(status, audit_transport_verified=True, performance_verified=False)
    dest = state / 'results.zip'
    if not dest.exists():
        temp = state / 'results.zip.partial'
        with api.common.make_authenticated_request('GET', prefix + 'results.zip', stream=True,
                                                    timeout=(7, 120), allow_redirects=False) as r:
            require(r.status_code == 200, 'Result download unavailable')
            with temp.open('wb') as out:
                for data in r.iter_content(1 << 20):
                    require(out.tell() + len(data) <= identity['size_bytes'], 'Oversized result')
                    out.write(data)
        require(temp.stat().st_size == identity['size_bytes'] and sha(temp) == identity['sha256'], 'Result SHA mismatch')
        temp.replace(dest)
    require(sha(dest) == identity['sha256'] and dest.stat().st_size == identity['size_bytes'], 'Local archive mismatch')
    with zipfile.ZipFile(dest) as z:
        require(z.testzip() is None, 'Bad ZIP CRC')
        require_success(status, pub)
        require(hashlib.sha256(z.read('download-manifest.json')).hexdigest() == pub['download_manifest_sha256'],
                'Invalid download manifest')
    return dict(status, transport_verified=True, performance_verified=False)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'source', 'reports', 'state'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--client', type=Path, help='Tools/launch_tpu/job_client.py')
    parser.add_argument('--submit', action='store_true', help='Upload once, then submit this sealed round')
    parser.add_argument('--wait', action='store_true', help='Wait for terminal state and verify transport')
    parser.add_argument('--compact', action='store_true', help='With --wait, fetch the audit subset only')
    parser.add_argument('--reuse-state', type=Path,
                        help='State of a retained full upload to reuse as the base for a verified delta')
    args = parser.parse_args()
    if args.compact and not args.wait:
        parser.error('--compact requires --wait')
    if (args.submit and not args.client) or (args.wait and not args.submit):
        parser.error('--wait requires --submit and --submit requires --client')
    api = Method1(args.client) if args.submit else None
    reuse = None
    if args.reuse_state is not None:
        from tpu_method1_delta import SharedBase
        reuse = SharedBase.from_state(args.reuse_state)
    receipt = execute(read(args.plan), args.source, args.state,
                      lambda plan, src: check_round(plan, src, args.reports), api, reuse=reuse)
    print(json.dumps(receipt), flush=True)
    if args.wait:
        while True:
            result = collect_round(api, receipt, args.state, compact=args.compact)
            print(json.dumps(result), flush=True)
            if result['status'] in TERMINAL:
                return 0 if result["status"] == "SUCCEEDED" else 1
            time.sleep(45)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
