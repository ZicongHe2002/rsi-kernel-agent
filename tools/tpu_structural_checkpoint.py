"""Back up reviewed Controller decisions locally, then reparse the parent's real LLO passes.

Never creates a device Run, submission receipt, measurement or feedback snapshot.
The restored copy is disposable. The original Memory database is read-only here.
"""
import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from tpu_campaign_history import C, W, KERNELS, ExperimentStore, MemoryReader, check, read, write
from tpu_structural_verify import digest, verify_research, verify_web_selection
from rsi_kernel_agent.contracts import ArtifactRef
from rsi_kernel_agent.profiler.lloscope_adapter import analyze_dump
from rsi_kernel_agent.workflow.diagnostics import read_compile_attempt
from rsi_kernel_agent.workflow.research import read_research_draft
from rsi_kernel_agent.workflow.tpu_llo import files_for, UNITS


def export(root, target):
    if target.is_file():
        return
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        dest = Path(tmp) / 'store.sqlite3'
        with closing(sqlite3.connect((root / 'store.sqlite3').as_uri() + '?mode=ro', uri=True)) as src, \
                closing(sqlite3.connect(dest)) as copy:
            src.backup(copy)
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.zip.part', delete=False) as f:
            tmp_zip = Path(f.name)
        with ZipFile(tmp_zip, 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
            archive.write(dest, 'store.sqlite3')
            archive.write(root / 'provenance', 'provenance')
            for blob in sorted((root / 'artifacts/sha256').glob('*/*')):
                check(blob.is_file() and not blob.is_symlink() and blob.name == digest(blob)
                      and blob.parent.name == blob.name[:2], 'Invalid artifact in local Memory')
                archive.write(blob, blob.relative_to(root).as_posix())
        check(not target.exists(), 'Concurrent checkpoint')
        tmp_zip.rename(target)


def restore(archive, root):
    with ZipFile(archive) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) and {'store.sqlite3', 'provenance'} <= set(names), 'Bad backup')
        for name in names:
            file = root / name
            check(file.resolve().is_relative_to(root) and file.relative_to(root).as_posix() == name,
                  'Unsafe backup member')
            if name not in {'store.sqlite3', 'provenance'}:
                check(file.parent.parent == root / 'artifacts/sha256' and file.name[:2] == file.parent.name,
                      'Unexpected member')
            z.extract(name, root)
            if name.startswith('artifacts/'):
                check(digest(file) == file.name, 'Artifact identity mismatch')
    with closing(sqlite3.connect(root / 'store.sqlite3')) as db:
        check(db.execute('pragma integrity_check').fetchall() == [('ok',)] and
              not db.execute('pragma foreign_key_check').fetchall(), 'Damaged Memory database')
        counts = dict(db.execute('select kind, count(*) from records group by kind'))
    return ExperimentStore(root / 'store.sqlite3', root / 'artifacts'), counts, len(names) - 2


def replay_parent(prev, records, store, job, dest):
    archive = prev / 'state/audit.zip'
    report = read(prev / 'evidence/report.json')
    check(job == report['job_id'] and digest(archive) == report['audit_sha256'], 'Wrong parent audit')
    metrics = read(prev / 'diagnostics/summary.json')
    rows = [row for row in records['rows'] if row['job'] == str(job)]
    check(len(rows) == 33 and {row['original_run'] for row in rows} == set(metrics), 'Incomplete runs')
    results = {}
    with ZipFile(archive) as z:
        names = z.namelist()
        check(len(names) == len(set(names)), 'Duplicate archive files')
        for row in rows:
            run = row['original_run']
            payload = read_compile_attempt(store, row['compile_attempt_id'])
            check(payload['binding'] == row['binding'] and not payload['runtime_link']['mismatches'],
                  'Changed compile linkage')
            inventory = payload['dump_inventory']
            by_path = {'runs/' + run + '/dump_jf/' + f['path']: f['artifact_ref'] for f in inventory['files']}
            check(sorted(by_path) == files_for(names, row), 'Missing compiler pass')
            for name, ref in by_path.items():
                check(z.read(name) == store.artifacts.read(ArtifactRef(**ref)), 'Compiler evidence differs')
            # Direct SDK execution, even when a previous measurement is present in the Store.
            fresh = analyze_dump(store.artifacts, inventory, hardware_profile=payload['producer']['hardware_profile'])
            analysis = fresh['analysis']
            check(analysis['status'] == 'parsed', f"LLOscope failed: {analysis['reason']}")
            summary = json.loads(store.artifacts.read(ArtifactRef(**analysis['summary_ref'])))
            units = {u['locator']['name']: {k: v['value'] for k, v in u['metrics'].items()
                                           if v['value'] is not None} for u in summary['units']}
            check(units == metrics[run] and {k.rsplit('.', 1)[0] for k in units} == UNITS[row['kernel']],
                  'LLOscope metrics differ')
            results[run] = dict(units=units, passes=len(by_path), attempt=row['compile_attempt_id'],
                                runtime_link=payload['runtime_link']['status'], sdk=fresh['producer']['sdk_version'],
                                summary_sha256=analysis['summary_ref']['digest'])
            write(dest / run / 'lloscope.json', summary)
            print('LLOscope parent replay', job, len(results), run, flush=True)
    out = dict(scope='parent_replay_only', job_id=job, audit_sha256=report['audit_sha256'],
               calls=len(results), units=sum(len(v['units']) for v in results.values()),
               passes=sum(v['passes'] for v in results.values()), results=results)
    check((out['calls'],out['units'],out['passes']) == (33,44,176), 'Incomplete replay')
    write(dest / 'summary.json', out)
    return out


def checkpoint(n):
    check(__debug__ and n == 10, 'Expected round 10')
    d, prev = C / f'round-{n:02}', C / f'round-{n-1:02}'
    plan = read(d / 'plan.json')
    job = read(prev / 'state/submission.json')['job_id']
    check(plan['parent_job_id'] == job and plan['round_id'] == d.name, 'Wrong parent')
    root = W / d.name / 'memory'
    history = d / 'history'
    history.mkdir(exist_ok=True)
    target = history / 'memory-preflight.zip'
    controller = read(d / 'controller-variants.json')
    check(set(controller) == set(KERNELS), 'Incomplete Controller batch')
    export(root, target)
    records = read(prev / f'history/memory-{n-1}.json')
    prior = read(prev / f'history/memory-{job}-receipt.json')['records']
    decisions = {}
    with tempfile.TemporaryDirectory() as tmp:
        restored = Path(tmp)
        store, counts, artifacts = restore(target, restored)
        for kind in ('Candidate','Run','EvaluationBundle'):
            check(counts[kind] == prior[kind], 'Unexpected device data in preflight snapshot')
        for kernel, item in controller.items():
            note = store.get(item['id'])
            check(all(item[k] == v for k,v in note.details.items()) and item['round'] == n
                  and item['parent_job'] == job, 'Controller record mismatch')
            study_file = C / item['study_file']
            check(digest(study_file) == item['study_hash'], 'Changed research')
            report = read(study_file)
            check((restored / 'provenance').read_text() == read(study_file.parents[1] / 'summary.json')['sealed_sha256'],
                  'Wrong research basis')
            verify_web_selection(report, fold=True)
            check(verify_research(report) == 'full_shape_passed', 'Unreviewed design')
            study = store.get(item['study'])
            proof = json.loads(store.artifacts.read(ArtifactRef(**study.details['record_ref'])))
            check(all(proof[k] == report[k] for k in ('decision', 'cpu', 'options', 'web_archives'))
                  and study.details['selected'] == item['selection'] == report['selected']
                  and read_research_draft(store, study.details['draft_id'])['result'] == report['analyzer'],
                  'Restored research does not match review')
            for arm, sha in item['source_refs'].items():
                path = restored / 'artifacts/sha256' / sha[:2] / sha
                check(digest(path) == sha, 'Missing variant in restored Memory')
                if arm != 'A':
                    check(digest(d / 'overlays' / arm / (kernel + '.py')) == sha, 'Wrong overlay')
            snapshot = MemoryReader(store).open_snapshot(records['views'][kernel])
            feedback = read(prev / 'evidence/comparison.json')['groups'][kernel]['feedback']
            sid = item['strategy_id']
            check(any(r['payload']['id'] == feedback for r in snapshot.histories([sid])[sid]['records']),
                  'Missing previous feedback')
            decisions[kernel] = dict(controller=note.id, research=study.id, parent_snapshot=records['views'][kernel],
                                     selected=item['selection'], parent_run=item['parent_run'])
        replay = replay_parent(prev, records, store, job, d / 'parent-lloscope')
    result = dict(round=d.name, scope='preflight_only', parent_job_id=job, records=counts, artifacts=artifacts,
                  decisions=decisions, verified_restoration=True, sha256=digest(target), bytes=target.stat().st_size,
                  plan_sha256=digest(d / 'plan.json'), parent_llo={k:replay[k] for k in ('job_id','calls','units','passes')},
                  new_device_runs=0, new_device_feedback=0)
    write(history / 'memory-preflight-receipt.json', result)
    print('Restored verified local checkpoint', result['sha256'], counts, artifacts, flush=True)


if __name__ == '__main__':
    checkpoint(int(sys.argv[1]))
