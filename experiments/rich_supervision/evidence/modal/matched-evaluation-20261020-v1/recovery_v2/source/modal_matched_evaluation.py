"""Two fixed-checkpoint evaluations using the verified native trace harness."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged, evidence_bundle, extract_evidence, validate_run_id
from lewam.rich_supervision.baseline import episode_successes
from lewam.rich_supervision.matched import verify_checkpoint

ROOT = Path(__file__).resolve().parent
if not (ROOT / 'pyproject.toml').exists(): ROOT = REMOTE
app = modal.App('lewam-matched-checkpoint-evaluation')
image = (base_image.add_local_file(ROOT / 'modal_lewam.py', '/root/modal_lewam.py')
    .add_local_dir(ROOT / 'tests/rich_supervision', '/root/lewam/tests/rich_supervision'))


@app.function(image=image, env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, gpu='L40S',
    cpu=(8, 8), memory=(98304, 98304), volumes={str(STORAGE): volume},
    timeout=1200, startup_timeout=600, retries=0, max_containers=1,
    single_use_containers=True, scaledown_window=2)
def run(run_id: str, arm: str):
    validate_run_id(run_id)
    if arm not in ('ordinary', 'staged'): raise ValueError('Only the two declared new evaluations')
    start = time.monotonic()
    output = STORAGE / 'results/rich_supervision/modal' / run_id / 'matched_evaluation'
    output.mkdir(parents=True, exist_ok=True)
    stage = output / arm
    if stage.exists() or (output / f'started_{arm}.json').exists():
        raise ValueError('Refusing to repeat/overwrite an invocation')
    atomic_json(output / f'started_{arm}.json', {'created_at': utc_now(), 'arm': arm,
        'function_cap_seconds': 1200, 'container_id': os.environ.get('MODAL_TASK_ID'),
        'training': False, 'test_evaluated': False})
    volume.commit()
    try:
        verify_checkpoint(STORAGE, arm)
        protected = verify_source_snapshot(REMOTE, REMOTE / 'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(output / f'protected_source_{arm}.json', protected)
        if protected['status'] != 'passed': raise ValueError('Protected source differs')
        tests = run_logged([sys.executable, '-m', 'pytest', 'tests/rich_supervision/test_replay.py',
            'tests/rich_supervision/test_matched.py', '-q', f'--junitxml={output}/tests_{arm}.xml'],
            root=REMOTE, output=output, name=f'tests_{arm}', timeout=45, commit=volume.commit)
        if tests['status'] != 'passed': raise RuntimeError('Invariant tests failed')
        child = run_logged([sys.executable, 'scripts/rich/diagnose_replay.py', '--variant', 'native',
            '--repeat', '0', '--full-trajectory', '--arm', arm, '--output', str(stage)],
            root=REMOTE, output=output, name=f'evaluation_{arm}', timeout=780, commit=volume.commit)
        if child['status'] != 'passed': raise RuntimeError('Evaluation failed; no adaptive retry')
        outcome = json.loads((stage / 'outcome.json').read_text())
        paths = list(Path(outcome['native_video_dir']).glob('*_results.txt'))
        if len(paths) != 1: raise ValueError('Expected one isolated native result')
        flags = episode_successes(paths[0].read_text(), expected_count=20)
        if flags != outcome['full_result']['episode_successes']: raise ValueError('Native and trace scores disagree')
        shutil.copyfile(paths[0], stage / 'native_results.txt')
        phase_dirs = {arm: stage}
        if arm == 'ordinary':
            phase_dirs['frozen'] = STORAGE / 'results/rich_supervision/modal/full-replay-20261020-v1/full_replay/repeat_0'
        for name, trace_dir in phase_dirs.items():
            analysis = run_logged([sys.executable, 'scripts/rich/reconstruct_stages.py',
                '--trace-dir', str(trace_dir), '--output', str(output / f'stages_{name}')],
                root=REMOTE, output=output, name=f'stages_{name}', timeout=150, commit=volume.commit)
            if analysis['status'] != 'passed': raise RuntimeError(f'Stage reconstruction failed: {name}; no evaluation retry')
        summary = {'status': 'passed', 'arm': arm, 'successes': sum(flags), 'episodes': 20,
            'episode_successes': flags, 'world_steps': outcome['world_steps'],
            'trace_sha256': outcome['trace_sha256'], 'checkpoint_sha256': outcome['checkpoint_sha256'],
            'hardware': outcome['hardware'], 'container_id': os.environ.get('MODAL_TASK_ID'),
            'training': False, 'test_evaluated': False}
    except Exception as exc:
        summary = {'status': 'failed', 'arm': arm, 'error': f'{type(exc).__name__}: {exc}',
                   'training': False, 'test_evaluated': False}
    atomic_json(output / f'summary_{arm}.json', summary)
    elapsed = time.monotonic() - start
    atomic_json(output / f'compute_{arm}.json', {'kind': 'requested_function_resource_proxy_not_invoice',
        'seconds': elapsed, 'usd_per_second_previously_recorded': .00085992,
        'estimated_usd': elapsed * .00085992,
        'exclusions': 'Build/startup/storage/egress; RLM resources and ledgers untouched.'})
    volume.commit()
    return {'summary': summary, 'bundle': evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id: str = 'matched-evaluation-20261020-v1'):
    validate_run_id(run_id)
    dest = ROOT / 'experiments/rich_supervision/evidence/modal' / run_id
    dest.mkdir(parents=True, exist_ok=False)
    names = ['modal_matched_evaluation.py', 'scripts/rich/diagnose_replay.py',
        'scripts/rich/reconstruct_stages.py', 'lewam/rich_supervision/replay.py',
        'lewam/rich_supervision/matched.py', 'tests/rich_supervision/test_replay.py',
        'tests/rich_supervision/test_matched.py', 'experiments/rich_supervision/MATCHED_EVALUATION_RUN.md']
    hashes = {}
    for name in names:
        path = ROOT / name; target = dest / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
        hashes[name] = file_sha256(path)
    atomic_json(dest / 'source_manifest.json', hashes)
    results = []
    for arm in ['ordinary', 'staged']:
        call = run.spawn(run_id, arm)
        atomic_json(dest / f'call_{arm}.json', {'created_at': utc_now(), 'run_id': run_id,
            'arm': arm, 'app_id': app.app_id, 'call_id': call.object_id})
        print(json.dumps({'arm': arm, 'app_id': app.app_id, 'call_id': call.object_id}), flush=True)
        result = call.get(timeout=1300)
        extract_evidence(result['bundle'], dest / 'matched_evaluation')
        print(json.dumps(result['summary'], indent=2), flush=True)
        if result['summary']['status'] != 'passed': raise RuntimeError('Failure retained; subsequent invocation not submitted')
        results.append(result['summary'])
    atomic_json(dest / 'completed.json', {'status': 'passed', 'summaries': results,
        'training': False, 'test_evaluated': False})


@app.function(image=image, env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, gpu='L40S',
    cpu=(8, 8), memory=(98304, 98304), volumes={str(STORAGE): volume},
    timeout=600, startup_timeout=600, retries=0, max_containers=1,
    single_use_containers=True, scaledown_window=2)
def recover_stages(run_id: str, repair_version: int = 1):
    validate_run_id(run_id)
    if repair_version not in (1, 2): raise ValueError('Only the recorded repair versions')
    suffix = '' if repair_version == 1 else '_v2'
    start = time.monotonic()
    output = STORAGE / 'results/rich_supervision/modal' / run_id / 'matched_evaluation'
    failed = json.loads((output / 'summary_ordinary.json').read_text())
    evaluation = json.loads((output / 'evaluation_ordinary_command.json').read_text())
    assert failed['status'] == 'failed' and evaluation['status'] == 'passed'
    assert not (output / 'started_staged.json').exists()
    marker = output / f'recovery_started{suffix}.json'
    if marker.exists(): raise ValueError('Recovery is single-use')
    atomic_json(marker, {'created_at': utc_now(), 'rollouts': 0, 'training': False,
        'reason': 'Offline state analysis exceeded 150 seconds; remove repeated model/renderer rebuilding.',
        'function_cap_seconds': 600, 'container_id': os.environ.get('MODAL_TASK_ID')})
    volume.commit()
    try:
        protected = verify_source_snapshot(REMOTE, REMOTE / 'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(output / f'protected_source_recovery{suffix}.json', protected)
        assert protected['status'] == 'passed'
        paths = {'ordinary': output / 'ordinary',
                 'frozen': STORAGE / 'results/rich_supervision/modal/full-replay-20261020-v1/full_replay/repeat_0'}
        for arm, path in paths.items():
            child = run_logged([sys.executable, 'scripts/rich/reconstruct_stages.py',
                '--trace-dir', str(path), '--output', str(output / f'recovered_stages{suffix}_{arm}')],
                root=REMOTE, output=output, name=f'recovered_stages{suffix}_{arm}', timeout=240, commit=volume.commit)
            if child['status'] != 'passed': raise RuntimeError(f'Recovery analysis failed: {arm}')
        summary = {'status': 'passed', 'new_rollouts': 0, 'training': False, 'test_evaluated': False}
    except Exception as exc:
        summary = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                   'new_rollouts': 0, 'training': False, 'test_evaluated': False}
    atomic_json(output / f'recovery_summary{suffix}.json', summary)
    elapsed = time.monotonic() - start
    atomic_json(output / f'compute_recovery{suffix}.json', {'kind': 'requested_function_resource_proxy_not_invoice',
        'seconds': elapsed, 'usd_per_second_previously_recorded': .00085992, 'estimated_usd': elapsed*.00085992,
        'exclusions': 'Build/startup/storage/egress; RLM resources and ledgers untouched.'})
    volume.commit()
    return {'summary': summary, 'bundle': evidence_bundle(output)}


@app.local_entrypoint()
def recover(run_id: str = 'matched-evaluation-20261020-v1', repair_version: int = 1):
    validate_run_id(run_id)
    if repair_version not in (1,2): raise ValueError('Only the recorded repair versions')
    dest = ROOT / 'experiments/rich_supervision/evidence/modal' / run_id
    if repair_version == 2 and not (dest / 'recovery/cancelled.json').exists():
        raise ValueError('Version 2 requires the retained cancelled analysis receipt')
    label = 'recovery' if repair_version == 1 else 'recovery_v2'
    recovery = dest / label; recovery.mkdir(exist_ok=False)
    hashes = {}
    for name in ['modal_matched_evaluation.py', 'scripts/rich/reconstruct_stages.py',
                 'scripts/rich/diagnose_replay.py', 'experiments/rich_supervision/MATCHED_EVALUATION_RUN.md']:
        path = ROOT / name; target = recovery / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
        hashes[name] = file_sha256(path)
    atomic_json(recovery / 'source_manifest.json', hashes)
    for label, function, arguments in [(label, recover_stages, (run_id, repair_version)), ('staged', run, (run_id, 'staged'))]:
        call = function.spawn(*arguments)
        atomic_json(dest / f'call_{label}.json', {'created_at': utc_now(), 'run_id': run_id,
            'arm': label, 'app_id': app.app_id, 'call_id': call.object_id})
        print(json.dumps({'step': label, 'app_id': app.app_id, 'call_id': call.object_id}), flush=True)
        result = call.get(timeout=1300)
        extract_evidence(result['bundle'], dest / 'matched_evaluation')
        print(json.dumps(result['summary'], indent=2), flush=True)
        if result['summary']['status'] != 'passed': raise RuntimeError('Repair/remaining evaluation failed; no retry')
    atomic_json(dest / 'completed.json', {'status': 'passed', 'valid_new_evaluations': ['ordinary','staged'],
        'offline_analysis_repair': True, 'original_failure_retained': True,
        'new_rollouts': 40, 'training': False, 'test_evaluated': False})
