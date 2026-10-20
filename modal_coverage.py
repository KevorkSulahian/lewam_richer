"""Bounded LeWAM coverage/duration study; separate from all prior completed apps."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.coverage import RUN_ID
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged, evidence_bundle, extract_evidence

ROOT = Path(__file__).resolve().parent
if not (ROOT / 'pyproject.toml').exists():
    ROOT = REMOTE
app = modal.App('lewam-coverage-duration')
image = (base_image.add_local_file(ROOT / 'modal_lewam.py', '/root/modal_lewam.py')
    .add_local_dir(ROOT / 'tests/rich_supervision', '/root/lewam/tests/rich_supervision'))


def output_root():
    return STORAGE / 'results/rich_supervision/modal' / RUN_ID / 'coverage_duration'


def source_snapshot(destination):
    destination.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), ROOT / 'experiments/rich_supervision/COVERAGE_DURATION_RUN.md',
        *sorted((ROOT / 'scripts/rich').glob('*.py')),
        *sorted((ROOT / 'lewam/rich_supervision').glob('*.py')),
        *sorted((ROOT / 'tests/rich_supervision').glob('*.py'))]
    hashes = {}
    for path in paths:
        name = path.relative_to(ROOT)
        target = destination / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[str(name)] = file_sha256(path)
    atomic_json(destination / 'source_manifest.json', hashes)


def begin(label):
    root = output_root()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / f'started_{label}.json'
    with marker.open('x') as handle:
        json.dump({'created_at': utc_now(), 'stage': label,
            'container_id': os.environ.get('MODAL_TASK_ID'), 'test_access': False}, handle)
    volume.commit()
    source = verify_source_snapshot(REMOTE, REMOTE / 'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
    atomic_json(root / f'protected_{label}.json', source)
    if source['status'] != 'passed':
        raise ValueError('Protected native source changed')
    return root


def finish(root, label, start, summary):
    atomic_json(root / f'summary_{label}.json', summary)
    seconds = time.monotonic()-start
    atomic_json(root / f'compute_{label}.json', {'kind': 'requested_function_resource_proxy_not_invoice',
        'seconds': seconds, 'estimated_usd': seconds*.00085992, 'rate_usd_per_second': .00085992,
        'exclusions': 'Build/startup/storage/egress; no RLM resource or ledger changes'})
    volume.commit()
    return {'summary': summary, 'bundle': evidence_bundle(root)}


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(98304, 98304),
    volumes={str(STORAGE): volume}, env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'PYTHONHASHSEED': '7'},
    timeout=1200, startup_timeout=600, retries=0, max_containers=1,
    single_use_containers=True, scaledown_window=2)
def audit():
    start = time.monotonic()
    root = begin('audit')
    try:
        result = run_logged([sys.executable, '-m', 'pytest', 'tests/rich_supervision/test_coverage.py',
            'tests/rich_supervision/test_task_supervision.py', '-q', f'--junitxml={root}/audit_tests.xml'],
            root=REMOTE, output=root, name='audit_tests', timeout=120, commit=volume.commit)
        if result['status'] != 'passed':
            raise RuntimeError('Coverage tests failed')
        result = run_logged([sys.executable, 'scripts/rich/audit_coverage.py', '--storage', str(STORAGE),
            '--output', str(root / 'labels')], root=REMOTE, output=root, name='audit',
            timeout=1020, commit=volume.commit)
        if result['status'] != 'passed':
            raise RuntimeError('Coverage or ending-alignment gate failed')
        manifest = json.loads((root / 'labels/manifest.json').read_text())
        summary = {'status': 'passed', 'label_sha256': manifest['label_sha256'],
            'positive_counts': manifest['positive_counts'], 'full_positive_counts': manifest['full_positive_counts'],
            'binary_loss_mask': manifest['binary_loss_mask'], 'record_counts': manifest['record_counts']}
    except Exception as exc:
        summary = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
    return finish(root, 'audit', start, summary)


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(98304, 98304),
    volumes={str(STORAGE): volume}, env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'PYTHONHASHSEED': '7'},
    timeout=1200, startup_timeout=600, retries=0, max_containers=1,
    single_use_containers=True, scaledown_window=2)
def evaluate(snapshot: str, flow_seed: int, repeat: int = 0):
    from lewam.rich_supervision.coverage import FLOW_SEEDS
    if snapshot not in ('frozen', 'e5', 'e10', 'e20') or flow_seed not in FLOW_SEEDS:
        raise ValueError('Undeclared candidate or noise seed')
    if repeat not in (0, 1) or (repeat == 1 and (snapshot != 'frozen' or flow_seed != FLOW_SEEDS[0])):
        raise ValueError('Only the predeclared frozen duplicate is allowed')
    label = f'{snapshot}_{flow_seed}_r{repeat}'
    start = time.monotonic()
    root = begin(label)
    try:
        if json.loads((root / 'summary_audit.json').read_text())['status'] != 'passed':
            raise ValueError('Coverage gate has not passed')
        if snapshot != 'frozen' and json.loads((root / 'summary_repeatability.json').read_text())['status'] != 'passed':
            raise ValueError('Repeatability gate has not passed')
        if label == 'frozen_70007_r0':
            tests = run_logged([sys.executable, '-m', 'pytest', 'tests/rich_supervision/test_coverage.py',
                'tests/rich_supervision/test_coverage_torch.py', '-q', f'--junitxml={root}/evaluation_tests.xml'],
                root=REMOTE, output=root, name='evaluation_tests', timeout=120, commit=volume.commit)
            if tests['status'] != 'passed':
                raise ValueError('Episode-noise isolation tests failed')
        result = run_logged([sys.executable, 'scripts/rich/evaluate_coverage.py', '--snapshot', snapshot,
            '--flow-seed', str(flow_seed), '--output', str(root / 'evaluations' / label)],
            root=REMOTE, output=root, name=label, timeout=1020, commit=volume.commit)
        if result['status'] != 'passed':
            raise RuntimeError('Controlled evaluation failed')
        outcome = json.loads((root / 'evaluations' / label / 'outcome.json').read_text())
        summary = {'status': 'passed', 'snapshot': snapshot, 'flow_seed': flow_seed,
            'successes': outcome['successes'], 'episode_successes': outcome['episode_successes'],
            'checkpoint_sha256': outcome['checkpoint_sha256'], 'episodes': 30}
    except Exception as exc:
        summary = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
    return finish(root, label, start, summary)


@app.function(image=image, cpu=(2, 2), memory=(4096, 4096), volumes={str(STORAGE): volume},
    timeout=180, retries=0, max_containers=1, single_use_containers=True, scaledown_window=2)
def check_repeatability():
    import numpy as np
    root = begin('repeatability')
    left = root / 'evaluations/frozen_70007_r0'
    right = root / 'evaluations/frozen_70007_r1'
    a, b = np.load(left / 'traces.npz'), np.load(right / 'traces.npz')
    if set(a.files) != set(b.files):
        raise ValueError('Trace schema differs')
    equal = {}
    for key in a.files:
        equal[key] = np.array_equal(a[key], b[key], equal_nan=True) if a[key].dtype.kind in 'fc' else np.array_equal(a[key], b[key])
    outcomes = [json.loads((path / 'outcome.json').read_text()) for path in (left, right)]
    noise_equal = (left / 'noise_trace.json').read_bytes() == (right / 'noise_trace.json').read_bytes()
    initial_equal = outcomes[0]['initial'] == outcomes[1]['initial']
    video_equal = outcomes[0]['videos'] == outcomes[1]['videos']
    status = 'passed' if all(equal.values()) and noise_equal and initial_equal else 'failed'
    summary = {'status': status, 'all_trace_arrays_exact': all(equal.values()), 'trace_fields': equal,
        'noise_and_proposals_exact': noise_equal, 'initial_fields_exact': initial_equal,
        'video_files_exact': video_equal, 'scores': [o['successes'] for o in outcomes],
        'physical_gpus': [o['hardware']['nvidia_smi'] for o in outcomes],
        'historical_native_discrepancy_resolved': False,
        'scope': 'Two repeats of the new controlled protocol only; no universal determinism claim'}
    atomic_json(root / 'summary_repeatability.json', summary)
    volume.commit()
    return {'summary': summary, 'bundle': evidence_bundle(root)}


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(98304, 98304),
    volumes={str(STORAGE): volume}, env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'PYTHONHASHSEED': '7'},
    timeout=2700, startup_timeout=600, retries=0, max_containers=1,
    single_use_containers=True, scaledown_window=2)
def fit():
    start = time.monotonic()
    root = begin('fit')
    try:
        for name in ('audit', 'repeatability', 'frozen_170007_r0'):
            if json.loads((root / f'summary_{name}.json').read_text())['status'] != 'passed':
                raise ValueError(f'Required {name} gate has not passed')
        tests = run_logged([sys.executable, '-m', 'pytest',
            'tests/rich_supervision/test_coverage.py', 'tests/rich_supervision/test_coverage_torch.py',
            'tests/rich_supervision/test_task_supervision.py', 'tests/rich_supervision/test_staged.py',
            'tests/rich_supervision/test_improvements_torch.py', '-q', f'--junitxml={root}/fit_tests.xml'],
            root=REMOTE, output=root, name='fit_tests', timeout=120, commit=volume.commit)
        if tests['status'] != 'passed':
            raise RuntimeError('Canonical training checks failed')
        result = run_logged([sys.executable, 'scripts/rich/train_coverage.py', '--storage', str(STORAGE),
            '--q-artifacts', str(STORAGE / 'q/q-prepare-20261019-v4'), '--output', str(root / 'training'),
            '--task-labels', str(root / 'labels'), '--run-id', RUN_ID], root=REMOTE, output=root,
            name='fit', timeout=2520, commit=volume.commit)
        if result['status'] != 'passed':
            raise RuntimeError('Duration fit failed; no automatic retry')
        summary = json.loads((root / 'training/training_summary.json').read_text())
    except Exception as exc:
        summary = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
    return finish(root, 'fit', start, summary)


def invoke(function, arguments, label, destination, timeout=1250):
    call = function.spawn(*arguments)
    atomic_json(destination / f'call_{label}.json', {'created_at': utc_now(), 'app_id': app.app_id,
        'call_id': call.object_id})
    print(json.dumps({'stage': label, 'app_id': app.app_id, 'call_id': call.object_id}), flush=True)
    result = call.get(timeout=timeout)
    extract_evidence(result['bundle'], destination / 'coverage_duration')
    print(json.dumps(result['summary']), flush=True)
    if result['summary']['status'] != 'passed':
        raise RuntimeError('Stage failed; dependent work stopped')


@app.function(image=image, cpu=(1, 1), memory=(2048, 2048), volumes={str(STORAGE): volume},
    timeout=14400, retries=0, max_containers=1, single_use_containers=True, scaledown_window=2)
def continue_study():
    """Keep sequential work alive in a remote controller across local disconnects."""
    start = time.monotonic()
    root = begin('continuation_controller')
    calls = []
    try:
        # Preserve the completed scored calls; resume only unfinished work.
        for label in ('frozen_70007_r0', 'frozen_70007_r1'):
            if json.loads((root / f'summary_{label}.json').read_text())['status'] != 'passed':
                raise ValueError('Both original frozen repeats must already exist')
        steps = [(check_repeatability, (), 'repeatability'),
            (evaluate, ('frozen', 170007, 0), 'frozen_170007_r0'), (fit, (), 'fit')]
        steps += [(evaluate, (snapshot, seed, 0), f'{snapshot}_{seed}_r0')
            for snapshot in ('e5', 'e10', 'e20') for seed in (70007, 170007)]
        for function, arguments, label in steps:
            call = function.spawn(*arguments)
            calls.append({'stage': label, 'call_id': call.object_id, 'created_at': utc_now()})
            atomic_json(root / 'controller_calls.json', calls)
            volume.commit()
            result = call.get(timeout=2800 if label == 'fit' else 1250)
            print(json.dumps({'stage': label, 'summary': result['summary']}), flush=True)
            if result['summary']['status'] != 'passed':
                raise RuntimeError(f'{label} failed; remaining calls not submitted')
            # No child writes while controller reloads between sequential stages.
            volume.reload()
        summary = {'status': 'passed', 'rollouts': 270, 'test_evaluated': False,
            'training_seeds': [7], 'executed_stages': [r['stage'] for r in calls]}
    except Exception as exc:
        summary = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
            'executed_stages': [r['stage'] for r in calls]}
    atomic_json(root / 'summary_continuation_controller.json', summary)
    seconds = time.monotonic()-start
    atomic_json(root / 'compute_controller.json', {'kind': 'requested_function_resource_proxy_not_invoice',
        'seconds': seconds, 'rate_usd_per_second': .00001723, 'estimated_usd': seconds*.00001723,
        'resources': '1 CPU, 2 GiB; GPU child resources recorded separately',
        'exclusions': 'Build/startup/storage/egress; no RLM resources'})
    volume.commit()
    return {'summary': summary, 'bundle': evidence_bundle(root)}


@app.local_entrypoint()
def main(stage: str = 'audit'):
    if stage not in ('audit', 'repeatability', 'duration', 'continue'):
        raise ValueError('Unknown stage')
    destination = ROOT / 'experiments/rich_supervision/evidence/modal' / RUN_ID
    destination.mkdir(parents=True, exist_ok=True)
    source_snapshot(destination / f'{stage}_source')
    if stage == 'audit':
        invoke(audit, (), 'audit', destination)
    elif stage == 'repeatability':
        invoke(evaluate, ('frozen', 70007, 0), 'frozen_70007_r0', destination)
        invoke(evaluate, ('frozen', 70007, 1), 'frozen_70007_r1', destination)
        invoke(check_repeatability, (), 'repeatability', destination, timeout=200)
        invoke(evaluate, ('frozen', 170007, 0), 'frozen_170007_r0', destination)
    elif stage == 'duration':
        invoke(fit, (), 'fit', destination, timeout=2750)
        for snapshot in ('e5', 'e10', 'e20'):
            for seed in (70007, 170007):
                invoke(evaluate, (snapshot, seed, 0), f'{snapshot}_{seed}_r0', destination)
        atomic_json(destination / 'duration_completed.json', {'status': 'passed',
            'rollouts': 270, 'test_evaluated': False, 'training_seeds': [7]})
    else:
        invoke(continue_study, (), 'continuation_controller', destination, timeout=14500)
