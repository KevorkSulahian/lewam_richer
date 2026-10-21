"""Bounded recovery-data engineering on the separate LeWAM Modal Volume."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.recovery import RUN_ID
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged, evidence_bundle, extract_evidence
ROOT = Path(__file__).resolve().parent
if not (ROOT/'pyproject.toml').exists(): ROOT = REMOTE
app = modal.App('lewam-recovery-pilot')
image = (base_image.add_local_file(ROOT/'modal_lewam.py', '/root/modal_lewam.py')
         .add_local_dir(ROOT/'tests/rich_supervision', str(REMOTE/'tests/rich_supervision')))


def root():
    return STORAGE/'results/rich_supervision/modal'/RUN_ID/'recovery'


def snapshot(destination):
    destination.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), ROOT/'experiments/rich_supervision/RECOVERY_RUN.md',
             *sorted((ROOT/'scripts/rich').glob('*.py')),
             *sorted((ROOT/'lewam/rich_supervision').glob('*.py')),
             *sorted((ROOT/'tests/rich_supervision').glob('*.py'))]
    hashes = {}
    for path in paths:
        target = destination/'source'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
        hashes[str(path.relative_to(ROOT))] = file_sha256(path)
    atomic_json(destination/'source_manifest.json', hashes)


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(98304, 98304),
              volumes={str(STORAGE): volume}, timeout=360, startup_timeout=600,
              retries=0, max_containers=1, single_use_containers=True, scaledown_window=2)
def audit(attempt: str = 'audit_v2'):
    if attempt not in ('audit_v2', 'audit_v3', 'terminal', 'terminal2'): raise ValueError('Undeclared offline audit attempt')
    start = time.monotonic(); out = root(); out.mkdir(parents=True, exist_ok=True)
    with (out/f'started_{attempt}.json').open('x') as handle:
        json.dump({'created_at': utc_now(), 'container_id': os.environ.get('MODAL_TASK_ID')}, handle)
    volume.commit()
    protected = verify_source_snapshot(REMOTE, REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
    atomic_json(out/f'protected_{attempt}.json', protected)
    try:
        assert protected['status'] == 'passed'
        check = run_logged([sys.executable, '-m', 'pytest', 'tests/rich_supervision/test_recovery.py',
                            '-q', f'--junitxml={out}/{attempt}_tests.xml'], root=REMOTE, output=out,
                           name=f'{attempt}_tests', timeout=45, commit=volume.commit)
        assert check['status'] == 'passed'
        script = 'diagnose_recovery_terminal.py' if attempt.startswith('terminal') else 'audit_recovery_failures.py'
        extra = ['--flow-seed', '170007'] if attempt == 'terminal2' else []
        result = run_logged([sys.executable, f'scripts/rich/{script}', '--storage', str(STORAGE),
                             '--output', str(out/attempt), *extra], root=REMOTE, output=out,
                            name=attempt, timeout=270, commit=volume.commit)
        if result['status'] != 'passed': raise RuntimeError('Failure audit did not pass')
        summary = json.loads((out/attempt/'summary.json').read_text())
    except Exception as exc:
        summary = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
    seconds = time.monotonic()-start
    atomic_json(out/f'summary_{attempt}.json', summary)
    atomic_json(out/f'compute_{attempt}.json', {'seconds': seconds, 'retained_rate_usd_per_second': .00085992,
        'resource_proxy_usd_not_invoice': seconds*.00085992, 'exclusions': 'Build/startup/storage/egress'})
    volume.commit()
    return {'summary': summary, 'bundle': evidence_bundle(out)}


@app.local_entrypoint()
def main(attempt: str = 'audit_v2'):
    destination = ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    snapshot(destination/f'{attempt}_source')
    call = audit.spawn(attempt)
    atomic_json(destination/f'call_{attempt}.json', {'created_at': utc_now(), 'app_id': app.app_id, 'call_id': call.object_id})
    print(json.dumps({'stage': attempt, 'app_id': app.app_id, 'call_id': call.object_id}), flush=True)
    result = call.get(timeout=400)
    extract_evidence(result['bundle'], destination/'recovery')
    print(json.dumps({'status': result['summary']['status'], 'stage': 'audit',
        'failure_counts': result['summary'].get('failure_counts'),
        'target_category': result['summary'].get('target_category')}), flush=True)
    if result['summary']['status'] != 'passed': raise RuntimeError('Audit failed; dependent work stopped')
