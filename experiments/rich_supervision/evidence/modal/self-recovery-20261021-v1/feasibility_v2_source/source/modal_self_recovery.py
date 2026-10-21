"""Single-use bounded frozen-policy recovery feasibility on the LeWAM Volume."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.self_recovery import RUN_ID
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged, evidence_bundle, extract_evidence
ROOT = Path(__file__).resolve().parent
if not (ROOT/'pyproject.toml').exists(): ROOT = REMOTE
app = modal.App('lewam-self-recovery-pilot')
image = (base_image
    .add_local_file(ROOT/'modal_lewam.py', '/root/modal_lewam.py')
    .add_local_dir(ROOT/'tests/rich_supervision', str(REMOTE/'tests/rich_supervision')))


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(98304, 98304),
    volumes={str(STORAGE): volume}, timeout=1740, startup_timeout=600, retries=0,
    max_containers=1, single_use_containers=True, scaledown_window=2)
def feasibility():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    start = time.monotonic(); out = STORAGE/'results/rich_supervision/modal'/RUN_ID/'self_recovery_v2'
    out.mkdir(parents=True, exist_ok=True)
    with (out/'started.json').open('x') as handle:
        json.dump({'created_at': utc_now(), 'container_id': os.environ.get('MODAL_TASK_ID')}, handle)
    volume.commit()
    try:
        protected = verify_source_snapshot(REMOTE, REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(out/'protected.json', protected); assert protected['status'] == 'passed'
        tests = run_logged([sys.executable, '-m', 'pytest', 'tests/rich_supervision/test_self_recovery.py',
            'tests/rich_supervision/test_self_recovery_policy.py', '-q', f'--junitxml={out}/tests.xml'],
            root=REMOTE, output=out, name='tests', timeout=60, commit=volume.commit)
        assert tests['status'] == 'passed'
        result = run_logged([sys.executable, 'scripts/rich/collect_self_recovery.py', '--storage', str(STORAGE),
            '--output', str(out/'feasibility')], root=REMOTE, output=out, name='feasibility',
            timeout=1590, commit=volume.commit)
        assert result['status'] == 'passed'
        summary = json.loads((out/'feasibility/summary.json').read_text())
    except Exception as exc:
        summary = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
    seconds = time.monotonic()-start
    atomic_json(out/'summary.json', summary)
    atomic_json(out/'compute.json', dict(seconds=seconds, rate_usd_per_second=.00085992,
        resource_proxy_usd_not_invoice=seconds*.00085992, exclusions='Build/startup/storage/egress'))
    volume.commit()
    return {'summary': summary, 'bundle': evidence_bundle(out)}


@app.local_entrypoint()
def main():
    destination = ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    snapshot = destination/'feasibility_v2_source'; snapshot.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), ROOT/'experiments/rich_supervision/SELF_RECOVERY_RUN.md',
        *sorted((ROOT/'scripts/rich').glob('*.py')), *sorted((ROOT/'lewam/rich_supervision').glob('*.py')),
        *sorted((ROOT/'tests/rich_supervision').glob('*.py'))]
    hashes = {}
    for path in paths:
        target = snapshot/'source'/path.relative_to(ROOT); target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target); hashes[str(path.relative_to(ROOT))] = file_sha256(path)
    atomic_json(snapshot/'source_manifest.json', hashes)
    call = feasibility.spawn()
    atomic_json(destination/'call_v2.json', {'created_at': utc_now(), 'app_id': app.app_id, 'call_id': call.object_id})
    print(json.dumps({'app_id': app.app_id, 'call_id': call.object_id}), flush=True)
    result = call.get(timeout=1790); extract_evidence(result['bundle'], destination/'self_recovery_v2')
    print(json.dumps({'status': result['summary']['status'], 'gate': result['summary'].get('recovery_gate')}), flush=True)
    if result['summary']['status'] == 'failed': raise RuntimeError('Feasibility execution failed; inspect retained evidence')
