"""Versioned missing-pair CPU recovery; preserves original fits and failed attempt."""
import json
import os
import subprocess
import sys
import time
os.environ['LEWAM_RUNTIME_MINIMAL'] = '1'
from modal_lewam import ROOT, REMOTE, STORAGE, image, volume
import modal
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.cloud_queue import claim_submission
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.state_flexibility import PASSES
from lewam.rich_supervision.state_flexibility_recovery import RUN_ID, MISSING, REUSED, validate_approval

APPROVAL = ROOT / 'experiments/rich_supervision/STATE_FLEXIBILITY_RECOVERY_APPROVAL.json'
SELECTION = 'experiments/rich_supervision/STATE_FLEXIBILITY_SELECTION.json'
MANIFEST = 'experiments/rich_supervision/STATE_FLEXIBILITY_RECOVERY_INPUTS.json'
app = modal.App('lewam-state-flexibility-recovery')
image = image.add_local_file(ROOT / 'modal_lewam.py', '/root/modal_lewam.py')
image = image.add_local_file(ROOT / SELECTION, str(REMOTE / SELECTION))
image = image.add_local_file(ROOT / MANIFEST, str(REMOTE / MANIFEST))


@app.function(image=image, cpu=(8, 8), memory=(16384, 16384), volumes={str(STORAGE): volume},
              timeout=3600, startup_timeout=600, retries=0, max_containers=1,
              single_use_containers=True, scaledown_window=2)
def flexibility(provenance):
    os.environ['MUJOCO_GL'] = 'osmesa'
    os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
    validate_approval(provenance['approval'])
    out = STORAGE / 'results/rich_supervision/modal' / RUN_ID
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'started.json', dict(provenance=provenance,
        owner=modal.current_function_call_id(), created_at=utc_now()))
    volume.commit()
    try:
        protected = verify_source_snapshot(REMOTE, REMOTE / 'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        assert protected['status'] == 'passed'
        atomic_json(out / 'protected_source.json', protected)
        for name, sha in provenance['sources'].items():
            if not name.startswith('modal_'):
                assert file_sha256(REMOTE / name) == sha
        result = run_logged([sys.executable, 'scripts/rich/check_state_flexibility_recovery.py',
            '--storage', str(STORAGE), '--selection', str(REMOTE / SELECTION),
            '--output', str(out / 'flexibility'), '--prior-manifest', str(REMOTE / MANIFEST)], root=REMOTE, output=out,
            name='flexibility', timeout=3540, commit=volume.commit)
        assert result['status'] == 'passed', result
        checks = json.loads((out / 'flexibility/summary.json').read_text())
        assert checks['status'] == 'complete_offline_flexibility_only'
        assert checks['passes_per_fit'] == PASSES and checks['updates_per_fit'] == 600
        assert len(checks['conditions']) == 4
        assert checks['new_conditions'] == list(MISSING) and checks['reused_conditions'] == list(REUSED)
        assert checks['rollouts'] == 0 and checks['deployable_checkpoints_saved'] is False
        record = dict(status='complete_offline_flexibility_only', created_at=utc_now(),
            passes_per_fit=PASSES, new_updates=1200, reused_updates=1200, closed_loop_rollouts=0, gpu_requested=False,
            result_sha256=file_sha256(out / 'flexibility/summary.json'),
            improved_task_success_established=False, automatic_next_stage=False)
    except Exception as exc:
        # A partial fit may have run. Never report zero updates or automatically retry.
        record = dict(status='failed_no_retry', error=f'{type(exc).__name__}: {exc}',
            created_at=utc_now(), optimizer_updates='Inspect preserved progress; partial work possible',
            closed_loop_rollouts=0, gpu_requested=False, automatic_next_stage=False)
    atomic_json(out / 'summary.json', record)
    volume.commit()
    return record


@app.local_entrypoint()
def main():
    assert APPROVAL.exists(), 'Separate scoped compute approval is required; old preflight allowance is consumed'
    approved = json.loads(APPROVAL.read_text())
    validate_approval(approved)
    names = ['modal_state_flexibility_recovery.py', 'scripts/rich/check_state_flexibility_recovery.py',
        'scripts/rich/check_state_information.py', 'lewam/rich_supervision/state_learning.py',
        'lewam/rich_supervision/state_flexibility.py', 'lewam/rich_supervision/state_flexibility_recovery.py', 'lewam/rich_supervision/state_information.py', 'lewam/rich_supervision/state_conditioning.py',
        SELECTION, MANIFEST, str(APPROVAL.relative_to(ROOT))]
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--', *names], cwd=ROOT, text=True).strip()
    assert subprocess.check_output(['git', 'ls-remote', 'origin', 'refs/heads/main'], cwd=ROOT, text=True).split()[0] == head
    provenance = dict(git_head=head, sources={name: file_sha256(ROOT / name) for name in names}, approval=approved)
    # Approval stays local; validate it again remotely through the hashed provenance.
    provenance['sources'].pop(str(APPROVAL.relative_to(ROOT)))
    ledger = modal.Dict.from_name('lewam-' + RUN_ID, create_if_missing=True)
    claim = claim_submission(ledger, RUN_ID, lambda: flexibility.spawn(provenance), time.time, 4200)
    evidence = ROOT / 'experiments/rich_supervision/evidence/modal' / RUN_ID
    atomic_json(evidence / 'call_flexibility_recovery_v1.json', dict(app_id=app.app_id,
        call_id=claim['call_id'], created_at=utc_now(), **provenance))
