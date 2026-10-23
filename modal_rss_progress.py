"""Bounded, single-use RSS diagnostics; no correction collection or benchmark calls."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

os.environ['LEWAM_RUNTIME_MINIMAL'] = '1'
from modal_lewam import ROOT, REMOTE, STORAGE, image, volume
import modal
from lewam.rich_supervision.rss_study import RUN_ID, output_root, resource_bound
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission

app = modal.App('lewam-rss-progress')
CONTRACT = ROOT/'experiments/rich_supervision/RSS_STUDY_RUN.md'
image = image.add_local_file(ROOT/'modal_lewam.py', '/root/modal_lewam.py').add_local_file(
    CONTRACT, str(REMOTE/'experiments/rich_supervision/RSS_STUDY_RUN.md'))


@app.function(image=image, gpu='L40S', cpu=(8,8), memory=(98304,98304),
    volumes={str(STORAGE): volume}, timeout=1860, startup_timeout=600, retries=0,
    max_containers=1, single_use_containers=True, scaledown_window=2)
def diagnose(attempt, provenance, budget):
    assert attempt == 'diagnostics-v1'
    out = output_root(STORAGE)/'diagnostics'/attempt
    out.mkdir(parents=True, exist_ok=True)
    owner = modal.current_function_call_id()
    # Any preemption after entry requires an audit; no silent diagnostic repeats.
    with (out/'started.json').open('x') as handle:
        json.dump(dict(owner=owner, created_at=utc_now(), provenance=provenance, budget=budget), handle, indent=2)
    volume.commit()
    tick = time.monotonic()
    error = None
    try:
        protected = verify_source_snapshot(REMOTE, REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(out/'protected_source.json', protected)
        assert protected['status'] == 'passed'
        for relative, sha in provenance['sources'].items():
            path = REMOTE/relative if relative != 'modal_rss_progress.py' else Path('/root/modal_rss_progress.py')
            # Modal serializes this entry module separately; all executed subprocess sources are checked.
            if relative != 'modal_rss_progress.py':
                assert file_sha256(path) == sha, relative
        command = [sys.executable, 'scripts/rich/diagnose_rss_progress.py', '--storage', str(STORAGE), '--attempt', attempt]
        result = run_logged(command, root=REMOTE, output=out, name='execution', timeout=1800, commit=volume.commit)
        assert result['status'] == 'passed', result
        measured = json.loads((out/'diagnostics.json').read_text())
        status = 'passed' if measured['gate']['passed'] else 'diagnostic_gate_failed'
    except Exception as exc:
        status = 'failed'
        error = f'{type(exc).__name__}: {exc}'
    summary = dict(status=status, error=error, owner=owner, seconds=time.monotonic()-tick,
        maximum_reserved_usd=resource_bound(1860, gpu=True), no_dependent_jobs_submitted=True,
        test_access=False, benchmark_rollouts=0, completed_at=utc_now())
    atomic_json(out/'status.json', summary)
    volume.commit()
    return summary


@app.local_entrypoint()
def main():
    evidence = ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    budget = json.loads((evidence/'budget.json').read_text())
    attempt = 'diagnostics-v1'
    assert budget['entries'][attempt]['maximum_usd'] >= resource_bound(1860, gpu=True)
    tracked = ['modal_rss_progress.py', 'scripts/rich/diagnose_rss_progress.py',
        'lewam/rich_supervision/rss_study.py', 'experiments/rich_supervision/RSS_STUDY_RUN.md']
    provenance = dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                     sources={p:file_sha256(ROOT/p) for p in tracked})
    assert not subprocess.check_output(['git','status','--porcelain','--',*tracked], cwd=ROOT, text=True).strip(), 'Commit sources before submission'
    remote = subprocess.check_output(['git','ls-remote','origin','refs/heads/main'], cwd=ROOT, text=True).split()[0]
    assert remote == provenance['git_head'], 'Verify pushed source before paid work'
    ledger = modal.Dict.from_name('lewam-'+RUN_ID, create_if_missing=True)
    ledger.put('initial_budget', budget, skip_if_exists=True)
    claim = claim_submission(ledger, attempt, lambda: diagnose.spawn(attempt, provenance, budget), time.time, 2460)
    receipt = dict(app_id=app.app_id, call_id=claim['call_id'], created_at=utc_now(), attempt=attempt,
                   **provenance, reservation=budget['entries'][attempt])
    path = evidence/'call_diagnostics_v1.json'
    if path.exists():
        assert json.loads(path.read_text())['call_id'] == claim['call_id']
    else:
        atomic_json(path, receipt)
    print(json.dumps(receipt, indent=2), flush=True)
