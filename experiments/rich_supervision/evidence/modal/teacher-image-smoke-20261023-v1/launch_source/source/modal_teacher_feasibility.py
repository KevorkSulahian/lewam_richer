"""Isolated pinned teacher smoke; one GPU only after Square scoring completes."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import time
import modal
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.teacher_feasibility import *
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
app = modal.App('lewam-semantic-teacher-feasibility')
volume = modal.Volume.from_name('lewam-rich-supervision-storage')
STORAGE = Path('/vol/lewam')
REMOTE = Path('/opt/teacher')
image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.8.0', 'torchvision==0.23.0', index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('transformers==5.20.2', 'sentence-transformers==6.2.0', 'Pillow==12.0.0',
                 'h5py==3.15.1', 'hdf5plugin==6.0.0')
    .env({'PYTHONPATH': str(REMOTE), 'HF_HUB_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
          'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1'})
    .add_local_file(ROOT/'lewam/__init__.py', str(REMOTE/'lewam/__init__.py'))
    .add_local_dir(ROOT/'lewam/rich_supervision', str(REMOTE/'lewam/rich_supervision'))
    .add_local_file(ROOT/'scripts/rich/teacher_feasibility.py', str(REMOTE/'scripts/rich/teacher_feasibility.py'))
    .add_local_file(ROOT/'experiments/rich_supervision/TEACHER_FEASIBILITY_RUN.md', str(REMOTE/'experiments/rich_supervision/TEACHER_FEASIBILITY_RUN.md')))

def execute(label, limit):
    root = output_root(STORAGE)
    with (root/f'started_{label}.json').open('x') as handle:
        json.dump(dict(created_at=utc_now(), stage=label), handle)
    volume.commit()
    tick = time.monotonic()
    try:
        result = subprocess.run([sys.executable, str(REMOTE/'scripts/rich/teacher_feasibility.py'),
            '--storage', str(STORAGE), '--stage', label], timeout=limit, capture_output=True, text=True)
        (root/f'{label}.log').write_text(result.stdout+'\n'+result.stderr)
        if result.returncode:
            raise RuntimeError(f'{label} exited {result.returncode}; see preserved log')
        status, error = 'passed', None
    except Exception as exc:
        status, error = 'failed', f'{type(exc).__name__}: {exc}'
        if isinstance(exc, subprocess.TimeoutExpired):
            (root/f'{label}.log').write_bytes((exc.stdout or b'')+b'\n'+(exc.stderr or b''))
    seconds = time.monotonic()-tick
    atomic_json(root/f'stage_{label}.json', dict(status=status, error=error, seconds=seconds,
        resource_proxy_usd_not_invoice=seconds*(.00085992 if label=='smoke' else .00007),
        exclusions='Startup/build/storage/egress'))
    volume.commit()
    return dict(status=status, error=error)

@app.function(image=image, cpu=(4,4), memory=(16384,16384), volumes={str(STORAGE):volume},
    timeout=660, startup_timeout=600, retries=0, max_containers=1, single_use_containers=True, scaledown_window=2)
def prepare():
    return execute('prepare', 600)

@app.function(image=image, gpu='L40S', cpu=(8,8), memory=(49152,49152), volumes={str(STORAGE):volume},
    timeout=1260, startup_timeout=600, retries=0, max_containers=1, single_use_containers=True, scaledown_window=2)
def smoke():
    return execute('smoke', 1200)

@app.function(image=image, cpu=(1,1), memory=(1024,1024), volumes={str(STORAGE):volume},
    timeout=40000, retries=0, max_containers=1, single_use_containers=True, scaledown_window=2)
def controller():
    root = output_root(STORAGE)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'started_controller.json').open('x') as handle:
        json.dump(dict(created_at=utc_now()),handle)
    volume.commit()
    tick = time.monotonic()
    calls = []
    status, error = 'failed', None
    try:
        call = prepare.spawn()
        calls.append(dict(stage='prepare', call_id=call.object_id))
        atomic_json(root/'calls.json', calls); volume.commit()
        try:
            result = call.get(timeout=1260)
        except Exception:
            call.cancel(terminate_containers=True)
            raise
        assert result['status']=='passed', result
        # No GPU is requested by the teacher until the fixed scoring controller
        # has completed every stage. A failed score gate defers this smoke.
        score = STORAGE/'results/rich_supervision/modal'/SCORE_RUN_ID/'controller_summary.json'
        while True:
            volume.reload()
            if score.exists():
                assert json.loads(score.read_text())['status']=='passed', 'Scoring prerequisite did not pass'
                break
            if time.monotonic()-tick > 37000:
                raise TimeoutError('Bounded prerequisite wait expired')
            atomic_json(root/'progress.json', dict(phase='waiting_for_square_scoring_gpu_to_finish', updated_at=utc_now()))
            volume.commit(); time.sleep(30)
        time.sleep(5)  # preceding single-use GPU container has scaled down
        call = smoke.spawn()
        calls.append(dict(stage='smoke', call_id=call.object_id))
        atomic_json(root/'calls.json', calls); volume.commit()
        try:
            result = call.get(timeout=1860)
        except Exception:
            call.cancel(terminate_containers=True)
            raise
        assert result['status']=='passed', result
        status = 'technical_smoke_passed_semantic_quality_pending'
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    volume.reload()
    atomic_json(root/'controller_summary.json', dict(status=status, error=error, calls=calls,
        seconds=time.monotonic()-tick, policy_updates=0, test_access=False,
        semantic_quality_gate='pending_human_gold', full_cache=False, cd_fits=False,
        no_extra_ml_queued=True, resource_proxy_controller_usd_not_invoice=(time.monotonic()-tick)*.00001532))
    volume.commit()
    return dict(status=status, error=error)

@app.local_entrypoint()
def main():
    ev = ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    checked = verify_source_snapshot(ROOT, ROOT/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
    # The local checkout has long-standing project artifact exclusions in its
    # .gitignore. Remote native LeWAM containers verify all54 original files;
    # this isolated teacher image imports no native simulator/model code.
    assert checked['status']=='passed' or checked['errors']==['Source content changed: .gitignore'], checked
    committed_ignore = subprocess.check_output(['git','show','HEAD:.gitignore'],cwd=ROOT)
    assert (ROOT/'.gitignore').read_bytes()==committed_ignore, 'Uncommitted ignorefile change'
    atomic_json(ev/'host_source_verification.json', dict(status='passed_with_disclosed_checkout_ignorefile_adaptation',
        original_check=checked, runtime_source_unchanged=True,
        local_gitignore_sha256=file_sha256(ROOT/'.gitignore'),
        adaptation_origin='Existing project artifact exclusions committed before this milestone; original manifest unchanged'))
    source = ev/'launch_source/source'
    source.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), ROOT/'scripts/rich/teacher_feasibility.py',
             ROOT/'lewam/rich_supervision/teacher_feasibility.py', ROOT/'lewam/rich_supervision/teacher_cache.py',
             ROOT/'experiments/rich_supervision/TEACHER_FEASIBILITY_RUN.md']
    for path in paths:
        target = source/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path,target)
    atomic_json(ev/'launch_source/manifest.json', dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files={str(path.relative_to(ROOT)):file_sha256(path) for path in paths}))
    cached = Path('/home/hero/.cache/huggingface/hub/models--google--embeddinggemma-2/snapshots')/REVISION
    assert file_sha256(cached/'model.safetensors')==WEIGHTS_SHA256
    files = {str(path.relative_to(cached)):file_sha256(path) for path in cached.rglob('*') if path.is_file()}
    atomic_json(ev/'model_upload.json', dict(revision=REVISION, files=files, weights_sha256=WEIGHTS_SHA256,
        source='Existing local HF cache; weight SHA256 equals pinned HF LFS SHA256; credentials excluded'))
    with volume.batch_upload(force=False) as batch:
        for name in files:
            batch.put_file((cached/name).resolve(), str(model_root(Path('/'))/name))
        batch.put_file(ev/'model_upload.json', str(model_root(Path('/'))/'upload_manifest.json'))
    call = controller.spawn()
    receipt = dict(created_at=utc_now(), app_id=app.app_id, call_id=call.object_id)
    atomic_json(ev/'call_study.json', receipt)
    print(json.dumps(receipt), flush=True)
