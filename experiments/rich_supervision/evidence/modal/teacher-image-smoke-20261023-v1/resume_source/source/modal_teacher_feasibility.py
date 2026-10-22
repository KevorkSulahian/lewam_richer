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

def resume_local():
    """Retain completed CPU preparation and supervise the one GPU call locally."""
    from datetime import datetime
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    artifact=ROOT.parent/'artifacts/teacher'
    prefix=f'/results/rich_supervision/modal/{RUN_ID}'
    original=json.loads((ev/'call_study.json').read_text())
    def read_remote(name):return json.loads(b''.join(volume.read_file(prefix+'/'+name)))
    def exists_remote(name):
        try:read_remote(name);return True
        except FileNotFoundError:return False
    def write_remote(name,value):
        path=artifact/'supervisor_receipts'/name;atomic_json(path,value)
        with volume.batch_upload(force=True) as batch:batch.put_file(path,prefix+'/'+name)
    assert read_remote('stage_prepare.json')['status']=='passed'
    assert read_remote('prepared.json')['status']=='passed'
    calls=read_remote('calls.json');assert len(calls)==1 and calls[0]['stage']=='prepare'
    assert modal.FunctionCall.from_id(calls[0]['call_id']).get(timeout=1)['status']=='passed'
    assert not exists_remote('started_smoke.json') and not exists_remote('controller_summary.json')
    # The old CPU controller is still only waiting. Stop it before taking
    # ownership so two supervisors can never submit the same image smoke.
    modal.FunctionCall.from_id(original['call_id']).cancel(terminate_containers=True)
    query="""import asyncio,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 client=await _Client.from_env()
 response=await client.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=sys.argv[1]))
 print(api_pb2.AppState.Name(response.lifecycle.app_state))
asyncio.run(main())
"""
    def lifecycle():return subprocess.check_output([sys.executable,'-c',query,original['app_id']],text=True,timeout=30).strip()
    if lifecycle()!='APP_STATE_STOPPED':
        subprocess.run([sys.executable,'-m','modal','app','stop',original['app_id'],'--yes'],check=True,timeout=30)
    assert lifecycle()=='APP_STATE_STOPPED'
    assert not exists_remote('started_smoke.json')
    source=ev/'resume_source/source';source.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'scripts/rich/teacher_feasibility.py',ROOT/'lewam/rich_supervision/teacher_feasibility.py',
           ROOT/'lewam/rich_supervision/teacher_cache.py',ROOT/'experiments/rich_supervision/TEACHER_FEASIBILITY_RUN.md']
    original_manifest=json.loads((ev/'launch_source/manifest.json').read_text())['files']
    for path in paths:
        name=str(path.relative_to(ROOT))
        if path!=Path(__file__):assert file_sha256(path)==original_manifest[name]
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    atomic_json(ev/'resume_source/manifest.json',dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files={str(p.relative_to(ROOT)):file_sha256(p) for p in paths}))
    receipt=dict(created_at=utc_now(),app_id=app.app_id,local_supervisor_pid=__import__('os').getpid(),
        original_app_id=original['app_id'],original_controller_cancelled=True,completed_cpu_preparation_retained=True,
        reason='Avoid waiting CPU-controller preemption after observed Square controller preemption; no ML retry',gpu_smokes_submitted=0)
    atomic_json(ev/'call_resume.json',receipt);write_remote('controller_resume.json',receipt)
    deadline=datetime.fromisoformat(original['created_at']).timestamp()+39000
    tick=time.monotonic();status='failed';error=None
    try:
        while True:
            assert time.time()<deadline-2000, 'Bounded prerequisite wait expired'
            try:score=json.loads(b''.join(volume.read_file(f'/results/rich_supervision/modal/{SCORE_RUN_ID}/controller_summary.json')))
            except FileNotFoundError:
                progress=dict(phase='waiting_for_square_scoring_gpu_to_finish',updated_at=utc_now(),local_supervisor=True)
                atomic_json(artifact/'supervisor_status.json',progress);time.sleep(30);continue
            assert score['status']=='passed', 'Square scoring prerequisite failed'
            break
        assert not exists_remote('started_smoke.json')
        call=smoke.spawn();calls.append(dict(stage='smoke',call_id=call.object_id));write_remote('calls.json',calls)
        atomic_json(artifact/'supervisor_status.json',dict(phase='image_smoke_running',call_id=call.object_id,updated_at=utc_now()))
        try:result=call.get(timeout=1860)
        except Exception:
            call.cancel(terminate_containers=True);raise
        assert result['status']=='passed',result
        status='technical_smoke_passed_semantic_quality_pending'
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    write_remote('controller_summary.json',dict(status=status,error=error,calls=calls,seconds=time.monotonic()-tick,
        policy_updates=0,test_access=False,semantic_quality_gate='pending_human_gold',full_cache=False,cd_fits=False,
        no_extra_ml_queued=True,local_supervisor=True,resource_proxy_controller_usd_not_invoice=0.,
        cancelled_remote_controller_seconds_incomplete_not_invoice=True))
    atomic_json(artifact/'supervisor_status.json',dict(phase=status,error=error,updated_at=utc_now()))
    print(json.dumps(dict(status=status,error=error)),flush=True)

@app.local_entrypoint()
def main(resume:bool=False):
    if resume:return resume_local()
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
