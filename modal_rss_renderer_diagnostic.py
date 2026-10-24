"""Bounded GPU-host initialization diagnostic without policy inference or updates."""
import json,os,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.rss_study import RUN_ID,output_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission
app=modal.App('lewam-rss-renderer-diagnostic')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=900,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def diagnostic(provenance):
    import numpy as np
    root=output_root(STORAGE);out=root/'evaluation-repair-v1';out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'started.json',dict(provenance=provenance,owner=modal.current_function_call_id(),started_at=utc_now()));volume.commit()
    try:
        assert verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')['status']=='passed'
        for name,sha in provenance['sources'].items():
            if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha
        for backend in ('egl','osmesa'):
            os.environ['MUJOCO_GL']=backend;os.environ['PYOPENGL_PLATFORM']=backend
            result=run_logged([sys.executable,'scripts/rich/diagnose_rss_renderer.py','--storage',str(STORAGE),'--backend',backend],root=REMOTE,output=out,name=backend,timeout=360,commit=volume.commit)
            assert result['status']=='passed',result
        gpu=json.loads((out/'osmesa/summary.json').read_text());assert gpu['status']=='passed' and gpu['cases']==80
        comparison={}
        for partition in ('development','confirmation'):
            left=np.load(out/'osmesa'/(partition+'_initial_rgb.npy'));right=np.load(out/'egl'/(partition+'_initial_rgb.npy'))
            delta=np.abs(left.astype(float)-right.astype(float));comparison[partition]=dict(rgb_mae=float(delta.mean()),rgb_max=float(delta.max()),changed_channels=int((delta>0).sum()))
        record=dict(status='passed',required_backend='osmesa',cases=80,comparison=comparison,
            evaluation_manifest_sha256=gpu['evaluation_manifest_sha256'],osmesa_summary_sha256=file_sha256(out/'osmesa/summary.json'),
            mean_render_seconds=gpu['mean_render_seconds'],policy_inference_calls=0,optimizer_updates=0,completed_at=utc_now())
    except Exception as exc:record=dict(status='failed',error=f'{type(exc).__name__}: {exc}',policy_inference_calls=0,optimizer_updates=0,completed_at=utc_now())
    atomic_json(out/'summary.json',record);volume.commit();return record


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=900,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def native_reference(provenance):
    os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
    root=output_root(STORAGE);out=root/'evaluation-repair-v1/native-renderer-v1';out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'started.json',dict(provenance=provenance,owner=modal.current_function_call_id(),started_at=utc_now()));volume.commit()
    try:
        assert verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')['status']=='passed'
        for name,sha in provenance['sources'].items():
            if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha
        result=run_logged([sys.executable,'scripts/rich/freeze_rss_native_renderer.py','--storage',str(STORAGE)],root=REMOTE,output=out,name='freeze',timeout=840,commit=volume.commit)
        assert result['status']=='passed',result
        manifest=json.loads((out/'manifest.json').read_text());assert manifest['status']=='passed' and manifest['cases']==80
        record=dict(status='passed',required_backend='egl',cases=80,evaluation_manifest_sha256=manifest['evaluation_manifest_sha256'],
            renderer_manifest_sha256=file_sha256(out/'manifest.json'),original_fresh_files_unchanged=True,
            independent_runtime_cases=len(manifest['independent_runtime_verification']),policy_inference_calls=0,optimizer_updates=0,completed_at=utc_now())
    except Exception as exc:record=dict(status='failed',error=f'{type(exc).__name__}: {exc}',policy_inference_calls=0,optimizer_updates=0,completed_at=utc_now())
    atomic_json(out/'summary.json',record);volume.commit();return record


@app.local_entrypoint()
def main(native_egl:bool=False):
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    budget=json.loads((ev/'budget.json').read_text());assert 'evaluation-runtime-repair-v1' in budget['entries']
    names=['modal_rss_renderer_diagnostic.py','scripts/rich/diagnose_rss_renderer.py','scripts/rich/freeze_rss_native_renderer.py','lewam/rich_supervision/square_runtime.py','lewam/rich_supervision/rss_fitting.py']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names})
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    if native_egl:
        assert 'native-egl-reference-v1' in budget['entries']
        claim=claim_submission(ledger,'renderer-native-egl-v1',lambda:native_reference.spawn(provenance),time.time,1500)
    else:
        claim=claim_submission(ledger,'renderer-diagnostic-v1',lambda:diagnostic.spawn(provenance),time.time,1500)
    receipt=dict(app_id=app.app_id,call_id=claim['call_id'],created_at=utc_now(),**provenance)
    path=ev/('call_renderer_native_v1.json' if native_egl else 'call_renderer_diagnostic_v1.json');assert not path.exists();atomic_json(path,receipt);print(json.dumps(receipt,indent=2),flush=True)
