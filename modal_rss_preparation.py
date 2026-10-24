"""Durable CPU audit and review packaging after the owned collection call."""
import json
import os
import subprocess
import sys
import time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT, REMOTE, STORAGE, image, volume
import modal
from lewam.rich_supervision.rss_study import RUN_ID, output_root, resource_bound
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission

app=modal.App('lewam-rss-source-audit')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
image=image.add_local_file(ROOT/'experiments/rich_supervision/RSS_PREPARATION_RUN.md',str(REMOTE/'experiments/rich_supervision/RSS_PREPARATION_RUN.md'))


@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},
    timeout=2400,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def prepare(provenance):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    out=output_root(STORAGE)/'preparation-v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'started.json').open('x') as handle:json.dump(dict(created_at=utc_now(),owner=modal.current_function_call_id(),provenance=provenance),handle,indent=2)
    volume.commit();tick=time.monotonic();error=None
    try:
        check=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(out/'protected_source.json',check);assert check['status']=='passed'
        for name,sha in provenance['sources'].items():
            if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha,name
        result=run_logged([sys.executable,'scripts/rich/prepare_rss_corrections.py','--storage',str(STORAGE)],
            root=REMOTE,output=out,name='execution',timeout=2340,commit=volume.commit)
        assert result['status']=='passed',result
        manifest=json.loads((out/'manifest.json').read_text());status=manifest['status']
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    result=dict(status=status,error=error,seconds=time.monotonic()-tick,completed_at=utc_now(),
        gpu_requested=False,human_review='pending',training_submitted=False,test_access=False)
    atomic_json(out/'status.json',result);volume.commit();return result


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},
    timeout=14520,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller(collection_call,provenance,budget):
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    owner=modal.current_function_call_id();ledger.put('preparation_owner',owner,skip_if_exists=True)
    assert ledger.get('preparation_owner')==owner,'Another controller owns source preparation'
    out=output_root(STORAGE)/'preparation-controller-v1';out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'started.json',dict(owner=owner,collection_call=collection_call,provenance=provenance,budget=budget,created_at=utc_now()));volume.commit()
    error=None
    try:
        result=modal.FunctionCall.from_id(collection_call).get(timeout=11500)
        assert result['status'] in ('passed','source_gate_failed'),result
        volume.reload()
        claim=claim_submission(ledger,'preparation-v1',lambda:prepare.spawn(provenance),time.time,3000)
        result=modal.FunctionCall.from_id(claim['call_id']).get(timeout=max(1,claim['deadline']-time.time()))
        status='ready_for_human_review' if result['status']=='passed' else result['status']
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    record=dict(status=status,error=error,completed_at=utc_now(),collection_call=collection_call,
        no_policy_fit_submitted=True,no_test_access=True,local_browser_and_readback='pending')
    atomic_json(out/'summary.json',record);volume.commit();return record


@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    collection=json.loads((ev/'call_collection_v1.json').read_text())
    budget=json.loads((ev/'budget.json').read_text());assert 'preparation-and-wait-v1' in budget['entries']
    names=['modal_rss_preparation.py','scripts/rich/prepare_rss_corrections.py','lewam/rich_supervision/rss_review.py',
        'scripts/rich/rss_review.html','experiments/rich_supervision/RSS_PREPARATION_RUN.md']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names})
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    claim=claim_submission(ledger,'preparation-controller-v1',lambda:controller.spawn(collection['call_id'],provenance,budget),time.time,15120)
    receipt=dict(app_id=app.app_id,call_id=claim['call_id'],collection_call=collection['call_id'],created_at=utc_now(),**provenance)
    path=ev/'call_preparation_controller_v1.json'
    if path.exists():assert json.loads(path.read_text())['call_id']==claim['call_id']
    else:atomic_json(path,receipt)
    print(json.dumps(receipt,indent=2),flush=True)
