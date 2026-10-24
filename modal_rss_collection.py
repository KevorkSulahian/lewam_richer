"""One bounded paired-source collection; human review and fits stay gated."""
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

app=modal.App('lewam-rss-paired-collection')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
image=image.add_local_file(ROOT/'experiments/rich_supervision/RSS_COLLECTION_RUN.md',str(REMOTE/'experiments/rich_supervision/RSS_COLLECTION_RUN.md'))


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    timeout=10860,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def collect(provenance,budget):
    out=output_root(STORAGE)/'collection-v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'started.json').open('x') as handle:
        json.dump(dict(owner=modal.current_function_call_id(),created_at=utc_now(),provenance=provenance,budget=budget),handle,indent=2)
    volume.commit();tick=time.monotonic();error=None
    try:
        checked=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(out/'protected_source.json',checked);assert checked['status']=='passed'
        for name,sha in provenance['sources'].items():
            if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha,name
        result=run_logged([sys.executable,'scripts/rich/collect_rss_corrections.py','--storage',str(STORAGE)],
            root=REMOTE,output=out,name='execution',timeout=10800,commit=volume.commit)
        assert result['status']=='passed',result
        gate=json.loads((out/'gate.json').read_text())
        status='passed' if gate['passed'] else 'source_gate_failed'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    record=dict(status=status,error=error,seconds=time.monotonic()-tick,completed_at=utc_now(),
        maximum_reserved_usd=resource_bound(10860,gpu=True),training_submitted=False,human_review='pending',test_access=False)
    atomic_json(out/'status.json',record);volume.commit();return record


@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    assert json.loads((ev/'qualification-v1/gate.json').read_text())['passed']
    budget=json.loads((ev/'budget.json').read_text())
    assert budget['entries']['collection-v1']['maximum_usd']>=resource_bound(10860,gpu=True)
    names=['modal_rss_collection.py','scripts/rich/collect_rss_corrections.py','scripts/rich/qualify_rss_corrections.py',
        'lewam/rich_supervision/rss_corrections.py','lewam/rich_supervision/square_corrections.py',
        'experiments/rich_supervision/RSS_COLLECTION_RUN.md']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names})
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    claim=claim_submission(ledger,'collection-v1',lambda:collect.spawn(provenance,budget),time.time,11460)
    receipt=dict(app_id=app.app_id,call_id=claim['call_id'],created_at=utc_now(),**provenance)
    path=ev/'call_collection_v1.json'
    if path.exists():assert json.loads(path.read_text())['call_id']==claim['call_id']
    else:atomic_json(path,receipt)
    print(json.dumps(receipt,indent=2),flush=True)
