"""Bounded, isolated Square-from-scratch engineering and matched training calls."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import image,volume,STORAGE,REMOTE,ROOT
import modal
from lewam.rich_supervision.square import RUN_ID,output_root,primary_protocol
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged

app=modal.App('lewam-square-specialist')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
image=image.add_local_file(ROOT/'experiments/rich_supervision/SQUARE_RUN.md',str(REMOTE/'experiments/rich_supervision/SQUARE_RUN.md'))
image=image.add_local_dir(ROOT/'tests/rich_supervision',str(REMOTE/'tests/rich_supervision'))


def execute(label,script,arguments,limit):
    root=output_root(STORAGE);root.mkdir(parents=True,exist_ok=True)
    with (root/f'started_{label}.json').open('x') as f:json.dump(dict(created_at=utc_now(),label=label,protocol=primary_protocol()),f)
    volume.commit();tick=time.monotonic()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/f'protected_{label}.json',protected);assert protected['status']=='passed'
        result=run_logged([sys.executable,script,'--storage',str(STORAGE),*arguments],root=REMOTE,output=root,name=label,timeout=limit,commit=volume.commit)
        assert result['status']=='passed',result
        status='passed';error=None
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    seconds=time.monotonic()-tick
    atomic_json(root/f'compute_{label}.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*.00085992,exclusions='Build/startup/storage/egress'))
    atomic_json(root/f'stage_{label}.json',dict(status=status,error=error,seconds=seconds));volume.commit()
    return dict(status=status,error=error)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
              timeout=5700,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def prepare():return execute('preparation','scripts/rich/prepare_square.py',[],5400)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
              timeout=660,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def diagnose():return execute('restoration_diagnosis','scripts/rich/diagnose_square.py',[],600)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
              timeout=5700,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def prepare_v2():return execute('preparation_v2','scripts/rich/prepare_square.py',[],5400)


@app.local_entrypoint()
def main(phase:str='prepare'):
    if phase not in ('prepare','prepare_fixed','diagnose','prepare_v2'):raise ValueError('Unknown executable preparation stage')
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;snapshot=ev/f'{phase}_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'modal_lewam.py',ROOT/'experiments/rich_supervision/SQUARE_RUN.md',
           *sorted((ROOT/'scripts/rich').glob('*square*')),*sorted((ROOT/'lewam/rich_supervision').glob('square*')),
           ROOT/'tests/rich_supervision/test_square.py']
    files={}
    for path in paths:
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        files[str(path.relative_to(ROOT))]=file_sha256(path)
    atomic_json(snapshot/'source_manifest.json',dict(files=files,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip()))
    function={'prepare':prepare,'prepare_fixed':prepare,'diagnose':diagnose,'prepare_v2':prepare_v2}[phase]
    call=function.spawn();receipt=dict(created_at=utc_now(),phase=phase,app_id=app.app_id,call_id=call.object_id)
    atomic_json(ev/f'call_{phase}.json',receipt);print(json.dumps(receipt),flush=True)
