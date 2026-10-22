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


def execute(label,script,arguments,limit,*,cpu_only=False):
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
    rate=(4*.0000131+16*.00000222) if cpu_only else .00085992
    atomic_json(root/f'compute_{label}.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*rate,exclusions='Build/startup/storage/egress'))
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


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
              timeout=1050,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def preflight():
    root=output_root(STORAGE)
    assert json.loads((root/'preparation_v2/summary.json').read_text())['status']=='passed'
    tests=run_logged([sys.executable,'-m','pytest','tests/rich_supervision/test_square.py','tests/rich_supervision/test_q_splits.py',
        '-q',f'--junitxml={root}/preflight_tests.xml'],root=REMOTE,output=root,name='preflight_tests',timeout=60,commit=volume.commit)
    assert tests['status']=='passed'
    return execute('preflight','scripts/rich/preflight_square.py',[],900)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
              timeout=29000,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def gpu_stage(label):
    parts=label.split('_')
    if label=='policy_smoke':return execute(label,'scripts/rich/smoke_square_policy.py',[],300)
    if parts[0]=='fit' and len(parts)==2 and parts[1] in ('vanilla','location'):
        return execute(label,'scripts/rich/train_square.py',['--arm',parts[1]],28800)
    if parts[0]=='eval' and len(parts)==4 and parts[1] in ('vanilla','location') and parts[2] in ('validation','test') and parts[3] in ('70007','170007'):
        return execute(label,'scripts/rich/evaluate_square.py',['--arm',parts[1],'--partition',parts[2],'--flow-seed',parts[3]],1800)
    raise ValueError('Undeclared Square stage')


@app.function(image=image,cpu=(4,4),memory=(16384,16384),volumes={str(STORAGE):volume},
              timeout=660,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def weights():return execute('weights','scripts/rich/verify_square.py',[],600,cpu_only=True)


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},
              timeout=86400,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller():
    root=output_root(STORAGE);tick=time.monotonic();deadline=tick+85800
    assert json.loads((root/'preparation_v2/summary.json').read_text())['status']=='passed'
    pre=json.loads((root/'preflight/summary.json').read_text());assert pre['status']=='passed'
    assert pre['projected_full120_pass_seconds_per_fit']<28800 and pre['projected_pair_total_resource_proxy_usd_not_invoice']<80
    with (root/'started_controller.json').open('x') as f:json.dump(dict(created_at=utc_now(),protocol=primary_protocol()),f)
    stages=[('policy_smoke',300),('fit_vanilla',28800),('fit_location',28800),('weights',600)]
    stages += [(f'eval_{arm}_{partition}_{noise}',1800) for partition in ('validation','test') for noise in (70007,170007) for arm in ('vanilla','location')]
    calls=[];status='running';volume.commit()
    for label,limit in stages:
        remaining=deadline-time.monotonic()
        spent=sum(json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in root.glob('compute_*.json'))
        rate=(4*.0000131+16*.00000222) if label=='weights' else .00085992
        if remaining<limit+180 or spent+limit*rate>79:status='reservation_bound';break
        call=weights.spawn() if label=='weights' else gpu_stage.spawn(label)
        calls.append(dict(label=label,call_id=call.object_id,created_at=utc_now()))
        atomic_json(root/'controller_calls.json',calls);volume.commit()
        try:result=call.get(timeout=min(limit+180,remaining))
        except Exception as exc:
            call.cancel(terminate_containers=True);status='failed';calls[-1]['error']=f'{type(exc).__name__}: {exc}';break
        volume.reload();calls[-1]['status']=result['status'];print(json.dumps(dict(label=label,**result)),flush=True)
        if result['status']!='passed':status='failed';break
    else:status='passed'
    seconds=time.monotonic()-tick
    atomic_json(root/'controller_calls.json',calls)
    atomic_json(root/'controller_summary.json',dict(status=status,calls=calls,seconds=seconds,no_extra_ml_queued=True))
    atomic_json(root/'compute_controller.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*(.0000131+2*.00000222),exclusions='Build/startup/storage/egress'))
    volume.commit();return dict(status=status)


@app.local_entrypoint()
def main(phase:str='prepare'):
    if phase not in ('prepare','prepare_fixed','diagnose','prepare_v2','preflight','study'):raise ValueError('Unknown executable stage')
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;snapshot=ev/f'{phase}_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'modal_lewam.py',ROOT/'experiments/rich_supervision/SQUARE_RUN.md',
           *sorted((ROOT/'scripts/rich').glob('*square*')),*sorted((ROOT/'lewam/rich_supervision').glob('square*')),
           ROOT/'tests/rich_supervision/test_square.py']
    files={}
    for path in paths:
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        files[str(path.relative_to(ROOT))]=file_sha256(path)
    atomic_json(snapshot/'source_manifest.json',dict(files=files,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip()))
    function={'prepare':prepare,'prepare_fixed':prepare,'diagnose':diagnose,'prepare_v2':prepare_v2,'preflight':preflight,'study':controller}[phase]
    call=function.spawn();receipt=dict(created_at=utc_now(),phase=phase,app_id=app.app_id,call_id=call.object_id)
    atomic_json(ev/f'call_{phase}.json',receipt);print(json.dumps(receipt),flush=True)
