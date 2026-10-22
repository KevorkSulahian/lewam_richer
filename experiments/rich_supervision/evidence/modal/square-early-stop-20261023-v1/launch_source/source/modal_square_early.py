"""Bounded validation-only comparison of retained Square pass30 models."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import image,volume,STORAGE,REMOTE,ROOT
import modal
from lewam.rich_supervision.square_early import RUN_ID,output_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged

app=modal.App('lewam-square-early-stop')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
image=image.add_local_file(ROOT/'experiments/rich_supervision/SQUARE_EARLY_RUN.md',str(REMOTE/'experiments/rich_supervision/SQUARE_EARLY_RUN.md'))
image=image.add_local_dir(ROOT/'tests/rich_supervision',str(REMOTE/'tests/rich_supervision'))

@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
              timeout=1950,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def stage(label):
    root=output_root(STORAGE);root.mkdir(parents=True,exist_ok=True)
    with (root/f'started_{label}.json').open('x') as f:json.dump(dict(created_at=utc_now(),label=label),f)
    volume.commit();tick=time.monotonic()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/f'protected_{label}.json',protected);assert protected['status']=='passed'
        if label=='audit':script='audit_square_early.py';args=[];limit=600
        else:
            parts=label.split('_');assert len(parts)==3 and parts[0]=='eval' and parts[1] in ('vanilla','location') and parts[2] in ('70007','170007')
            script='evaluate_square_early.py';args=['--arm',parts[1],'--flow-seed',parts[2]];limit=1800
        result=run_logged([sys.executable,'scripts/rich/'+script,'--storage',str(STORAGE),*args],root=REMOTE,output=root,name=label,timeout=limit,commit=volume.commit)
        assert result['status']=='passed',result
        status='passed';error=None
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    seconds=time.monotonic()-tick
    atomic_json(root/f'compute_{label}.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*.00085992,exclusions='Startup/build/storage/egress'))
    atomic_json(root/f'stage_{label}.json',dict(status=status,error=error,seconds=seconds));volume.commit()
    return dict(status=status,error=error)

@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=8400,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller():
    root=output_root(STORAGE);root.mkdir(parents=True,exist_ok=True);tick=time.monotonic();deadline=tick+8300
    with (root/'started_controller.json').open('x') as f:json.dump(dict(created_at=utc_now(),new_training_updates=0,test_access=False),f)
    calls=[];status='running';volume.commit()
    for label,limit in [('audit',600),*[(f'eval_{arm}_{seed}',1800) for seed in (70007,170007) for arm in ('vanilla','location')]]:
        spent=sum(json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in root.glob('compute_*.json'))
        if spent+limit*.00085992>7.8 or deadline-time.monotonic()<limit+120:status='reservation_bound';break
        call=stage.spawn(label);calls.append(dict(label=label,call_id=call.object_id,created_at=utc_now()))
        atomic_json(root/'controller_calls.json',calls);volume.commit()
        try:result=call.get(timeout=limit+120)
        except Exception as exc:
            call.cancel(terminate_containers=True);calls[-1]['error']=f'{type(exc).__name__}: {exc}';status='failed';break
        volume.reload();calls[-1]['status']=result['status']
        if result['status']!='passed':status='failed';break
    else:status='passed'
    seconds=time.monotonic()-tick
    atomic_json(root/'controller_calls.json',calls)
    atomic_json(root/'controller_summary.json',dict(status=status,calls=calls,seconds=seconds,new_training_updates=0,test_access=False,no_extra_ml_queued=True))
    atomic_json(root/'compute_controller.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*(.0000131+2*.00000222)))
    volume.commit();return dict(status=status)

@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;snapshot=ev/'launch_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'modal_lewam.py',ROOT/'experiments/rich_supervision/SQUARE_EARLY_RUN.md',
        *sorted((ROOT/'scripts/rich').glob('*square_early*')),ROOT/'lewam/rich_supervision/square_early.py',
        *[ROOT/name for name in ('scripts/rich/evaluate_square.py','lewam/rich_supervision/square_training.py','lewam/rich_supervision/square_policy.py','lewam/rich_supervision/square_runtime.py','scripts/rich/square_viewer.html','scripts/rich/verify_square_viewer.mjs')]]
    files={}
    for path in paths:
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target);files[str(path.relative_to(ROOT))]=file_sha256(path)
    atomic_json(snapshot/'source_manifest.json',dict(files=files,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    call=controller.spawn();receipt=dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id)
    atomic_json(ev/'call_study.json',receipt);print(json.dumps(receipt),flush=True)
