"""Single-use, bounded full-pass pilot with preparation gates and native evaluation."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.recovery_location import RUN_ID,FLOW_SEEDS,ARMS
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged,evidence_bundle
ROOT=Path(__file__).resolve().parent
if not (ROOT/'pyproject.toml').exists():ROOT=REMOTE
app=modal.App('lewam-recovery-location-fullpass')
image=(base_image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
    .add_local_dir(ROOT/'tests/rich_supervision',str(REMOTE/'tests/rich_supervision')))
LABELS=['prepare',*ARMS,*[f'{arm}_{seed}' for arm in ARMS for seed in FLOW_SEEDS]]


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    timeout=7350,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def stage(label):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    assert label in LABELS;tick=time.monotonic();root=STORAGE/'results/rich_supervision/modal'/RUN_ID/'recovery_location'
    root.mkdir(parents=True,exist_ok=True)
    with (root/f'started_{label}.json').open('x') as f:json.dump(dict(created_at=utc_now(),container_id=os.environ.get('MODAL_TASK_ID')),f)
    volume.commit();summary={}
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/f'protected_{label}.json',protected);assert protected['status']=='passed'
        if label=='prepare':
            tests=run_logged([sys.executable,'-m','pytest','tests/rich_supervision/test_recovery_location.py',
                'tests/rich_supervision/test_recovery_location_torch.py','tests/rich_supervision/test_recovery_fitting_torch.py',
                'tests/rich_supervision/test_staged.py','-q',f'--junitxml={root}/tests.xml'],root=REMOTE,output=root,name='tests',timeout=120,commit=volume.commit)
            assert tests['status']=='passed'
        if label in ('prepare',*ARMS):
            dest=root/('prepared' if label=='prepare' else label)
            command=[sys.executable,'scripts/rich/train_recovery_location.py','--stage',label,'--storage',str(STORAGE),'--output',str(dest)]
            endpoint=dest/'summary.json'
        else:
            arm,seed=label.rsplit('_',1);command=[sys.executable,'scripts/rich/evaluate_recovery_location.py','--snapshot',arm,
                '--flow-seed',seed,'--output',str(root/'evaluations'/label)];endpoint=root/'evaluations'/label/'outcome.json'
        limit=1080 if label=='prepare' else 1140 if '_' in label else 7140
        result=run_logged(command,root=REMOTE,output=root,name=label,timeout=limit,commit=volume.commit)
        assert result['status']=='passed';summary=json.loads(endpoint.read_text())
    except Exception as exc:summary=dict(status='failed',error=f'{type(exc).__name__}: {exc}')
    seconds=time.monotonic()-tick;atomic_json(root/f'summary_{label}.json',summary)
    atomic_json(root/f'compute_{label}.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*.00085992,
        rate_usd_per_second=.00085992,exclusions='Build/startup/storage/egress'))
    volume.commit();return summary


@app.function(image=image,cpu=(4,4),memory=(8192,8192),volumes={str(STORAGE):volume},
    timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def verify_weights():
    import numpy as np
    import torch
    from lewam.rich_supervision.recovery_location import trainable,pass_order,check_coverage
    from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256
    from lewam.rich_supervision.reproducibility import state_hash
    tick=time.monotonic();torch.set_num_threads(4)
    root=STORAGE/'results/rich_supervision/modal'/RUN_ID/'recovery_location'
    with (root/'started_verify.json').open('x') as f:json.dump(dict(created_at=utc_now()),f)
    source=STORAGE/'checkpoints'/SOURCE_POLICY;assert file_sha256(source/'lewam_best.pt')==SOURCE_SHA256
    initial=torch.load(source/'lewam_best.pt',map_location='cpu',weights_only=True)
    entries={arm:json.loads((root/arm/'summary.json').read_text()) for arm in ARMS}
    assert entries['recovery']['order_hashes']==entries['combined']['order_hashes']
    assert entries['recovery']['initial_head_state_sha256']==entries['combined']['initial_head_state_sha256']
    assert json.loads((root/'recovery/history.json').read_text())[0]==json.loads((root/'combined/history.json').read_text())[0]
    outcomes={}
    for arm,entry in entries.items():
        path=STORAGE/'checkpoints'/entry['policy'];assert file_sha256(path/'lewam_best.pt')==entry['sha256']
        assert (path/'lewam_config.json').read_bytes()==(source/'lewam_config.json').read_bytes()
        final=torch.load(path/'lewam_best.pt',map_location='cpu',weights_only=True);assert set(final)==set(initial)
        changed=[n for n,v in initial.items() if not torch.equal(v,final[n])]
        assert all(trainable(n) for n in changed) and any(n.startswith('encoder.trunk.7.') for n in changed) and any('action' in n for n in changed)
        assert all(torch.isfinite(v).all() for v in final.values())
        exposure=np.load(root/arm/'exposures.npy');assert check_coverage(exposure,10)['total_presentations']==586230
        gradients=json.loads((root/arm/'gradients.json').read_text());assert len(gradients)==9160
        for step,row in enumerate(gradients,1):
            assert row['step']==step and np.isfinite([row[k] for k in ('base','anchor','location','gradient_norm','head_gradient_norm')]).all()
            if arm=='combined':
                assert row['caps']['weight']>0
                for group in ('encoder','projector'):assert 0<row['caps'][group]['weighted_ratio']<=.100001
            else:assert row['caps']['policy_gradient_contribution']==0
        assert entry['order_hashes']==[__import__('hashlib').sha256(pass_order(len(exposure),epoch).astype('<i8').tobytes()).hexdigest() for epoch in range(10)]
        outcomes[arm]=dict(checkpoint_sha256=entry['sha256'],changed_names=changed,config_bytes_exact=True,coverage=check_coverage(exposure,10),gradient_records=len(gradients),gradient_stream_sha256=file_sha256(root/arm/'gradients.json'))
    # Independently reconstruct every normalized action target and every temporal window.
    import h5py
    import hdf5plugin
    from lewam.rich_supervision.recovery_location import action_windows
    prepared=root/'prepared';prep=json.loads((prepared/'summary.json').read_text());episodes=json.loads((prepared/'episodes.json').read_text())
    target=np.load(prepared/'targets.npz')['actions'];config=json.loads((source/'lewam_config.json').read_text())
    mean=np.asarray(config['action_mean'],np.float32);std=np.asarray(config['action_std'],np.float32)
    split=json.loads((STORAGE/'q/q-prepare-20261019-v4/split.json').read_text());inventory={r['episode_id']:r for r in split['episodes']}
    trace_hashes=dict(prep['recovery_trace_hashes'])
    with h5py.File(STORAGE/'datasets/toolhang.h5','r') as h:
        for e in episodes:
            if e['partition']=='recovery':
                trace=STORAGE/'results/rich_supervision/modal/self-recovery-20261021-v1/self_recovery_v2/feasibility'/f"{e['identity']}.npz"
                assert file_sha256(trace)==trace_hashes[e['identity']]
                with np.load(trace) as data:raw=data['actions'][4:]
            else:
                row=inventory[e['identity']];assert e['identity'] in split['partitions'][e['partition']]
                raw=np.asarray(h['action'][row['offset']:row['offset']+row['length']-1])
            start=e['image_offset'];assert np.array_equal(target[start:start+len(raw)],(raw.astype(np.float32)-mean)/std)
    expected=action_windows([e for e in episodes if e['partition']!='validation'])
    with np.load(prepared/'windows.npz') as windows:
        for key in windows.files:assert np.array_equal(windows[key],expected[key])
    receipt=dict(status='passed',outcomes=outcomes,every_action_target_exact=True,every_temporal_window_exact=True,
        shared_order_and_initial_validation_exact=True,test_evaluated=False,seconds=time.monotonic()-tick)
    receipt['resource_proxy_usd_not_invoice']=receipt['seconds']*(4*.0000131+8*.00000222)
    atomic_json(root/'runtime_verification.json',receipt);volume.commit();return receipt


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},
    timeout=21600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller():
    tick=time.monotonic();root=STORAGE/'results/rich_supervision/modal'/RUN_ID/'recovery_location';root.mkdir(parents=True,exist_ok=True)
    with (root/'started_controller.json').open('x') as f:json.dump(dict(created_at=utc_now()),f)
    volume.commit();calls=[];status='running'
    for label in ['prepare',*ARMS,'verify',*[f'{arm}_{seed}' for arm in ARMS for seed in FLOW_SEEDS]]:
        call=verify_weights.spawn() if label=='verify' else stage.spawn(label)
        calls.append(dict(stage=label,created_at=utc_now(),call_id=call.object_id));atomic_json(root/'controller_calls.json',calls);volume.commit()
        try:result=call.get(timeout=7400 if label in ARMS else 1500)
        except Exception as exc:status='failed';calls[-1]['error']=f'{type(exc).__name__}: {exc}';break
        volume.reload();calls[-1]['status']=result['status']
        print(json.dumps(dict(stage=label,status=result['status'],successes=result.get('successes'))),flush=True)
        if result['status']!='passed':status='failed';break
        if label=='combined':
            atomic_json(root/'checkpoints.json',dict(run_id=RUN_ID,candidates={arm:json.loads((root/arm/'summary.json').read_text()) for arm in ARMS}));volume.commit()
    else:status='passed'
    seconds=time.monotonic()-tick;atomic_json(root/'controller_calls.json',calls);atomic_json(root/'controller_summary.json',dict(status=status,calls=calls,seconds=seconds))
    atomic_json(root/'compute_controller.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*(.0000131+2*.00000222),exclusions='Build/startup/storage/egress'))
    volume.commit();return dict(status=status)


@app.local_entrypoint()
def main():
    import subprocess
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;snapshot=ev/'pilot_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'modal_lewam.py',ROOT/'experiments/rich_supervision/RECOVERY_LOCATION_RUN.md',ROOT/'experiments/rich_supervision/SELF_RECOVERY_FIT.json',
        *sorted((ROOT/'scripts/rich').glob('*.*')),*sorted((ROOT/'lewam/rich_supervision').glob('*.py')),*sorted((ROOT/'tests/rich_supervision').glob('*.py'))]
    hashes={}
    for path in paths:
        if path.suffix not in {'.py','.html','.mjs','.json','.md'}:continue
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target);hashes[str(path.relative_to(ROOT))]=file_sha256(path)
    atomic_json(snapshot/'source_manifest.json',dict(files=hashes,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    call=controller.spawn();atomic_json(ev/'call_controller.json',dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id))
    print(json.dumps(dict(status='submitted',app_id=app.app_id,call_id=call.object_id)),flush=True)
