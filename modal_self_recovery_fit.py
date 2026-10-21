"""Gated paired fits followed by six fixed controlled native evaluations."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.self_recovery import RUN_ID,FLOW_SEEDS
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged,evidence_bundle,extract_evidence
ROOT=Path(__file__).resolve().parent
if not (ROOT/'pyproject.toml').exists():ROOT=REMOTE
app=modal.App('lewam-self-recovery-fit')
image=(base_image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
    .add_local_dir(ROOT/'tests/rich_supervision',str(REMOTE/'tests/rich_supervision')))


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    timeout=1800,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def stage(label):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    if label not in ['fit',*[f'{arm}_{seed}' for arm in ('frozen','ordinary','recovery') for seed in FLOW_SEEDS]]:
        raise ValueError('Undeclared stage')
    tick=time.monotonic();root=STORAGE/'results/rich_supervision/modal'/RUN_ID/'self_recovery_fit'
    root.mkdir(parents=True,exist_ok=True)
    with (root/f'started_{label}.json').open('x') as handle:json.dump(dict(created_at=utc_now(),container_id=os.environ.get('MODAL_TASK_ID')),handle)
    volume.commit()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/f'protected_{label}.json',protected);assert protected['status']=='passed'
        manifest=REMOTE/'experiments/rich_supervision/SELF_RECOVERY_FIT.json'
        if label=='fit':
            tests=run_logged([sys.executable,'-m','pytest','tests/rich_supervision/test_self_recovery.py',
                'tests/rich_supervision/test_self_recovery_policy.py','tests/rich_supervision/test_recovery_fitting.py',
                'tests/rich_supervision/test_recovery_fitting_torch.py','-q',f'--junitxml={root}/tests.xml'],
                root=REMOTE,output=root,name='tests',timeout=60,commit=volume.commit)
            assert tests['status']=='passed'
            command=[sys.executable,'scripts/rich/train_self_recovery.py','--storage',str(STORAGE),
                '--output',str(root/'training'),'--manifest',str(manifest)]
        else:
            registry=json.loads((root/'training/checkpoints.json').read_text())
            # Evaluator uses an immutable registry at the stage root.
            if not (root/'checkpoints.json').exists():atomic_json(root/'checkpoints.json',registry)
            arm,seed=label.rsplit('_',1)
            command=[sys.executable,'scripts/rich/evaluate_self_recovery.py','--snapshot',arm,
                '--flow-seed',seed,'--output',str(root/'evaluations'/label)]
        result=run_logged(command,root=REMOTE,output=root,name=label,timeout=1650 if label=='fit' else 1140,commit=volume.commit)
        assert result['status']=='passed'
        summary=json.loads((root/'training/summary.json' if label=='fit' else root/'evaluations'/label/'outcome.json').read_text())
    except Exception as exc:summary=dict(status='failed',error=f'{type(exc).__name__}: {exc}')
    seconds=time.monotonic()-tick
    atomic_json(root/f'summary_{label}.json',summary)
    atomic_json(root/f'compute_{label}.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*.00085992,
        rate_usd_per_second=.00085992,exclusions='Build/startup/storage/egress'))
    volume.commit();return dict(summary=summary,bundle=evidence_bundle(root))


@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    snapshot=ev/'fit_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'experiments/rich_supervision/SELF_RECOVERY_FIT.json',
        ROOT/'experiments/rich_supervision/SELF_RECOVERY_FIT_RUN.md',*sorted((ROOT/'scripts/rich').glob('*.py')),
        *sorted((ROOT/'lewam/rich_supervision').glob('*.py')),*sorted((ROOT/'tests/rich_supervision').glob('*.py'))]
    hashes={}
    for path in paths:
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);hashes[str(path.relative_to(ROOT))]=file_sha256(path)
    atomic_json(snapshot/'source_manifest.json',hashes)
    call=controller.spawn()
    atomic_json(ev/'call_fit_controller.json',dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id))
    print(json.dumps(dict(status='controller_submitted',app_id=app.app_id,call_id=call.object_id)),flush=True)


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},
    timeout=10800,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller():
    tick=time.monotonic();root=STORAGE/'results/rich_supervision/modal'/RUN_ID/'self_recovery_fit'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'started_controller.json').open('x') as handle:json.dump(dict(created_at=utc_now()),handle)
    volume.commit();calls=[];status='running'
    for label in ['fit',*[f'{arm}_{seed}' for arm in ('frozen','ordinary','recovery') for seed in FLOW_SEEDS]]:
        call=stage.spawn(label)
        calls.append(dict(stage=label,created_at=utc_now(),call_id=call.object_id))
        atomic_json(root/'controller_calls.json',calls);volume.commit()
        try:result=call.get(timeout=1850)
        except Exception as exc:
            status='failed';calls[-1]['error']=f'{type(exc).__name__}: {exc}';break
        print(json.dumps(dict(stage=label,status=result['summary']['status'],successes=result['summary'].get('successes'))),flush=True)
        calls[-1]['status']=result['summary']['status']
        # Child owns its evidence; reload before publishing controller receipts.
        volume.reload()
        if result['summary']['status']!='passed':status='failed';break
    else:status='passed'
    seconds=time.monotonic()-tick
    atomic_json(root/'controller_calls.json',calls)
    atomic_json(root/'controller_summary.json',dict(status=status,calls=calls,seconds=seconds))
    atomic_json(root/'compute_controller.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*(.0000131+2*.00000222),
        exclusions='Build/startup/storage/egress'))
    volume.commit();return dict(status=status)
