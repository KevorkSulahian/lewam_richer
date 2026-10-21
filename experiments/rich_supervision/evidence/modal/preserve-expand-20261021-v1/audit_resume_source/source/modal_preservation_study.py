"""Bounded preservation/data-expansion study on the dedicated LeWAM Volume."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
import modal
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.preservation_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
ROOT=Path(__file__).resolve().parent
if not (ROOT/'pyproject.toml').exists():ROOT=REMOTE
app=modal.App('lewam-preservation-expansion')
image=(base_image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
    .add_local_dir(ROOT/'tests/rich_supervision',str(REMOTE/'tests/rich_supervision')))


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    timeout=1200,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def audit(resume:bool=False):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';tick=time.monotonic()
    root=STORAGE/'results/rich_supervision/modal'/RUN_ID;root.mkdir(parents=True,exist_ok=True)
    with (root/('started_audit_resume.json' if resume else 'started_audit.json')).open('x') as f:json.dump(dict(created_at=utc_now(),container_id=os.environ.get('MODAL_TASK_ID')),f)
    volume.commit()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/('protected_audit_resume.json' if resume else 'protected_audit.json'),protected);assert protected['status']=='passed'
        tests=run_logged([sys.executable,'-m','pytest','tests/rich_supervision/test_preservation_study.py',
            'tests/rich_supervision/test_recovery_location.py','tests/rich_supervision/test_recovery_location_torch.py',
            'tests/rich_supervision/test_recovery_fitting_torch.py','tests/rich_supervision/test_staged.py','-q',f'--junitxml={root}/tests_audit_resume.xml' if resume else f'--junitxml={root}/tests.xml'],
            root=REMOTE,output=root,name='tests_audit_resume' if resume else 'tests',timeout=60,commit=volume.commit)
        assert tests['status']=='passed'
        result=run_logged([sys.executable,'scripts/rich/audit_preservation.py','--storage',str(STORAGE),'--output',str(root/'audit'),*(['--resume'] if resume else [])],
            root=REMOTE,output=root,name='audit_resume' if resume else 'audit',timeout=1080,commit=volume.commit);assert result['status']=='passed'
        summary=json.loads((root/'audit/summary.json').read_text())
    except Exception as exc:summary=dict(status='failed',error=f'{type(exc).__name__}: {exc}')
    atomic_json(root/('summary_audit_resume.json' if resume else 'summary_audit.json'),summary);seconds=time.monotonic()-tick
    atomic_json(root/('compute_audit_resume.json' if resume else 'compute_audit.json'),dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*.00085992,exclusions='Build/startup/storage/egress'))
    volume.commit();return summary


@app.local_entrypoint()
def main(phase:str='audit'):
    if phase not in ('audit','audit_resume'):raise ValueError('Only executable audit milestone is available')
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;snapshot=ev/f'{phase}_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'modal_lewam.py',ROOT/'experiments/rich_supervision/PRESERVATION_EXPANSION_RUN.md',
        ROOT/'scripts/rich/audit_preservation.py',*sorted((ROOT/'lewam/rich_supervision').glob('*.py')),
        *sorted((ROOT/'tests/rich_supervision').glob('*.py'))]
    hashes={}
    for path in paths:
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target);hashes[str(path.relative_to(ROOT))]=file_sha256(path)
    atomic_json(snapshot/'source_manifest.json',dict(files=hashes,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    call=audit.spawn(resume=phase=='audit_resume');atomic_json(ev/f'call_{phase}.json',dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id))
    print(json.dumps(dict(status='submitted',phase=phase,app_id=app.app_id,call_id=call.object_id)),flush=True)
