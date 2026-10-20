"""Bounded improvement-study preparation and sequential native evaluations."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.improvements import RUN_ID,BLENDS,FITS
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged,evidence_bundle,extract_evidence
from lewam.rich_supervision.baseline import episode_successes

ROOT=Path(__file__).resolve().parent
if not (ROOT/'pyproject.toml').exists():ROOT=REMOTE
app=modal.App('lewam-three-improvements')
image=(base_image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
    .add_local_dir(ROOT/'tests/rich_supervision','/root/lewam/tests/rich_supervision'))
TESTS=['tests/rich_supervision/test_improvements.py','tests/rich_supervision/test_improvements_torch.py',
       'tests/rich_supervision/test_replay.py','tests/rich_supervision/test_matched.py']


def root_dir():return STORAGE/'results/rich_supervision/modal'/RUN_ID/'improvements'


def checked_sources(output,label):
    receipt=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
    atomic_json(output/f'protected_{label}.json',receipt)
    if receipt['status']!='passed':raise ValueError('Protected native source changed')


def cost(output,label,start,rate=.00085992):
    seconds=time.monotonic()-start
    atomic_json(output/f'compute_{label}.json',{'kind':'requested_function_resource_proxy_not_invoice',
        'seconds':seconds,'estimated_usd':seconds*rate,'rate_usd_per_second':rate,
        'exclusions':'Build/startup/storage/egress; RLM resources and ledgers untouched.'})


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    env={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},timeout=900,startup_timeout=600,retries=0,
    max_containers=1,single_use_containers=True,scaledown_window=2)
def prepare():
    start=time.monotonic();out=root_dir();out.mkdir(parents=True,exist_ok=True)
    marker=out/'prepare_started.json'
    if marker.exists():raise ValueError('Preparation is single-use')
    atomic_json(marker,{'created_at':utc_now(),'container_id':os.environ.get('MODAL_TASK_ID')});volume.commit()
    try:
        checked_sources(out,'prepare')
        test=run_logged([sys.executable,'-m','pytest',*TESTS,'-q',f'--junitxml={out}/tests.xml'],
            root=REMOTE,output=out,name='tests',timeout=120,commit=volume.commit)
        if test['status']!='passed':raise RuntimeError('Canonical tests failed')
        result=run_logged([sys.executable,'scripts/rich/build_blends.py','--storage',str(STORAGE)],
            root=REMOTE,output=out,name='build_blends',timeout=600,commit=volume.commit)
        if result['status']!='passed':raise RuntimeError('Blend construction failed')
        summary={'status':'passed','registry':json.loads((out/'checkpoints.json').read_text()),'training':False}
    except Exception as exc:summary={'status':'failed','error':f'{type(exc).__name__}: {exc}'}
    atomic_json(out/'prepare_summary.json',summary);cost(out,'prepare',start);volume.commit()
    return {'summary':summary,'bundle':evidence_bundle(out)}


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    env={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},timeout=1200,startup_timeout=600,retries=0,
    max_containers=1,single_use_containers=True,scaledown_window=2)
def evaluate(candidate:str):
    if candidate not in ('frozen','staged',*BLENDS,*FITS):raise ValueError('Undeclared candidate')
    start=time.monotonic();out=root_dir();out.mkdir(parents=True,exist_ok=True)
    stage=out/'evaluations'/candidate;marker=out/f'started_{candidate}.json'
    if marker.exists() or stage.exists():raise ValueError('Evaluation is single-use; no score retries')
    atomic_json(marker,{'created_at':utc_now(),'candidate':candidate,'container_id':os.environ.get('MODAL_TASK_ID'),
        'training':False,'test_evaluated':False});volume.commit()
    try:
        checked_sources(out,candidate)
        command=[sys.executable,'scripts/rich/diagnose_replay.py','--variant','native','--repeat','0',
            '--full-trajectory','--interop-threads','4','--output',str(stage)]
        command+=['--arm',candidate] if candidate in ('frozen','staged') else ['--candidate',candidate]
        result=run_logged(command,root=REMOTE,output=out,name=f'evaluate_{candidate}',timeout=780,commit=volume.commit)
        if result['status']!='passed':raise RuntimeError('Native evaluation failed')
        outcome=json.loads((stage/'outcome.json').read_text());native=list(Path(outcome['native_video_dir']).glob('*_results.txt'))
        if len(native)!=1:raise ValueError('Isolated native text missing')
        flags=episode_successes(native[0].read_text(),expected_count=20)
        if flags!=outcome['full_result']['episode_successes']:raise ValueError('Native outcome mismatch')
        assert outcome['hardware']['torch_interop_threads']==4 and outcome['hardware']['torch_threads']==8
        shutil.copyfile(native[0],stage/'native_results.txt')
        result=run_logged([sys.executable,'scripts/rich/reconstruct_stages.py','--trace-dir',str(stage),
            '--output',str(out/'stages'/candidate)],root=REMOTE,output=out,name=f'stages_{candidate}',timeout=150,commit=volume.commit)
        if result['status']!='passed':raise RuntimeError('Offline stage analysis failed; preserve valid evaluation')
        summary={'status':'passed','candidate':candidate,'successes':sum(flags),'episode_successes':flags,
            'checkpoint_sha256':outcome['checkpoint_sha256'],'training':False,'test_evaluated':False}
    except Exception as exc:summary={'status':'failed','candidate':candidate,'error':f'{type(exc).__name__}: {exc}'}
    atomic_json(out/f'summary_{candidate}.json',summary);cost(out,candidate,start);volume.commit()
    return {'summary':summary,'bundle':evidence_bundle(out)}


def snapshot(dest):
    dest.mkdir(parents=True,exist_ok=False);hashes={}
    paths=[Path(__file__),ROOT/'experiments/rich_supervision/IMPROVEMENT_STUDY_RUN.md',
        *sorted((ROOT/'scripts/rich').glob('*.py')),*sorted((ROOT/'lewam/rich_supervision').glob('*.py')),
        *sorted((ROOT/'tests/rich_supervision').glob('*.py'))]
    for path in paths:
        name=path.relative_to(ROOT);target=dest/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);hashes[str(name)]=file_sha256(path)
    atomic_json(dest/'source_manifest.json',hashes)


def invoke(function,arguments,label,dest,timeout=1300):
    call=function.spawn(*arguments)
    atomic_json(dest/f'call_{label}.json',{'created_at':utc_now(),'app_id':app.app_id,'call_id':call.object_id})
    print(json.dumps({'step':label,'app_id':app.app_id,'call_id':call.object_id}),flush=True)
    result=call.get(timeout=timeout);extract_evidence(result['bundle'],dest/'improvements')
    print(json.dumps({k:v for k,v in result['summary'].items() if k!='registry'},indent=2),flush=True)
    if result['summary']['status']!='passed':raise RuntimeError('Stage failed; dependent calls not submitted')


@app.local_entrypoint()
def main():
    dest=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;dest.mkdir(parents=True,exist_ok=True)
    snapshot(dest/'blends')
    invoke(prepare,(),'prepare',dest)
    for candidate in ['frozen','staged',*BLENDS]:invoke(evaluate,(candidate,),candidate,dest)
    atomic_json(dest/'blends_completed.json',{'status':'passed','evaluations':['frozen','staged',*BLENDS],
        'new_rollouts':100,'training':False,'test_evaluated':False})


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    env={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},timeout=900,startup_timeout=600,retries=0,
    max_containers=1,single_use_containers=True,scaledown_window=2)
def label_tasks():
    start=time.monotonic();out=root_dir();marker=out/'labels_started.json'
    if marker.exists():raise ValueError('Task-label preparation is single-use')
    atomic_json(marker,{'created_at':utc_now(),'test_labels':False});volume.commit()
    try:
        checked_sources(out,'labels')
        result=run_logged([sys.executable,'-m','pytest',*TESTS,'tests/rich_supervision/test_task_supervision.py',
            'tests/rich_supervision/test_staged.py',
            '-q',f'--junitxml={out}/training_tests.xml'],root=REMOTE,output=out,name='training_tests',timeout=120,commit=volume.commit)
        if result['status']!='passed':raise RuntimeError('Training tests failed')
        result=run_logged([sys.executable,'scripts/rich/prepare_task_labels.py','--storage',str(STORAGE),
            '--output',str(out/'task_labels')],root=REMOTE,output=out,name='task_labels',timeout=660,commit=volume.commit)
        if result['status']!='passed':raise RuntimeError('Task-label identity/support gate failed')
        manifest=json.loads((out/'task_labels/manifest.json').read_text())
        summary={'status':'passed','label_sha256':manifest['label_sha256'],
            'positive_counts':manifest['positive_counts'],'test_labels_generated':False}
    except Exception as exc:summary={'status':'failed','error':f'{type(exc).__name__}: {exc}'}
    atomic_json(out/'labels_summary.json',summary);cost(out,'labels',start);volume.commit()
    return {'summary':summary,'bundle':evidence_bundle(out)}


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    env={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},timeout=10800,startup_timeout=600,retries=0,
    max_containers=1,single_use_containers=True,scaledown_window=2)
def fit_policies():
    start=time.monotonic();out=root_dir();marker=out/'fit_started.json'
    if marker.exists():raise ValueError('Training is single-use')
    atomic_json(marker,{'created_at':utc_now(),'arms':FITS,'test_evaluated':False});volume.commit()
    try:
        checked_sources(out,'fit')
        result=run_logged([sys.executable,'scripts/rich/train_improvements.py','--storage',str(STORAGE),
            '--q-artifacts',str(STORAGE/'q/q-prepare-20261019-v4'),'--output',str(out/'training'),
            '--task-labels',str(out/'task_labels_v2'),
            '--run-id',RUN_ID],root=REMOTE,output=out,name='fit',timeout=9900,commit=volume.commit)
        if result['status']!='passed':raise RuntimeError('Matched training failed')
        summary=json.loads((out/'training/training_summary.json').read_text())
    except Exception as exc:summary={'status':'failed','error':f'{type(exc).__name__}: {exc}'}
    atomic_json(out/'fit_summary.json',summary);cost(out,'fit',start);volume.commit()
    return {'summary':summary,'bundle':evidence_bundle(out)}


@app.local_entrypoint()
def train():
    dest=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    if not json.loads((dest/'blends_completed.json').read_text()).get('status')=='passed':
        raise ValueError('Finish the five sequential blend/reference evaluations first')
    snapshot(dest/'training_source')
    invoke(label_tasks,(),'labels',dest)
    invoke(fit_policies,(),'fit',dest,timeout=11000)
    for candidate in FITS:invoke(evaluate,(candidate,),candidate,dest)
    atomic_json(dest/'training_completed.json',{'status':'passed','training_arms':FITS,
        'new_rollouts_this_stage':60,'total_new_rollouts':160,'test_evaluated':False})


@app.function(image=image,cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    env={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},timeout=600,startup_timeout=600,retries=0,
    max_containers=1,single_use_containers=True,scaledown_window=2)
def repair_labels():
    start=time.monotonic();out=root_dir();marker=out/'label_repair_started.json'
    if marker.exists():raise ValueError('Label repair is single-use')
    atomic_json(marker,{'created_at':utc_now(),'gpu':False,'new_target_values':False});volume.commit()
    try:
        checked_sources(out,'label_repair')
        result=run_logged([sys.executable,'-m','pytest',*TESTS,'tests/rich_supervision/test_task_supervision.py',
            'tests/rich_supervision/test_staged.py','-q',f'--junitxml={out}/repair_tests.xml'],
            root=REMOTE,output=out,name='repair_tests',timeout=120,commit=volume.commit)
        if result['status']!='passed':raise RuntimeError('Masked-label tests failed')
        result=run_logged([sys.executable,'scripts/rich/repair_task_labels.py','--storage',str(STORAGE)],
            root=REMOTE,output=out,name='label_repair',timeout=360,commit=volume.commit)
        if result['status']!='passed':raise RuntimeError('Recorded label repair failed')
        manifest=json.loads((out/'task_labels_v2/manifest.json').read_text())
        summary={'status':'passed','binary_loss_mask':manifest['binary_loss_mask'],
            'label_sha256':manifest['label_sha256'],'target_values_changed':False,'gpu':False}
    except Exception as exc:summary={'status':'failed','error':f'{type(exc).__name__}: {exc}'}
    atomic_json(out/'label_repair_summary.json',summary);cost(out,'label_repair',start,rate=.00031792);volume.commit()
    return {'summary':summary,'bundle':evidence_bundle(out)}


@app.local_entrypoint()
def repaired_train():
    dest=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    if json.loads((dest/'improvements/labels_summary.json').read_text())['status']!='failed':
        raise ValueError('Repair requires the preserved V1 support-gate failure')
    if (dest/'call_fit.json').exists():raise ValueError('No training retry is authorized by this label-only repair')
    snapshot(dest/'label_repair_source')
    invoke(repair_labels,(),'label_repair',dest)
    invoke(fit_policies,(),'fit',dest,timeout=11000)
    for candidate in FITS:invoke(evaluate,(candidate,),candidate,dest)
    atomic_json(dest/'training_completed.json',{'status':'passed','training_arms':FITS,
        'new_rollouts_this_stage':60,'total_new_rollouts':160,'test_evaluated':False,
        'repair':'Persistent target excluded from loss; V1 label values retained unchanged'})
