"""Single predeclared ordinary control matching the reference's inter-op setting."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged, evidence_bundle, extract_evidence
from lewam.rich_supervision.baseline import episode_successes

ROOT = Path(__file__).resolve().parent
if not (ROOT / 'pyproject.toml').exists(): ROOT = REMOTE
app = modal.App('lewam-ordinary-thread-control')
image = (base_image.add_local_file(ROOT / 'modal_lewam.py','/root/modal_lewam.py')
    .add_local_dir(ROOT / 'tests/rich_supervision','/root/lewam/tests/rich_supervision'))
RUN = 'matched-evaluation-20261020-v1'


@app.function(image=image, env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, gpu='L40S',
    cpu=(8,8), memory=(98304,98304), volumes={str(STORAGE):volume}, timeout=1200,
    startup_timeout=600, retries=0, max_containers=1, single_use_containers=True, scaledown_window=2)
def run():
    start = time.monotonic()
    output = STORAGE / 'results/rich_supervision/modal' / RUN / 'matched_evaluation'
    stage = output / 'ordinary_thread4'
    if stage.exists() or (output / 'started_ordinary_thread4.json').exists(): raise ValueError('Single-use control')
    previous = json.loads((output / 'ordinary/outcome.json').read_text())
    assert previous['hardware']['torch_interop_threads'] == 8
    atomic_json(output / 'started_ordinary_thread4.json', {'created_at':utc_now(),
        'container_id':os.environ.get('MODAL_TASK_ID'),'training':False,'test_evaluated':False,
        'reason':'Predeclared settings-compliance control: 4 inter-op threads like frozen/staged; retain original 8-thread result.'})
    volume.commit()
    try:
        protected = verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(output / 'protected_source_ordinary_thread4.json',protected)
        assert protected['status']=='passed'
        tests = run_logged([sys.executable,'-m','pytest','tests/rich_supervision/test_replay.py',
            'tests/rich_supervision/test_matched.py','-q',f'--junitxml={output}/tests_ordinary_thread4.xml'],
            root=REMOTE,output=output,name='tests_ordinary_thread4',timeout=45,commit=volume.commit)
        assert tests['status']=='passed'
        child = run_logged([sys.executable,'scripts/rich/diagnose_replay.py','--variant','native','--repeat','0',
            '--arm','ordinary','--interop-threads','4','--full-trajectory','--output',str(stage)],
            root=REMOTE,output=output,name='evaluation_ordinary_thread4',timeout=780,commit=volume.commit)
        assert child['status']=='passed'
        outcome = json.loads((stage/'outcome.json').read_text())
        assert outcome['hardware']['torch_interop_threads']==4
        native = list(Path(outcome['native_video_dir']).glob('*_results.txt'));assert len(native)==1
        flags = episode_successes(native[0].read_text(),expected_count=20)
        assert flags==outcome['full_result']['episode_successes']
        shutil.copyfile(native[0],stage/'native_results.txt')
        child = run_logged([sys.executable,'scripts/rich/reconstruct_stages.py','--trace-dir',str(stage),
            '--output',str(output/'stages_ordinary_thread4')],root=REMOTE,output=output,
            name='stages_ordinary_thread4',timeout=150,commit=volume.commit)
        assert child['status']=='passed'
        summary={'status':'passed','arm':'ordinary_thread4','successes':sum(flags),'episode_successes':flags,
            'training':False,'test_evaluated':False}
    except Exception as exc:
        summary={'status':'failed','error':f'{type(exc).__name__}: {exc}','training':False,'test_evaluated':False}
    atomic_json(output/'summary_ordinary_thread4.json',summary)
    elapsed=time.monotonic()-start
    atomic_json(output/'compute_ordinary_thread4.json',{'kind':'requested_function_resource_proxy_not_invoice',
        'seconds':elapsed,'estimated_usd':elapsed*.00085992,'usd_per_second_previously_recorded':.00085992,
        'exclusions':'Build/startup/storage/egress; RLM resources and ledgers untouched.'})
    volume.commit()
    return {'summary':summary,'bundle':evidence_bundle(output)}


@app.local_entrypoint()
def main():
    dest=ROOT/'experiments/rich_supervision/evidence/modal'/RUN
    source=dest/'thread_control';source.mkdir(exist_ok=False)
    hashes={}
    for name in ['modal_thread_control.py','scripts/rich/diagnose_replay.py','scripts/rich/reconstruct_stages.py',
                 'experiments/rich_supervision/MATCHED_EVALUATION_RUN.md']:
        path=ROOT/name;target=source/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);hashes[name]=file_sha256(path)
    atomic_json(source/'source_manifest.json',hashes)
    call=run.spawn()
    atomic_json(dest/'call_ordinary_thread4.json',{'created_at':utc_now(),'app_id':app.app_id,'call_id':call.object_id})
    print(json.dumps({'app_id':app.app_id,'call_id':call.object_id}),flush=True)
    result=call.get(timeout=1300)
    extract_evidence(result['bundle'],dest/'matched_evaluation')
    print(json.dumps(result['summary'],indent=2),flush=True)
    if result['summary']['status']!='passed': raise RuntimeError('Control failed; no retry')
    atomic_json(source/'completed.json',result['summary'])
