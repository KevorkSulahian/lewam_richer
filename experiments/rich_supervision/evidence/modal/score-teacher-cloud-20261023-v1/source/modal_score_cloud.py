"""Retain300 scored episodes; finish only six remaining cases on Modal itself."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
import modal
import modal_square_score as native
from lewam.rich_supervision.square_score import RUN_ID, SOURCE_RUN_ID, cases
from lewam.rich_supervision.cloud_queue import claim_submission
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now

ROOT=native.ROOT;STORAGE=native.STORAGE;volume=native.volume
CLOUD_ID='score-teacher-cloud-20261023-v1'
TEACHER_RUN='teacher-image-smoke-20261023-v1'
app=modal.App('lewam-score-teacher-cloud')
image=native.image.add_local_file(ROOT/'modal_square_score.py','/root/modal_square_score.py')
# These are small source/metadata receipts, never datasets or checkpoints.
report_image=(image.add_local_dir(ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID,
    str(native.REMOTE/'experiments/rich_supervision/evidence/modal'/RUN_ID))
    .add_local_dir(ROOT/'experiments/rich_supervision/evidence/modal'/TEACHER_RUN,
    str(native.REMOTE/'experiments/rich_supervision/evidence/modal'/TEACHER_RUN))
    .add_local_file(ROOT/'experiments/rich_supervision/evidence/modal'/SOURCE_RUN_ID/'comparison.json',
    str(native.REMOTE/'experiments/rich_supervision/evidence/modal'/SOURCE_RUN_ID/'comparison.json')))

@app.function(image=report_image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    timeout=1950,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def score_stage(label):
    return native.stage.local(label)

@app.function(image=report_image,cpu=(4,4),memory=(16384,16384),volumes={str(STORAGE):volume},
    timeout=3600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def build_reports():
    """CPU-only verification/figures/viewer archive, independent of the workspace."""
    from scripts.rich import complete_square_score as score
    from scripts.rich import finish_teacher_feasibility as teacher
    cloud=STORAGE/'results/rich_supervision/modal'/CLOUD_ID
    cloud.mkdir(parents=True,exist_ok=True);tick=time.monotonic()
    try:
        previous=json.loads(score.OLD.joinpath('comparison.json').read_text())
        for arm in ('vanilla','location'):
            for seed in (70007,170007):
                key=f'{arm}_validation_{seed}';reference=previous['outcomes'][key]
                source=STORAGE/'results/rich_supervision/modal'/SOURCE_RUN_ID/'evaluations'/key
                target=score.ROOT.parent/'artifacts/square/numeric'/key;target.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source/'noise_trace.json',target/'noise_trace.json')
                for record in reference['records']:
                    target=score.ROOT.parent/'artifacts/square/videos'/key/(record['episode_id']+'.mp4')
                    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/target.name,target)
        score.synchronize(volume);score.analyze(volume);score.report()
        teacher_root=STORAGE/'results/rich_supervision/modal'/TEACHER_RUN
        teacher_summary=json.loads((teacher_root/'controller_summary.json').read_text())
        passed=teacher.reconcile(volume,teacher_summary);teacher.report(passed)
        archive=STORAGE/'artifacts/cloud'/CLOUD_ID
        pairs=[]
        for path in [*score.EV.rglob('*'),*teacher.EV.rglob('*'),
            score.EXP/'SQUARE_SCORE_REPORT.md',teacher.EXP/'TEACHER_FEASIBILITY_REPORT.md',
            *[score.EXP/'figures'/name for name in json.loads((score.EV/'report_build.json').read_text())['figures']],
            *[teacher.EXP/'figures'/name for name in json.loads((teacher.EV/'report_build.json').read_text())['figures']]]:
            if path.is_file() and path.suffix not in {'.pyc','.mp4','.npz'}:
                pairs.append((path,archive/'report'/path.relative_to(score.ROOT)))
        pairs.extend((p,archive/'viewer'/p.relative_to(score.VIEWER)) for p in score.VIEWER.rglob('*') if p.is_file())
        pairs.extend((p,archive/'teacher_run'/p.relative_to(teacher.ART/'run')) for p in (teacher.ART/'run').rglob('*') if p.is_file())
        pairs=list(dict.fromkeys(pairs))
        for source,target in pairs:
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            assert file_sha256(source)==file_sha256(target)
        volume.commit()
        from concurrent.futures import ThreadPoolExecutor
        import hashlib
        def verify(pair):
            source,target=pair;digest=hashlib.sha256();size=0
            for chunk in volume.read_file('/'+str(target.relative_to(STORAGE))):digest.update(chunk);size+=len(chunk)
            assert digest.hexdigest()==file_sha256(source) and size==source.stat().st_size
            return dict(volume_path='/'+str(target.relative_to(STORAGE)),sha256=digest.hexdigest(),bytes=size)
        with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,pairs))
        atomic_json(cloud/'report_archive_verification.json',dict(status='passed',files=verified))
        status='verified_reports_archived_browser_and_git_publication_pending';error=None
    except Exception as exc:
        status='failed';error=f'{type(exc).__name__}: {exc}'
    atomic_json(cloud/'report_summary.json',dict(status=status,error=error,seconds=time.monotonic()-tick,
        no_ml_submitted=True,browser_qa='pending_local_readback',git_publication='pending_local_readback'))
    volume.commit();return dict(status=status,error=error)

@app.function(image=report_image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},
    timeout=18000,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller():
    root=STORAGE/'results/rich_supervision/modal'/RUN_ID
    cloud=STORAGE/'results/rich_supervision/modal'/CLOUD_ID;cloud.mkdir(parents=True,exist_ok=True)
    ledger=modal.Dict.from_name('lewam-'+CLOUD_ID,create_if_missing=True)
    owner=modal.current_function_call_id()
    ledger.put('owner',owner,skip_if_exists=True);assert ledger.get('owner')==owner,'Another controller owns this queue'
    ledger.put('deadline',time.time()+17400,skip_if_exists=True)
    atomic_json(cloud/'controller_heartbeat.json',dict(call_id=owner,updated_at=utc_now(),phase='reconciling'))
    volume.commit();status='failed';error=None
    try:
        volume.reload()
        calls=json.loads((root/'controller_calls.json').read_text())
        labels=['audit',*[r['case_id'] for r in cases()]]
        assert [r['label'] for r in calls]==labels[:len(calls)]
        assert json.loads((root/'checkpoint_verification.json').read_text())['status']=='passed'
        # Reconcile already completed calls, including one whose supervisor died
        # after the GPU had saved all30 outcomes. Never execute those again.
        for row in calls:
            path=root/f"stage_{row['label']}.json"
            if path.exists():
                assert json.loads(path.read_text())['status']=='passed','A failed scored stage cannot be retried'
                row['status']='passed'
        atomic_json(root/'controller_calls.json',calls);volume.commit()
        for label in labels[1:]:
            volume.reload();existing=next((r for r in calls if r['label']==label),None)
            if existing and existing.get('status')=='passed':continue
            if existing:
                record=dict(call_id=existing['call_id'],deadline=ledger.get('deadline'))
            else:
                key='score:'+label
                if ledger.get(key) is None:
                    assert not (root/f'started_{label}.json').exists(),'Unknown prior stage; never resubmit'
                spent=sum(json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in root.glob('compute_*.json'))
                assert spent+1800*.00085992+.7<27.3,'Original requested-function reservation exceeded'
                assert time.time()+1920<ledger.get('deadline'),'Cloud continuation wall bound reached'
                record=claim_submission(ledger,key,lambda:score_stage.spawn(label),time.time,1920)
                existing=dict(label=label,call_id=record['call_id'],created_at=utc_now());calls.append(existing)
                atomic_json(root/'controller_calls.json',calls);volume.commit()
            atomic_json(cloud/'controller_heartbeat.json',dict(call_id=owner,updated_at=utc_now(),phase='score',active_stage=label))
            volume.commit();call=modal.FunctionCall.from_id(record['call_id'])
            try:result=call.get(timeout=max(1,min(1920,record['deadline']-time.time())))
            except Exception:
                call.cancel(terminate_containers=True);raise
            volume.reload();assert result['status']=='passed',result
            existing['status']='passed';atomic_json(root/'controller_calls.json',calls);volume.commit()
        assert [r['label'] for r in calls]==labels and all(r['status']=='passed' for r in calls)
        atomic_json(root/'controller_summary.json',dict(status='passed',calls=calls,new_training_updates=0,test_access=False,
            no_extra_ml_queued=True,cloud_continuation=True,completed_or_scored_stages_retried=0,
            idle_workspace_interruption_excluded_from_new_controller_wall_bound=True))
        volume.commit()
        teacher=STORAGE/'results/rich_supervision/modal'/TEACHER_RUN
        teacher_calls=json.loads((teacher/'calls.json').read_text())
        assert json.loads((teacher/'stage_prepare.json').read_text())['status']=='passed'
        if not (teacher/'stage_smoke.json').exists():
            key='teacher:image_smoke'
            if ledger.get(key) is None:assert not (teacher/'started_smoke.json').exists(),'Unknown teacher submission'
            time.sleep(5)
            function=modal.Function.from_name('lewam-semantic-teacher-feasibility','smoke')
            record=claim_submission(ledger,key,lambda:function.spawn(),time.time,1860)
            if not any(r.get('call_id')==record['call_id'] for r in teacher_calls):
                teacher_calls.append(dict(stage='smoke',call_id=record['call_id']))
                atomic_json(teacher/'calls.json',teacher_calls);volume.commit()
            atomic_json(cloud/'controller_heartbeat.json',dict(call_id=owner,updated_at=utc_now(),phase='teacher_image_smoke'))
            volume.commit();call=modal.FunctionCall.from_id(record['call_id'])
            try:call.get(timeout=max(1,min(1860,record['deadline']-time.time())))
            except Exception:
                call.cancel(terminate_containers=True);raise
            volume.reload()
        teacher_stage=json.loads((teacher/'stage_smoke.json').read_text());teacher_passed=teacher_stage['status']=='passed'
        atomic_json(teacher/'controller_summary.json',dict(status='technical_smoke_passed_semantic_quality_pending' if teacher_passed else 'failed',
            error=teacher_stage.get('error'),calls=teacher_calls,policy_updates=0,test_access=False,full_cache=False,cd_fits=False,
            semantic_quality_gate='pending_human_gold',no_extra_ml_queued=True,cloud_continuation=True))
        volume.commit()
        key='cpu:reports'
        record=claim_submission(ledger,key,lambda:build_reports.spawn(),time.time,3720)
        atomic_json(cloud/'controller_heartbeat.json',dict(call_id=owner,updated_at=utc_now(),phase='cpu_reports',report_call_id=record['call_id']))
        volume.commit();result=modal.FunctionCall.from_id(record['call_id']).get(timeout=max(1,min(3720,record['deadline']-time.time())))
        volume.reload();status='ml_finished_reports_archived_publication_pending' if result['status'].startswith('verified_reports') else 'ml_finished_report_gate_failed'
        error=result.get('error')
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    atomic_json(cloud/'controller_summary.json',dict(status=status,error=error,completed_at=utc_now(),call_id=owner,
        no_extra_ml_queued=True,checkpoint_and_scored_protocol_unchanged=True))
    volume.commit();return dict(status=status,error=error)

@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/CLOUD_ID
    ev.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'lewam/rich_supervision/cloud_queue.py',ROOT/'modal_square_score.py',
        ROOT/'scripts/rich/complete_square_score.py',ROOT/'scripts/rich/finish_teacher_feasibility.py']
    for p in paths:
        target=ev/'source'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    atomic_json(ev/'manifest.json',dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files={str(p.relative_to(ROOT)):file_sha256(p) for p in paths}))
    call=controller.spawn();receipt=dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id,
        retained_scored_episodes=300,remaining_scored_episodes=180,local_process_required=False)
    atomic_json(ev/'call_study.json',receipt);print(json.dumps(receipt),flush=True)
