"""Finish saved results only: verify, report, browser-check, archive and push."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rich import complete_square_score as score
from scripts.rich import finish_teacher_feasibility as teacher
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
CLOUD='score-teacher-cloud-20261023-v1'
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/CLOUD
ART=ROOT.parent/'artifacts/cloud_readback'
def read(p):return json.loads(p.read_text())
def run(*args):return subprocess.run(list(map(str,args)),cwd=ROOT,check=True)
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def state(phase,**fields):
    atomic_json(ART/'status.json',dict(phase=phase,updated_at=utc_now(),**fields))
    print(phase,flush=True)

def stop_exact_apps():
    receipts=[score.EV/'call_study.json',score.EV/'call_resume.json',teacher.EV/'call_study.json',
        teacher.EV/'call_resume.json',teacher.EV/'local_supervisor_pre_gpu_failure.json',EV/'call_study.json',EV/'teacher_deployment.json']
    ids=list(dict.fromkeys(read(p)['app_id'] for p in receipts if p.exists()))
    query='''import asyncio,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 client=await _Client.from_env()
 r=await client.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=sys.argv[1]))
 print(api_pb2.AppState.Name(r.lifecycle.app_state))
asyncio.run(main())
'''
    states={}
    for app in ids:
        def lifecycle():return subprocess.check_output([sys.executable,'-c',query,app],text=True,timeout=30).strip()
        current=lifecycle()
        if current!='APP_STATE_STOPPED':run(sys.executable,'-m','modal','app','stop',app,'--yes');current=lifecycle()
        assert current=='APP_STATE_STOPPED';states[app]=current
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True,timeout=30))
    own=[r for r in containers if r['app_id'] in ids];assert not own
    result=dict(status='passed',checked_at=utc_now(),apps=states,active_project_containers=own,
        scope='Exact scoring/teacher continuation apps only; prior viewers and RLM untouched')
    for ev in (EV,score.EV,teacher.EV):atomic_json(ev/'shutdown.json',result)

def browser():
    state('starting_inference_viewer')
    with (ART/'server.log').open('ab') as log:
        subprocess.Popen([sys.executable,'scripts/rich/serve_inference.py','--directory',str(score.VIEWER),'--port','4190'],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(30):
        try:
            with urllib.request.urlopen('http://127.0.0.1:4190/data.json',timeout=2) as r:assert r.read()==(score.VIEWER/'data.json').read_bytes()
            break
        except OSError:time.sleep(1)
    else:raise RuntimeError('Viewer failed to start')
    with (ART/'browser.log').open('ab') as log:
        chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox',
            '--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=9231',
            '--user-data-dir='+str(ART/f'chrome_profile_{os.getpid()}'),'about:blank'],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for _ in range(30):
            try:urllib.request.urlopen('http://127.0.0.1:9231/json/version',timeout=2).close();break
            except OSError:time.sleep(1)
        else:raise RuntimeError('Dedicated Chrome failed to start')
        state('checking_browser_playback');run('/home/hero/.local/bin/node','scripts/rich/verify_square_viewer.mjs',score.VIEWER,'http://127.0.0.1:4190/')
    finally:chrome.terminate();chrome.wait(timeout=20)
    qa=read(score.VIEWER/'browser_validation.json')
    assert qa['status']=='passed' and len(qa['methods'])==20 and len(qa['episodes'])==30
    assert qa['mobile']['width']==qa['mobile']['scrollWidth']==390
    atomic_json(score.EV/'browser_validation.json',qa)

def main():
    import modal
    ART.mkdir(parents=True,exist_ok=True)
    lock=(ART/'finalization.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    v=modal.Volume.from_name('lewam-rich-supervision-storage');prefix=f'/results/rich_supervision/modal/{CLOUD}/'
    state('checking_saved_completion')
    for name in ('controller_summary.json','controller_heartbeat.json','report_summary.json'):
        (EV/name).write_bytes(b''.join(v.read_file(prefix+name)))
    assert read(EV/'controller_summary.json')['status']=='ml_finished_report_gate_failed'
    assert 'figures/square_score_success.png' in read(EV/'report_summary.json')['error']
    summary=json.loads(b''.join(v.read_file(teacher.PREFIX+'/controller_summary.json')))
    assert summary['status']=='technical_smoke_passed_semantic_quality_pending'
    state('synchronizing_score_evidence');score.synchronize(v)
    assert read(score.EV/'controller_summary.json')['status']=='passed'
    state('verifying_exact_app_shutdown');stop_exact_apps()
    state('verifying_all_score_recordings');score.analyze(v)
    state('building_score_charts');score.report()
    state('verifying_teacher_crops_and_vectors');assert teacher.reconcile(v,summary)
    state('building_teacher_charts');teacher.report(True)
    browser()
    (EXP/'SQUARE_SCORE_STATUS.md').write_text('# Square checkpoint and feedback comparisons\n\nStatus: COMPLETE. All480 new validation episodes and120 reused references are reconciled;600 recordings available in the browser-checked viewer. No ML calls remain queued.\n\nRead [visual results](SQUARE_SCORE_REPORT.md). Exact app shutdown and artifact readback passed. No new fit, TEST rerun or automatic promotion.\n')
    (EXP/'TEACHER_FEASIBILITY_STATUS.md').write_text('# Semantic teacher feasibility\n\nStatus: TECHNICAL SMOKE COMPLETE; semantic quality remains pending. All96 source-aligned images,768D frozen vectors, same-runtime repeat checks and cache readback passed.\n\nRead [visual report](TEACHER_FEASIBILITY_REPORT.md). No calls remain queued; exact app shutdown verified. Human gold, full cache, native student projection-head integration and C/D pilots remain pending.\n')
    p=EXP/'IMPLEMENTATION_STATUS.md';s=p.read_text().replace('Not implemented/run; cached teacher metadata is not inference evidence',
        '96-image technical inference/cache smoke passed; semantic quality, full cache, native student head and C/D pilots pending');p.write_text(s)
    p=ROOT/'AGENTS.md';s=p.read_text();anchor='# Project collaboration preferences\n';p.write_text(s.replace(anchor,anchor+'\n- COMPLETED: `square-score-20261023-v1` all480 declared new validation rollouts plus120 reused references; `teacher-image-smoke-20261023-v1` all96-image frozen technical/cache smoke. Read `SQUARE_SCORE_REPORT.md` and `TEACHER_FEASIBILITY_REPORT.md`. All seven exact score/teacher apps stopped, zero own containers; browser QA and artifact readback complete. Cloud report folder failure preserved and repaired with CPU-only saved-result readback; no ML stage retried. No calls remain queued. Never relaunch completed stages. Original core semantic-quality/human-gold/C-D/final12-fit gates remain pending; no TEST rerun or RLM changes. Historical ACTIVE notes below are superseded.\n',1))
    atomic_json(EV/'local_report_repair.json',dict(status='passed',completed_at=utc_now(),
        preserved_failure='report_summary.json',repair='Create report figure directories before saving; regenerate from saved artifacts only',
        source_results_reverified=True,no_ml_submitted=True,browser_qa='passed',exact_apps_stopped=True))
    state('archiving_and_readback')
    figure_names=[*read(score.EV/'report_build.json')['figures'],*read(teacher.EV/'report_build.json')['figures']]
    docs=[ROOT/'AGENTS.md',EXP/'SQUARE_SCORE_STATUS.md',EXP/'SQUARE_SCORE_REPORT.md',EXP/'TEACHER_FEASIBILITY_STATUS.md',
        EXP/'TEACHER_FEASIBILITY_REPORT.md',EXP/'IMPLEMENTATION_STATUS.md']
    sources=[Path(__file__),ROOT/'scripts/rich/complete_square_score.py',ROOT/'scripts/rich/finish_teacher_feasibility.py',ROOT/'modal_score_cloud.py']
    files=[*docs,*sources,*score.EV.rglob('*'),*teacher.EV.rglob('*'),*EV.rglob('*'),*[EXP/'figures'/n for n in figure_names]]
    archive=f'/artifacts/cloud/{CLOUD}/final-readback-v1'
    pairs=[(p,archive+'/report/'+str(p.relative_to(ROOT))) for p in files if p.is_file() and p.suffix not in {'.pyc','.mp4','.npz'} and p.name!='artifact_verification.json']
    pairs.extend((p,archive+'/viewer/'+str(p.relative_to(score.VIEWER))) for p in score.VIEWER.rglob('*') if p.is_file())
    pairs.extend((p,archive+'/teacher_run/'+str(p.relative_to(teacher.ART/'run'))) for p in (teacher.ART/'run').rglob('*') if p.is_file())
    pairs=list(dict.fromkeys(pairs))
    with v.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def verify(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in v.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return dict(volume_path=remote,sha256=digest.hexdigest(),bytes=size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,pairs))
    atomic_json(EV/'artifact_verification.json',dict(status='passed',files=verified,new_rollouts=480,reused_rollouts=120,teacher_images=96))
    with v.batch_upload(force=True) as batch:batch.put_file(EV/'artifact_verification.json',archive+'/artifact_verification.json')
    assert b''.join(v.read_file(archive+'/artifact_verification.json'))==(EV/'artifact_verification.json').read_bytes()
    state('publishing_to_github')
    assert not git('diff','--cached','--name-only'),'Preserve unrelated staged changes'
    run('git','add',*[str(p.relative_to(ROOT)) for p in [*docs,*sources,score.EV,teacher.EV,EV,*[EXP/'figures'/n for n in figure_names]]])
    run('git','diff','--cached','--check');run('git','commit','-m','Complete480 fixed evaluations and frozen teacher smoke with verified visual reports and shutdown')
    run('git','push','origin','HEAD:main');commit=git('rev-parse','HEAD');assert git('ls-remote','origin','refs/heads/main').split()[0]==commit
    receipt=dict(status='complete',completed_at=utc_now(),commit=commit,commit_url=f'https://github.com/KevorkSulahian/lewam_richer/commit/{commit}',
        new_evaluations=480,reused_reference_evaluations=120,teacher_images=96,all_exact_apps_stopped=True)
    atomic_json(ART/'completion.json',receipt)
    with v.batch_upload(force=True) as batch:batch.put_file(ART/'completion.json',archive+'/completion.json')
    assert b''.join(v.read_file(archive+'/completion.json'))==(ART/'completion.json').read_bytes()
    state('complete',**receipt)

if __name__=='__main__':
    try:main()
    except Exception as exc:state('failed',error=f'{type(exc).__name__}: {exc}');raise
