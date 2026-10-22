"""Bounded local completion worker for the validation-only checkpoint/feedback trial."""
from pathlib import Path
import json,os,subprocess,sys,time,urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rich.complete_square_score import *

def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def run(*args):return subprocess.run(list(map(str,args)),cwd=ROOT,check=True)
def state(phase,**fields):atomic_json(ART/'automation_status.json',dict(phase=phase,updated_at=utc_now(),**fields))

def main():
    import modal,aiohttp
    ART.mkdir(parents=True,exist_ok=True)
    head=git('rev-parse','HEAD')
    with (ART/'automation_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),created_at=utc_now(),git_head=head),f)
    guarded=[ROOT/'AGENTS.md',EXP/'SQUARE_SCORE_RUN.md',EXP/'SQUARE_SCORE_STATUS.md',ROOT/'modal_square_score.py',
        *list((ROOT/'scripts/rich').glob('*square_score*')),ROOT/'lewam/rich_supervision/square_score.py',ROOT/'lewam/rich_supervision/square_score_policy.py']
    hashes={str(p):file_sha256(p) for p in guarded};atomic_json(ART/'automation_guard.json',dict(git_head=head,files=hashes))
    v=modal.Volume.from_name('lewam-rich-supervision-storage');deadline=time.monotonic()+43200
    while True:
        if (ART/'AUTOMATION_STOP').exists():state('stopped_by_user_sentinel');return
        if time.monotonic()>deadline:raise TimeoutError('Bounded12-hour completion wait expired')
        try:
            try:summary=json.loads(b''.join(v.read_file(PREFIX+'/controller_summary.json')));break
            except FileNotFoundError:
                try:calls=json.loads(b''.join(v.read_file(PREFIX+'/controller_calls.json')));state('waiting_for_evaluation',active_stage=calls[-1]['label'])
                except FileNotFoundError:state('waiting_for_startup')
        except (TimeoutError,OSError,modal.exception.ConnectionError,aiohttp.ClientError) as exc:state('waiting_after_transport_error',error=str(exc))
        time.sleep(30)
    assert git('rev-parse','HEAD')==head,'Concurrent HEAD change; preserve source and stop publication'
    assert all(file_sha256(Path(name))==digest for name,digest in hashes.items()),'Concurrent guarded edit'
    state('synchronizing_evidence');synchronize(v)
    passed=summary['status']=='passed'
    if passed:
        state('verifying_recordings');analyze(v);state('building_visual_report');report()
        with (ART/'server.log').open('ab') as log:
            subprocess.Popen([sys.executable,'scripts/rich/serve_inference.py','--directory',str(VIEWER),'--port','4190'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(30):
            try:
                with urllib.request.urlopen('http://127.0.0.1:4190/data.json',timeout=2) as response:assert response.read()==(VIEWER/'data.json').read_bytes()
                break
            except OSError:time.sleep(1)
        else:raise RuntimeError('Viewer startup failed')
        with (ART/'browser.log').open('ab') as log:
            chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox',
                '--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=9231',
                '--user-data-dir='+str(ART/'chrome_profile'),'about:blank'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(30):
                try:urllib.request.urlopen('http://127.0.0.1:9231/json/version',timeout=2).close();break
                except OSError:time.sleep(1)
            else:raise RuntimeError('Dedicated Chrome startup failed')
            state('browser_verification');run('/home/hero/.local/bin/node','scripts/rich/verify_square_viewer.mjs',VIEWER,'http://127.0.0.1:4190/')
        finally:chrome.terminate();chrome.wait(timeout=20)
        qa=read(VIEWER/'browser_validation.json');assert qa['status']=='passed' and len(qa['methods'])==20 and len(qa['episodes'])==30
        assert qa['mobile']['width']==qa['mobile']['scrollWidth']==390;atomic_json(EV/'browser_validation.json',qa)
        outcome='complete_validation_only'
    else:
        outcome='stopped_at_gate'
        (EXP/'SQUARE_SCORE_REPORT.md').write_text('# Square checkpoint-feedback trial stopped at a gate\n\nThe comparison is incomplete; no scored retry or new fit was submitted.\n\n```json\n'+json.dumps(summary,indent=2)+'\n```\n')
        atomic_json(EV/'report_build.json',dict(status='gated',figures={},report_sha256=file_sha256(EXP/'SQUARE_SCORE_REPORT.md')))
    (EXP/'SQUARE_SCORE_STATUS.md').write_text('# Square checkpoint-feedback validation\n\nStatus: '+outcome+'.\n\nSee [visual report](SQUARE_SCORE_REPORT.md). No further ML calls are queued. No new fit, TEST rerun or automatic checkpoint promotion.\n')
    p=ROOT/'AGENTS.md';s=p.read_text();anchor='# Project collaboration preferences\n';p.write_text(s.replace(anchor,anchor+f'\n- Checkpoint-feedback trial `{RUN_ID}`: {outcome}. Read `SQUARE_SCORE_REPORT.md` and status. No more ML calls queued; never duplicate completed or scored stages. Original pass120 study is unchanged; no new fit, additional seeds, TEST rerun or RLM changes.\n',1))
    finalize(v,passed,outcome)


def finalize(v,passed,outcome):
    state('new_app_shutdown')
    app_ids=[read(EV/'call_study.json')['app_id']]
    if (EV/'call_resume.json').exists():app_ids.append(read(EV/'call_resume.json')['app_id'])
    query="""import asyncio,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 client=await _Client.from_env()
 response=await client.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=sys.argv[1]))
 print(api_pb2.AppState.Name(response.lifecycle.app_state))
asyncio.run(main())
"""
    states={}
    for app_id in app_ids:
        lifecycle_state=subprocess.check_output([sys.executable,'-c',query,app_id],text=True).strip()
        if lifecycle_state!='APP_STATE_STOPPED':
            run(sys.executable,'-m','modal','app','stop',app_id,'--yes')
            lifecycle_state=subprocess.check_output([sys.executable,'-c',query,app_id],text=True).strip()
        assert lifecycle_state=='APP_STATE_STOPPED';states[app_id]=lifecycle_state
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    own=[r for r in containers if r['app_id'] in app_ids];assert not own
    atomic_json(EV/'shutdown.json',dict(status='passed',apps=states,active_project_containers=own,scope='Exact original and continuation Square apps only; teacher and other projects untouched'))
    state('archiving_and_readback');build=read(EV/'report_build.json')
    assert build['report_sha256']==file_sha256(EXP/'SQUARE_SCORE_REPORT.md')
    files=[ROOT/'AGENTS.md',ROOT/'modal_square_score.py',*EXP.glob('SQUARE_SCORE*'),*EV.rglob('*'),
        *list((ROOT/'scripts/rich').glob('*square_score*')),ROOT/'lewam/rich_supervision/square_score.py',ROOT/'lewam/rich_supervision/square_score_policy.py',
        *[EXP/'figures'/name for name in build['figures']]]
    archive=f'/artifacts/square/{RUN_ID}'
    pairs=[(p,archive+'/report/'+str(p.relative_to(ROOT))) for p in files if p.is_file() and p.suffix not in {'.pyc','.mp4','.npz'}]
    if passed:pairs.extend((p,archive+'/viewer/'+str(p.relative_to(VIEWER))) for p in VIEWER.rglob('*') if p.is_file())
    pairs=list(dict.fromkeys(pairs))
    with v.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def verify(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in v.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return dict(volume_path=remote,sha256=digest.hexdigest(),bytes=size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,pairs))
    atomic_json(EV/'artifact_verification.json',dict(status='passed',files=verified,completed_comparison=passed,new_rollouts=480 if passed else None))
    with v.batch_upload(force=True) as batch:batch.put_file(EV/'artifact_verification.json',archive+'/artifact_verification.json')
    assert b''.join(v.read_file(archive+'/artifact_verification.json'))==(EV/'artifact_verification.json').read_bytes()
    assert not git('diff','--cached','--name-only'),'Preserve unrelated staged work'
    run('git','add','scripts/rich/finish_square_score.py','scripts/rich/complete_square_score.py','AGENTS.md','experiments/rich_supervision/SQUARE_SCORE_STATUS.md','experiments/rich_supervision/SQUARE_SCORE_REPORT.md',str(EV.relative_to(ROOT)),
        *['experiments/rich_supervision/figures/'+name for name in build['figures']])
    run('git','diff','--cached','--check');run('git','commit','-m','Complete Square checkpoint-feedback candidates with matched inference and shutdown')
    run('git','push','origin','HEAD:main');commit=git('rev-parse','HEAD');assert git('ls-remote','origin','refs/heads/main').split()[0]==commit
    receipt=dict(status=outcome,completed_at=utc_now(),commit=commit,commit_url=f'https://github.com/KevorkSulahian/lewam_richer/commit/{commit}')
    atomic_json(ART/'completion.json',receipt)
    with v.batch_upload(force=True) as batch:batch.put_file(ART/'completion.json',archive+'/completion.json')
    assert b''.join(v.read_file(archive+'/completion.json'))==(ART/'completion.json').read_bytes()
    state(outcome,**receipt)

def finalize_only():
    import modal
    import os
    previous=read(ART/'automation_status.json');started=read(ART/'automation_started.json')
    assert previous['phase']=='failed' and previous['error'].startswith('CalledProcessError:')
    assert 'modal' in previous['error'] and 'stop' in previous['error']
    try:os.kill(started['pid'],0)
    except ProcessLookupError:pass
    else:raise RuntimeError('Completion worker is still alive')
    assert read(EV/'finalizer_already_stopped_failure.json')['status']=='preserved_local_finalization_failure'
    assert read(EV/'controller_summary.json')['status']=='passed'
    assert read(EV/'comparison.json')['status']=='passed' and read(EV/'report_build.json')['status']=='passed'
    assert read(EV/'browser_validation.json')['status']=='passed'
    atomic_json(ART/'finalization_continuation.json',dict(started_at=utc_now(),pid=os.getpid(),previous_failure=previous,no_ml_submitted=True))
    finalize(modal.Volume.from_name('lewam-rich-supervision-storage'),True,'complete_validation_only')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--finalize-only',action='store_true')
    args=parser.parse_args()
    try:finalize_only() if args.finalize_only else main()
    except Exception as exc:state('failed',error=f'{type(exc).__name__}: {exc}');raise
