"""Prepare/review/publish the saved-state diagnosis; never submits ML or actions."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,os,shutil,subprocess,sys,time,urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rich.analyze_square_failures import *
from scripts.rich.report_square_failures import report
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def run(*args):subprocess.run(list(map(str,args)),cwd=ROOT,check=True)
def state(phase,**fields):atomic_json(ART/'completion_status.json',dict(phase=phase,updated_at=utc_now(),**fields));print(phase,flush=True)

def prepare():
    import modal
    ART.mkdir(parents=True,exist_ok=True);v=modal.Volume.from_name('lewam-rich-supervision-storage')
    prefix=f'/results/rich_supervision/modal/{RUN_ID}'
    state('synchronizing_native_audit')
    for e in v.iterdir(prefix):
        if Path(e.path).suffix in {'.json','.log'}:(EV/Path(e.path).name).write_bytes(b''.join(v.read_file(e.path)))
    assert read(EV/'job_status.json')['status']=='passed'
    population=read(EV/'population.json');assert read(EV/'summary.json')['manifest_sha256']==file_sha256(EV/'population.json')
    for r in read(EV/'records.json'):
        if r['arm']=='vanilla' and r['pass_number']==120 and r['execute']==5 and r['category']=='raised_near_peg_unfinished':
            target=ART/'features'/r['method']/(r['episode_id']+'.npz');target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():target.write_bytes(b''.join(v.read_file('/'+r['feature_path'])))
            assert file_sha256(target)==r['feature_sha256']
    state('analyzing_and_building_report');analyze();report()
    try:
        with urllib.request.urlopen('http://127.0.0.1:4191/data.json',timeout=2) as r:assert r.read()==(VIEWER/'data.json').read_bytes()
        serving=True
    except OSError:serving=False
    if not serving:
        with (ART/'server.log').open('ab') as log:
            subprocess.Popen([sys.executable,'scripts/rich/serve_inference.py','--directory',str(VIEWER),'--port','4191'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(30):
        try:
            with urllib.request.urlopen('http://127.0.0.1:4191/data.json',timeout=2) as r:assert r.read()==(VIEWER/'data.json').read_bytes()
            break
        except OSError:time.sleep(1)
    else:raise RuntimeError('Failure report did not start')
    profile=ART/f'chrome_profile_{os.getpid()}'
    with (ART/'browser.log').open('ab') as log:
        chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox',
            '--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for _ in range(30):
            if (profile/'DevToolsActivePort').exists():break
            time.sleep(1)
        else:raise RuntimeError('Dedicated Chrome did not start')
        port=(profile/'DevToolsActivePort').read_text().splitlines()[0]
        state('browser_verification');run('/home/hero/.local/bin/node','scripts/rich/verify_square_failure_viewer.mjs',VIEWER,'http://127.0.0.1:4191/','http://127.0.0.1:'+port)
    finally:chrome.terminate();chrome.wait(timeout=20)
    qa=read(VIEWER/'browser_validation.json');assert qa['status']=='passed' and len(qa['reviews'])==12
    atomic_json(EV/'browser_validation.json',qa);state('awaiting_assistant_frame_review',no_ml_submitted=True)

def publish():
    import modal
    review=read(EV/'visual_review.json');assert review['status']=='complete_with_stated_ambiguities' and len(review['cases'])==12
    assert read(EV/'browser_validation.json')['status']=='passed' and read(EV/'analysis.json')['status']=='passed'
    assert review['source_analysis_sha256']==file_sha256(EV/'analysis.json')
    state('exact_audit_app_shutdown')
    ids=[read(EV/'call_study.json')['app_id'],read(EV/'image_order_prelaunch_failure.json')['app_id']]
    query='''import asyncio,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 c=await _Client.from_env();r=await c.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=sys.argv[1]));print(api_pb2.AppState.Name(r.lifecycle.app_state))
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
    atomic_json(EV/'shutdown.json',dict(status='passed',apps=states,active_audit_containers=own,scope='Exact two new CPU audit apps only; no original study/viewer/RLM changes'))
    (EXP/'SQUARE_FAILURE_AUDIT_STATUS.md').write_text('# Saved Square failure audit\n\nStatus: COMPLETE.600 saved validation trajectories /145,955 native success flags reconstructed;57 restored-frame checks passed.9/12 original failures do not lift4cm;3 reach the peg XY window but remain too high. No new rollout, policy inference, training or TEST inspection.\n\nRead [visual diagnosis](SQUARE_FAILURE_REPORT.md) and [recorded failure review](http://127.0.0.1:4191/). Native phase labels and assistant sampled-frame review are not causal proof or human training gold. Exact CPU apps stopped; artifact readback complete.\n')
    p=ROOT/'AGENTS.md';s=p.read_text();anchor='# Project collaboration preferences\n';p.write_text(s.replace(anchor,anchor+'\n- Saved Square failure audit `square-failure-audit-20261023-v1` is COMPLETE:600 validation trajectories,145,955 reproduced native success flags,57 restored RGB checks. Original-policy12 failures:6 no sustained grasp/raise,3 contact without lift,3 raised/near-peg but too high; classification stable at2/4/6cm. Read `SQUARE_FAILURE_REPORT.md` and status; all12 assistant sampled-frame reviews, paired-source viewer4191, archive/readback and exact CPU-app shutdown retained. This is descriptive diagnosis, not causal attribution or human training gold. No new policy rollout, inference, fit, TEST inspection or correction collection. Do not train on validation traces or relaunch completed work; TRAIN-only reliable corrections remain a future gated proposal. RLM resources untouched.\n',1))
    state('archiving_and_readback');v=modal.Volume.from_name('lewam-rich-supervision-storage');build=read(EV/'report_build.json')
    assert build['report_sha256']==file_sha256(EXP/'SQUARE_FAILURE_REPORT.md')
    sources=[ROOT/'modal_square_failure_audit.py',ROOT/'lewam/rich_supervision/square_failure.py',ROOT/'tests/rich_supervision/test_square_failure.py',
        *list((ROOT/'scripts/rich').glob('*square_failure*'))]
    docs=[ROOT/'AGENTS.md',*EXP.glob('SQUARE_FAILURE*')]
    archive=f'/artifacts/square_failure_audit/{RUN_ID}'
    files=[*docs,*sources,*EV.rglob('*'),*[EXP/'figures'/n for n in build['figures']]]
    pairs=[(p,archive+'/report/'+str(p.relative_to(ROOT))) for p in files if p.is_file() and p.suffix not in {'.pyc','.mp4','.npz'} and p.name!='artifact_verification.json']
    pairs.extend((p,archive+'/viewer/'+str(p.relative_to(VIEWER))) for p in VIEWER.rglob('*') if p.is_file())
    pairs=list(dict.fromkeys(pairs))
    with v.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def verify(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in v.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return dict(volume_path=remote,sha256=digest.hexdigest(),bytes=size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,pairs))
    atomic_json(EV/'artifact_verification.json',dict(status='passed',files=verified,source_features='Raw600 phase streams remain under results/rich_supervision/modal/'+RUN_ID+'/features; hashes in records.json'))
    with v.batch_upload(force=True) as batch:batch.put_file(EV/'artifact_verification.json',archive+'/artifact_verification.json')
    assert b''.join(v.read_file(archive+'/artifact_verification.json'))==(EV/'artifact_verification.json').read_bytes()
    assert not git('diff','--cached','--name-only'),'Preserve unrelated staged changes'
    run('git','add',*[str(p.relative_to(ROOT)) for p in [*docs,*sources,EV,*[EXP/'figures'/n for n in build['figures']]]])
    run('git','diff','--cached','--check');run('git','commit','-m','Diagnose Square pickup and placement failures with native-state and visual evidence')
    run('git','push','origin','HEAD:main');commit=git('rev-parse','HEAD');assert git('ls-remote','origin','refs/heads/main').split()[0]==commit
    result=dict(status='complete',completed_at=utc_now(),commit=commit,commit_url=f'https://github.com/KevorkSulahian/lewam_richer/commit/{commit}',new_rollouts=0,new_training_updates=0)
    atomic_json(ART/'completion.json',result)
    with v.batch_upload(force=True) as batch:batch.put_file(ART/'completion.json',archive+'/completion.json')
    assert b''.join(v.read_file(archive+'/completion.json'))==(ART/'completion.json').read_bytes()
    state('complete',**result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['prepare','publish'],required=True);args=p.parse_args()
    try:prepare() if args.stage=='prepare' else publish()
    except Exception as exc:state('failed',error=f'{type(exc).__name__}: {exc}');raise
