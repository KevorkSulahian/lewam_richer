"""No-ML reader: sync/verify completed source, stage human review, archive, stop exact apps."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from datetime import datetime
import shutil
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID
ART=ROOT.parent/'artifacts/rss_progress';REMOTE='/results/rich_supervision/modal/'+RUN_ID


def read_json(path):return json.loads(Path(path).read_text())


def run(*args):return subprocess.run(list(map(str,args)),cwd=ROOT,check=True)


def serve(directory,annotations,port):
    wanted=(directory/'review.json').read_bytes()
    url=f'http://127.0.0.1:{port}/'
    try:
        actual=urllib.request.urlopen(url+'review.json',timeout=2).read()
        assert actual==wanted,'Port belongs to a different review'
        return None
    except OSError:pass
    with (ART/f'server_{port}.log').open('ab') as log:
        process=subprocess.Popen([sys.executable,'scripts/rich/serve_rss_review.py','--directory',str(directory),
            '--annotations',str(annotations),'--port',str(port)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    for _ in range(30):
        try:
            assert urllib.request.urlopen(url+'review.json',timeout=2).read()==wanted
            return process
        except OSError:time.sleep(.2)
    raise RuntimeError('Review server failed to start')


def browser(web):
    # Entirely separate public root/annotations for QA. Never write synthetic labels
    # into the real user review or describe QA labels as user feedback.
    qa=ART/'qa_review'
    if qa.exists():shutil.rmtree(qa)
    shutil.copytree(web,qa)
    annotations=ART/'qa_annotations.json'
    if annotations.exists():annotations.unlink()
    server=serve(qa,annotations,4194)
    with (ART/'browser.log').open('ab') as log:
        chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox',
            '--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=9235',
            '--user-data-dir='+str(ART/f'chrome_profile_{__import__("os").getpid()}'),'about:blank'],stdout=log,stderr=log)
    try:
        for _ in range(40):
            try:urllib.request.urlopen('http://127.0.0.1:9235/json/version',timeout=2).close();break
            except OSError:time.sleep(.2)
        else:raise RuntimeError('QA Chrome failed')
        run('/home/hero/.local/bin/node','scripts/rich/verify_rss_review.mjs',ART,'http://127.0.0.1:4194/','9235')
    finally:
        chrome.terminate();chrome.wait(timeout=20)
        if server is not None:server.terminate();server.wait(timeout=20)


def stop_apps():
    # Only this new RSS source study; never viewers, old studies or RLM apps.
    names=('call_diagnostics_v1.json','call_qualification_v1.json','call_collection_v1.json','call_preparation_controller_v1.json','call_recovery_controller_v1.json')
    ids=sorted({read_json(EV/name)['app_id'] for name in names if (EV/name).exists()})
    code='''import asyncio,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 c=await _Client.from_env();r=await c.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=sys.argv[1]));print(api_pb2.AppState.Name(r.lifecycle.app_state))
asyncio.run(main())'''
    states={}
    for app_id in ids:
        def state():return subprocess.check_output([sys.executable,'-c',code,app_id],text=True,timeout=30).strip()
        if state()!='APP_STATE_STOPPED':run(sys.executable,'-m','modal','app','stop',app_id,'--yes')
        states[app_id]=state();assert states[app_id]=='APP_STATE_STOPPED'
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True,timeout=30))
    assert not [r for r in containers if r['app_id'] in ids]
    atomic_json(EV/'source_shutdown.json',dict(status='passed',checked_at=utc_now(),states=states,active_own_containers=0,rlm_untouched=True))


def main():
    import modal
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait',action='store_true')
    p.add_argument('--controller-receipt',default='call_preparation_controller_v1.json')
    p.add_argument('--no-git',action='store_true',help='Root agent will commit while implementing later phases');a=p.parse_args()
    ART.mkdir(parents=True,exist_ok=True)
    assert a.controller_receipt in ('call_preparation_controller_v1.json','call_recovery_controller_v1.json')
    owner=read_json(EV/a.controller_receipt)
    wait_deadline=datetime.fromisoformat(owner['created_at']).timestamp()+owner.get('wait_bound_seconds',15120)+60
    while True:
        try:result=modal.FunctionCall.from_id(owner['call_id']).get(timeout=0);break
        except (TimeoutError,modal.exception.TimeoutError):
            atomic_json(ART/'reader_status.json',dict(status='waiting_for_owned_cloud_preparation',updated_at=utc_now(),call_id=owner['call_id'],ml_submissions=0))
            if not a.wait:raise SystemExit('Owned cloud source/audit still running; no new ML submitted')
            if time.time()>wait_deadline:raise SystemExit('Original cloud wall bound exceeded; inspect owned calls without resubmission')
            time.sleep(10)
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    def download(relative,destination):
        data=b''.join(volume.read_file(REMOTE+'/'+relative));destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    groups={'collection-v1':['status.json','summary.json','gate.json','records.json','invocation.json','started.json','protected_source.json','execution_command.json'],
        'preparation-v1':['status.json','manifest.json','invocation.json','trace_checks.json','protected_source.json','started.json','review_files.json'],
        'preparation-controller-v1':['summary.json','started.json']}
    if a.controller_receipt=='call_recovery_controller_v1.json':
        groups.pop('preparation-controller-v1')
        groups['recovery-v1']=['status.json','summary.json','preflight.json','reference_parity.json','immutable_files.json','protected_source.json','started.json']
        groups['recovery-controller-v1']=['summary.json','started.json','calls.json']
    def sync(task):
        stage,name=task
        try:return download(stage+'/'+name,EV/stage/name)
        except FileNotFoundError:
            if name in ('status.json','summary.json','started.json'):return None
            if result['status']=='ready_for_human_review':raise
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(sync,[(stage,name) for stage,names in groups.items() for name in names]))
    if result['status']!='ready_for_human_review':
        atomic_json(ART/'reader_status.json',dict(status='cloud_stage_failed',result=result,updated_at=utc_now(),ml_submissions=0))
        stop_apps();raise SystemExit('Source/audit gate failed; preserved evidence, no policy fitting')
    manifest=read_json(EV/'preparation-v1/manifest.json');assert manifest['status']=='passed'
    web=ART/'review';files=read_json(EV/'preparation-v1/review_files.json')
    def media(item):
        relative,expected=item;dest=web/relative
        sha=download('preparation-v1/review/'+relative,dest)
        assert sha==expected['sha256'] and dest.stat().st_size==expected['bytes']
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(media,files.items()))
    download('preparation-v1/private_review_key.json',ART/'private_review_key.json')
    public=read_json(web/'review.json');assert public['count']==40
    browser(web)
    serve(web,ART/'human_annotations.json',4193)
    assert urllib.request.urlopen('http://127.0.0.1:4193/review.json',timeout=3).read()==(web/'review.json').read_bytes()
    # The original cloud review/media is persistent. Archive local QA and public
    # report metadata separately; private mapping never enters public web root.
    run(sys.executable,'scripts/rich/report_rss_source.py')
    archive='/artifacts/rss_progress/'+RUN_ID+'/source-ready/'
    docs=[p for stage in groups for p in (EV/stage).glob('*.json')]
    docs += [ART/'browser_validation.json',ART/'review_desktop.png',ART/'review_mobile.png',
        EXP/'RSS_SOURCE_REPORT.md',EXP/'RSS_STUDY_STATUS.md',EXP/'figures/rss_source.png',EXP/'figures/rss_source.pdf']
    def archive_relative(path):
        if EV in path.parents:return str(path.relative_to(EV))
        if EXP in path.parents:return 'report/'+str(path.relative_to(EXP))
        return 'browser/'+path.name
    with volume.batch_upload() as upload:
        for path in docs:
            relative=archive_relative(path)
            upload.put_file(path,archive+relative)
    def verify(path):
        relative=archive_relative(path)
        data=b''.join(volume.read_file(archive+relative));sha=hashlib.sha256(data).hexdigest();assert sha==file_sha256(path)
        return dict(path=archive+relative,sha256=sha,bytes=len(data))
    with ThreadPoolExecutor(max_workers=4) as pool:verified=list(pool.map(verify,docs))
    atomic_json(EV/'source_archive_readback.json',dict(status='passed',files=verified,media_hashes_verified=len(files)))
    stop_apps()
    atomic_json(ART/'reader_status.json',dict(status='ready_for_human_review',updated_at=utc_now(),
        url='http://127.0.0.1:4193/',manifest_sha256=public['manifest_sha256'],ml_submissions=0,
        human_annotations=str(ART/'human_annotations.json'),review_count=40,training_submitted=False))
    if a.no_git:
        print(json.dumps(read_json(ART/'reader_status.json'),indent=2),flush=True)
        return
    changed=['experiments/rich_supervision/RSS_SOURCE_REPORT.md','experiments/rich_supervision/RSS_STUDY_STATUS.md',
        'experiments/rich_supervision/figures/rss_source.png','experiments/rich_supervision/figures/rss_source.pdf',str(EV.relative_to(ROOT))]
    run('git','add','--',*changed)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    if any(not (p in changed or p.startswith(str(EV.relative_to(ROOT))+'/')) for p in staged):
        raise RuntimeError('Unexpected staged changes; report ready, Git commit requires audit')
    if staged:
        run('git','commit','-m','Verify paired correction source and publish blinded human review')
        run('git','push','origin','HEAD:main')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]
    assert head==remote
    completion=read_json(ART/'reader_status.json');completion.update(git_commit=head,push_verified=True)
    atomic_json(ART/'reader_status.json',completion)
    print(json.dumps(completion,indent=2),flush=True)


if __name__=='__main__':main()
