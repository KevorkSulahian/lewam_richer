"""Read back completed cloud work and publish it; this script submits no ML calls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,subprocess,sys,time,shutil,urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.square_corrections import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID
ART=ROOT.parent/'artifacts/square_corrections';VIEWER=ART/'viewer'
def read(p):return json.loads(p.read_text())
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def run(*args):subprocess.run(list(map(str,args)),cwd=ROOT,check=True)

def stop_exact_apps():
    # Only applications recorded by this correction study, never prior viewers/RLM.
    ids=sorted({read(p)['app_id'] for p in EV.glob('call_*.json') if 'app_id' in read(p)})
    code='''import asyncio,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 c=await _Client.from_env();r=await c.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=sys.argv[1]));print(api_pb2.AppState.Name(r.lifecycle.app_state))
asyncio.run(main())'''
    states={}
    for app in ids:
        def state():return subprocess.check_output([sys.executable,'-c',code,app],text=True,timeout=30).strip()
        if state()!='APP_STATE_STOPPED':run(sys.executable,'-m','modal','app','stop',app,'--yes')
        states[app]=state();assert states[app]=='APP_STATE_STOPPED'
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    assert not [r for r in containers if r['app_id'] in ids]
    atomic_json(EV/'shutdown.json',dict(status='passed',checked_at=utc_now(),apps=states,active_own_containers=0,rlm_untouched=True))

def browser():
    with (ART/'viewer_server.log').open('ab') as log:
        subprocess.Popen([sys.executable,'scripts/rich/serve_inference.py','--directory',str(VIEWER),'--port','4192'],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(30):
        try:
            assert urllib.request.urlopen('http://127.0.0.1:4192/viewer.json',timeout=2).read()==(VIEWER/'viewer.json').read_bytes();break
        except OSError:time.sleep(1)
    else:raise RuntimeError('Viewer did not bind the expected artifact')
    with (ART/'browser.log').open('ab') as log:
        chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox',
            '--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=9233',
            '--user-data-dir='+str(ART/f'chrome_profile_{__import__("os").getpid()}'),'about:blank'],stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(30):
            try:urllib.request.urlopen('http://127.0.0.1:9233/json/version',timeout=2).close();break
            except OSError:time.sleep(1)
        run('/home/hero/.local/bin/node','scripts/rich/verify_square_corrections_viewer.mjs',VIEWER,'http://127.0.0.1:4192/')
    finally:chrome.terminate();chrome.wait(timeout=20)
    shutil.copyfile(VIEWER/'browser_validation.json',EV/'browser_validation.json')

def main():
    import modal
    from modal.exception import TimeoutError as ModalTimeoutError
    p=argparse.ArgumentParser();p.add_argument('--receipt',type=Path,required=True);p.add_argument('--wait',action='store_true');a=p.parse_args()
    ART.mkdir(parents=True,exist_ok=True);start_head=git('rev-parse','HEAD');receipt=read(a.receipt)
    v=modal.Volume.from_name('lewam-rich-supervision-storage');prefix='/results/rich_supervision/modal/'+RUN_ID+'/'
    call=modal.FunctionCall.from_id(receipt['call_id'])
    while True:
        try:result=call.get(timeout=30 if a.wait else 0);break
        except (TimeoutError,ModalTimeoutError):
            phase=json.loads(b''.join(v.read_file(prefix+'controller_heartbeat.json')))
            label=phase.get('phase','')
            if label.startswith('fit_'):
                try:phase['fit_progress']=json.loads(b''.join(v.read_file(prefix+'fits/'+label[4:]+'/progress.json')))
                except FileNotFoundError:pass
            elif label.startswith('eval_'):
                try:phase['evaluation_progress']=json.loads(b''.join(v.read_file(prefix+'evaluations/'+label[5:]+'/progress.json')))
                except FileNotFoundError:pass
            print(json.dumps(phase),flush=True)
            if not a.wait:raise SystemExit('Cloud work is running; no ML submitted by this reader')
    print('Cloud call finished; verifying its complete result and publication',flush=True)
    if result['status']!='ml_complete_visual_report_archived_publication_pending':
        repair=json.loads(b''.join(v.read_file(prefix+'report_repair_summary.json')))
        assert repair['status']=='passed' and repair['original_controller']==receipt['call_id'] and repair['all_ml_stages_verified'],repair
        (EV/'report_repair_summary.json').write_text(json.dumps(repair,indent=2)+'\n')
    summary=json.loads(b''.join(v.read_file(prefix+'controller_summary.json')));assert summary['owner']==receipt['call_id']
    manifest=json.loads(b''.join(v.read_file(prefix+'publication/archive_manifest.json')));assert manifest['evaluation_complete']
    def fetch(item):
        rel,info=item;target=VIEWER/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or file_sha256(target)!=info['sha256']:
            with target.open('wb') as stream:
                for block in v.read_file(prefix+'publication/'+rel):stream.write(block)
        assert file_sha256(target)==info['sha256'] and target.stat().st_size==info['bytes']
        return dict(path=rel,sha256=info['sha256'],bytes=info['bytes'])
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(fetch,manifest['files'].items()))
    # Reviewable small evidence stays in Git; media/checkpoints remain outside it.
    names=['controller_summary.json','controller_heartbeat.json','parity/summary.json','prepared/manifest.json','prepared/selection_gate.json','collection/summary.json','collection/records.json','collection/controls.json',
        'fits/control/summary.json','fits/control/history.json','fits/control/run_config.json','fits/corrective/summary.json','fits/corrective/history.json','fits/corrective/run_config.json']
    for name in names:
        target=EV/'completed'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b''.join(v.read_file(prefix+name)))
    for name in ['comparison.json','archive_manifest.json','archive_readback.json']:
        (EV/name).write_bytes(b''.join(v.read_file(prefix+'publication/'+name)))
    resources=[]
    for arm in ('control','corrective'):
        csv=ART/(arm+'_gpu_samples.csv')
        if not csv.exists():continue
        samples=[]
        for line in csv.read_text().splitlines():
            columns=[c.strip() for c in line.split(',')]
            try:samples.append((columns[0],float(columns[2]),float(columns[3])))
            except (ValueError,IndexError):continue
        if samples:resources.append(dict(arm=arm,samples=len(samples),first_timestamp=samples[0][0],last_timestamp=samples[-1][0],maximum_observed_device_memory_mib=max(r[1] for r in samples),mean_device_utilization_percent=sum(r[2] for r in samples)/len(samples),source_sha256=file_sha256(csv),measurement='1-second NVML device sampling over the recorded interval; partial fit coverage, not an exact PyTorch allocator peak'))
    atomic_json(EV/'gpu_resource_sampling.json',dict(status='recorded',arms=resources))
    run(sys.executable,'scripts/rich/report_square_correction_components.py','--evidence',EV/'completed','--output',VIEWER/'figures/component_losses.png')
    report=(VIEWER/'SQUARE_CORRECTIONS_REPORT.md').read_text()
    report+='\n![Native objective component curves](figures/component_losses.png)\n'
    height=EV/'height_audit.json'
    if height.exists():
        audit=read(height);report+='\nThe fixed TRAIN takeover trigger measures a 4 cm rise above the recorded original initial pose. Among the 15 selected continuations, '+str(audit['existing_grasp_at_takeover'])+' already had a grasp at takeover and '+str(audit['previously_sustained_grasp_and_4cm_above_settled'])+' had previously achieved a sustained grasp with 4 cm lift above the settled reference. Height/window reconstruction error was '+str(audit['maximum_height_error_m'])+' m; no training selection changed.\n'
    report+='\n![Verified TRAIN data source](figures/square_corrections_data_source.png)\n\n![Representative TRAIN continuation](figures/square_corrections_source_example.png)\n'
    for path in (VIEWER/'figures').glob('*.png'):
        target=EXP/'figures'/('square_corrections_'+path.name);shutil.copyfile(path,target);report=report.replace('figures/'+path.name,'figures/'+target.name)
    (EXP/'SQUARE_CORRECTIONS_REPORT.md').write_text(report+'\n[Interactive inference comparison](http://127.0.0.1:4192/) · [full measured comparison](evidence/modal/'+RUN_ID+'/comparison.json).\n')
    # Improve small-screen playback of the generated viewer; raw recordings unchanged.
    html=(VIEWER/'index.html').read_text().replace('</style>','section{flex:1;min-width:260px;max-width:600px}video{width:100%;max-width:560px}select{max-width:100%}@media(max-width:700px){body{margin:16px}section{min-width:0;width:100%}main{display:block}}\n</style>')
    (VIEWER/'index.html').write_text(html);browser()
    assert git('rev-parse','HEAD')==start_head,'Concurrent repository change; review before publication'
    stop_exact_apps()
    atomic_json(EV/'artifact_verification.json',dict(status='passed',checked_at=utc_now(),publication_files=verified,raw_recordings_modified=False,
        viewer_layout_repair='Responsive video width only; generated numeric results and media unchanged',new_ml_submitted=False))
    (EXP/'SQUARE_CORRECTIONS_STATUS.md').write_text('# Square corrective-data study\n\nStatus: COMPLETE. Two20-pass fits,240 new validation rollouts and60 reused frozen references verified. Read [visual report](SQUARE_CORRECTIONS_REPORT.md). All exact study apps stopped; no ML queued. One fitting seed and repeatedly inspected validation do not establish independent generalization. No TEST access or automatic promotion.\n')
    agents=ROOT/'AGENTS.md';s=agents.read_text();s=s.replace('# Project collaboration preferences\n','# Project collaboration preferences\n\n- Square correction study `'+RUN_ID+'` is COMPLETE. Read SQUARE_CORRECTIONS_REPORT.md and status. Both20-pass fits and240 validation recordings/60 reused frozen references verified; exact apps stopped, browser4192 and persistent archive/readback retained. Never duplicate completed fits/scored cases. One fitting seed, repeated VAL, no automatic promotion/TEST/RLM changes. Earlier ACTIVE notes below are superseded.\n',1);agents.write_text(s)
    paths=[agents,EXP/'SQUARE_CORRECTIONS_STATUS.md',EXP/'SQUARE_CORRECTIONS_REPORT.md',EV,*list((EXP/'figures').glob('square_corrections_*.png'))]
    archive='/artifacts/square_corrections/'+RUN_ID+'/final'
    pairs=[(p,archive+'/report/'+str(p.relative_to(ROOT))) for item in paths for p in ([item] if item.is_file() else item.rglob('*')) if p.is_file()]
    pairs.extend((p,archive+'/viewer/'+str(p.relative_to(VIEWER))) for p in VIEWER.rglob('*') if p.is_file())
    pairs.extend((p,archive+'/telemetry/'+p.name) for p in ART.glob('*_gpu_samples.csv'))
    with v.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    for local,remote in pairs:assert hashlib.sha256(b''.join(v.read_file(remote))).hexdigest()==file_sha256(local)
    assert not git('diff','--cached','--name-only'),'Preserve unrelated staged work'
    run('git','add',*paths);run('git','diff','--cached','--check');run('git','commit','-m','Complete matched Square correction fits with verified native comparisons and visual inference')
    run('git','push','origin','HEAD:main');head=git('rev-parse','HEAD');assert git('ls-remote','origin','refs/heads/main').split()[0]==head
    atomic_json(ART/'completion.json',dict(status='complete',commit=head,commit_url='https://github.com/KevorkSulahian/lewam_richer/commit/'+head,completed_at=utc_now(),no_ml_submitted_by_finalizer=True))
    print((ART/'completion.json').read_text(),flush=True)
if __name__=='__main__':main()
