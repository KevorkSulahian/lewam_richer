"""Follow owned study controllers; verify/archive results, QA real clips, stop owned app.

Does not submit fits, inference or retries. Without --commit, leave verified
publication changes for the caller. Media and screenshots stay outside Git.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,subprocess,sys,time,urllib.request
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.rss_artifacts import publication_inventory,verify_download
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EV=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
ART=ROOT.parent/'artifacts/rss_progress';REMOTE='/results/rich_supervision/modal/'+RUN_ID


def run(*args,**kwargs):return subprocess.run(list(map(str,args)),cwd=ROOT,check=True,**kwargs)


def main():
    import modal
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait',action='store_true');p.add_argument('--commit',action='store_true');p.add_argument('--recovery',action='store_true');p.add_argument('--report-recovery',action='store_true');a=p.parse_args()
    receipt_name='call_study_recovery_v1.json' if a.recovery else 'call_study_controller_v1.json'
    development_name='development-recovery' if a.recovery else 'development'
    report_owner=json.loads((EV/'call_report_recovery_v1.json').read_text()) if a.report_recovery else None
    owner=json.loads((EV/receipt_name).read_text());owned_apps=[owner['app_id']]+([report_owner['app_id']] if report_owner else []);deadline=datetime.fromisoformat(owner['created_at']).timestamp()+63840+60600+51000+3600;call_id=owner['call_id'];volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    for stage in (development_name,'confirmation-fits','confirmation-evals'):
        while True:
            try:result=modal.FunctionCall.from_id(call_id).get(timeout=0);break
            except (TimeoutError,modal.exception.TimeoutError):
                atomic_json(ART/'study_reader_status.json',dict(status='waiting_for_owned_study',stage=stage,call_id=call_id,updated_at=utc_now(),ml_submissions=0))
                if not a.wait:raise SystemExit('Owned cloud stage still running; no ML submitted')
                if time.time()>deadline:raise SystemExit('Owned total study bound exceeded; inspect without resubmitting')
                time.sleep(15)
        atomic_json(EV/(stage+'-controller-v1')/'local_readback.json',result)
        if result['status']=='failed' and a.report_recovery and stage=='confirmation-evals':
            assert result['calls'][-1]['stage']=='final_report','Report recovery may not bypass a failed ML stage'
            report_deadline=datetime.fromisoformat(report_owner['created_at']).timestamp()+4260
            while True:
                try:report_result=modal.FunctionCall.from_id(report_owner['call_id']).get(timeout=0);break
                except (TimeoutError,modal.exception.TimeoutError):
                    atomic_json(ART/'study_reader_status.json',dict(status='waiting_for_cpu_report_recovery',call_id=report_owner['call_id'],updated_at=utc_now(),ml_submissions=0))
                    if not a.wait:raise SystemExit('Owned CPU report still running; no ML submitted')
                    assert time.time()<report_deadline,'CPU report recovery bound exceeded'
                    time.sleep(15)
            atomic_json(EV/'report-recovery-v1/local_readback.json',report_result)
            assert report_result['status']=='ml_complete_report_pending_local_readback',report_result
            result=report_result
        if result['status']=='failed':
            # Preserve small stage receipts/logs without repeating any scored attempt.
            for item in result.get('calls',[]):
                for name in ('status.json','started.json'):
                    path='study-stages/'+item['stage']+'/'+name
                    try:data=b''.join(volume.read_file(REMOTE+'/'+path))
                    except FileNotFoundError:continue
                    dest=EV/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
            from lewam.rich_supervision.rss_lifecycle import stop_owned_apps
            states=stop_owned_apps(owned_apps)
            atomic_json(EV/(stage+'_failure_shutdown.json'),dict(status='passed',states=states,active_own_containers=0,checked_at=utc_now()))
            atomic_json(ART/'study_reader_status.json',dict(status='cloud_failed_audit_required',stage=stage,result=result,owned_apps_stopped=states,ml_submissions=0))
            raise SystemExit('Owned study failed; exact app stopped, no automatic fit or scored retry')
        if stage!='confirmation-evals':call_id=result['next_call_id'];assert call_id
    assert result['status']=='ml_complete_report_pending_local_readback'
    manifest_data=b''.join(volume.read_file(REMOTE+'/publication/archive_manifest.json'));manifest=json.loads(manifest_data);size=publication_inventory(manifest)
    local=ART/'publication';local.mkdir(parents=True,exist_ok=True)
    def download(item):
        name,entry=item;dest=local/name
        if dest.exists():
            try:verify_download(dest.read_bytes(),entry);return
            except ValueError:pass
        data=b''.join(volume.read_file(REMOTE+'/publication/'+name));verify_download(data,entry);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(download,manifest.items()))
    (local/'archive_manifest.json').write_bytes(manifest_data)
    outcome=json.loads((local/'results.json').read_text());assert outcome['status']=='passed' and outcome['verified_recordings']==1900 and outcome['native_final_checks']==1900
    # Serve only already-verified publication files, with no annotation endpoint.
    with (ART/'inference_server.log').open('ab') as log:
        server=subprocess.Popen([sys.executable,'-m','http.server','4195','--bind','127.0.0.1','--directory',str(local/'viewer')],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    chrome=None
    try:
        for _ in range(50):
            try:
                assert urllib.request.urlopen('http://127.0.0.1:4195/viewer.json',timeout=2).read()==(local/'viewer/viewer.json').read_bytes();break
            except OSError:time.sleep(.2)
        else:raise RuntimeError('Inference server unavailable')
        assert server.poll() is None,'Port belongs to another process'
        with (ART/'inference_browser.log').open('ab') as log:
            chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox','--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=9236','--user-data-dir='+str(ART/('inference_chrome_'+str(__import__('os').getpid()))),'about:blank'],stdout=log,stderr=log)
        for _ in range(50):
            try:urllib.request.urlopen('http://127.0.0.1:9236/json/version',timeout=2).close();break
            except OSError:time.sleep(.2)
        else:raise RuntimeError('Inference QA browser unavailable')
        run('/home/hero/.local/bin/node','scripts/rich/verify_rss_inference.mjs',ART,'http://127.0.0.1:4195/','9236',timeout=600)
    except BaseException:
        server.terminate();server.wait(timeout=20);raise
    finally:
        if chrome is not None:chrome.terminate();chrome.wait(timeout=20)
    # Full media package already resides persistently on the dedicated Volume.
    receipt=dict(status='passed',checked_at=utc_now(),publication_manifest_sha256=file_sha256(local/'archive_manifest.json'),
        downloaded_files=len(manifest),downloaded_bytes=size,all_content_verified=True,
        browser_validation=json.loads((ART/'inference_validation.json').read_text()),
        persistent_publication='lewam-rich-supervision-storage:'+REMOTE+'/publication/',viewer_url='http://127.0.0.1:4195/',ml_submissions=0)
    # Exact app only; detached controllers have returned and cannot queue more work.
    from lewam.rich_supervision.rss_lifecycle import stop_owned_apps
    states=stop_owned_apps(owned_apps)
    receipt.update(archive_readback=True,owned_app_stopped=owner['app_id'],owned_apps_stopped=owned_apps,app_states=states,active_own_containers=0)
    from lewam.rich_supervision.rss_artifacts import archive_receipt
    receipt_path=ART/'study_readback.json';atomic_json(receipt_path,receipt)
    archive=archive_receipt(volume,receipt_path,REMOTE)
    atomic_json(EV/'study_readback_archive.json',archive)
    atomic_json(EV/'study_readback.json',receipt)
    publication=ROOT/'experiments/rich_supervision/rss_publication';publication.mkdir(exist_ok=True)
    for name in ('results.json','artifact_checks.json','success.pdf','success.png','RSS_RESULTS_REPORT.md','archive_manifest.json'):
        __import__('shutil').copyfile(local/name,publication/name)
    report_receipts=[]
    if report_owner:
        for name in ('summary.json','started.json','immutable_outcomes.json','protected_source.json','report_command.json'):
            relative='report-recovery-v1/'+name;data=b''.join(volume.read_file(REMOTE+'/'+relative));dest=EV/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);report_receipts.append(dest)
        report_receipts.extend([EV/'report-recovery-v1/local_readback.json',EV/'call_report_recovery_v1.json'])
    for name in ('development_selection.json','final_lock.json'):
        data=b''.join(volume.read_file(REMOTE+'/'+name));(EV/name).write_bytes(data)
    from lewam.rich_supervision.rss_pipeline import development_jobs,confirmation_jobs
    selection=json.loads((EV/'development_selection.json').read_text())['selected']
    jobs=development_jobs()+confirmation_jobs(selection)
    fit_files=[]
    for job in jobs:
        for name in ('summary.json','run_config.json','history.json'):
            relative='fits/'+job['key']+'/'+name;data=b''.join(volume.read_file(REMOTE+'/'+relative))
            dest=EV/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);fit_files.append(dest)
    status=ROOT/'experiments/rich_supervision/RSS_STUDY_STATUS.md'
    status.write_text('# RSS progress study\n\nLocked confirmation, numeric/video checks, browser QA and archive readback COMPLETE.\nRead [all policy results](rss_publication/RSS_RESULTS_REPORT.md).\nNo automatic policy promotion. Publication manuscript must be updated against the locked results before submission.\n')
    atomic_json(ART/'study_reader_status.json',dict(status='complete',viewer_url=receipt['viewer_url'],updated_at=utc_now(),ml_submissions=0))
    if a.commit:
        assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip(),'Unrelated staged changes'
        run('git','add',str(publication),str(EV/'study_readback.json'),str(EV/'study_readback_archive.json'),str(EV/'development_selection.json'),str(EV/'final_lock.json'),str(status),*map(str,fit_files),*map(str,report_receipts),*[str(EV/(stage+'-controller-v1')/'local_readback.json') for stage in (development_name,'confirmation-fits','confirmation-evals')])
        run('git','commit','-m','Report locked RSS continuation outcomes with verified inference clips')
        run('git','push','origin','HEAD:main')
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':main()
