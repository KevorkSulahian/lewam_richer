"""Bounded local completion worker: no ML submissions or silent failed-stage retries."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID;ART=ROOT.parent/'artifacts/preservation'


def state(phase,**fields):atomic_json(ART/'automation_status.json',dict(phase=phase,updated_at=utc_now(),run_id=RUN_ID,**fields))
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def run(*args):
    print(json.dumps(dict(command=list(map(str,args)),at=utc_now())),flush=True)
    return subprocess.run(list(map(str,args)),cwd=ROOT,check=True)


def main():
    import modal
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true',help='Resume local completion after verifying the preserved original guard and absent worker.')
    args=parser.parse_args()
    ART.mkdir(parents=True,exist_ok=True)
    if args.resume:
        original=json.loads((ART/'automation_started.json').read_text())
        try:os.kill(original['pid'],0)
        except ProcessLookupError:pass
        else:raise RuntimeError('Original completion worker is still alive')
        previous=json.loads((ART/'automation_guard.json').read_text())
        verified=json.loads((ART/'resume_preedit_verification.json').read_text())
        assert verified['status']=='passed' and verified['guard_sha256']==file_sha256(ART/'automation_guard.json')
        assert git('rev-parse','HEAD')==previous['git_head']==verified['git_head']
        for name,digest in previous['hashes'].items():
            candidate=ART/'finish_preservation_original.py' if Path(name)==Path(__file__).resolve() else Path(name)
            assert file_sha256(candidate)==digest,f'Changed original guarded source: {name}'
        assert verified['worker_sha256']==file_sha256(ART/'finish_preservation_original.py')
        assert not (ART/'AUTOMATION_STOP').exists(),'Local stop sentinel remains set'
        with (ART/'automation_resume_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),created_at=utc_now(),git_head=git('rev-parse','HEAD')),f)
        atomic_json(EV/'local_completion_resume.json',dict(**verified,resumed_at=utc_now(),resume_worker_sha256=file_sha256(Path(__file__)),scope='Local synchronization, verification, visual reporting, archival, shutdown and publication only; no ML submissions.'))
    else:
        with (ART/'automation_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),created_at=utc_now(),git_head=git('rev-parse','HEAD')),f)
    head=git('rev-parse','HEAD');guarded=[ROOT/'AGENTS.md',EXP/'PRESERVATION_EXPANSION_RUN.md',EXP/'PRESERVATION_EXPANSION_STATUS.md',ROOT/'scripts/rich/train_recovery_location.py',ROOT/'modal_preservation_study.py',*list((ROOT/'scripts/rich').glob('*preservation*'))]
    hashes={str(p):file_sha256(p) for p in guarded};atomic_json(ART/('automation_resume_guard.json' if args.resume else 'automation_guard.json'),dict(git_head=head,hashes=hashes))
    v=modal.Volume.from_name('lewam-rich-supervision-storage');remote=f'/results/rich_supervision/modal/{RUN_ID}';deadline=time.monotonic()+43200
    while True:
        if (ART/'AUTOMATION_STOP').exists():state('stopped_by_local_sentinel');return
        if time.monotonic()>deadline:raise TimeoutError('Bounded twelve-hour completion wait expired')
        try:summary=json.loads(b''.join(v.read_file(remote+'/controller_summary.json')))
        except FileNotFoundError:
            try:
                calls=json.loads(b''.join(v.read_file(remote+'/controller_calls.json')));state('waiting_for_bounded_compute',active_stage=calls[-1]['stage'] if calls else None)
            except FileNotFoundError:state('waiting_for_controller_startup')
            except (TimeoutError,modal.exception.ConnectionError) as exc:state('waiting_after_transport_error',error=str(exc))
            time.sleep(30);continue
        except (TimeoutError,modal.exception.ConnectionError) as exc:state('waiting_after_transport_error',error=str(exc));time.sleep(30);continue
        if summary['status'] not in ('passed','coverage_gate_failed'):raise RuntimeError(f'Controller stopped: {summary}')
        break
    if git('rev-parse','HEAD')!=head:raise RuntimeError('Concurrent HEAD change; preserve work and stop automatic publication')
    for name,digest in hashes.items():
        if file_sha256(Path(name))!=digest:raise RuntimeError(f'Concurrent edit: {name}')
    state('synchronizing');run(sys.executable,'scripts/rich/sync_preservation.py')
    state('independent_analysis');run(sys.executable,'scripts/rich/analyze_preservation.py')
    state('building_visual_report');run(sys.executable,'scripts/rich/report_preservation.py')
    viewer=ROOT.parent/'artifacts/preservation_viewer';log=(ART/'viewer_server.log').open('ab')
    subprocess.Popen([sys.executable,'scripts/rich/serve_inference.py','--directory',str(viewer),'--port','4187'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(30):
        try:
            with urllib.request.urlopen('http://127.0.0.1:4187/data.json',timeout=2) as response:assert response.read()==(viewer/'data.json').read_bytes()
            break
        except OSError:time.sleep(1)
    else:raise RuntimeError('Native viewer server startup failed')
    chrome_log=(ART/'browser.log').open('ab');chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox','--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=9230','--user-data-dir='+str(ART/'chrome_profile'),'about:blank'],stdin=subprocess.DEVNULL,stdout=chrome_log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for _ in range(30):
            try:urllib.request.urlopen('http://127.0.0.1:9230/json/version',timeout=2).close();break
            except OSError:time.sleep(1)
        else:raise RuntimeError('Dedicated browser startup failed')
        state('browser_validation');run('/home/hero/.local/bin/node','scripts/rich/verify_preservation_viewer.mjs',viewer,'http://127.0.0.1:4187/')
        run('/home/hero/.local/bin/node','scripts/rich/verify_preservation_viewer.mjs',viewer/'sources','http://127.0.0.1:4187/sources/')
    finally:chrome.terminate();chrome.wait(timeout=20)
    comp=json.loads((EV/'comparison.json').read_text());status='complete' if comp['controller_status']=='passed' else 'completed_preservation_expansion_gated'
    scores={k:r['successes'] for k,r in comp['outcomes'].items()}
    (EXP/'PRESERVATION_EXPANSION_STATUS.md').write_text('# Preservation / recovery expansion study\n\nStatus: '+status+'.\n\nMeasured native successes out of30: '+json.dumps(scores)+'\n\nSee PRESERVATION_EXPANSION_REPORT.md for all seeds, exact ten-pass coverage and limitations. All authorized executable stages finished or stopped at the declared data gate. No additional ML work queued; no scored retries, sealed test or automatic promotion.\n')
    p=ROOT/'AGENTS.md';text=p.read_text();anchor='# Project collaboration preferences\n'
    p.write_text(text.replace(anchor,anchor+'\n- Preservation/expansion study `'+RUN_ID+'`: '+status+'. Read `PRESERVATION_EXPANSION_REPORT.md` and status for all outcomes and any failed source gate. No more ML calls queued; do not rerun completed stages. Every executed fit has10 complete data passes; preserve all training/noise seeds and references. Final native/source viewers4187 and artifact/readback/shutdown receipts retained. No sealed TEST/final four-arm or RLM changes.\n',1))
    state('persistent_readback_and_project_only_shutdown');run(sys.executable,'scripts/rich/verify_preservation_artifacts.py')
    if git('diff','--cached','--name-only'):raise RuntimeError('Preserve unrelated staged work')
    paths=['AGENTS.md','scripts/rich/finish_preservation.py','experiments/rich_supervision/PRESERVATION_EXPANSION_STATUS.md','experiments/rich_supervision/PRESERVATION_EXPANSION_REPORT.md',f'experiments/rich_supervision/evidence/modal/{RUN_ID}',*['experiments/rich_supervision/figures/'+name for name in json.loads((EV/'report_build.json').read_text())['figure_sha256']]]
    run('git','add',*paths);run('git','diff','--cached','--check','--','.',f':!experiments/rich_supervision/evidence/modal/{RUN_ID}/*_source/source/**')
    run('git','commit','-m','Complete preservation and recovery expansion study with verified replicas and inference')
    run('git','push','origin','HEAD:main');commit=git('rev-parse','HEAD');assert git('ls-remote','origin','refs/heads/main').split()[0]==commit
    receipt=dict(status=status,completed_at=utc_now(),commit=commit,commit_url=f'https://github.com/KevorkSulahian/lewam_richer/commit/{commit}')
    atomic_json(ART/'completion.json',receipt)
    with v.batch_upload(force=True) as batch:batch.put_file(ART/'completion.json',f'/artifacts/preservation/{RUN_ID}/completion.json')
    assert b''.join(v.read_file(f'/artifacts/preservation/{RUN_ID}/completion.json'))==(ART/'completion.json').read_bytes();state(status,**receipt)


if __name__=='__main__':
    try:main()
    except Exception as exc:state('failed',error=f'{type(exc).__name__}: {exc}');raise
