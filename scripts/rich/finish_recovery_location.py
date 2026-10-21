"""Bounded durable completion: no ML submissions; verifies/reports/archives/pushes."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.recovery_location import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID;ART=ROOT.parent/'artifacts/recovery_location'


def state(phase,**fields):atomic_json(ART/'automation_status.json',dict(phase=phase,updated_at=utc_now(),run_id=RUN_ID,**fields))
def run(*args):
    print(json.dumps(dict(command=list(map(str,args)),at=utc_now())),flush=True)
    return subprocess.run(list(map(str,args)),cwd=ROOT,check=True)
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    import modal
    ART.mkdir(parents=True,exist_ok=True)
    with (ART/'automation_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),started_at=utc_now(),git_head=git('rev-parse','HEAD')),f)
    guarded=[ROOT/'AGENTS.md',EXP/'RECOVERY_LOCATION_RUN.md',EXP/'RECOVERY_LOCATION_STATUS.md',*list((ROOT/'scripts/rich').glob('*recovery_location*'))]
    hashes={str(p):file_sha256(p) for p in guarded};initial_head=git('rev-parse','HEAD')
    atomic_json(ART/'automation_guard.json',dict(git_head=initial_head,hashes=hashes))
    volume=modal.Volume.from_name('lewam-rich-supervision-storage');remote=f'/results/rich_supervision/modal/{RUN_ID}/recovery_location'
    deadline=time.monotonic()+21600
    while True:
        if (ART/'AUTOMATION_STOP').exists():state('stopped_by_local_sentinel');return
        if time.monotonic()>deadline:raise TimeoutError('Bounded six-hour wait expired')
        try:summary=json.loads(b''.join(volume.read_file(remote+'/controller_summary.json')))
        except FileNotFoundError:
            try:
                calls=json.loads(b''.join(volume.read_file(remote+'/controller_calls.json')));stage=calls[-1]['stage'] if calls else None
                state('waiting_for_bounded_compute',active_stage=stage)
            except FileNotFoundError:state('waiting_for_controller_startup')
            except (TimeoutError,modal.exception.ConnectionError) as exc:state('waiting_after_transport_error',error=str(exc))
            time.sleep(30);continue
        except (TimeoutError,modal.exception.ConnectionError) as exc:state('waiting_after_transport_error',error=str(exc));time.sleep(30);continue
        if summary['status']!='passed':raise RuntimeError(f'Pilot stopped at gate: {summary}')
        break
    if git('rev-parse','HEAD')!=initial_head:raise RuntimeError('Concurrent HEAD change; preserve work and stop automatic publication')
    for name,digest in hashes.items():
        if file_sha256(Path(name))!=digest:raise RuntimeError(f'Concurrent edit: {name}')
    state('synchronizing');run(sys.executable,'scripts/rich/sync_recovery_location.py')
    state('independent_analysis');run(sys.executable,'scripts/rich/analyze_recovery_location.py')
    state('building_visual_report');run(sys.executable,'scripts/rich/report_recovery_location.py')
    viewer=ROOT.parent/'artifacts/recovery_location_viewer';log=(ART/'viewer_server.log').open('ab')
    server=subprocess.Popen([sys.executable,'scripts/rich/serve_inference.py','--directory',str(viewer),'--port','4186'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(30):
        try:
            with urllib.request.urlopen('http://127.0.0.1:4186/data.json',timeout=2) as response:assert response.read()==(viewer/'data.json').read_bytes()
            break
        except OSError:time.sleep(1)
    else:raise RuntimeError('Viewer server startup failed')
    chrome_log=(ART/'browser.log').open('ab')
    chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox',
        '--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=9229','--user-data-dir='+str(ART/'chrome_profile'),'about:blank'],
        stdin=subprocess.DEVNULL,stdout=chrome_log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for _ in range(30):
            try:urllib.request.urlopen('http://127.0.0.1:9229/json/version',timeout=2).close();break
            except OSError:time.sleep(1)
        else:raise RuntimeError('Dedicated browser startup failed')
        state('browser_validation');run('/home/hero/.local/bin/node','scripts/rich/verify_recovery_location_viewer.mjs',viewer,'http://127.0.0.1:4186/')
    finally:chrome.terminate();chrome.wait(timeout=20)
    comp=json.loads((EV/'recovery_location/comparison.json').read_text());scores={key:r['successes'] for key,r in comp['outcomes'].items()}
    (EXP/'RECOVERY_LOCATION_STATUS.md').write_text('# Recovery plus location pilot complete\n\nMeasured native successes out of30 per noise seed: '+json.dumps(scores)+
        '\n\nEach arm completed ten exact full passes,586,230 presentations and9,160 updates. The visual report and all180 recordings (120 new +60 reused) are complete. '
        'No automatic promotion, sealed test or additional ML stages. See RECOVERY_LOCATION_REPORT.md and evidence/modal/'+RUN_ID+'/recovery_location/comparison.json.\n')
    agents=ROOT/'AGENTS.md';text=agents.read_text();anchor='# Project collaboration preferences\n'
    agents.write_text(text.replace(anchor,anchor+'\n- The recovery/location full-pass pilot `'+RUN_ID+'` is COMPLETE. Scores/limits are in `RECOVERY_LOCATION_REPORT.md` and status; no more ML work is queued. Both arms saw every58,623 eligible action-start row ten times (9,160 updates each). Preserve all outcomes and original P overlap; do not rerun completed stages or promote a favorable seed. Full data/checkpoints/traces stay outside Git on dedicated LeWAM Volume.\n',1))
    state('persistent_readback_and_project_only_shutdown');run(sys.executable,'scripts/rich/verify_recovery_location_artifacts.py')
    if git('diff','--cached','--name-only'):raise RuntimeError('Preserve unrelated staged work')
    paths=['AGENTS.md','experiments/rich_supervision/RECOVERY_LOCATION_REPORT.md','experiments/rich_supervision/RECOVERY_LOCATION_STATUS.md',
        f'experiments/rich_supervision/evidence/modal/{RUN_ID}',*['experiments/rich_supervision/figures/'+n for n in json.loads((EV/'recovery_location/report_build.json').read_text())['figure_sha256']]]
    run('git','add',*paths);run('git','diff','--cached','--check','--','.',f':!experiments/rich_supervision/evidence/modal/{RUN_ID}/*_source/source/**')
    run('git','commit','-m','Complete ten-pass recovery and location comparison with verified inference')
    run('git','push','origin','HEAD:main');head=git('rev-parse','HEAD');assert git('ls-remote','origin','refs/heads/main').split()[0]==head
    receipt=dict(status='passed',completed_at=utc_now(),commit=head,commit_url=f'https://github.com/KevorkSulahian/lewam_richer/commit/{head}')
    atomic_json(ART/'completion.json',receipt)
    with volume.batch_upload(force=True) as batch:batch.put_file(ART/'completion.json',f'/artifacts/recovery_location/{RUN_ID}/completion.json')
    assert b''.join(volume.read_file(f'/artifacts/recovery_location/{RUN_ID}/completion.json'))==(ART/'completion.json').read_bytes()
    state('complete',**receipt)


if __name__=='__main__':
    try:main()
    except Exception as exc:state('failed',error=f'{type(exc).__name__}: {exc}');raise
