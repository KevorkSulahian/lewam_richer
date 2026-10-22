"""Bounded local completion worker, with source guards and no ML submissions."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.square import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from scripts.rich.complete_square import EXP,EV,ART,VIEWER,synchronize


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def state(phase,**fields):atomic_json(ART/'automation_status.json',dict(phase=phase,updated_at=utc_now(),run_id=RUN_ID,**fields))
def run(*args):
    print(json.dumps(dict(command=list(map(str,args)),at=utc_now())),flush=True)
    return subprocess.run(list(map(str,args)),cwd=ROOT,check=True)


def main():
    import modal
    ART.mkdir(parents=True,exist_ok=True)
    with (ART/'automation_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),created_at=utc_now(),git_head=git('rev-parse','HEAD')),f)
    head=git('rev-parse','HEAD');guarded=[ROOT/'AGENTS.md',EXP/'README.md',EXP/'SQUARE_RUN.md',EXP/'SQUARE_STATUS.md',ROOT/'modal_square.py',
        *list((ROOT/'scripts/rich').glob('*square*')),*list((ROOT/'lewam/rich_supervision').glob('square*'))]
    hashes={str(p):file_sha256(p) for p in guarded}
    atomic_json(ART/'automation_guard.json',dict(git_head=head,hashes=hashes))
    v=modal.Volume.from_name('lewam-rich-supervision-storage');prefix=f'/results/rich_supervision/modal/{RUN_ID}'
    deadline=time.monotonic()+93600
    while True:
        if (ART/'AUTOMATION_STOP').exists():state('stopped_by_local_sentinel');return
        if time.monotonic()>deadline:raise TimeoutError('Bounded26-hour completion wait expired; inspect exact Square app before continuing')
        try:summary=json.loads(b''.join(v.read_file(prefix+'/controller_summary.json')))
        except FileNotFoundError:
            try:
                calls=json.loads(b''.join(v.read_file(prefix+'/controller_calls.json')))
                state('waiting_for_bounded_compute',active_stage=calls[-1]['label'] if calls else None)
            except FileNotFoundError:state('waiting_for_controller_startup')
            except (TimeoutError,modal.exception.ConnectionError) as exc:state('waiting_after_transport_error',error=str(exc))
            time.sleep(30);continue
        except (TimeoutError,modal.exception.ConnectionError) as exc:
            state('waiting_after_transport_error',error=str(exc));time.sleep(30);continue
        break
    if git('rev-parse','HEAD')!=head:raise RuntimeError('Concurrent HEAD change; preserve work and stop automatic publication')
    for name,digest in hashes.items():
        if file_sha256(Path(name))!=digest:raise RuntimeError(f'Concurrent guarded edit: {name}')
    passed=summary['status']=='passed'
    if passed:
        state('independent_analysis');run(sys.executable,'scripts/rich/complete_square.py','--stage','analyze')
        state('building_report');run(sys.executable,'scripts/rich/complete_square.py','--stage','report')
        serverlog=(ART/'viewer_server.log').open('ab')
        subprocess.Popen([sys.executable,'scripts/rich/serve_inference.py','--directory',str(VIEWER),'--port','4188'],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=serverlog,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(30):
            try:
                with urllib.request.urlopen('http://127.0.0.1:4188/test/data.json',timeout=2) as response:
                    assert response.read()==(VIEWER/'test/data.json').read_bytes()
                break
            except OSError:time.sleep(1)
        else:raise RuntimeError('Square viewer startup failed')
        browserlog=(ART/'browser.log').open('ab')
        chrome=subprocess.Popen(['/home/hero/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome','--headless','--no-sandbox',
            '--disable-dev-shm-usage','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=9231',
            '--user-data-dir='+str(ART/'chrome_profile'),'about:blank'],stdin=subprocess.DEVNULL,stdout=browserlog,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(30):
                try:urllib.request.urlopen('http://127.0.0.1:9231/json/version',timeout=2).close();break
                except OSError:time.sleep(1)
            else:raise RuntimeError('Dedicated browser startup failed')
            state('browser_validation')
            for partition in ('validation','test'):
                run('/home/hero/.local/bin/node','scripts/rich/verify_square_viewer.mjs',VIEWER/partition,f'http://127.0.0.1:4188/{partition}/')
        finally:chrome.terminate();chrome.wait(timeout=20)
        status='complete_first_training_pair'
    else:
        state('synchronizing_failed_controller');synchronize(v);status='stopped_at_declared_gate'
        report=EXP/'SQUARE_REPORT.md';report.write_text('# Square study stopped at a gate\n\nStatus: '+status+'.\n\n'
            'The full requested comparison is not complete. No failed stage, fit or scored rollout was automatically retried.\n\n'
            'Controller result:\n\n```json\n'+json.dumps(summary,indent=2)+'\n```\n\n'
            f'All source/call/failure receipts remain under `evidence/modal/{RUN_ID}/` and the dedicated LeWAM Volume. No Tool Hang TEST or RLM resources were changed.\n')
        atomic_json(EV/'report_build.json',dict(status='gated',report_sha256=file_sha256(report),figures={},viewers={}))
    (EXP/'SQUARE_STATUS.md').write_text('# Square specialist study\n\nStatus: '+status+'.\n\n'
        'See [visual report](SQUARE_REPORT.md), [fixed contract](SQUARE_RUN.md), controller, independent verification and final shutdown/readback receipts. '
        'No additional ML calls are queued. Extra training seeds and joint multitask remain unlaunched; Tool Hang TEST remains closed.\n')
    p=ROOT/'AGENTS.md';text=p.read_text();anchor='# Project collaboration preferences\n'
    p.write_text(text.replace(anchor,anchor+f'\n- Square study `{RUN_ID}`: {status}. Read `experiments/rich_supervision/SQUARE_REPORT.md` and status before any continuation. No additional ML calls are queued; never duplicate completed fits or scored rollouts. Exact Square-only shutdown/readback receipts and all failed preparation gates are preserved. Extra training seeds, joint multitask, Tool Hang TEST and RLM changes are not launched.\n',1))
    p=EXP/'README.md';text=p.read_text();p.write_text(text.replace('# Rich-supervision experiment workspace\n','# Rich-supervision experiment workspace\n\n**Latest Square outcome:** '+status+'. See [visual report](SQUARE_REPORT.md) and [final status](SQUARE_STATUS.md). No further ML work is queued in this first pair.\n',1))
    state('persistent_readback_and_square_only_shutdown');run(sys.executable,'scripts/rich/complete_square.py','--stage','archive')
    if git('diff','--cached','--name-only'):raise RuntimeError('Preserve unrelated staged work')
    build=json.loads((EV/'report_build.json').read_text())
    paths=['AGENTS.md','experiments/rich_supervision/README.md','experiments/rich_supervision/SQUARE_STATUS.md','experiments/rich_supervision/SQUARE_REPORT.md',str(EV.relative_to(ROOT)),
        *['experiments/rich_supervision/figures/'+name for name in build['figures']]]
    run('git','add',*paths);run('git','diff','--cached','--check')
    run('git','commit','-m','Complete Square first-pair readout with verified artifacts and shutdown')
    run('git','push','origin','HEAD:main');commit=git('rev-parse','HEAD');assert git('ls-remote','origin','refs/heads/main').split()[0]==commit
    receipt=dict(status=status,completed_at=utc_now(),commit=commit,commit_url=f'https://github.com/KevorkSulahian/lewam_richer/commit/{commit}')
    atomic_json(ART/'completion.json',receipt)
    with v.batch_upload(force=True) as batch:batch.put_file(ART/'completion.json',f'/artifacts/square/{RUN_ID}/completion.json')
    assert b''.join(v.read_file(f'/artifacts/square/{RUN_ID}/completion.json'))==(ART/'completion.json').read_bytes()
    state(status,**receipt)


if __name__=='__main__':
    try:main()
    except Exception as exc:state('failed',error=f'{type(exc).__name__}: {exc}');raise
