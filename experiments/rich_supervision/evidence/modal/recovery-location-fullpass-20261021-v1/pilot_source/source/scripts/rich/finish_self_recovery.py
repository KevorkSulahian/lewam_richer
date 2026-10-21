"""Local bounded completion worker: wait for fixed jobs, verify/report/push results.

Never submits ML compute. Stops on validation failure or concurrent repository edits.
All subprocess output and live state stay in the project's external artifact folder.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.self_recovery import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now

EXP=ROOT/'experiments/rich_supervision'
EVIDENCE=EXP/'evidence/modal'/RUN_ID
ARTIFACTS=ROOT.parent/'artifacts/self_recovery_fit'


def run(*args):
    print(json.dumps({'command':list(map(str,args)),'at':utc_now()}),flush=True)
    return subprocess.run(list(map(str,args)),cwd=ROOT,check=True)


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def state(phase,**fields):
    atomic_json(ARTIFACTS/'automation_status.json',dict(phase=phase,updated_at=utc_now(),run_id=RUN_ID,**fields))


def update_documents():
    fit=EVIDENCE/'self_recovery_fit';comp=json.loads((fit/'comparison.json').read_text())
    scores={key:row['successes'] for key,row in comp['outcomes'].items()}
    summary='; '.join(f"{arm}: {scores[f'{arm}_70007']}/30 and {scores[f'{arm}_170007']}/30" for arm in ('frozen','ordinary','recovery'))
    block=f'''**Completed matched recovery-learning pilot:** {summary} at the two declared action-noise seeds.
Both copies started from P and received 1,280 equal updates. The recovery source
passed on five TRAIN demos (seven traces, 1,894 post-disturbance actions).
All 180 native inference recordings and 32 source attempts are retained; one fit
seed, thirty familiar validation starts reused twice, original P pretraining overlap.
Keep frozen P as the reference pending independent replicas. See the
[visual comparison](SELF_RECOVERY_FIT_REPORT.md), [all 180 recordings](http://127.0.0.1:4185/),
[source report](SELF_RECOVERY_REPORT.md) and [completion status](SELF_RECOVERY_STATUS.md).
No sealed test or final four-arm study; no ML work remains queued in this run.
'''
    readme=EXP/'README.md';text=readme.read_text();start=text.index('**New verified recovery source:**')
    end=text.index('**Completed recovery diagnosis',start)
    readme.write_text(text[:start]+block+'\n'+text[end:])
    (EXP/'SELF_RECOVERY_STATUS.md').write_text(f'''# Matched recovery-learning pilot complete

Run `{RUN_ID}` completed the fixed 32 TRAIN source attempts, both equal-update
fine-tunes and all six controlled evaluations. Measured: {summary}.
Five distinct TRAIN demos qualify; seven accepted traces supply 1,894 actual
post-disturbance actions. This is success-filtered self-imitation, not an independent
stronger expert or an unseen-generalization study. Frozen P remains the reference
pending independent replicas. No checkpoint is automatically promoted.

All 2,560 gradient records, exact frozen encoder/config/normalization, cached action
targets and strict native reloads passed independent checks. All 180 full native
inference recordings and 32 source attempts are hash-verified. Eight canonical fit
tests passed without skips; local suite102 passed with8 optional-dependency skips.
Desktop/mobile browser checks cover both players. Final persistent readback and
exact project-only app shutdown are recorded in `self_recovery_fit/artifact_verification.json`
and `shutdown.json` after completion verification. RLM resources remain untouched.

No more ML work is queued. Do not relaunch completed stages or old failed teachers.
The sealed test and final four-arm study remain untouched. Initial pre-inference
image/frame errors and pre-submission connection/upload failures remain preserved.
Read `SELF_RECOVERY_FIT_REPORT.md`, the fixed manifest and comparison receipts.
Reports/recordings persist on the dedicated LeWAM Volume; full paths and hashes
are in the final artifact receipt. Local players: source4184, learned comparison4185.
''')
    agents=ROOT/'AGENTS.md';text=agents.read_text();anchor='# Project collaboration preferences\n'
    instruction=f'\n- The matched self-recovery pilot is COMPLETE: {summary}. Both P copies received1,280 equal updates; seven verified TRAIN recovery traces across five demos,1,894 actions. All180 scored recordings and32 source attempts retained, eight canonical fit tests and independent CPU weights/data checks passed. Keep frozen P pending independent replicas; no automatic checkpoint promotion. Read `SELF_RECOVERY_FIT_REPORT.md` and `SELF_RECOVERY_STATUS.md`. No more ML calls queued; do not relaunch completed stages or pre-submission failures. Preserve every result, original normalization/pretraining overlap, sealed test and RLM separation.\n'
    agents.write_text(text.replace(anchor,anchor+instruction,1))
    implementation=EXP/'IMPLEMENTATION_STATUS.md';text=implementation.read_text();first,_,rest=text.partition('\n')
    implementation.write_text(first+'\n\n'+block.replace('(SELF_RECOVERY_FIT_REPORT.md)','(SELF_RECOVERY_FIT_REPORT.md)')+'\n'+rest)


def main():
    import modal
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    with (ARTIFACTS/'automation_started.json').open('x') as handle:
        json.dump(dict(pid=os.getpid(),started_at=utc_now(),git_head=git('rev-parse','HEAD'),
            worker_source_sha256=file_sha256(Path(__file__))),handle)
    initial_head=git('rev-parse','HEAD')
    guarded=[ROOT/'AGENTS.md',EXP/'README.md',EXP/'IMPLEMENTATION_STATUS.md',EXP/'SELF_RECOVERY_STATUS.md',
        ROOT/'scripts/rich/analyze_self_recovery_fit.py',ROOT/'scripts/rich/report_self_recovery_fit.py',
        ROOT/'scripts/rich/verify_self_recovery_artifacts.py',ROOT/'scripts/rich/self_recovery_fit_viewer.html',
        ROOT/'scripts/rich/verify_self_recovery_fit_viewer.mjs',Path(__file__)]
    hashes={str(p):file_sha256(p) for p in guarded}
    atomic_json(ARTIFACTS/'automation_guard.json',dict(git_head=initial_head,hashes=hashes))
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    remote=f'/results/rich_supervision/modal/{RUN_ID}/self_recovery_fit'
    deadline=time.monotonic()+10800;last_stage=None
    while True:
        if (ARTIFACTS/'AUTOMATION_STOP').exists():state('stopped_by_local_sentinel');return
        if time.monotonic()>deadline:raise TimeoutError('Bounded three-hour wait expired')
        try:
            summary=json.loads(b''.join(volume.read_file(remote+'/controller_summary.json')))
        except (TimeoutError,modal.exception.ConnectionError) as exc:
            state('waiting_after_transport_error',error=str(exc));time.sleep(30);continue
        except FileNotFoundError:
            try:
                calls=json.loads(b''.join(volume.read_file(remote+'/controller_calls.json')))
                label=calls[-1]['stage'] if calls else None
                state('waiting_for_evaluations',active_stage=label)
                if label!=last_stage:print(json.dumps(dict(active_stage=label,at=utc_now())),flush=True);last_stage=label
            except FileNotFoundError:state('waiting_for_controller_receipt')
            except (TimeoutError,modal.exception.ConnectionError) as exc:state('waiting_after_transport_error',error=str(exc))
            time.sleep(30);continue
        assert summary['status']=='passed',f'Controller stopped: {summary}'
        break
    if git('rev-parse','HEAD')!=initial_head:raise RuntimeError('Repository HEAD changed during compute; preserve concurrent work')
    for name,digest in hashes.items():
        if file_sha256(Path(name))!=digest:raise RuntimeError(f'Concurrent edit in guarded file: {name}')
    state('synchronizing_results');run(sys.executable,'scripts/rich/sync_self_recovery_fit.py')
    runtime=json.loads((EVIDENCE/'self_recovery_fit/runtime_verification.json').read_text())
    assert runtime['status']=='passed'
    state('independent_analysis');run(sys.executable,'scripts/rich/analyze_self_recovery_fit.py')
    state('building_visual_report');run(sys.executable,'scripts/rich/report_self_recovery_fit.py')
    viewer=ROOT.parent/'artifacts/self_recovery_fit_viewer'
    try:
        with urllib.request.urlopen('http://127.0.0.1:4185/data.json',timeout=2) as response:
            assert response.read()==(viewer/'data.json').read_bytes()
    except (OSError,urllib.error.URLError):
        log=(ARTIFACTS/'viewer_server.log').open('ab')
        subprocess.Popen([sys.executable,'scripts/rich/serve_inference.py','--directory',str(viewer),'--port','4185'],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(30):
            try:
                with urllib.request.urlopen('http://127.0.0.1:4185/data.json',timeout=2) as response:
                    assert response.read()==(viewer/'data.json').read_bytes();break
            except OSError:time.sleep(1)
        else:raise RuntimeError('Viewer server did not start')
    # Source-viewer QA already passed in this dedicated Chrome instance.
    state('browser_validation')
    run('node','scripts/rich/verify_self_recovery_fit_viewer.mjs',viewer,'http://127.0.0.1:4185/')
    update_documents()
    state('persistent_verification_and_shutdown');run(sys.executable,'scripts/rich/verify_self_recovery_artifacts.py')
    if git('diff','--cached','--name-only'):raise RuntimeError('Preserve unrelated staged work; completion push stopped')
    run('git','add','AGENTS.md','experiments/rich_supervision/README.md','experiments/rich_supervision/IMPLEMENTATION_STATUS.md',
        'experiments/rich_supervision/SELF_RECOVERY_STATUS.md','experiments/rich_supervision/SELF_RECOVERY_FIT_REPORT.md',
        'experiments/rich_supervision/evidence/modal/'+RUN_ID,
        'experiments/rich_supervision/figures/self_recovery_fit_scores.png',
        'experiments/rich_supervision/figures/self_recovery_fit_learning.png',
        'experiments/rich_supervision/figures/self_recovery_fit_first_demo.gif')
    allowed={'AGENTS.md','experiments/rich_supervision/README.md','experiments/rich_supervision/IMPLEMENTATION_STATUS.md',
        'experiments/rich_supervision/SELF_RECOVERY_STATUS.md','experiments/rich_supervision/SELF_RECOVERY_FIT_REPORT.md'}
    for name in git('diff','--cached','--name-only').splitlines():
        if name not in allowed and not name.startswith(f'experiments/rich_supervision/evidence/modal/{RUN_ID}/') and not name.startswith('experiments/rich_supervision/figures/self_recovery_fit_'):
            raise RuntimeError(f'Unexpected staged path; preserve concurrent work: {name}')
    run('git','diff','--cached','--check','--','.',f':!experiments/rich_supervision/evidence/modal/{RUN_ID}/*_source/source/**')
    run('git','commit','-m','Complete matched recovery action-learning pilot with verified visual results')
    run('git','push','origin','HEAD:main')
    head=git('rev-parse','HEAD');remote_head=git('ls-remote','origin','refs/heads/main').split()[0]
    assert head==remote_head
    completion=dict(status='passed',completed_at=utc_now(),commit=head,
        commit_url=f'https://github.com/KevorkSulahian/lewam_richer/commit/{head}',
        report_url='https://github.com/KevorkSulahian/lewam_richer/blob/main/experiments/rich_supervision/SELF_RECOVERY_FIT_REPORT.md')
    path=ARTIFACTS/'completion.json';atomic_json(path,completion)
    with volume.batch_upload(force=True) as batch:batch.put_file(path,f'/artifacts/self_recovery/{RUN_ID}/completion.json')
    assert b''.join(volume.read_file(f'/artifacts/self_recovery/{RUN_ID}/completion.json'))==path.read_bytes()
    state('complete',**completion);print(json.dumps(completion),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('failed',error=f'{type(exc).__name__}: {exc}');raise
