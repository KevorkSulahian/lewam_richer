"""Wait for real user review; import it, commit, launch the authorized study once.

The watcher performs no annotation and no automatic failed-fit/evaluation retry.
It runs locally without a GPU; Modal controllers own all bounded paid work.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_review import review_complete
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.rss_fitting import ENGINEERING_DIR,EVALUATION_DIR
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EV=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
ART=ROOT.parent/'artifacts/rss_progress'


def run(*args,**kwargs):return subprocess.run(list(map(str,args)),cwd=ROOT,check=True,**kwargs)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--watch',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--hours',type=float,default=168);a=p.parse_args()
    assert 0<a.hours<=168
    manifest=json.loads((ART/'review/review.json').read_text());started=time.time()
    # Source-code changes while waiting require a deliberate new watcher invocation.
    names=['modal_lewam.py','modal_rss_study.py','scripts/rich/import_rss_review.py','scripts/rich/finish_rss_study.py']
    names+=sorted(str(p.relative_to(ROOT)) for p in (ROOT/'lewam/rich_supervision').glob('*.py'))
    names+=sorted(str(p.relative_to(ROOT)) for p in (ROOT/'scripts/rich').glob('*rss*') if p.is_file())
    pinned={name:file_sha256(ROOT/name) for name in names}
    while True:
        receipt=json.loads((EV/'engineering_readback_v2.json').read_text())
        assert receipt['status']=='passed' and receipt['archive_readback'] and receipt['active_own_containers']==0
        rows=json.loads((ART/'human_annotations.json').read_text()) if (ART/'human_annotations.json').exists() else []
        ready=review_complete(rows,manifest)
        atomic_json(ART/'continuation_watcher_status.json',dict(status='ready' if ready else 'waiting_for_actual_user_review',
            saved_judgments=len(rows),required=40,manifest_sha256=manifest['manifest_sha256'],updated_at=utc_now(),ml_submissions=0))
        if ready:break
        if not a.watch:return
        if time.time()-started>=a.hours*3600:
            atomic_json(ART/'continuation_watcher_status.json',dict(status='watcher_expired_without_submission',updated_at=utc_now(),ml_submissions=0));return
        time.sleep(15)
    assert all(file_sha256(ROOT/name)==sha for name,sha in pinned.items()),'Code changed during wait; stop before submission'
    parity=json.loads((EV/ENGINEERING_DIR/'parity.json').read_text())
    assert parity['status']=='passed' and parity['profile']['projected_ten_pass_seconds_with_50percent_margin']<4140
    assert json.loads((EV/EVALUATION_DIR/'cross_runtime.json').read_text())['status']=='passed'
    if not a.launch:return
    claim=ART/'continuation_submission.claim';claim.mkdir()  # Fail closed on any ambiguous earlier attempt.
    atomic_json(claim/'owner.json',dict(pid=os.getpid(),created_at=utc_now(),pinned_sources=pinned))
    assert not (EV/'call_study_controller_v1.json').exists(),'Study already submitted; follow existing receipt'
    run(sys.executable,'scripts/rich/import_rss_review.py',timeout=600)
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip(),'Unrelated staged changes'
    run('git','add',EV/'human_review_completion.json')
    run('git','commit','-m','Preserve completed blinded human review before RSS fitting')
    run('git','push','origin','HEAD:main')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    run(sys.executable,'-m','modal','run','--detach','modal_rss_study.py',timeout=600)
    assert (EV/'call_study_controller_v1.json').exists()
    run('git','add',EV/'call_study_controller_v1.json')
    run('git','commit','-m','Record authorized single-use RSS continuation launch')
    run('git','push','origin','HEAD:main')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    atomic_json(ART/'continuation_watcher_status.json',dict(status='study_started_following_owned_controllers',updated_at=utc_now(),ml_submissions=1))
    run(sys.executable,'scripts/rich/finish_rss_study.py','--wait','--commit')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        atomic_json(ART/'continuation_watcher_status.json',dict(status='stopped_for_audit',error=f'{type(exc).__name__}: {exc}',updated_at=utc_now(),automatic_retry=False))
        raise
