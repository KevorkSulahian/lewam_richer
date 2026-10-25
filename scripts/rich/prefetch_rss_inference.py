"""Read-only prefetch of locked recorded videos while independent CPU audit runs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import modal
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;art=ROOT.parent/'artifacts/rss_progress'
    lock=json.loads((ev/'final_lock.json').read_text());assert lock['status']=='locked'
    directory=art/'publication/viewer/media';volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    remote='/results/rich_supervision/modal/'+RUN_ID;tasks=[]
    for key,model in lock['models'].items():
        for noise in (9107001,9107002):
            case=f'confirmation_{key}_p{model["passes"]}_n{noise}';path=ev/'evaluations'/case/'outcome.json';outcome=json.loads(path.read_text())
            assert outcome['status']=='passed' and outcome['checkpoint_sha256']==model['checkpoint_sha256'] and len(outcome['records'])==50
            for row in outcome['records']:
                tasks.append((remote+'/evaluations/'+case+'/'+row['episode_id']+'.mp4',directory/(key+'_n'+str(noise))/(row['episode_id']+'.mp4'),row['video_sha256']))
    assert len(tasks)==1900 and len({str(r[1]) for r in tasks})==1900
    def download(task):
        remote_path,path,sha=task
        if path.exists() and file_sha256(path)==sha:return 0
        data=b''.join(volume.read_file(remote_path));assert hashlib.sha256(data).hexdigest()==sha,remote_path
        path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.mp4.part');temporary.write_bytes(data);temporary.replace(path)
        return len(data)
    completed=0;downloaded=0;started=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(download,t) for t in tasks]):
            downloaded+=future.result();completed+=1
            if completed%100==0:
                record=dict(status='prefetching',completed=completed,total=len(tasks),downloaded_bytes=downloaded,seconds=time.monotonic()-started,updated_at=utc_now(),full_native_audit_still_required=True)
                atomic_json(art/'prefetch_status.json',record);print(json.dumps(record),flush=True)
    atomic_json(art/'prefetch_status.json',dict(status='complete_video_hash_checks',completed=completed,total=len(tasks),downloaded_bytes=downloaded,seconds=time.monotonic()-started,updated_at=utc_now(),full_native_audit_still_required=True))


if __name__=='__main__':main()
