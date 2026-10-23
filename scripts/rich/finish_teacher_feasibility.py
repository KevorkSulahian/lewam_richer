"""Bounded local reconciliation/report/archive worker; submits no ML calls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.teacher_feasibility import *
from lewam.rich_supervision.teacher_cache import read_shard
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID
ART=ROOT.parent/'artifacts/teacher';PREFIX=f'/results/rich_supervision/modal/{RUN_ID}'
def read(p):return json.loads(p.read_text())
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def state(phase,**fields):atomic_json(ART/'automation_status.json',dict(phase=phase,updated_at=utc_now(),**fields))
def run(*args):subprocess.run(list(map(str,args)),cwd=ROOT,check=True)

def stop_app():
    app_ids=[read(EV/'call_study.json')['app_id']]
    if (EV/'call_resume.json').exists():app_ids.append(read(EV/'call_resume.json')['app_id'])
    if (EV/'local_supervisor_pre_gpu_failure.json').exists():app_ids.append(read(EV/'local_supervisor_pre_gpu_failure.json')['app_id'])
    query="""import asyncio,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 client=await _Client.from_env()
 r=await client.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=sys.argv[1]))
 print(api_pb2.AppState.Name(r.lifecycle.app_state))
asyncio.run(main())
"""
    states={}
    for app_id in app_ids:
        lifecycle=subprocess.check_output([sys.executable,'-c',query,app_id],text=True).strip()
        if lifecycle!='APP_STATE_STOPPED':
            run(sys.executable,'-m','modal','app','stop',app_id,'--yes')
            lifecycle=subprocess.check_output([sys.executable,'-c',query,app_id],text=True).strip()
        assert lifecycle=='APP_STATE_STOPPED';states[app_id]=lifecycle
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    own=[r for r in containers if r['app_id'] in app_ids];assert not own
    atomic_json(EV/'shutdown.json',dict(status='passed',apps=states,active_project_containers=own,
        scope='Exact isolated teacher apps only; scoring, viewers and RLM untouched'))

def reconcile(v,summary):
    import numpy as np
    from PIL import Image
    for entry in v.iterdir(PREFIX,recursive=True):
        relative=Path(entry.path.lstrip('/')).relative_to(PREFIX.lstrip('/'))
        if relative.suffix in {'.json','.log'}:
            path=EV/relative;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b''.join(v.read_file(entry.path)))
    manifest=read(EV/'launch_source/manifest.json')
    for name,digest in manifest['files'].items():assert file_sha256(EV/'launch_source/source'/name)==digest
    passed=summary['status']=='technical_smoke_passed_semantic_quality_pending'
    verified=[]
    if passed:
        smoke=read(EV/'smoke.json');prepared=read(EV/'prepared.json')
        assert smoke['status']=='passed' and smoke['image_rows']==96 and smoke['dimension']==768
        assert smoke['policy_updates']==0 and not smoke['test_access'] and not smoke['cd_policy_fits']
        expected=dict(smoke['files'])
        expected.update({'inputs/'+r['file']:r['png_sha256'] for r in prepared['rows']})
        expected['inputs/split.json']=file_sha256(EV/'inputs/split.json')
        def fetch(item):
            name,digest=item;path=ART/'run'/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b''.join(v.read_file(PREFIX+'/'+name)))
            assert file_sha256(path)==digest
            return dict(path=PREFIX+'/'+name,sha256=digest,bytes=path.stat().st_size)
        with ThreadPoolExecutor(4) as pool:verified=list(pool.map(fetch,expected.items()))
        split=read(EV/'inputs/split.json')
        for partition in ('train','validation'):
            rows=read(ART/'run/cache'/partition/'rows.json')
            assert len(rows)==48
            vectors=read_shard(ART/'run/cache'/partition,rows,split,partition)
            assert vectors.shape==(48,768)
            for row in rows:
                assert row['teacher_revision']==REVISION and row['teacher_weights_sha256']==WEIGHTS_SHA256
                assert row['runtime_sha256']==file_sha256(EV/'runtime.json')
                assert row['preprocessing_sha256']==file_sha256(EV/'preprocessing.json')
        for row in prepared['rows']:
            rgb=np.asarray(Image.open(ART/'run/inputs'/row['file']).convert('RGB'))
            assert hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()==row['crop_rgb_sha256']
        similarity=np.load(ART/'run/validation_similarity.npy',allow_pickle=False)
        val=np.load(ART/'run/cache/validation/vectors.npy',allow_pickle=False)
        assert similarity.shape==(48,48) and np.allclose(similarity,val@val.T,atol=2e-6)
    atomic_json(EV/'reconciliation.json',dict(status='passed' if passed else 'preserved_failed_gate',verified=verified,
        source_verified=True,policy_updates=0,test_access=False,semantic_quality_pending=True))
    return passed

def report(passed):
    (EXP/'figures').mkdir(parents=True,exist_ok=True)
    figures=[]
    if passed:
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from PIL import Image
        prepared=read(EV/'prepared.json');smoke=read(EV/'smoke.json')
        selected=[r for r in prepared['rows'] if r['partition']=='validation' and r['crop_index']==0]
        fig,axes=plt.subplots(3,4,figsize=(11,8.7))
        for i,row in enumerate(selected):
            ax=axes[i%3,i//3];ax.imshow(Image.open(ART/'run/inputs'/row['file']));ax.axis('off')
            ax.set_title(f"{row['episode_id']} · frame{row['frame_index_episode']}",fontsize=8)
        fig.suptitle('Actual fixed validation inputs · whole-observation center crops\nOther three Q crops are also encoded; no annotation boxes select inputs.',fontsize=12)
        fig.tight_layout(rect=[0,0,1,.94]);path=EXP/'figures/teacher_smoke_inputs.png';fig.savefig(path,dpi=140);plt.close(fig);figures.append(path)
        similarity=np.load(ART/'run/validation_similarity.npy',allow_pickle=False)
        fig,ax=plt.subplots(figsize=(8,6.6));image=ax.imshow(similarity,vmin=-1,vmax=1,cmap='coolwarm')
        ax.set(title='Measured image-embedding similarity ·48 validation crops',xlabel='Fixed image/crop index',ylabel='Fixed image/crop index')
        fig.colorbar(image,ax=ax,label='Cosine similarity');fig.text(.05,.02,'Descriptive only: no human-gold retrieval or pose-accuracy gate has passed.',fontsize=9)
        fig.tight_layout(rect=[0,.04,1,1]);path=EXP/'figures/teacher_smoke_similarity.png';fig.savefig(path,dpi=150);plt.close(fig);figures.append(path)
        text=(f"# Semantic teacher technical feasibility\n\nThe isolated image/cache smoke passed. **Semantic usefulness and G4 remain pending.** No policy was trained or evaluated.\n\n"
            f"| Measured check | Result |\n|---|---:|\n| Exact Q image crops |96 (48 TRAIN /48 validation)|\n| Embedding dimension |768|\n| Same-runtime repeat maximum component error |{smoke['repeated_max_absolute_error']:.8g}|\n"
            f"| Vector norm range |{smoke['norm_min']:.6f}–{smoke['norm_max']:.6f}|\n| Warmed image throughput |{smoke['images_per_second']:.2f}/s|\n| Peak allocated GPU memory |{smoke['peak_gpu_allocated_bytes']/2**30:.3f} GiB|\n| Policy updates / TEST access |0 / no|\n\n"
            "![Actual validation inputs](figures/teacher_smoke_inputs.png)\n\n![Measured image similarity](figures/teacher_smoke_similarity.png)\n\n"
            "The completed CPU preparation was retained when its waiting controller was moved to local supervision after the observed Square controller preemption. Only one image GPU smoke was submitted; no completed ML stage was retried.\n\nThe frozen teacher uses image+text modules in BF16, with audio disabled, exact whole-observation Q crops and no box-conditioned selection. All source/crop/model/runtime identities and separate TRAIN/validation shards passed numeric/checksum readback. Repeated inference is checked only within this pinned runtime; no cross-hardware identity is claimed. Two unreviewed phrases test the text API; they are not a semantic evaluation.\n\n"
            "The matrix does not show whether the embeddings capture the tool's task-critical position or orientation. Reviewed retrieval against challenging alternatives, verified pose-sensitivity probes, complete cache extraction, native student projection-head integration, C/D pilots and the full12-fit study remain unimplemented or gated. Improved embeddings or cosine alignment alone would not establish improved task completion.\n")
    else:
        text='# Semantic teacher feasibility stopped at a gate\n\nNo technical success or semantic/control improvement is claimed. All logs and failed receipts are preserved; no automatic retry, replacement teacher, cache expansion or policy fit.\n\n```json\n'+json.dumps(read(EV/'controller_summary.json'),indent=2)+'\n```\n'
    text+='\n[Fixed protocol](TEACHER_FEASIBILITY_RUN.md). Model/checkpoint bytes, exact crops, cache vectors and logs remain on dedicated LeWAM storage; Git contains small receipts and figures. Human-gold and expert-correction gates remain pending. RLM resources are unchanged.\n'
    (EXP/'TEACHER_FEASIBILITY_REPORT.md').write_text(text)
    atomic_json(EV/'report_build.json',dict(status='passed' if passed else 'gated',report_sha256=file_sha256(EXP/'TEACHER_FEASIBILITY_REPORT.md'),figures={p.name:file_sha256(p) for p in figures}))
    return figures

def main():
    import modal,aiohttp
    ART.mkdir(parents=True,exist_ok=True)
    with (ART/'automation_started.json').open('x') as handle:json.dump(dict(pid=os.getpid(),created_at=utc_now(),git_head=git('rev-parse','HEAD')),handle)
    guarded=[ROOT/'modal_teacher_feasibility.py',ROOT/'scripts/rich/teacher_feasibility.py',Path(__file__),
        ROOT/'lewam/rich_supervision/teacher_feasibility.py',ROOT/'lewam/rich_supervision/teacher_cache.py',EXP/'TEACHER_FEASIBILITY_RUN.md']
    hashes={str(p):file_sha256(p) for p in guarded}
    v=modal.Volume.from_name('lewam-rich-supervision-storage');deadline=time.monotonic()+43200
    while True:
        if (ART/'AUTOMATION_STOP').exists():state('stopped_by_user_sentinel');return
        if time.monotonic()>deadline:raise TimeoutError('Bounded teacher wait expired')
        try:
            summary=json.loads(b''.join(v.read_file(PREFIX+'/controller_summary.json')));break
        except FileNotFoundError:state('waiting_for_teacher_controller')
        except (OSError,TimeoutError,modal.exception.ConnectionError,aiohttp.ClientError) as exc:state('waiting_after_transport_error',error=str(exc))
        time.sleep(30)
    state('reconciling');passed=reconcile(v,summary);stop_app();figures=report(passed)
    # The score worker has its own immutable-HEAD guard. Let it publish first.
    score_completion=ROOT.parent/'artifacts/square_score/completion.json'
    while not score_completion.exists():
        if (ART/'AUTOMATION_STOP').exists():state('stopped_by_user_sentinel');return
        if time.monotonic()>deadline:raise TimeoutError('Score report publication prerequisite did not finish; teacher app already stopped')
        state('waiting_for_score_publication');time.sleep(30)
    assert git('rev-parse','HEAD')==read(score_completion)['commit'],'Unexpected concurrent HEAD change'
    assert all(file_sha256(Path(name))==digest for name,digest in hashes.items()),'Concurrent teacher source edit'
    status='technical_smoke_complete_quality_pending' if passed else 'stopped_at_gate'
    (EXP/'TEACHER_FEASIBILITY_STATUS.md').write_text(f'# Semantic teacher feasibility\n\nStatus: {status}.\n\nRead [visual report](TEACHER_FEASIBILITY_REPORT.md). No more ML calls queued. Human-gold retrieval and C/D policy training remain pending.\n')
    p=ROOT/'AGENTS.md';s=p.read_text();anchor='# Project collaboration preferences\n';p.write_text(s.replace(anchor,anchor+f'\n- Teacher feasibility `{RUN_ID}`: {status}. Read `TEACHER_FEASIBILITY_REPORT.md`; no more calls queued, no policy fit/TEST/full cache. Never duplicate single-use stages; semantic quality/G4 still pending.\n',1))
    p=EXP/'IMPLEMENTATION_STATUS.md';s=p.read_text().replace('Not implemented/run; cached teacher metadata is not inference evidence',
        'Technical image/cache smoke passed; human-gold semantic quality, full cache and C/D integration/pilots pending' if passed else 'Isolated image/cache feasibility attempted; see preserved teacher gate failure. G4 remains pending');p.write_text(s)
    state('archiving_and_readback')
    files=[ROOT/'AGENTS.md',*guarded,*EV.rglob('*'),*figures,*EXP.glob('TEACHER_FEASIBILITY*'),EXP/'IMPLEMENTATION_STATUS.md']
    archive=f'/artifacts/teacher/{RUN_ID}'
    pairs=[(p,archive+'/report/'+str(p.relative_to(ROOT))) for p in files if p.is_file() and p.suffix!='.pyc']
    pairs.extend((p,archive+'/run/'+str(p.relative_to(ART/'run'))) for p in (ART/'run').rglob('*') if p.is_file())
    pairs=list(dict.fromkeys(pairs))
    with v.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def verify(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in v.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return dict(volume_path=remote,sha256=digest.hexdigest(),bytes=size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,pairs))
    atomic_json(EV/'artifact_verification.json',dict(status='passed',files=verified))
    with v.batch_upload(force=True) as batch:batch.put_file(EV/'artifact_verification.json',archive+'/artifact_verification.json')
    assert b''.join(v.read_file(archive+'/artifact_verification.json'))==(EV/'artifact_verification.json').read_bytes()
    assert not git('diff','--cached','--name-only'),'Preserve unrelated staged work'
    run('git','add','AGENTS.md',str(EV.relative_to(ROOT)),'experiments/rich_supervision/TEACHER_FEASIBILITY_STATUS.md',
        'experiments/rich_supervision/TEACHER_FEASIBILITY_REPORT.md','experiments/rich_supervision/IMPLEMENTATION_STATUS.md',
        *[str(p.relative_to(ROOT)) for p in figures])
    run('git','diff','--cached','--check');run('git','commit','-m','Report isolated semantic teacher feasibility with cache and archive verification')
    run('git','push','origin','HEAD:main');commit=git('rev-parse','HEAD');assert git('ls-remote','origin','refs/heads/main').split()[0]==commit
    receipt=dict(status=status,commit=commit,commit_url=f'https://github.com/KevorkSulahian/lewam_richer/commit/{commit}',completed_at=utc_now())
    atomic_json(ART/'completion.json',receipt)
    with v.batch_upload(force=True) as batch:batch.put_file(ART/'completion.json',archive+'/completion.json')
    assert b''.join(v.read_file(archive+'/completion.json'))==(ART/'completion.json').read_bytes()
    state(status,**receipt)

if __name__=='__main__':
    try:main()
    except Exception as exc:state('failed',error=f'{type(exc).__name__}: {exc}');raise
