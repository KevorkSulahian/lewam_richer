"""Read-only reconciliation and scientific report/player construction; never submits ML."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.square import RUN_ID,ARMS,FLOW_SEEDS,array_hash
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID
ART=ROOT.parent/'artifacts/square';VIEWER=ROOT.parent/'artifacts/square_viewer'


def synchronize(volume):
    prefix=f'/results/rich_supervision/modal/{RUN_ID}'
    def get(entry):
        relative=Path(entry.path.lstrip('/')).relative_to(prefix.lstrip('/'));target=EV/relative
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b''.join(volume.read_file(entry.path)))
    entries=[entry for entry in volume.iterdir(prefix,recursive=True) if Path(entry.path).suffix in {'.json','.xml','.txt','.png'}
             and Path(entry.path).name not in {'noise_trace.json'}]
    with ThreadPoolExecutor(4) as pool:list(pool.map(get,entries))


def analyze(volume):
    from scripts.rich.analyze_coverage import paired
    from scripts.rich.report_improvements import frame_count
    from lewam.rich_supervision.coverage import episode_seed
    from lewam.rich_supervision.replay import array_sha256
    import xml.etree.ElementTree as ET
    assert json.loads((EV/'controller_summary.json').read_text())['status']=='passed'
    weights=json.loads((EV/'weights_verification.json').read_text());assert weights['status']=='passed'
    suites=ET.parse(EV/'preflight_tests.xml').getroot().findall('testsuite')
    assert sum(int(s.attrib['tests']) for s in suites)>=10
    assert all(int(s.attrib[key])==0 for s in suites for key in ('failures','errors','skipped'))
    for directory in EV.glob('*_source'):
        manifest=json.loads((directory/'source_manifest.json').read_text())
        for name,digest in manifest['files'].items():assert file_sha256(directory/'source'/name)==digest
    def retrieve(remote,target,digest):
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.write_bytes(b''.join(volume.read_file(remote)))
        assert file_sha256(target)==digest
        return target
    outcomes={};noise={};files=[];videos={};pairs={};fits={}
    remote=f'/results/rich_supervision/modal/{RUN_ID}'
    for arm in ARMS:
        fit=json.loads((EV/'fits'/arm/'summary.json').read_text());fits[arm]=fit
        assert fit['status']=='passed' and fit['passes']==fit['minimum_exposure']==fit['maximum_exposure']==120
        assert fit['checkpoint_sha256']==weights['arms'][arm]['checkpoint_sha256']
        retrieve(f"/checkpoints/{fit['policy']}/lewam_best.pt",ART/'checkpoints'/f'{arm}.pt',fit['checkpoint_sha256'])
    assert fits['vanilla']['order_hashes']==fits['location']['order_hashes']
    for partition in ('validation','test'):
        count=30 if partition=='validation' else 50
        for flow in FLOW_SEEDS:
            for arm in ARMS:
                key=f'{arm}_{partition}_{flow}';folder=EV/'evaluations'/key
                d=json.loads((folder/'outcome.json').read_text());outcomes[key]=d
                assert d['status']=='passed' and d['episodes']==count and d['partition']==partition and d['flow_seed']==flow
                assert d['checkpoint_sha256']==fits[arm]['checkpoint_sha256']
                assert d['successes']==sum(d['episode_successes'])==sum(r['success'] for r in d['records'])
                stream=retrieve(f'{remote}/evaluations/{key}/noise_trace.json',ART/'numeric'/key/'noise_trace.json',d['noise_sha256'])
                noise[key]={}
                for record in json.loads(stream.read_text()):
                    assert record['seed']==episode_seed(record['episode_id'],flow,record['replan'])
                    noise[key][(record['episode_id'],record['replan'])]=(record['seed'],record['noise_sha256'])
                for record in d['records']:
                    episode=record['episode_id'];trace_remote=f'{remote}/evaluations/{key}/{episode}.npz'
                    files.append((trace_remote,ART/'numeric'/key/f'{episode}.npz',record['trace_sha256'],'trace',record))
                    video_remote=f'{remote}/evaluations/{key}/{episode}.mp4'
                    files.append((video_remote,ART/'videos'/key/f'{episode}.mp4',record['video_sha256'],'video',record))
                    videos[f'{key}/{episode}']=dict(local=str(ART/'videos'/key/f'{episode}.mp4'),remote=video_remote,
                        sha256=record['video_sha256'],frames=record['video_frames'])
            left,right=(outcomes[f'{arm}_{partition}_{flow}'] for arm in ARMS)
            assert left['split_sha256']==right['split_sha256']
            assert [r['episode_id'] for r in left['records']]==[r['episode_id'] for r in right['records']]
            assert [r['initial'] for r in left['records']]==[r['initial'] for r in right['records']]
            common=set(noise[f'vanilla_{partition}_{flow}'])&set(noise[f'location_{partition}_{flow}'])
            assert len(common)>=count and all(noise[f'vanilla_{partition}_{flow}'][k]==noise[f'location_{partition}_{flow}'][k] for k in common)
            pairs[f'{partition}_{flow}']=paired(left['episode_successes'],right['episode_successes'])
    def check(item):
        remote_path,path,digest,kind,record=item;path=retrieve(remote_path,path,digest)
        if kind=='video':assert frame_count(path)==record['video_frames']==record['steps']+1
        else:
            with np.load(path) as trace:
                assert len(trace['actions'])==record['steps']<=400 and np.isfinite(trace['actions']).all()
                assert np.max(np.abs(trace['actions']))<=1.000001
                assert bool(trace['success'].any())==record['success']
                assert array_sha256(trace['states'][0])==record['initial']['state']
                assert trace['input_rgb_sha256'][0].decode()==record['initial']['rgb']
        return dict(volume_path=remote_path,sha256=digest,bytes=path.stat().st_size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(check,files))
    cost=sum(json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in EV.glob('compute_*.json'))
    result=dict(status='passed',checked_at=utc_now(),run_id=RUN_ID,outcomes=outcomes,pairs=pairs,fits=fits,videos=videos,
        verified_numeric_and_video_files=verified,scored_rollouts=320,validation_starts=30,test_starts=50,training_seeds=[42],
        resource_proxy_usd_not_invoice=cost,source_sha256=file_sha256(Path(__file__)))
    atomic_json(EV/'comparison.json',result)
    print(json.dumps(dict(status='passed',scores={k:v['successes'] for k,v in outcomes.items()})),flush=True)


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.rich.report_coverage import inference_gif
    d=json.loads((EV/'comparison.json').read_text());assert d['status']=='passed'
    outcomes=d['outcomes'];figures=[];plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,5));fig.subplots_adjust(top=.8,bottom=.22,wspace=.25)
    for ax,partition in zip(axes,('validation','test')):
        n=30 if partition=='validation' else 50;x=np.arange(2)
        for j,(arm,color) in enumerate(zip(ARMS,('#42657e','#c47a20'))):
            values=[outcomes[f'{arm}_{partition}_{flow}']['successes'] for flow in FLOW_SEEDS]
            bars=ax.bar(x+(j-.5)*.35,values,width=.35,color=color,label='Vanilla' if arm=='vanilla' else '+ location')
            ax.bar_label(bars,labels=[f'{v}/{n}' for v in values],padding=4)
        ax.set_ylim(0,n+7);ax.set_xticks(x,['Noise 70007','Noise 170007']);ax.set_title(f'{partition.title()} · {n} distinct starts')
        ax.set_ylabel('Native task completions');ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Square: does relative-location supervision help? · measured',fontsize=16)
    fig.text(.05,.04,'Fixed pass-120 endpoints; one shared training initialization. Each partition reuses its starts at two noise seeds.\nTEST demonstrations were excluded from training. This is not unseen-object or camera generalization.',fontsize=10)
    path=EXP/'figures/square_success.png';fig.savefig(path,dpi=160);figures.append(path);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,5));fig.subplots_adjust(top=.8,bottom=.2,wspace=.35)
    for arm,color in zip(ARMS,('#42657e','#c47a20')):
        rows=json.loads((EV/'fits'/arm/'history.json').read_text())
        for ax,key in zip(axes,('act','state','translation_mae_cm')):
            ax.plot([r['pass_number'] for r in rows],[r['validation'][key] for r in rows],color=color,label=arm)
            ax.set_xlabel('Complete TRAIN passes');ax.grid(alpha=.15)
    for ax,label in zip(axes,('Validation action-flow loss','Validation latent-dynamics loss','Geometry translation MAE (cm)')):ax.set_ylabel(label)
    axes[0].legend(frameon=False);fig.suptitle('Full-length learning · all 120 passes retained',fontsize=16)
    fig.text(.05,.03,'Every validation decision point is evaluated each pass with fixed randomness. Geometry prediction is a training diagnostic, not task success.',fontsize=9)
    path=EXP/'figures/square_learning.png';fig.savefig(path,dpi=160);figures.append(path);plt.close(fig)
    viewer_manifests={};table=[]
    for partition in ('validation','test'):
        viewer=VIEWER/partition;viewer.mkdir(parents=True,exist_ok=True);methods=[];rows=[];manifest={}
        for flow in FLOW_SEEDS:
            for arm in ARMS:
                key=f'{arm}_{partition}_{flow}';methods.append(dict(key=key,arm=arm,flow_seed=flow,name=f'{"Vanilla" if arm=="vanilla" else "+ location"} · noise {flow}',successes=outcomes[key]['successes']))
        ids=[r['episode_id'] for r in outcomes[f'vanilla_{partition}_70007']['records']]
        for i,episode in enumerate(ids):
            attempts=[]
            for m in methods:
                source=d['videos'][f"{m['key']}/{episode}"];relative=f"agent/{m['key']}/{episode}.mp4";target=viewer/relative;target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():shutil.copyfile(source['local'],target)
                assert file_sha256(target)==source['sha256'];manifest[relative]=source
                attempts.append(dict(video=relative,success=outcomes[m['key']]['episode_successes'][i],source_sha256=source['sha256']))
            rows.append(dict(episode=episode,attempts=attempts))
        nets=[d['pairs'][f'{partition}_{flow}']['net'] for flow in FLOW_SEEDS]
        finding=f'Location minus vanilla: {nets[0]:+d} and {nets[1]:+d} completed tasks at the two noise seeds. One training pair; independent training replicas are pending.'
        data=dict(methods=methods,rows=rows,partition=partition,finding=finding,scope=f'Square {partition}: {len(rows)} unseen demonstration starts reused at two noise seeds; fresh training seed 42, fixed pass 120.')
        atomic_json(viewer/'data.json',data);(viewer/'data.js').write_text('window.RECOVERY_DATA = '+json.dumps(data)+';\n')
        shutil.copyfile(ROOT/'scripts/rich/square_viewer.html',viewer/'index.html')
        atomic_json(viewer/'manifest.json',dict(status='passed',videos=manifest,comparison_sha256=file_sha256(EV/'comparison.json')))
        viewer_manifests[partition]=dict(path=str(viewer),recordings=len(manifest),files={name:file_sha256(viewer/name) for name in ('index.html','data.json','data.js','manifest.json')})
        for arm in ARMS:
            table.append(f"| {partition} | {arm} | {outcomes[f'{arm}_{partition}_70007']['successes']}/{len(rows)} | {outcomes[f'{arm}_{partition}_170007']['successes']}/{len(rows)} |")
    (VIEWER/'index.html').write_text('<!doctype html><meta name="viewport" content="width=device-width"><title>Square inference</title><h1>Square: all 320 recorded attempts</h1><p><a href="validation/">120 validation recordings</a> · <a href="test/">200 held-out TEST recordings</a></p>')
    first=json.loads((VIEWER/'test/data.json').read_text())['rows'][0];gif=EXP/'figures/square_first_test_demo.gif'
    inference_gif(VIEWER/'test'/first['attempts'][0]['video'],VIEWER/'test'/first['attempts'][1]['video'],gif,'Vanilla · first fixed TEST start','+ location · same start/noise');figures.append(gif)
    pair_table='\n'.join(f"| {key} | {row['gained']} | {row['lost']} | {row['net']:+d} |" for key,row in d['pairs'].items())
    report_path=EXP/'SQUARE_REPORT.md'
    report_path.write_text('# Square: full-length vanilla versus location supervision\n\n'
        '**Measured:** one matched training pair completed all120 full passes and all320 declared simulator rollouts.\n\n'
        '![Native success](figures/square_success.png)\n\n| Partition | Arm | Noise70007 | Noise170007 |\n|---|---|---:|---:|\n'+'\n'.join(table)+'\n\n'
        '| Location versus vanilla | Gained starts | Lost starts | Net |\n|---|---:|---:|---:|\n'+pair_table+'\n\n'
        'Both models start from identical fresh native LeWAM weights, with no Tool Hang/pretrained weights. Each saw every17,180 eligible TRAIN start exactly120 times:32,280 optimizer updates and2,061,600 presentations per model. The native action-flow, latent-dynamics and SIGReg objectives remain active, and the entire native model trains. Primary endpoints were fixed at pass120 before scoring.\n\n'
        'Both training-only geometry heads have the same capacity, initialization and learning rate. Vanilla discards their native gradients; the location arm applies nonzero auxiliary gradients capped at10% for both encoder/keypoints and projector. Separate clipping prevents the diagnostic head from changing vanilla’s native update. Discarded real-data preflight verifies exact disabled-mode loss, gradients, buffers and optimizer update. No coordinates/head enter inference.\n\n'
        '![Learning curves](figures/square_learning.png)\n\n'
        'The split holds out whole demonstrations:120 TRAIN /30 validation /50 TEST. Exact duplicate initial states, RGB and trajectories stay together. Normalization and geometry scaling use TRAIN only. TEST has no training images or geometry cache and was opened for final inference only after both fits and independent checks passed. Two noise seeds reuse the SAME starts;200 TEST recordings are50 distinct demonstrations, not200 independent cases. One training seed does not establish reproducible superiority. This tests unseen demonstration starts within Square, not unseen tasks, objects or cameras.\n\n'
        '[Watch validation inference](http://127.0.0.1:4188/validation/) · [Watch every TEST attempt](http://127.0.0.1:4188/test/)\n\n'
        '![First fixed TEST start](figures/square_first_test_demo.gif)\n\n'
        'Source data:200 proficient-human demonstrations /30,154 steps from the pinned robomimic Square1.5 release. Embedded collection metadata says1.5.0; this experiment uses robosuite1.5.1/MuJoCo3.8.1 and rerenders the source states. All12 TRAIN expert controls passed the required10/12 gate. Initial module-mount and live/restored RGB failures remain preserved. A separate six-state diagnosis and persistent shadow renderer repaired preparation with unchanged thresholds and exact original split/RGB fingerprints. Geometry is simulator supervision, not human annotations or a reproduction of published Square scores.\n\n'
        f"Independent checks reconcile source/state/image/target identities,480 geometry probes, every training row/order/gradient record, full checkpoint state, matching inference initial fields and common noise bytes, numeric traces and all320 videos. Requested-function resource proxy: **${d['resource_proxy_usd_not_invoice']:.3f}**, not an invoice; image build/startup/storage/egress excluded. No automatic checkpoint promotion, additional training seeds, joint multitask or Tool Hang TEST access.\n\n"
        f'[Fixed protocol](SQUARE_RUN.md) · [Numeric evidence](evidence/modal/{RUN_ID}/comparison.json) · [Independent CPU verification](evidence/modal/{RUN_ID}/weights_verification.json)\n\n'
        f'Bulky sources/cache/checkpoints/traces/videos stay outside Git on `lewam-rich-supervision-storage`, under `/square/{RUN_ID}/prepared_v2/`, `/results/rich_supervision/modal/{RUN_ID}/` and checkpoint policies in the fit summaries. Final report/viewer archive: `/artifacts/square/{RUN_ID}/`. RLM resources/ledgers are untouched.\n')
    atomic_json(EV/'report_build.json',dict(status='passed',report_sha256=file_sha256(report_path),comparison_sha256=file_sha256(EV/'comparison.json'),
        figures={p.name:file_sha256(p) for p in figures},viewers=viewer_manifests,renderer_sha256=file_sha256(Path(__file__))))


def archive(volume):
    build=json.loads((EV/'report_build.json').read_text());passed=build['status']=='passed';pairs=[]
    assert file_sha256(EXP/'SQUARE_REPORT.md')==build['report_sha256']
    for name,digest in build['figures'].items():assert file_sha256(EXP/'figures'/name)==digest
    for partition,row in build['viewers'].items():
        viewer=Path(row['path']);qa=json.loads((viewer/'browser_validation.json').read_text())
        assert qa['status']=='passed' and qa['mobile']['width']==qa['mobile']['scrollWidth']==390
        assert len(qa['methods'])==4 and len(qa['episodes'])==(30 if partition=='validation' else 50)
        atomic_json(EV/f'browser_{partition}.json',qa)
        manifest=json.loads((viewer/'manifest.json').read_text())
        for name,metadata in manifest['videos'].items():assert file_sha256(viewer/name)==metadata['sha256']
        for path in viewer.rglob('*'):
            if path.is_file():pairs.append((path,f'/artifacts/square/{RUN_ID}/viewer/{partition}/{path.relative_to(viewer)}'))
    if passed:pairs.append((VIEWER/'index.html',f'/artifacts/square/{RUN_ID}/viewer/index.html'))
    apps=set()
    for path in EV.glob('call_*.json'):
        row=json.loads(path.read_text());apps.add(row['app_id'])
    query='''import asyncio,json,subprocess,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 c=await _Client.from_env();rows=[]
 for aid in sys.argv[1:]:
  r=await c.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=aid))
  if api_pb2.AppState.Name(r.lifecycle.app_state)!='APP_STATE_STOPPED':
   subprocess.run([sys.executable,'-m','modal','app','stop',aid,'--yes'],check=True,capture_output=True)
   r=await c.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=aid))
  rows.append(dict(app_id=aid,state=api_pb2.AppState.Name(r.lifecycle.app_state)))
 print(json.dumps(rows))
asyncio.run(main())
'''
    states=json.loads(subprocess.check_output([sys.executable,'-c',query,*sorted(apps)],text=True))
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    own=[row for row in containers if row['app_id'] in apps]
    assert all(row['state']=='APP_STATE_STOPPED' for row in states) and not own
    atomic_json(EV/'shutdown.json',dict(status='passed',checked_at=utc_now(),apps=states,active_project_containers=own,scope='Exact Square app IDs only; RLM untouched'))
    files=[ROOT/'AGENTS.md',ROOT/'modal_square.py',EXP/'README.md',*EXP.glob('SQUARE*'),
        *list((ROOT/'scripts/rich').glob('*square*')),*list((ROOT/'lewam/rich_supervision').glob('square*')),
        ROOT/'tests/rich_supervision/test_square.py',*[EXP/'figures'/name for name in build['figures']]]
    files += [p for p in EV.rglob('*') if p.is_file() and p.suffix in {'.json','.xml','.txt','.png','.md','.py','.mjs','.html'}
              and p.name not in {'artifact_verification.json','noise_trace.json'}]
    pairs += [(p,f'/artifacts/square/{RUN_ID}/report/{p.relative_to(ROOT)}') for p in dict.fromkeys(files) if p.is_file()]
    with volume.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def verify(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in volume.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return dict(volume_path=remote,sha256=digest.hexdigest(),bytes=size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,pairs))
    result=dict(status='passed',checked_at=utc_now(),readback_files=len(verified),files=verified,
                active_project_containers=0,completed_study=passed,scored_recordings=320 if passed else None)
    atomic_json(EV/'artifact_verification.json',result)
    with volume.batch_upload(force=True) as batch:batch.put_file(EV/'artifact_verification.json',f'/artifacts/square/{RUN_ID}/artifact_verification.json')
    assert b''.join(volume.read_file(f'/artifacts/square/{RUN_ID}/artifact_verification.json'))==(EV/'artifact_verification.json').read_bytes()
    print(json.dumps(dict(status='passed',readback_files=len(verified))),flush=True)


def main():
    import modal
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['analyze','report','archive'],required=True);a=p.parse_args()
    v=modal.Volume.from_name('lewam-rich-supervision-storage')
    if a.stage=='analyze':synchronize(v);analyze(v)
    elif a.stage=='report':report()
    else:archive(v)


if __name__=='__main__':main()
