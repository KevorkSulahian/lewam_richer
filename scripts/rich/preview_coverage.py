"""Render the first completed matched inference pair while the fixed study continues."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,shutil,subprocess,sys
import modal,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.coverage import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from scripts.rich.analyze_coverage import paired
from scripts.rich.report_improvements import frame_count


def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'coverage_duration'
    preview=ROOT.parent/'artifacts/coverage_duration_preview';preview.mkdir(parents=True,exist_ok=True)
    final=ROOT.parent/'artifacts/coverage_duration_viewer';bulk=ROOT.parent/'artifacts/coverage_duration'/RUN_ID
    volume=modal.Volume.from_name('lewam-rich-supervision-storage');outcomes=[];executed=[];video_metadata={}
    keys=['frozen_70007','e5_70007']
    for key in keys:
        label=key+'_r0';o=json.loads((ev/'evaluations'/label/'outcome.json').read_text());assert o['status']=='passed'
        trace=bulk/label/'traces.npz';trace.parent.mkdir(parents=True,exist_ok=True)
        if not trace.exists():trace.write_bytes(b''.join(volume.read_file(f'/results/rich_supervision/modal/{RUN_ID}/coverage_duration/evaluations/{label}/traces.npz')))
        assert file_sha256(trace)==o['trace_sha256']
        arrays=np.load(trace);assert np.array_equal(arrays['terminated'].any(0),o['episode_successes'])
        executed.append(arrays['execution_masks'].sum(0).tolist());outcomes.append(o)
    assert outcomes[0]['initial']==outcomes[1]['initial']
    def clip(pair):
        model,index=pair;final_model=[0,2][model];name=f'env_{index}.mp4';o=outcomes[model]
        native=final/f'native/{final_model}/{name}';assert file_sha256(native)==o['videos'][name]['sha256']
        assert frame_count(native)==o['world_steps']
        cropped=final/f'agent/{final_model}/{name}';cropped.parent.mkdir(parents=True,exist_ok=True)
        if not cropped.exists():
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(native),'-vf','crop=224:224:16:16',
                '-an','-c:v','libx264','-crf','22','-preset','veryfast','-threads','1','-frames:v',str(executed[model][index]),
                '-movflags','+faststart',str(cropped)],check=True)
        assert frame_count(cropped)==executed[model][index]
        target=preview/f'agent/{model}/{name}';target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(cropped,target)
        return f'{model}/{index}',{'native_sha256':o['videos'][name]['sha256'],'agent_sha256':file_sha256(target),
            'agent_frames':executed[model][index]}
    with ThreadPoolExecutor(4) as pool:video_metadata=dict(pool.map(clip,[(m,i) for m in range(2) for i in range(30)]))
    records=json.loads((ev/'evaluations/frozen_70007_r0/allowlist.json').read_text())
    created_at=utc_now()
    data={'models':['Frozen P · noise 70007','Epoch 5 · noise 70007'],'arms':keys,
        'scores':[o['successes'] for o in outcomes],
        'paired':{keys[i]:paired(outcomes[0]['episode_successes'],o['episode_successes']) for i,o in enumerate(outcomes)},
        'rows':[{'index':i,'episode':r['episode_id'],'budget':r['budget'],
            'flags':[o['episode_successes'][i] for o in outcomes],'executed':[e[i] for e in executed],
            'categories':['success' if o['episode_successes'][i] else 'failure' for o in outcomes]} for i,r in enumerate(records)],
        'defaultRight':1,'intro':f'PARTIAL PREVIEW · snapshot at {created_at}. First declared checkpoint and noise seed only; five candidate evaluations were pending at build time. No training or rollout is selected or retried based on this preview.',
        'finding':'Measured: frozen 21/30, epoch 5 20/30. This first comparison shows no task gain. All thirty attempt pairs are available, including failures. The complete fixed comparison will include every checkpoint at both noise seeds.'}
    atomic_json(preview/'data.json',data);(preview/'data.js').write_text('window.COVERAGE_DATA = '+json.dumps(data)+';\n')
    html=(ROOT/'scripts/rich/coverage_viewer.html').read_text().replace('30 validation starts and two action-noise seeds.','30 validation starts and one completed action-noise seed at preview build time.')
    (preview/'index.html').write_text(html)
    atomic_json(preview/'manifest.json',{'scope':'partial_first_declared_pair_only','created_at':created_at,'completed_candidate_evaluations_at_build':1,
        'pending_candidate_evaluations_at_build':5,'recordings':video_metadata,'renderer_sha256':file_sha256(Path(__file__))})
    print(json.dumps({'status':'passed','preview':str(preview),'native_hashes_verified':60}))


if __name__=='__main__':main()
