"""Independent saved-artifact audit; no training, simulator calls or rescoring."""
from pathlib import Path
import json,sys,subprocess
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.history_pilot import epoch_schedule
RUN=ROOT.parent/'artifacts/research_v2/history_pilot_execution_v1'


def main():
    import h5py,torch
    torch.set_num_threads(2)
    cpath=ROOT/'experiments/rich_supervision/research_v2/HISTORY_PILOT_CONTRACT.json'
    c=json.loads(cpath.read_text());identity=file_sha256(cpath)
    complete=json.loads((RUN/'completion.json').read_text())
    assert complete['status']=='complete' and complete['contract_sha256']==identity
    assert [(r['stage'],r['arm']) for r in complete['completed']]==[
        ('fit',a) for a in c['arms']]+[('evaluate',a) for a in ['frozen']+c['arms']]
    for path,sha in c['source_hashes'].items():assert file_sha256(ROOT/path)==sha
    receipts={(r['stage'],r['arm']):r for r in complete['completed']}
    files={};fit_stats={};first=[]
    for arm in c['arms']:
        path=RUN/'fit'/arm/'latest.pt';sha=file_sha256(path)
        assert sha==receipts['fit',arm]['verification']['checkpoint_sha256']
        files[str(path.relative_to(RUN))]=sha
        x=torch.load(path,map_location='cpu',weights_only=False)
        assert x['spec']['identity']==identity and x['spec']['arm']==arm and x['cursor']==26600
        metrics=x['metrics'];assert len(metrics)==26600
        pass_losses=[]
        for epoch in range(10):
            schedule=epoch_schedule(10640,7791,4,7,epoch)
            rows=metrics[epoch*2660:(epoch+1)*2660]
            for i,(row,(ordinary,corrective)) in enumerate(zip(rows,schedule)):
                assert row['update']==epoch*2660+i+1 and row['ordinary_examples']==len(ordinary)
                expected=len(corrective) if arm.endswith('_rich') else 0
                assert row['corrective_examples']==expected
                assert np.isfinite(row['ordinary']) and np.isfinite(row['preclip_norm'])
                if expected:assert row['corrective'] is not None and np.isfinite(row['corrective'])
                else:assert row['corrective'] is None
            assert sum(r['ordinary_examples'] for r in rows)==10640
            assert sum(r['corrective_examples'] for r in rows)==(7791 if arm.endswith('_rich') else 0)
            pass_losses.append(dict(pass_number=epoch+1,
                ordinary=float(np.average([r['ordinary'] for r in rows],weights=[r['ordinary_examples'] for r in rows])),
                corrective=float(sum((r['corrective'] or 0)*r['corrective_examples'] for r in rows)/7791) if arm.endswith('_rich') else None))
        assert x['counts']==dict(ordinary=106400,corrective=77910 if arm.endswith('_rich') else 0)
        assert all(torch.isfinite(v).all() for v in x['model'].values())
        for state in x['optimizer']['state'].values():
            assert all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v))
        first.append(metrics[0]['ordinary'])
        fit_stats[arm]=dict(passes=pass_losses,first_ordinary_loss=first[-1],
            clipped_update_fraction=float(np.mean([r['preclip_norm']>1 for r in metrics])),
            median_preclip_norm=float(np.median([r['preclip_norm'] for r in metrics])),
            adapter_weight_norm=float(x['model']['action_projection.weight'].norm()) if arm.startswith('history_') else None)
        del x
    np.testing.assert_allclose(first,first[0],rtol=0,atol=1e-6)
    dataset=ROOT.parent/'artifacts/square/source/demo_v15.hdf5'
    assert file_sha256(dataset)==c['dataset_sha256']
    scores={};traces=0;frames=0
    with h5py.File(dataset,'r') as h5:
        for arm in ['frozen']+c['arms']:
            summary=RUN/'evaluate'/arm/'summary.json';s=json.loads(summary.read_text())
            assert file_sha256(summary)==receipts['evaluate',arm]['verification']['summary_sha256']
            assert s['contract_sha256']==identity and [r['case'] for r in s['outcomes']]==c['evaluation']['cases']
            successes=0
            for index,expected in enumerate(c['evaluation']['cases']):
                d=summary.parent/f'case_{index:03d}'
                outcome=json.loads((d/'outcome.json').read_text())
                assert outcome==s['outcomes'][index] and outcome['case']==expected
                assert json.loads((d/'intent.json').read_text())==expected
                assert type(outcome['success']) is bool and 1<=outcome['steps']<=expected['horizon']
                if not outcome['success']:assert outcome['steps']==expected['horizon']
                with np.load(d/'trace.npz') as z:
                    assert z['actions'].shape==(outcome['steps'],7) and z['states'].shape==(outcome['steps'],45)
                    assert all(np.isfinite(z[k]).all() for k in ['actions','states','final_state'])
                    assert np.abs(z['actions']).max()<=1
                    np.testing.assert_array_equal(z['states'][0],h5['data'][expected['episode_id']]['states'][0])
                probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                    'stream=width,height,nb_frames','-of','json',str(d/'video.mp4')],check=True,capture_output=True,text=True)
                stream=json.loads(probe.stdout)['streams'][0]
                assert stream['width']==stream['height']==224 and int(stream['nb_frames'])==outcome['steps']+1
                for p in d.iterdir():
                    assert p.name in {'intent.json','outcome.json','trace.npz','video.mp4'}
                    files[str(p.relative_to(RUN))]=file_sha256(p)
                traces+=1;frames+=outcome['steps']+1;successes+=outcome['success']
            assert successes==receipts['evaluate',arm]['verification']['successes']
            scores[arm]=dict(successes=successes,total=len(s['outcomes']))
            files[str(summary.relative_to(RUN))]=file_sha256(summary)
    write_new(RUN/'independent_validation.json',dict(status='passed_saved_artifact_validation',
        contract_sha256=identity,fit_statistics=fit_stats,scores=scores,
        exact_source_start_states=traces,video_frame_counts_verified=traces,total_video_frames=frames,
        first_ordinary_objective_parity=True,files=files,
        limitations=['Validates recorded success and rollout integrity; no simulator replay or independent re-evaluation of success',
            'Video metadata checked for all cases, not all frames visually inspected'],
        new_policy_updates=0,new_simulator_actions=0,new_scored_rollouts=0,paid_jobs=0))


if __name__=='__main__':main()
