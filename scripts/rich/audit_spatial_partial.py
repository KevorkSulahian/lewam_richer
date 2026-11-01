"""Read-only evidence audit for the interrupted spatial screen; never launches ML."""
import json, sys, math
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256 as sha
from lewam.rich_supervision.history_pilot import epoch_schedule
from scripts.rich.report_history_pilot import grouped_comparison
BASE=ROOT/'experiments/rich_supervision/research_v2'
RUN=ROOT.parent/'artifacts/research_v2/spatial_residual_execution_v1'

def main():
    cpath=BASE/'SPATIAL_RESIDUAL_CONTRACT.json';c=json.loads(cpath.read_text());identity=sha(cpath)
    hashes={str(cpath.relative_to(ROOT)):identity}
    def record(p):hashes[str(p.relative_to(ROOT.parent))]=sha(p)
    for p,h in c['source_hashes'].items():assert sha(ROOT/p)==h,p
    fail=json.loads((RUN/'failure.json').read_text());assert fail['status']=='stopped_incomplete'
    sup=RUN.parent/'spatial_residual_supervisor_v1'
    exit_=json.loads((sup/'exit.json').read_text());assert exit_['exit_status']=='1'
    assert exit_['invocation_id']==json.loads((RUN/'authorization.json').read_text())['invocation_id']
    for p in (RUN/'failure.json',sup/'exit.json',sup/'finish_failure.json',RUN/'ordinary_gate.json'):record(p)
    source=torch.load(RUN.parent/'information_cache_inputs_v1/lewam_best.pt',map_location='cpu',weights_only=True)
    assert sha(RUN.parent/'information_cache_inputs_v1/lewam_best.pt')==c['assets']['lewam_best.pt']
    fits={};matrices={};outcomes={}
    episodes=sorted({r['episode_id'] for r in c['evaluation']['cases']});noises=sorted({r['flow_seed'] for r in c['evaluation']['cases']})
    for arm in c['arms']:
        path=RUN/'fit'/arm/'latest.pt';record(path)
        s=torch.load(path,map_location='cpu',weights_only=False)
        assert s['spec']==dict(identity=identity,arm='original_'+arm.split('_')[1],ordinary_count=10640,corrective_count=7791,passes=10,batch_size=4,seed=7,checkpoint_every=100)
        cursor=s['cursor'];assert len(s['metrics'])==cursor
        expected=dict(ordinary=0,corrective=0)
        for e in range(10):
            for i,(ordinary,corrective) in enumerate(epoch_schedule(10640,7791,4,7,e)):
                step=e*2660+i
                if step>=cursor:break
                expected['ordinary']+=len(ordinary)
                expected['corrective']+=len(corrective) if arm.endswith('_rich') else 0
                m=s['metrics'][step];assert m['update']==step+1
                assert m['ordinary_examples']==len(ordinary)
                assert m['corrective_examples']==(len(corrective) if arm.endswith('_rich') else 0)
                assert all(math.isfinite(m[k]) for k in ('ordinary','preclip_norm'))
                assert m['corrective'] is None or math.isfinite(m['corrective'])
        assert expected==s['counts']
        assert all(torch.isfinite(v).all() for v in s['model'].values())
        for v in s['optimizer']['state'].values():
            for t in v.values():
                if torch.is_tensor(t):assert torch.isfinite(t).all()
        for key,v in source.items():
            if key.startswith('encoder.'):assert torch.equal(v,s['model']['native.encoder.source.'+key[8:]])
        if arm!='spatial_rich':
            assert cursor==26600 and s['logical_arm']==arm
            completed=json.loads((RUN/f'fit_{arm}_completed.json').read_text())
            assert sha(path)==completed['verification']['checkpoint_sha256']
        else:assert cursor==5000 and not (RUN/'fit_spatial_rich_completed.json').exists()
        fits[arm]=dict(cursor=cursor,counts=expected,checkpoint_sha256=sha(path),optimizer_state_entries=len(s['optimizer']['state']),source_encoder_unchanged=True)
    for arm in ('pooled_ordinary','spatial_ordinary'):
        p=RUN/'evaluate'/arm/'summary.json';record(p);s=json.loads(p.read_text())
        assert s['contract_sha256']==identity and s['checkpoint_sha256']==fits[arm]['checkpoint_sha256']
        assert [r['case'] for r in s['outcomes']]==c['evaluation']['cases']
        matrix=np.zeros((24,2))
        for i,row in enumerate(s['outcomes']):
            d=p.parent/f'case_{i:03d}'
            assert json.loads((d/'intent.json').read_text())==row['case']
            assert json.loads((d/'outcome.json').read_text())==row
            with np.load(d/'trace.npz',allow_pickle=False) as z:
                assert len(z['actions'])==row['steps'] and np.isfinite(z['actions']).all() and np.abs(z['actions']).max()<=1
            assert (d/'video.mp4').stat().st_size>0
            for name in ('intent.json','outcome.json','trace.npz','video.mp4'):record(d/name)
            matrix[episodes.index(row['case']['episode_id']),noises.index(row['case']['flow_seed'])]=row['success']
        matrices[arm]=matrix;outcomes[arm]=s['outcomes']
    assert not any((RUN/'evaluate'/a).exists() for a in ('pooled_rich','spatial_rich'))
    delta=matrices['spatial_ordinary']-matrices['pooled_ordinary']
    start=json.loads((RUN/'fit_spatial_rich_started.json').read_text())['started']
    status=json.loads((RUN/'status.json').read_text())
    result=dict(status='audited_partial_not_full_screen',fits=fits,scores={a:int(v.sum()) for a,v in matrices.items()},contrast=grouped_comparison(matrices['spatial_ordinary'],matrices['pooled_ordinary']),gained_cases=int((delta>0).sum()),lost_cases=int((delta<0).sum()),spatial_rich_wall_seconds=status['heartbeat_unix']-start,spatial_rich_checkpoint_mtime=(RUN/'fit/spatial_rich/latest.pt').stat().st_mtime,screen_passed=None,paid_jobs=0,underlying_stall_cause='unresolved; no child error or supporting system journal entries available',sources=hashes)
    out=BASE/'spatial_residual_partial_results';out.mkdir(exist_ok=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(out/'outcomes.json').write_text(json.dumps(outcomes,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('sources','fits')},indent=2))
if __name__=='__main__':main()
