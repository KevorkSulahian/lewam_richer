"""Validate completed encoder-lock evidence and report all fixed outcomes."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.report_history_pilot import grouped_comparison
from scripts.rich.research_program import write_new
BASE=ROOT/'experiments/rich_supervision/research_v2'
RUN=ROOT.parent/'artifacts/research_v2/source_encoder_lock_execution_v1'
OLD=ROOT.parent/'artifacts/research_v2/history_pilot_execution_v1'


def main():
    import torch
    contract=BASE/'SOURCE_ENCODER_LOCK_CONTRACT.json';c=json.loads(contract.read_text());identity=file_sha256(contract)
    completion=json.loads((RUN/'completion.json').read_text())
    assert completion['status']=='complete' and completion['contract_sha256']==identity
    assert [(r['stage'],r['arm']) for r in completion['completed']]==[(stage,arm) for stage in ('fit','evaluate') for arm in c['arms']]
    exit_path=ROOT.parent/'artifacts/research_v2/source_encoder_lock_supervisor_v1/exit.json'
    exit_receipt=json.loads(exit_path.read_text())
    assert exit_receipt['service_result']=='success' and exit_receipt['exit_status']=='0'
    assert exit_receipt['invocation_id']==json.loads((RUN/'authorization.json').read_text())['invocation_id']
    for p,h in c['source_hashes'].items():assert file_sha256(ROOT/p)==h,p
    source=torch.load(ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1/lewam_best.pt',map_location='cpu',weights_only=True)
    for arm in c['arms']:
        checkpoint=torch.load(RUN/'fit'/arm/'latest.pt',map_location='cpu',weights_only=False)
        assert checkpoint['cursor']==c['updates_per_arm'] and checkpoint['spec']['identity']==identity
        assert checkpoint['counts']==dict(ordinary=106400,corrective=77910 if arm.endswith('rich') else 0)
        for k,v in source.items():
            if k.startswith('encoder.'):assert torch.equal(v,checkpoint['model']['native.'+k]),k
        assert all(torch.isfinite(v).all() for v in checkpoint['model'].values())
    episodes=sorted({x['episode_id'] for x in c['evaluation']['cases']})
    noises=sorted({x['flow_seed'] for x in c['evaluation']['cases']})
    matrices={};scores={};hashes={};outcomes={}
    for name,run,arm in [('frozen',OLD,'frozen'),('historical_ordinary',OLD,'original_ordinary'),('historical_rich',OLD,'original_rich'),('locked_ordinary',RUN,'original_ordinary'),('locked_rich',RUN,'original_rich')]:
        path=run/'evaluate'/arm/'summary.json';s=json.loads(path.read_text());hashes[str(path)]=file_sha256(path)
        expected_identity=identity if run==RUN else file_sha256(BASE/'HISTORY_PILOT_CONTRACT.json')
        assert s['contract_sha256']==expected_identity
        assert [r['case'] for r in s['outcomes']]==c['evaluation']['cases']
        if run==RUN:assert s['checkpoint_sha256']==file_sha256(RUN/'fit'/arm/'latest.pt')
        matrix=np.zeros((len(episodes),len(noises)))
        for i,row in enumerate(s['outcomes']):
            directory=run/'evaluate'/arm/f'case_{i:03d}'
            assert json.loads((directory/'outcome.json').read_text())==row
            with np.load(directory/'trace.npz',allow_pickle=False) as z:
                assert len(z['actions'])==row['steps'] and np.isfinite(z['actions']).all()
                assert np.abs(z['actions']).max()<=1
            assert (directory/'video.mp4').stat().st_size>0
            case=row['case'];matrix[episodes.index(case['episode_id']),noises.index(case['flow_seed'])]=row['success']
        matrices[name]=matrix;outcomes[name]=s['outcomes']
        scores[name]=dict(successes=int(matrix.sum()),cases=int(matrix.size))
    contrasts={}
    for left,right in [('locked_rich','locked_ordinary'),('locked_ordinary','frozen'),('locked_rich','frozen'),('locked_ordinary','historical_ordinary'),('locked_rich','historical_rich')]:
        contrasts[left+'_minus_'+right]=grouped_comparison(matrices[left],matrices[right])
    passed=scores['locked_rich']['successes']>=41 and scores['locked_rich']['successes']-scores['locked_ordinary']['successes']>=3
    evidence=BASE/'source_encoder_lock_results'
    result=dict(scores=scores,contrasts=contrasts,development_screen_passed=passed,
                sources=hashes,contract_sha256=identity,encoder_exactly_preserved=True,
                validation='96 new outcomes and saved traces/videos checked; two endpoint encoder states equal source',
                limitations=['One adaptation seed; 24 reused development episodes with two flow seeds',
                             'Conditional descriptive bootstrap; not fresh confirmation; source pretraining exposure persists'])
    write_new(evidence/'summary.json',result);write_new(evidence/'outcomes.json',outcomes)
    write_new(evidence/'completion.json',completion);write_new(evidence/'supervisor_exit.json',exit_receipt)
    lines=['# Full source encoder lock results','',
           'Two fixed-endpoint local fits and 96 development rollouts completed. No paid jobs. Encoder weights and buffers exactly match the source at both endpoints.','',
           '| Arm | Successes / 48 |','|---|---:|']
    for name,score in scores.items():lines.append(f"| {name.replace('_',' ')} | {score['successes']} |")
    lines+=['','## Paired development comparisons','',
            '| Comparison | Difference | Episode-grouped 95% interval |','|---|---:|---:|']
    for name,v in contrasts.items():
        lo,hi=v['interval'];lines.append(f"| {name.replace('_',' ')} | {100*v['difference']:+.2f} pp | [{100*lo:+.2f}, {100*hi:+.2f}] pp |")
    lines+=['',f"Declared development screen: **{'passed' if passed else 'not passed'}**. Requires at least 41/48 rich successes and at least three more rich successes than locked ordinary.",
            '', 'These are reused development starts, not independent confirmation. Both noise seeds stay together in the 24-episode bootstrap (10,000 replicates, seed 20261029). No new source checkpoint, alternative endpoint or favorable-seed selection.',
            '', 'Each fit used 26,600 updates and 106,400 ordinary examples; rich added 77,910 corrective examples. Three disposable optimizer updates were used earlier for engineering preflight and were not research initialization. Full encoder freezing also fixes encoder forward mode; the experiment does not isolate a single encoder submodule.',
            '', 'Next: fresh locked confirmation specification only if the screen passed. Otherwise close this variant; no automatic encoder-subset, coefficient or endpoint sweep. Retain spatial representations and teacher-aware collection as separate hypotheses.',
            '', '[Metrics and hashes](source_encoder_lock_results/summary.json) · [Contract](SOURCE_ENCODER_LOCK_CONTRACT.json). Full outputs: workspace artifacts/research_v2/source_encoder_lock_execution_v1. Step 1 paper unchanged.']
    (BASE/'SOURCE_ENCODER_LOCK_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
