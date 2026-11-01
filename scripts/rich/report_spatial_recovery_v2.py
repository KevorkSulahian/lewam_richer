"""Audit all completed spatial screen endpoints, including an ordinary-gate stop."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new
from scripts.rich.report_history_pilot import grouped_comparison
BASE=ROOT/'experiments/rich_supervision/research_v2'
OLD=ROOT.parent/'artifacts/research_v2/spatial_residual_execution_v1'
RUN=ROOT.parent/'artifacts/research_v2/spatial_recovery_execution_v2'
def fit_root(arm):return RUN if arm=='spatial_rich' else OLD
def eval_root(arm):return OLD if arm.endswith('_ordinary') else RUN


def main():
    import torch
    cpath=BASE/'SPATIAL_RESIDUAL_CONTRACT.json';c=json.loads(cpath.read_text());identity=file_sha256(cpath)
    done=json.loads((RUN/'completion.json').read_text());assert done['contract_sha256']==identity
    assert done['status'] in ('complete','closed_at_ordinary_gate')
    sup=RUN.parent/'spatial_recovery_supervisor_v2';exit_receipt=json.loads((sup/'exit.json').read_text())
    assert exit_receipt['service_result']=='success' and exit_receipt['exit_status']=='0'
    assert exit_receipt['invocation_id']==json.loads((RUN/'authorization.json').read_text())['invocation_id']
    from spatial_recovery_common_v2 import validate_inputs,CONTRACT
    validate_inputs()
    assert done['recovery_contract_sha256']==file_sha256(CONTRACT)
    for p,h in c['source_hashes'].items():assert file_sha256(ROOT/p)==h,p
    source=torch.load(RUN.parent/'information_cache_inputs_v1/lewam_best.pt',map_location='cpu',weights_only=True)
    eps=sorted({x['episode_id'] for x in c['evaluation']['cases']});noises=sorted({x['flow_seed'] for x in c['evaluation']['cases']})
    arms=[r['arm'] for r in done['completed'] if r['stage']=='evaluate']
    assert arms==(['pooled_ordinary','spatial_ordinary'] if done['status']=='closed_at_ordinary_gate' else c['arms'])
    matrices={};scores={};hashes={};outcomes={}
    for arm in arms:
        checkpoint=torch.load(fit_root(arm)/'fit'/arm/'latest.pt',map_location='cpu',weights_only=False)
        assert checkpoint['cursor']==26600 and checkpoint['spec']['identity']==identity and checkpoint['logical_arm']==arm
        assert checkpoint['counts']==dict(ordinary=106400,corrective=77910 if arm.endswith('_rich') else 0)
        for key,value in source.items():
            if key.startswith('encoder.'):assert torch.equal(value,checkpoint['model']['native.encoder.source.'+key[8:]])
        p=eval_root(arm)/'evaluate'/arm/'summary.json';s=json.loads(p.read_text());hashes[str(p)]=file_sha256(p)
        assert s['contract_sha256']==identity and s['checkpoint_sha256']==file_sha256(fit_root(arm)/'fit'/arm/'latest.pt')
        assert [r['case'] for r in s['outcomes']]==c['evaluation']['cases']
        matrix=np.zeros((len(eps),len(noises)))
        for i,row in enumerate(s['outcomes']):
            d=eval_root(arm)/'evaluate'/arm/f'case_{i:03d}';assert json.loads((d/'outcome.json').read_text())==row
            with np.load(d/'trace.npz',allow_pickle=False) as z:assert len(z['actions'])==row['steps'] and np.isfinite(z['actions']).all() and np.abs(z['actions']).max()<=1
            assert (d/'video.mp4').stat().st_size>0
            matrix[eps.index(row['case']['episode_id']),noises.index(row['case']['flow_seed'])]=row['success']
        matrices[arm]=matrix;scores[arm]=int(matrix.sum());outcomes[arm]=s['outcomes']
    ordinary_gate=json.loads((OLD/'ordinary_gate.json').read_text())
    assert ordinary_gate['passed']==all(scores[a]>=41 for a in ('pooled_ordinary','spatial_ordinary'))
    contrasts={'spatial_minus_pooled_ordinary':grouped_comparison(matrices['spatial_ordinary'],matrices['pooled_ordinary'])}
    passed=False
    if done['status']=='complete':
        assert ordinary_gate['passed']
        for mode in ('pooled','spatial'):contrasts[mode+'_rich_minus_ordinary']=grouped_comparison(matrices[mode+'_rich'],matrices[mode+'_ordinary'])
        contrasts['spatial_minus_pooled_rich']=grouped_comparison(matrices['spatial_rich'],matrices['pooled_rich'])
        contrasts['supervision_interaction']=grouped_comparison(matrices['spatial_rich']-matrices['spatial_ordinary'],matrices['pooled_rich']-matrices['pooled_ordinary'])
        passed=scores['spatial_rich']>=41 and scores['spatial_rich']-scores['spatial_ordinary']>=3 and scores['spatial_rich']-scores['pooled_rich']>=3
    out=BASE/'spatial_recovery_results';out.mkdir(exist_ok=False)
    result=dict(status=done['status'],scores=scores,ordinary_gate=ordinary_gate,development_screen_passed=passed,contrasts=contrasts,sources=hashes,contract_sha256=identity,source_encoder_preserved=True,paid_jobs=0,
        limitations=['One adaptation seed; reused24development starts with2noise seeds; no fresh confirmation','Same parameter count, but pooled repeated values reduce functional information access','Failed paired-collection data not used; source pretraining exposure persists'])
    write_new(out/'outcomes.json',outcomes);write_new(out/'summary.json',result);write_new(out/'completion.json',done);write_new(out/'supervisor_exit.json',exit_receipt)
    lines=['# Spatial residual readout screen','',f"Execution status: **{done['status']}**. Zero paid jobs. No automatic expansion or confirmation.",'','| Arm | Successes /48 |','|---|---:|']
    for arm in c['arms']:lines.append(f"| {arm.replace('_',' ')} | {scores.get(arm,'Not run: ordinary retention gate')} |")
    lines+=['','Frozen source reference:43/48 from the same saved development panel; not rerun. All newly scored checkpoints preserve the complete source encoder.','',f"Declared added-benefit screen: **{'passed' if passed else 'not passed'}**.",'','| Paired comparison | Difference | Descriptive95% episode interval |','|---|---:|---:|']
    for name,v in contrasts.items():lo,hi=v['interval'];lines.append(f"| {name.replace('_',' ')} | {100*v['difference']:+.2f}pp | [{100*lo:+.2f},{100*hi:+.2f}]pp |")
    lines+=['','Intervals use10,000 paired episode bootstrap replicates, seed20261029. Both noise seeds stay with their episode. These exploratory intervals are conditional and unadjusted for repeated development use or multiple comparisons.',
        '', 'If the ordinary gate stopped execution, no rich comparison was measured and no conclusion about richer-data benefit follows. If the full screen failed, close this readout variant without a sweep. A passing screen justifies a separate prospectively locked confirmation design, not an improvement claim.',
        '', '[Contract](SPATIAL_RESIDUAL_CONTRACT.json) · [Evidence](spatial_recovery_results/summary.json) · [Design](next_steps/10_SPATIAL_RESIDUAL_SCREEN.md). Ordinary outputs and three original fits remain in spatial_residual_execution_v1; resumed spatial-rich and rich evaluations are in spatial_recovery_execution_v2. The original timeout and partial checkpoint are preserved. Recovery V1 then stopped before fit output because optional GPU telemetry was missing from the systemd PATH; the explicitly authorized V2 attempt repaired only telemetry lookup/failure handling. One explicitly authorized resume starts from saved update5000; up to99 unsaved updates may have been replayed. No scored cases were repeated.']
    (BASE/'SPATIAL_RECOVERY_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
