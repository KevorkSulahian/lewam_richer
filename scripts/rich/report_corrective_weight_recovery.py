"""Audit the new low-weight endpoint and matched preserved controls."""
import json,sys
import numpy as np
from corrective_weight_recovery_common import *
from scripts.rich.report_history_pilot import grouped_comparison

def main():
    c=validate_inputs();done=json.loads((OUT/'completion.json').read_text());exit_=json.loads((SUP/'exit.json').read_text())
    assert done['recovery_contract_sha256']==sha(RECOVERY)
    assert done['status']=='complete' and done['contract_sha256']==sha(CONTRACT)
    assert exit_['service_result']=='success' and exit_['exit_status']=='0'
    assert exit_['invocation_id']==json.loads((OUT/'authorization.json').read_text())['invocation_id']
    validate_endpoint(OUT/'fit/original_rich/latest.pt')
    eps=sorted({x['episode_id'] for x in c['evaluation']['cases']});noises=sorted({x['flow_seed'] for x in c['evaluation']['cases']})
    scores={};matrices={};outcomes={};hashes={}
    for label,run,arm in [('ordinary',OLD,'original_ordinary'),('weight1',OLD,'original_rich'),('weight01',OUT,'original_rich')]:
        path=run/'evaluate'/arm/'summary.json';r=json.loads(path.read_text());hashes[str(path)]=sha(path)
        assert r['contract_sha256']==sha(CONTRACT if run==OUT else BASE/'SOURCE_ENCODER_LOCK_CONTRACT.json')
        assert r['checkpoint_sha256']==sha(run/'fit'/arm/'latest.pt')
        assert [v['case'] for v in r['outcomes']]==c['evaluation']['cases']
        matrix=np.zeros((24,2))
        for i,row in enumerate(r['outcomes']):
            d=path.parent/f'case_{i:03d}'
            assert json.loads((d/'intent.json').read_text())==row['case'] and json.loads((d/'outcome.json').read_text())==row
            with np.load(d/'trace.npz',allow_pickle=False) as z:assert len(z['actions'])==row['steps'] and np.isfinite(z['actions']).all() and np.abs(z['actions']).max()<=1
            assert (d/'video.mp4').stat().st_size>0
            matrix[eps.index(row['case']['episode_id']),noises.index(row['case']['flow_seed'])]=row['success']
        matrices[label]=matrix;scores[label]=int(matrix.sum());outcomes[label]=r['outcomes']
    contrasts={name:grouped_comparison(matrices['weight01'],matrices[control]) for name,control in [('weight01_minus_ordinary','ordinary'),('weight01_minus_weight1','weight1')]}
    passed=scores['weight01']>=41 and scores['weight01']-scores['ordinary']>=3 and scores['weight01']-scores['weight1']>=3
    result=dict(status='complete',scores=scores,contrasts=contrasts,development_screen_passed=passed,contract_sha256=sha(CONTRACT),sources=hashes,paid_jobs=0,limitations=['One adaptation seed;24 reused development episodes with2flow seeds; source-pretraining exposure','Preserved controls reused after unit-weight parity and identity checks; no fresh confirmation'])
    dest=BASE/'corrective_weight_results';dest.mkdir(exist_ok=False)
    for name,value in [('summary',result),('outcomes',outcomes),('completion',done),('supervisor_exit',exit_)]:
        (dest/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    lines=['# Encoder-locked correction-weight comparison','','The interrupted coefficient0.1 fit was resumed once from saved update6800 under a separate authorization, then its48-case evaluation completed. Original checkpoint and interruption evidence remain preserved; up to99 uncommitted updates may have been replayed. The environment had restarted and owned services were absent; the precise shutdown trigger is unknown. Ordinary and weight1 controls were preserved, not rerun. Paid spend$0.','','| Arm | Successes /48 |','|---|---:|']
    lines += [f'| {a} | {v} |' for a,v in scores.items()]
    lines += ['','| Comparison | Difference | Descriptive95% episode interval |','|---|---:|---:|']
    for name,v in contrasts.items():lines.append(f"| {name} | {100*v['difference']:+.2f}pp | [{100*v['interval'][0]:+.2f},{100*v['interval'][1]:+.2f}]pp |")
    lines += ['',f"Original screen **{'passed' if passed else 'failed'}**: >=41/48 and at least3net successes above each preserved control. No threshold changes.",'','The coefficient0.1 multiplies the entire corrective native objective. Source encoder, data, optimizer, flow seeds and fixed10-pass endpoint were unchanged. Ordinary106400examples; corrective77910examples. Earlier7.6–10.8x gradient measurements covered the action component and do not calibrate the full objective.','', 'Intervals use10000 paired episode bootstrap replicates, seed20261029. Repeated development use and one adaptation seed prevent confirmation claims.','', 'Next: '+('prepare a separately locked independent-seed/fresh-initialization confirmation design; no automatic launch.' if passed else 'close this coefficient/recipe screen without a sweep. Correction content or missing teacher-state information remains a hypothesis for saved-data planning, not evidence that larger capacity is required.'),'','[Evidence](corrective_weight_results/summary.json) · [Contract](CORRECTIVE_WEIGHT_CONTRACT.json).']
    (BASE/'CORRECTIVE_WEIGHT_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
