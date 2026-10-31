"""Independently audit the preserved V1 and completed V2 full collection artifacts."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.paired_corrections import array_digest
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new
BASE=ROOT/'experiments/rich_supervision/research_v2'
V1=ROOT.parent/'artifacts/research_v2/paired_collection_full_v1'
V2=ROOT.parent/'artifacts/research_v2/paired_collection_full_v2'


def audit_case(run,episode,result):
    case=run/episode;rows=json.loads((case/'paired_rows.json').read_text());history=json.loads((case/'state_history.json').read_text())
    assert len(rows)==result['teacher_steps']
    assert len(list((case/'pairs').glob('*_intent.json')))==len(rows)==len(list((case/'pairs').glob('*_executed.json')))
    with np.load(case/'trace.npz',allow_pickle=False) as archive:z={k:archive[k] for k in archive.files}
    assert len(z['actions'])==len(history)==result['steps'];assert len(z['pixels'])==result['steps']+1
    np.testing.assert_allclose(z['post_states'][:-1],z['states'][1:],atol=1e-10,rtol=0)
    for t in range(1,len(history)):assert history[t]['previous_grip']==float(z['actions'][t-1,6])
    handbacks=[];checked=0
    for i,row in enumerate(rows):
        t=row['trajectory_step'];assert row['observation_id']==f'{episode}:{t}'
        assert row['step']==i and row['teacher_executed'] and not row['student_executed'] and not row['observed_student_failure']
        for field,key in [('image_sha256','pixels'),('state_sha256','states'),('post_state_sha256','post_states')]:
            assert row[field]==array_digest(z[key][t])
        np.testing.assert_array_equal(np.asarray(row['teacher_action'],np.float32),z['actions'][t])
        ack=json.loads((case/'pairs'/f'step_{i:04d}_executed.json').read_text())
        assert all(row[k]==v for k,v in ack.items())
        recent=history[max(0,t-2):t+1]
        expected=(row['teacher_steps_before']>=5 and len(recent)==3 and all(x['grasp'] for x in recent)
            and history[t]['height_above_settled']>=.04
            and (not row['entry_grasp'] or history[t]['distance']<=row['entry_distance']-.02))
        assert row['handback']==expected
        if expected:handbacks.append(t)
        checked+=1
    assert len(handbacks)==result['handbacks']
    student_after=0
    for t in range(result['steps']):
        intent=json.loads((case/f'action_{t:04d}_intent.json').read_text())
        np.testing.assert_array_equal(np.asarray(intent['applied'],np.float32),z['actions'][t])
        if handbacks and t>handbacks[0] and intent['owner']=='student':student_after+=1
    assert student_after==result['student_steps_after_handback']
    files={str(case/name):file_sha256(case/name) for name in
        ['paired_rows.json','state_history.json','trace.npz','outcome.json','teacher_reference.npz']}
    return {**result,'handback_steps':handbacks},checked,files


def main():
    contracts=[]
    for version,run in [(1,V1),(2,V2)]:
        cp=BASE/f'PAIRED_COLLECTION_FULL_V{version}_CONTRACT.json';c=json.loads(cp.read_text())
        assert json.loads((run/'invocation.json').read_text())['contract_sha256']==file_sha256(cp)
        for p,h in c['source_hashes'].items():assert file_sha256(ROOT/p)==h,p
        contracts.append((c,file_sha256(cp)))
    failure=json.loads((V1/'failure.json').read_text());assert failure['no_retry']
    first=failure['completed'];assert [r['episode'] for r in first]==contracts[0][0]['preserved_completed_v1_episodes'] if 'preserved_completed_v1_episodes' in contracts[0][0] else True
    second_summary=json.loads((V2/'summary.json').read_text());second=second_summary['outcomes']
    assert second_summary['status']=='complete' and len(second)==62
    assert [r['episode'] for r in second]==contracts[1][0]['episodes']
    assert not {r['episode'] for r in first}&{r['episode'] for r in second}
    details=[];files={};checked=0
    for run,outcomes in [(V1,first),(V2,second)]:
        for result in outcomes:
            detail,count,case_files=audit_case(run,result['episode'],result)
            details.append(detail);checked+=count;files.update(case_files)
    intervened=[r for r in details if r['teacher_steps']]
    no_handback=[r['episode'] for r in intervened if not r['handbacks']]
    pair_episodes=len(intervened);successes=sum(r['success'] for r in details);handbacks=sum(r['handbacks'] for r in details)
    operational=all(r['handbacks']>0 and (r['student_steps_after_handback']>=5 or
        (r['success'] and r['student_steps_after_handback']>=1)) for r in intervened)
    sample=checked>=500 and pair_episodes>=8
    passed=operational and sample and len(details)==64
    assert checked==5208 and pair_episodes==45 and not second_summary['collection_gate_passed']
    out=BASE/'paired_collection_full_results';out.mkdir(exist_ok=False)
    result=dict(status='complete_collection_failed_gate',episodes=len(details),total_actions=sum(r['steps'] for r in details),
        successes=successes,paired_rows=checked,pair_episodes=pair_episodes,handbacks=handbacks,no_handback_episodes=no_handback,
        operational_gate_passed=operational,sample_gate_passed=sample,collection_gate_passed=passed,training_gate_passed=False,
        training_gate_reason='Declared handback gate failed; three-arm fitting is stopped',no_training=True,paid_jobs=0,
        details=details,files=files,contract_sha256={f'v{i+1}':h for i,(c,h) in enumerate(contracts)})
    write_new(out/'summary.json',result)
    lines=['# Full paired collection — operational gate failed','',
        'The fixed 64-episode FIT collection completed across a stopped V1 and a no-repeat V2 continuation. All recorded outcomes are retained; no episodes were selected or removed based on success.','',
        f'- Executed actions: **{result["total_actions"]:,}**',f'- Independently verified teacher/student pairs: **{checked:,} across {pair_episodes} episodes**',
        f'- Handbacks: **{handbacks}**',f'- Teacher-assisted native successes: **{successes}/64**',f'- Sample-size gate: **PASSED**',f'- Operational handback gate: **FAILED**','',
        'The following intervened episodes did not hand control back to the student: '+', '.join(no_handback)+'.',
        '', 'All intent/acknowledgment joins, exact applied actions, image/state hashes, post-state transitions, handback conditions and subsequent student-action counts passed independent artifact checks.',
        '', 'These are teacher-assisted collection outcomes, not learned-policy performance. The failed operational gate blocks the matched three-arm fits and evaluations. No training or paid compute was used.',
        '', '[V1 stopped-run report](PAIRED_COLLECTION_FULL_V1_REPORT.md) · [V2 contract](PAIRED_COLLECTION_FULL_V2_CONTRACT.json) · [Audit receipt](paired_collection_full_results/summary.json). Raw evidence remains in `artifacts/research_v2/paired_collection_full_v1` and `paired_collection_full_v2`.']
    (BASE/'PAIRED_COLLECTION_FULL_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('details','files')},indent=2))
if __name__=='__main__':main()
