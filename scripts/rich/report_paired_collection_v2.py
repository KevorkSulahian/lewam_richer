"""Independent artifact audit for revised paired collection qualification."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.paired_corrections import array_digest
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new
BASE=ROOT/'experiments/rich_supervision/research_v2'
RUN=ROOT.parent/'artifacts/research_v2/paired_collection_qualification_v2'


def main():
    cp=BASE/'PAIRED_COLLECTION_V2_CONTRACT.json';c=json.loads(cp.read_text())
    summary=json.loads((RUN/'summary.json').read_text())
    assert summary['status']=='complete' and set(c['episodes']).isdisjoint(c['excluded_previous_qualification_episodes'])
    assert json.loads((RUN/'invocation.json').read_text())['contract_sha256']==file_sha256(cp)
    exit_receipt=json.loads((RUN.parent/'paired_collection_qualification_supervisor_v2/exit.json').read_text())
    assert exit_receipt['service_result']=='success' and exit_receipt['exit_status']=='0'
    for p,h in c['source_hashes'].items():assert file_sha256(ROOT/p)==h,p
    checked=0;files={};details=[]
    for episode,result in zip(c['episodes'],summary['outcomes'],strict=True):
        assert episode==result['episode'];case=RUN/episode
        rows=json.loads((case/'paired_rows.json').read_text());history=json.loads((case/'state_history.json').read_text())
        assert len(rows)==result['teacher_steps']
        assert len(list((case/'pairs').glob('*_intent.json')))==len(rows)==len(list((case/'pairs').glob('*_executed.json')))
        with np.load(case/'trace.npz',allow_pickle=False) as archive:z={k:archive[k] for k in archive.files}
        assert len(z['actions'])==len(history)==result['steps'];assert len(z['pixels'])==result['steps']+1
        np.testing.assert_allclose(z['post_states'][:-1],z['states'][1:],atol=1e-10,rtol=0)
        for t in range(1,len(history)):assert history[t]['previous_grip']==float(z['actions'][t-1,6])
        handbacks=[]
        for i,row in enumerate(rows):
            t=row['trajectory_step'];assert row['observation_id']==f'{episode}:{t}'
            assert row['step']==i and row['teacher_executed'] and not row['student_executed'] and not row['observed_student_failure']
            for field,key,offset in [('image_sha256','pixels',0),('state_sha256','states',0),('post_state_sha256','post_states',0)]:assert row[field]==array_digest(z[key][t+offset])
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
        details.append(dict(**result,handback_steps=handbacks))
        for name in ['paired_rows.json','state_history.json','trace.npz','outcome.json','teacher_reference.npz']:
            p=case/name;files[str(p)]=file_sha256(p)
    intervened=[r for r in details if r['teacher_steps']]
    passed=(checked>=20 and len(intervened)>=2 and all(r['handbacks']>0 and
             (r['student_steps_after_handback']>=5 or (r['success'] and r['student_steps_after_handback']>=1)) for r in intervened))
    assert summary['collection_gate_passed']==passed and checked==summary['paired_rows']
    out=BASE/'paired_collection_v2_results';out.mkdir(exist_ok=False)
    result=dict(**summary,details=details,independently_verified_pairs=checked,files=files,contract_sha256=file_sha256(cp),previous_cases_reused=False)
    write_new(out/'summary.json',result);write_new(out/'supervisor_exit.json',exit_receipt)
    lines=['# Release-aware takeover and state-based handback qualification','',
           'Four separate fixed FIT episodes, one attempt each, zero paid jobs or training updates. Earlier qualification outcomes are preserved and excluded.','',
           '| Episode | Actions | Teacher pairs | Handbacks | Student actions after handback | Native success |','|---|---:|---:|---:|---:|---|']
    for r in details:lines.append(f"| {r['episode']} | {r['steps']} | {r['teacher_steps']} | {r['handbacks']} | {r['student_steps_after_handback']} | {r['success']} |")
    lines+=['',f"Declared operational gate: **{'PASSED' if passed else 'FAILED'}**. Independently verified {checked} pairs, all intent/execution joins, state transitions, handback conditions and subsequent student-action counts.",
            '', 'The new takeover rule suppresses grasp-loss/stagnation alarms after a recent opening command following grasp. Handback requires three stable grasp observations, a nut lift of at least4cm, at least5 teacher actions, and either acquisition from an ungrasped takeover or2cm nut-to-peg improvement from an already grasped takeover. Command agreement is no longer required. At most one takeover is allowed per episode.',
            '', 'This is an engineering qualification, not a randomized comparison with v1: episodes and rules both differ. Teacher-assisted native success is not learned-policy performance, handback does not prove continued recovery, and an unexecuted proposal remains counterfactual. The release rule uses command history as a proxy for intended release; it is not proof that every suppressed trigger was unnecessary.',
            '', 'A passed gate establishes a functioning targeted recording path on these cases only. Full collection, three-arm policy training and fresh confirmation remain unexecuted and need their own fixed data/exposure/runtime contract. A failed gate stops those stages. No extra cases were selected based on outcomes.',
            '', '[Contract](PAIRED_COLLECTION_V2_CONTRACT.json) · [Audited evidence](paired_collection_v2_results/summary.json) · [Previous failed qualification](PAIRED_COLLECTION_QUALIFICATION_REPORT.md). Raw logs stay in workspace artifacts/research_v2/paired_collection_qualification_v2.']
    (BASE/'PAIRED_COLLECTION_V2_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
