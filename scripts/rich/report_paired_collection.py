"""Audit qualification logs without replaying actions or changing pair labels."""
import json,sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.paired_corrections import array_digest
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new
BASE=ROOT/'experiments/rich_supervision/research_v2'
RUN=ROOT.parent/'artifacts/research_v2/paired_collection_qualification_v1'


def main():
    cpath=BASE/'PAIRED_COLLECTION_QUALIFICATION_CONTRACT.json';c=json.loads(cpath.read_text())
    summary=json.loads((RUN/'summary.json').read_text())
    assert summary['status']=='complete'
    exit_path=ROOT.parent/'artifacts/research_v2/paired_collection_qualification_supervisor_v1/exit.json'
    exit_receipt=json.loads(exit_path.read_text());assert exit_receipt['service_result']=='success' and exit_receipt['exit_status']=='0'
    assert json.loads((RUN/'invocation.json').read_text())['contract_sha256']==file_sha256(cpath)
    for path,h in c['source_hashes'].items():assert file_sha256(ROOT/path)==h,path
    checked=0;details=[];hashes={}
    for expected,result in zip(c['episodes'],summary['outcomes'],strict=True):
        assert result['episode']==expected
        case=RUN/expected;rows=json.loads((case/'paired_rows.json').read_text())
        assert len(rows)==result['teacher_steps']
        assert len(list((case/'pairs').glob('*_intent.json')))==len(rows)==len(list((case/'pairs').glob('*_executed.json')))
        phases=Counter();agreement=0;longest=0;near=0;differences=[]
        with np.load(case/'trace.npz',allow_pickle=False) as archive:
            z={key:archive[key] for key in archive.files}
            assert len(z['actions'])==result['steps'] and len(z['pixels'])==result['steps']+1
            for i,row in enumerate(rows):
                t=row['trajectory_step'];assert row['observation_id']==f'{expected}:{t}'
                assert row['step']==i and row['status']=='executed' and row['teacher_executed'] and not row['student_executed']
                assert row['observed_student_failure'] is False
                assert row['image_sha256']==array_digest(z['pixels'][t])
                assert row['state_sha256']==array_digest(z['states'][t])
                assert row['post_state_sha256']==array_digest(z['post_states'][t])
                np.testing.assert_array_equal(np.asarray(row['teacher_action'],np.float32),z['actions'][t])
                ack=json.loads((case/'pairs'/f'step_{i:04d}_executed.json').read_text())
                assert all(ack[k]==v for k,v in row.items() if k!='trajectory_step')
                phases[row['teacher_memory_before']['phase']]+=1
                diff=float(np.max(np.abs(np.array(row['teacher_action'])-np.array(row['student_action']))));differences.append(diff)
                agreement=agreement+1 if diff<.1 else 0;longest=max(longest,agreement);near+=diff<.1
                checked+=1
        details.append(dict(**result,command_agreement_rows=int(near),longest_agreement_streak=longest,
                     median_max_command_difference=float(np.median(differences)) if differences else None,teacher_phase_counts=dict(phases)))
        for p in (case/'trace.npz',case/'paired_rows.json',case/'outcome.json',case/'teacher_reference.npz'):hashes[str(p)]=file_sha256(p)
    assert checked==summary['paired_rows']
    expected_gate=(checked>=20 and summary['pair_episodes']>=2 and all(x['handbacks']>0 for x in details if x['teacher_steps']))
    assert summary['collection_gate_passed']==expected_gate
    evidence=BASE/'paired_collection_results';evidence.mkdir(exist_ok=False)
    write_new(evidence/'summary.json',dict(**summary,independently_verified_pairs=checked,details=details,files=hashes,contract_sha256=file_sha256(cpath)))
    write_new(evidence/'supervisor_exit.json',exit_receipt)
    preflight=ROOT.parent/'artifacts/research_v2/paired_flow_native_preflight_v3/passed.json'
    write_new(evidence/'native_loss_preflight.json',json.loads(preflight.read_text()))
    for version in (1,2):
        p=ROOT.parent/f'artifacts/research_v2/paired_flow_native_preflight_v{version}/failure.json'
        write_new(evidence/f'native_loss_preflight_v{version}_failure.json',json.loads(p.read_text()))
    lines=['# Paired correction pipeline qualification','',
           'Four fixed FIT episodes completed. This is an engineering qualification, not a policy-learning experiment. No paid jobs or optimizer updates.','',
           '| Episode | Executed actions | Teacher pairs | Success | Handbacks | Longest command-agreement streak |','|---|---:|---:|---|---:|---:|']
    for r in details:lines.append(f"| {r['episode']} | {r['steps']} | {r['teacher_steps']} | {r['success']} | {r['handbacks']} | {r['longest_agreement_streak']} |")
    lines+=['',f"All **{checked}** pairs passed independent RGB/state/post-state hashes, action alignment, intent/acknowledgment and fit-only episode checks. Teacher memory and source-reference arrays are retained. Unexecuted student proposals remain counterfactual; none is relabeled an observed failure.",
            '',f"Collection gate: **{'passed' if expected_gate else 'FAILED'}**. Requires at least20 pairs in2episodes and an actual handback in every intervened episode. The gate was fixed before execution.",
            '', '## Interpretation and next work','',
            'The recorder works, but this does not establish a useful correction dataset or a better policy. A takeover two actions before success in demo_0 could reflect normal release; the continued student counterfactual was not executed, so neither necessity nor harm is established. Command agreement between a stochastic student and scripted teacher is not equivalent to safe handback.',
            '', 'On a failed collection gate, full collection, three-arm training and fresh confirmation remain unexecuted. Do not bypass the gate, change the threshold retrospectively, substitute convenient episodes or reuse these cases as a fresh qualification. Next is a versioned trigger/handback design: distinguish intended release from accidental loss, and define state-based handback evidence rather than relying only on action agreement. Validate new rules on separate fixed fit episodes before scaling.',
            '', 'The native paired flow-error surrogate passed finite-gradient, reference-detachment, unchanged-state and identical-candidate cancellation checks on real fit histories with synthetic candidate differences. No teacher-quality claim follows. Two earlier engineering checks failed an over-tight1e-6 equal-source scalar tolerance; observed error1.43e-6. Disabling attention fastpath did not fix it and was reverted. The final check uses64 float32 eps (7.63e-6); failed receipts remain visible. No optimizer update occurred in any attempt.',
            '', 'The encoder-lock study is closed with43/48 ordinary and41/48 rich; no added correction benefit. Its model remains a reference, not a license to rescore old endpoints.',
            '', '[Program and objective specification](next_steps/09_PAIRED_CORRECTION_PROGRAM.md) · [Exact audit evidence](paired_collection_results/summary.json) · [Qualification contract](PAIRED_COLLECTION_QUALIFICATION_CONTRACT.json). Raw traces and pair intents/acknowledgments remain in workspace artifacts/research_v2/paired_collection_qualification_v1. Step1 paper unchanged.']
    (BASE/'PAIRED_COLLECTION_QUALIFICATION_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(collection_gate_passed=expected_gate,checked_pairs=checked,details=details),indent=2))
if __name__=='__main__':main()
