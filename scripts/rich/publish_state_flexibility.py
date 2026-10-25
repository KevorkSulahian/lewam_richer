"""No-ML completion: read the owned call, report saved evidence, commit and push."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.state_flexibility import CONDITIONS
EV=ROOT/'experiments/rich_supervision/evidence/modal/state-flexibility-v1'
ART=ROOT.parent/'artifacts/state_flexibility'


def run(*args):
    return subprocess.run(list(map(str,args)),cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true')
    a=parser.parse_args()
    owner=json.loads((EV/'call_flexibility_v1.json').read_text())
    # No changes to submitted learning/runtime sources are permitted during the run.
    for name,sha in owner['sources'].items():
        assert file_sha256(ROOT/name)==sha,(name,'Submitted source changed')
    atomic_json(ART/'publication_status.json',dict(status='following_owned_cpu_call',call_id=owner['call_id'],
        ml_submissions=0,updated_at=utc_now()))
    args=[sys.executable,'scripts/rich/finish_state_flexibility.py']+(['--wait'] if a.wait else [])
    run(*args)
    outcome=json.loads((EV/'call_result.json').read_text())
    complete=outcome['status']=='complete_offline_flexibility_only'
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip(), 'Preserve existing staged changes'
    assert subprocess.run(['git','diff','--quiet','--','AGENTS.md'],cwd=ROOT).returncode==0, 'Preserve concurrent AGENTS edits'
    report=ROOT/'experiments/rich_supervision/STATE_FLEXIBILITY_REPORT.md'
    assert not report.exists(),'Preserve any existing report; do not overwrite a reviewed artifact'
    if complete:
        run(sys.executable,'scripts/rich/report_state_flexibility.py')
        r=json.loads((EV/'flexibility/summary.json').read_text())
        verification=json.loads((ROOT/'experiments/rich_supervision/figures/state_flexibility/verification.json').read_text())
        rows=[]
        for key in CONDITIONS:
            curve=r['conditions'][key]['curve'];initial,final=curve[0],curve[-1]
            rows.append(f"|{key}|{initial['fit_probe']:.6f}|{final['fit_probe']:.6f}|{initial['holdout']:.6f}|{final['holdout']:.6f}|")
        comparisons=r['comparisons']
        text='''# Final-block adaptation on expanded TRAIN data

Measured: all four fits completed10 whole passes/600 updates. Each of960 fitting
windows from80 original TRAIN episodes was used exactly10 times. The held-out
adaptation set has240 windows from20 other original TRAIN episodes. One fitting
seed7; four fixed evaluation flow draws per window. No robot evaluation ran.

![Measured action-flow learning curves](figures/state_flexibility/learning_curves.svg)

|Condition|Initial fitting probe|Final fitting probe|Initial adaptation holdout|Final adaptation holdout|
|---|---:|---:|---:|---:|
'''+ '\n'.join(rows)+f'''

Lower action-flow loss is better; these are not robot success percentages.
The fitting curve is a fixed128-window probe, not all960 training windows.

At fixed pass10, state minus image-only action loss is
**{comparisons['frozen_state_minus_image']:+.6f}** with the backbone frozen and
**{comparisons['block_state_minus_image']:+.6f}** with the final block trainable.
Their interaction is **{comparisons['interaction']:+.6f}**; a negative interaction
means unfreezing favored the state-input contrast under this recipe. It does not
alone establish a benefit: compare absolute losses to the source and each control.

![Paired episode contrasts](figures/state_flexibility/paired_contrasts.svg)

The intervals resample20 whole episodes, keeping their windows and noise draws
together. They are exploratory, conditional on one fitting seed and familiar
source data; they do not cover fitting-seed uncertainty or fresh robot situations.
All episodes were seen in source pretraining. “Holdout” means held out from these
four adaptation fits. No larger-model, full-network or task-success claim follows.

The same source checkpoint, data, adapter initialization, batch ordering and flow
noise were used throughout. Image-only received zeros after normalization. The
image encoder and earlier blocks remained frozen; allowed parameters and actual
final-block gradients/changes were checked. The objective is action flow only,
without native world/SIGReg terms. Source configuration and action normalization
were preserved. All forbidden native weights/buffers remained unchanged.

See [fixed protocol](STATE_FLEXIBILITY_RUN.md),
[frozen selection](STATE_FLEXIBILITY_SELECTION.json) and
[saved numerical evidence](evidence/modal/state-flexibility-v1/flexibility/summary.json).
All curves and fixed endpoints are retained, including unfavorable results.
No endpoint or fitting seed was selected after viewing these outcomes.

The CPU allowance was$2 total, not measured billing. The account invoice was not
retrieved. The owned app is STOPPED with zero own containers; its allowance is
consumed. No retry, GPU, rollout or automatic next study was launched. Recovery
weights/optimizer/input arrays remain outside Git on the dedicated project
Volume, with hashes and storage paths in the readback receipt. RLM resources were
untouched. Figures were generated and source values verified locally; manual
visual inspection remains pending.
'''
        headline=f"Completed four fits; state input effects frozen/block={comparisons['frozen_state_minus_image']:+.6f}/{comparisons['block_state_minus_image']:+.6f} action loss. One seed/familiar data; no robot-success claim."
    else:
        text=f'''# CPU flexibility check stopped without a complete comparison

The owned call ended with status `{outcome['status']}`. Its exact app was stopped
and evidence read back. No fit/rollout retry or new paid job was submitted.
Partial complete-pass recovery snapshots are retained where available. The
four-fit interaction cannot be interpreted from an incomplete result.

Inspect [call result](evidence/modal/state-flexibility-v1/call_result.json),
[command receipt](evidence/modal/state-flexibility-v1/flexibility_command.json)
and individual progress/recovery metadata. The$2 allowance is consumed;
additional spending is not authorized. RLM resources were untouched.
'''
        headline=f"Ended {outcome['status']}; incomplete comparison, no retry or task-success claim."
    report.write_text(text)
    agents=ROOT/'AGENTS.md';content=agents.read_text();content=content.replace('# Project collaboration preferences\n',
        '# Project collaboration preferences\n\n- state-flexibility-v1 FINISHED: '+headline+
        ' Exact app '+owner['app_id']+' STOPPED/zero own containers; readback verified. Read STATE_FLEXIBILITY_REPORT.md and receipts. Recovery snapshots remain on dedicated Volume; $2 allowance consumed, no additional paid work authorized. Earlier ACTIVE/pending notes are historical.\n',1)
    agents.write_text(content)
    paths=['AGENTS.md','experiments/rich_supervision/STATE_FLEXIBILITY_APPROVAL.json',
        'experiments/rich_supervision/STATE_FLEXIBILITY_REPORT.md',str(EV.relative_to(ROOT))]
    if complete:paths.append('experiments/rich_supervision/figures/state_flexibility')
    run('git','diff','--check')
    run('git','add','--',*paths)
    run('git','commit','-m','Archive CPU flexibility outcomes and matched action-learning report')
    run('git','push','origin','HEAD:main')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]
    assert remote==head,'Push verification mismatch'
    atomic_json(ART/'publication_status.json',dict(status='published_local_report_and_receipts',
        result=outcome,git_head=head,report=str(report),manual_visual_review_pending=complete,
        updated_at=utc_now(),ml_submissions=0))
    print(json.dumps(dict(status='published',git_head=head,result=outcome)),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        atomic_json(ART/'publication_status.json',dict(status='needs_local_review',error=f'{type(exc).__name__}: {exc}',updated_at=utc_now(),ml_submissions=0))
        raise
