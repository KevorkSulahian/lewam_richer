"""Append verified coefficient-screen results; preserve original negative confirmation."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def main():
    base=ROOT/'experiments/rich_supervision/research_v2';paper=ROOT/'docs/research_update_20261101'
    r=json.loads((base/'corrective_weight_results/summary.json').read_text());assert r['status']=='complete'
    scores=r['scores'];passed=r['development_screen_passed']
    lines=[r'\section{Encoder-locked correction-weight control}',
        'A subsequent one-factor screen reduces the entire corrective native objective coefficient from 1.0 to 0.1 while preserving the locked source encoder, source initialization, fit data, optimizer, per-update seeds and fixed ten-pass endpoint. The earlier gradient ratio concerned the action component, so it motivates this coefficient without calibrating the full objective. Unit-weight native model, optimizer and metric parity was checked using disposable updates before execution. The completed encoder-locked ordinary and unit-weight controls were reused after identity and artifact checks; they were not rerun.',
        r'\begin{center}\begin{tabular}{lr}\hline Arm & Successes /48 \\ \hline']
    for arm in ('ordinary','weight1','weight01'):lines.append(arm+f" & {scores[arm]} "+r'\\')
    lines += [r'\hline\end{tabular}\end{center}']
    for name,v in r['contrasts'].items():
        lo,hi=v['interval'];lines.append(name.replace('_',' ')+f": {100*v['difference']:+.2f} percentage points, descriptive episode-grouped 95\\% interval $[{100*lo:+.2f},{100*hi:+.2f}]$.")
    lines += ['The prospective screen '+('passed; this supports preparing independent confirmation, not an established improvement claim.' if passed else 'failed; this coefficient/recipe screen is closed without a sweep.'),
        'The fit was interrupted when the host environment restarted; the precise shutdown trigger is unknown. A separately authorized continuation resumed model and optimizer state from saved update6,800, preserving the original checkpoint and schedule. Up to99 uncommitted updates may have been replayed. The single new fit used 26,600 updates, 106,400 ordinary examples and 77,910 corrective examples, followed by 48 development evaluations. Bootstrap intervals use 10,000 paired episode replicates, seed 20261029. One adaptation seed, 24 reused development episodes with two flow seeds and source-pretraining exposure limit interpretation. No fresh confirmation or paid job was included.']
    target=paper/'corrective_weight.tex';assert not target.exists();target.write_text('\n\n'.join(lines)+'\n')
    p=paper/'followup.tex';p.write_text(p.read_text().replace('A proposed correction weight 0.1 was not run and must not be counted as evidence.', 'At that stage, correction weight 0.1 had not been run; the later encoder-locked comparison is reported below.').replace(r'\section{What remains unestablished}',r'\input{corrective_weight}'+'\n\n'+r'\section{What remains unestablished}'))
    for name in ('README.md','FINDINGS.md','RESEARCH_LEDGER.md'):
        with (paper/name).open('a') as f:f.write('\n## Correction-weight screen complete\n\n'+', '.join(f'{a} {v}/48' for a,v in scores.items())+'. Original screen '+('passed; confirmation design pending.' if passed else 'failed; coefficient/recipe closed.')+' [Verified report](../../experiments/rich_supervision/research_v2/CORRECTIVE_WEIGHT_REPORT.md).\n')
    p=base/'ROADMAP.md';p.write_text('# Current result: correction-weight screen complete\n\n[Verified results](CORRECTIVE_WEIGHT_REPORT.md). '+('Prepare a separately locked confirmation design; no automatic execution.' if passed else 'Close this tested coefficient/recipe. Next: saved-data planning for correction content or missing teacher state; no new model or collection is queued.')+'\n\n'+p.read_text())
    p=ROOT/'AGENTS.md';p.write_text(p.read_text().replace('# Project collaboration preferences\n','# Project collaboration preferences\n\n- Latest correction-weight screen COMPLETE. Read research_v2/CORRECTIVE_WEIGHT_REPORT.md\n  under experiments/rich_supervision. All fitting/evaluation/reporting completed;\n  '+('screen passed, confirmation requires separate locked design.' if passed else 'screen failed, tested coefficient/recipe closed.')+' No automatic new work.\n',1))
if __name__=='__main__':main()
