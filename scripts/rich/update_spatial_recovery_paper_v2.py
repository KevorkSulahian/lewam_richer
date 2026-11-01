"""Append verified recovery outcomes; retain the partial-run history and frozen paper."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def main():
    base=ROOT/'experiments/rich_supervision/research_v2';paper=ROOT/'docs/research_update_20261101'
    r=json.loads((base/'spatial_recovery_results/summary.json').read_text());assert r['status']=='complete'
    scores=r['scores'];passed=r['development_screen_passed']
    lines=[r'\section{Completion of the spatial screen}',
        'An initial recovery launch stopped before fit output because optional GPU telemetry was absent from the service PATH; it made no research update or evaluation. A separately authorized corrected continuation, with nonfatal telemetry and an explicit executable fallback, resumed the preserved spatial-rich checkpoint from update 5,000 to the original fixed endpoint of 26,600, retaining optimizer state, schedule, seed and data. The three completed fits and both ordinary evaluations were reused without repetition. The two previously unstarted rich evaluations each used the original 48-case development panel. The interruption remains part of the experiment history; up to 99 previously executed but unsaved updates may have been replayed from the committed checkpoint.',
        r'\begin{center}\begin{tabular}{lr}\hline Arm & Successes /48 \\ \hline']
    for arm in ('pooled_ordinary','spatial_ordinary','pooled_rich','spatial_rich'):
        lines.append(arm.replace('_',' ').capitalize()+f" & {scores[arm]} "+r'\\')
    lines += [r'\hline\end{tabular}\end{center}']
    for name,v in r['contrasts'].items():
        lo,hi=v['interval'];lines.append(name.replace('_',' ')+f": {100*v['difference']:+.2f} percentage points, descriptive episode-grouped 95\\% interval $[{100*lo:+.2f},{100*hi:+.2f}]$.")
    lines.append('The original descriptive screen '+('passed. This supports preparing a separately locked confirmation design, not an established improvement claim.' if passed else 'failed. This tested readout is closed without a coefficient, endpoint or capacity sweep.'))
    lines.append('Intervals use 10,000 episode bootstrap replicates with both noise seeds grouped. One adaptation seed, reused development initializations, shared source-pretraining exposure and repeated exploration limit interpretation. No fresh confirmation, alternative backbone, larger architecture or paid job was included.')
    target=paper/'spatial_recovery.tex'
    if target.exists():raise ValueError('Recovery paper section already exists')
    target.write_text('\n\n'.join(lines)+'\n')
    p=paper/'followup.tex';s=p.read_text();s=s.replace(r'\input{spatial_partial}',r'\input{spatial_partial}'+'\n\n'+r'\input{spatial_recovery}')
    s=s.replace('a completed spatial corrective-data comparison, ', '')
    p.write_text(s)
    p=paper/'spatial_partial.tex';s=p.read_text().replace('A bounded continuation is specified but not launched;', 'At that audit, a bounded continuation was specified but not launched;');p.write_text(s)
    for filename in ('README.md','FINDINGS.md','RESEARCH_LEDGER.md'):
        p=paper/filename
        with p.open('a') as f:f.write('\n## Spatial recovery completion\n\nThe separately authorized continuation completed. '+', '.join(f'{a.replace("_"," ")} {v}/48' for a,v in scores.items())+'. Original screen '+('passed; independent confirmation pending.' if passed else 'failed; tested readout closed.')+' [Verified report](../../experiments/rich_supervision/research_v2/SPATIAL_RECOVERY_REPORT.md). The earlier interruption remains preserved.\n')
if __name__=='__main__':main()
