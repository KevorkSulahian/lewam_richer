"""Visual source/data report reconstructed solely from verified receipts."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lewam.rich_supervision.rss_study import RUN_ID


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID
    rows=json.loads((ev/'collection-v1/records.json').read_text())
    audit=json.loads((ev/'preparation-v1/manifest.json').read_text());assert audit['status']=='passed'
    pairs=[r for r in rows if r['pair']];selected=set(audit['source_gate']['selected'])
    grasps={arm:[next(t for t in r['pair'] if t['arm']==arm) for r in pairs] for arm in ('reset','progress')}
    existing=sum(r['stable_grasp_at_takeover'] for r in grasps['reset'])
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    fig.suptitle('Paired TRAIN collection and independent source audit — policy fits remain pending',fontsize=13)
    names=['Planned\ncases','Unfinished\npaired cases','Matched\nsuccessful pairs']
    counts=[len(rows),len(pairs),len(selected)]
    axes[0].bar(names,counts,color=['#999999','#176f9b','#176f9b']);axes[0].set(ylabel='Collection cases',title='Source coverage',ylim=(0,270))
    for i,v in enumerate(counts):axes[0].text(i,v+4,str(v),ha='center')
    for i,arm in enumerate(('reset','progress')):
        successes=sum(r['qualified_success'] for r in grasps[arm]);losses=sum(r['grasp_lost_before_success_within_20'] for r in grasps[arm])
        axes[1].bar(i,successes,color=['#c46a32','#176f9b'][i]);axes[1].text(i,successes+2,f'{successes}/{len(pairs)}',ha='center')
        axes[2].bar(i,losses,color=['#c46a32','#176f9b'][i]);axes[2].text(i,losses+.5,str(losses),ha='center')
    axes[1].set(xticks=[0,1],xticklabels=['Reset','Preserve progress'],ylabel='Strict completions',title='All unfinished source cases',ylim=(0,len(pairs)*1.15))
    axes[2].set(xticks=[0,1],xticklabels=['Reset','Preserve progress'],ylabel='Cases losing grasp before success',title=f'Grasp retention ({existing} initially stable)',ylim=(0,max(5,existing*1.2)))
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=9)
    fig.savefig(exp/'figures/rss_source.png',dpi=170);fig.savefig(exp/'figures/rss_source.pdf');plt.close(fig)
    outcomes={arm:sum(r['qualified_success'] for r in items) for arm,items in grasps.items()}
    losses={arm:sum(r['grasp_lost_before_success_within_20'] for r in items) for arm,items in grasps.items()}
    content=f'''# Paired corrective data is ready for human review

**Measured:** {len(rows)} planned TRAIN cases yielded{len(pairs)} unfinished paired
interventions and{len(selected)} matched successful pairs across
{audit['source_gate']['distinct_train_starts']} distinct TRAIN initializations.
The source gate and independent state/image/video audit passed. Learned-policy
training and confirmation are still pending.

![Verified source comparison](figures/rss_source.png)

| Source controller | Strict completions / unfinished paired cases | Existing grasps lost within20 actions |
|---|---:|---:|
| Reset/reapproach | {outcomes['reset']}/{len(pairs)} | {losses['reset']}/{existing} |
| Preserve progress | {outcomes['progress']}/{len(pairs)} | {losses['progress']}/{existing} |

Fixed takeovers occur at actions80/120 with distinct prospective flow seeds.
They are unfinished policy-visited states, not necessarily diagnosed failures.
Two cases share each TRAIN initialization; these counts do not represent
independent new environments. All failures, unavailable sources and already
completed prefixes remain in the raw records. Policy fitting uses paired
successful corrections; report this selection restriction with any later benefit.

The CPU audit reproduced{audit['native_flags_reproduced']:,} native success/grasp
flags across{audit['verified_traces']} traces and decoded every video. Its
{audit['rendered_rgb_checks']} restored image checks had median/max MAE
{audit['rgb_mae_median']:.3f}/{audit['rgb_mae_maximum']:.3f} out255. Prepared expert
start counts: `{audit['eligible_rows']}`. These are overlapping windows, not distinct
demonstrations. Learner-prefix actions are excluded from targets; original
normalization is preserved. No TEST or new policy score is reported.

## Human review is the next dependency

[Open40 blinded clip pairs](http://127.0.0.1:4193/). The sample comes uniformly from
all unfinished paired outcomes, independently of completion or automated progress
labels. Judge each clip as preserved/discarded/ambiguous progress. An ambiguous
judgment is appropriate when no useful progress is visible at takeover. Saves
persist locally outside Git and are bound to the exact manifest. No annotations
have been supplied by the agent; browser QA uses an isolated copy.

After all40 judgments and native data parity pass, fit the locked factorial and
ordinary/intervention-weighting controls. Human audit is a single-reviewer check;
it does not establish inter-rater reliability or a learned-policy advantage.

[Exact source records](evidence/modal/{RUN_ID}/collection-v1/records.json) ·
[Independent audit](evidence/modal/{RUN_ID}/preparation-v1/manifest.json) ·
[Study protocol](RSS_STUDY_RUN.md).
Raw traces/checkpoints and prepared data stay on Modal Volume
`lewam-rich-supervision-storage`, under `/results/rich_supervision/modal/{RUN_ID}/`.
'''
    (exp/'RSS_SOURCE_REPORT.md').write_text(content)
    (exp/'RSS_STUDY_STATUS.md').write_text('# RSS progress study\n\nStatus: source collection and independent audit COMPLETE; forty-pair human review PENDING. Read [source report](RSS_SOURCE_REPORT.md). All policy fitting and sealed confirmation remain gated on human review and native parity. No learned-policy improvement or full-study completion claimed. $300 total ceiling, $40 extension reserve protected.\n')


if __name__=='__main__':main()
