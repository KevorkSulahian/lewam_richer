"""Source-backed design review; modeled power is explicitly not a measured result."""
from pathlib import Path
import json
import sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binom
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.rss_study import RUN_ID


def exact_paired_power(n, *, discordance, effect=.05, alpha=.05):
    """Exact McNemar rejection probability for a modeled independent binary pair.

    P(candidate-only)=(q+effect)/2; P(reference-only)=(q-effect)/2.
    Condition on the binomial count of discordant pairs, then enumerate wins.
    This is NOT a power calculation for the actual seed/noise clustered study.
    """
    if not 0<=effect<=discordance<=1 or n<1:raise ValueError('Invalid paired model')
    if discordance==0:return 0.
    power=0.
    for m in range(1,n+1):
        wins=np.arange(m+1)
        p_values=np.minimum(1.,2*binom.cdf(np.minimum(wins,m-wins),m,.5))
        power+=binom.pmf(m,n,discordance)*binom.pmf(wins,m,(discordance+effect)/(2*discordance))[p_values<=alpha].sum()
    return float(power)


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID
    source=ROOT.parent/'artifacts/rss_progress/source_signal_snapshot.json'
    snapshot=json.loads(source.read_text())
    captured=datetime.fromtimestamp(source.stat().st_mtime,timezone.utc).isoformat()
    evidence=dict(snapshot=snapshot,captured_at=captured,source_summary_sha256=file_sha256(source),
        source='Read-only JSON analysis inside the owned running collection container',
        snapshot_is_partial=not snapshot['snapshot_complete'],policy_fits_inspected=0)
    ns=[50,100,150,200,300,400,600]
    power=[dict(initializations=n,discordance=q,net_effect=.05,alpha=.05,
        power=exact_paired_power(n,discordance=q)) for q in (.1,.2) for n in ns]
    evidence['modeled_power']=dict(rows=power,
        assumption='Independent binary paired cases, exact two-sided McNemar test, fixed5pp mean benefit,10% or20% discordance. Not the actual multi-seed/two-noise design; no effect assumed established.',
        confirmation_size_changed=False,new_paid_runs=0)
    atomic_json(ev/'design_review_snapshot.json',evidence)
    q=snapshot['outcome_quadrants'];paired=snapshot['paired_unfinished_cases']
    successes=[q['both_success']+q['reset_only'],q['both_success']+q['progress_only']]
    fig,axes=plt.subplots(1,3,figsize=(15.5,4.8),layout='constrained')
    fig.suptitle('Study improvements: measured source snapshot and a separate modeled evaluation scenario',fontsize=13)
    axes[0].bar(['Reset','Preserve progress'],np.asarray(successes)/paired*100,color=['#c46a32','#176f9b'])
    for i,v in enumerate(successes):axes[0].text(i,v/paired*100+2,f'{v}/{paired}',ha='center')
    axes[0].set(ylim=(0,110),ylabel='Strict source completion (%)',title=f'MEASURED: first {snapshot["completed_planned_cases"]}/240 cases')
    axes[1].bar(['Both\nsucceed','Progress\nonly','Reset\nonly','Both\nfail'],list(q.values()),color=['#999999','#176f9b','#c46a32','#999999'])
    for i,v in enumerate(q.values()):axes[1].text(i,v+.7,str(v),ha='center')
    axes[1].set(ylim=(0,max(q.values())*1.2),ylabel='Paired source cases',title='MEASURED: successes excluded by pairing')
    for i,rate in enumerate((.1,.2)):
        rows=[r for r in power if r['discordance']==rate]
        axes[2].plot(ns,[100*r['power'] for r in rows],marker='o',label=f'{rate:.0%} discordant cases',color=['#176f9b','#c46a32'][i])
    axes[2].axhline(80,color='#444444',linestyle='--',linewidth=1)
    axes[2].axvline(50,color='#888888',linestyle=':',linewidth=1)
    axes[2].set(ylim=(0,100),xlabel='Independent paired initializations',ylabel='Chance to detect a true5pp gain (%)',title='MODELED: small gains need more evidence')
    axes[2].legend(frameon=False,fontsize=8,loc='lower right')
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=9)
    fig.savefig(exp/'figures/rss_design_review.png',dpi=170);fig.savefig(exp/'figures/rss_design_review.pdf');plt.close(fig)
    (exp/'RSS_DESIGN_REVIEW.md').write_text(f'''# Improve data coverage and evaluation before increasing model complexity

The largest opportunity is to test successful progress corrections from states
where the reset controller fails. The next statistical priority is making fresh
confirmation large enough to resolve the intended gain. The running collection,
controller thresholds and primary matched-pair experiment are unchanged.

![Measured source snapshot and modeled evaluation sensitivity](figures/rss_design_review.png)

## Measured partial evidence

At snapshot capture{captured}, the first{snapshot['completed_planned_cases']}/240
planned TRAIN cases contained{paired} unfinished paired interventions. Reset
completed{successes[0]}/{paired}; progress completed{successes[1]}/{paired}.
{q['progress_only']} cases succeeded only with the progress controller; none
succeeded only with reset. {snapshot['stable_grasp_takeovers']}/{paired} had a
stable grasp, and{snapshot['different_initial_controller_phase']}/{paired} started
in different controller phases. Shared phase does not prove identical actions.

The matched training set currently includes{snapshot['selected_paired_successes']}
successful pairs from{snapshot['selected_distinct_initializations']} TRAIN
initializations. Its partial count exceeds the minimum source-count gate, but the
fixed240-case collection continues. Later independent native/RGB/video checks and
human review remain required. Source completion is not learned-policy improvement;
these lexicographically early TRAIN cases are not a random sample of the final set.

## Prioritized improvements

| Priority | Improvement | Purpose and boundary |
|---|---|---|
| 1 | Add a separately named coverage comparison: paired-success progress data versus all independently verified progress successes. | Recover valuable examples from progress-only successes. Same ordinary data, preservation, examples/update and update budget; report different source coverage. Keep original paired factorial and all negative results. Proposed, not launched. |
| 2 | Track real teaching contrast, whole-demo coverage and per-window exposure. | Most current takeovers contain a grasp, so the intended contrast is present. Shorter progress traces still receive more repeats under equal update counts. Actual per-row and per-demo exposure must be measured by the future sampler. No source filtering change now. |
| 3 | Profile and lock a larger primary confirmation set before opening any confirmation outcomes. | Consider hundreds of unique native initializations for D-versus-frozen while retaining the common factorial set. Choose size from measured runtime, development-only discordance and the existing$110 confirmation allocation. Current50-case protocol remains the default until a prospective amendment; no new paid evaluation launched. |
| 4 | Select preservation strength and duration jointly exactly as the protocol says. | Implemented in `rss_design.select_development`; requires both strengths/all durations/all four arms, identical reused A/B results, and fixed tie-breaking. The old duration-only helper is insufficient for G2. No model selected or trained. |
| 5 | Prioritize an independent pretrained baseline replication over another new architectural branch. | Current0/1/7 seeds are three fine-tunes of one source checkpoint. A second pretrained source tests a stronger kind of robustness. Profile and scope separately; reserve$40 for April remains protected. Proposed, not launched. |

Under a hypothetical ten-pass fit on THIS PARTIAL source pool, mean expected
per-window presentations would be{snapshot['exposure_expectations']['reset']['expected_mean_presentations_per_start']:.1f}
for reset and{snapshot['exposure_expectations']['progress']['expected_mean_presentations_per_start']:.1f}
for progress, with some short progress traces reaching expected exposure
{snapshot['exposure_expectations']['progress']['expected_maximum_presentations_per_start']:.1f}.
These are modeled expectations, not measured training or projections for the
completed240-case dataset. Preserve trajectory-uniform sampling and inspect
coverage before deciding whether a separately controlled sampling ablation is needed.

## What the power scenario does and does not establish

The right-hand chart models an exact two-sided paired binary test with a true5pp
gain and10%/20% discordance. With50 independent cases its detection probability
is approximately6% in these two scenarios; with400 it is87%/57%. This is an
illustration of a design risk, not estimated power for our actual multi-seed,
two-noise experiment. Neither gain nor discordance is currently known. Repeated
noise trials share starting situations and cannot simply count as fresh cases.
Few-run uncertainty is a recognized evaluation issue; the appropriate intervals
must respect the actual pairing and dependence. [Agarwal et al.2021](https://arxiv.org/abs/2108.13264)

The shared source checkpoint also saw every original TRAIN demonstration used by
the earlier linear probes. Their visual readout advantage establishes decodable
information, not that vision has no missing information or that privileged state
cannot help. Revisit an observability experiment only if the revised policy still
fails in a consistent, diagnosable way.

Correction learning and reweighting already have strong prior art, including
[Sirius](https://ut-austin-rpl.github.io/sirius/). Novelty should come from a controlled
finding about teaching content, coverage and retained behavior, supported by
closed-loop performance. The16/16 teacher qualification alone is not that finding.

[Exact snapshot/model assumptions](evidence/modal/{RUN_ID}/design_review_snapshot.json).
No current source/qualification threshold, sealed data, paid run, or original
primary comparison was changed by this review.
''')


if __name__=='__main__':main()
