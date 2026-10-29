"""Read completed local pilot evidence and create reproducible Markdown/figures."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
RUN=ROOT.parent/'artifacts/research_v2/history_pilot_execution_v1'
REPORT=ROOT/'experiments/rich_supervision/research_v2'
LABELS={'frozen':'Frozen reference','original_ordinary':'Original / ordinary',
    'original_rich':'Original / rich','history_ordinary':'History / ordinary','history_rich':'History / rich'}


def grouped_comparison(left,right,*,seed=20261029):
    """Paired episode bootstrap; two flow seeds stay together in each episode."""
    if left.shape!=right.shape or left.ndim!=2:raise ValueError('Aligned episode-by-noise matrices required')
    delta=(left-right).mean(axis=1)
    rng=np.random.default_rng(seed)
    samples=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
    lo,hi=np.quantile(samples,[.025,.975])
    return dict(difference=float(delta.mean()),interval=[float(lo),float(hi)],episodes=len(delta),
        improved_episodes=int((delta>0).sum()),worsened_episodes=int((delta<0).sum()),
        bootstrap_replicates=10000,bootstrap_seed=seed)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    completion=json.loads((RUN/'completion.json').read_text())
    assert completion['status']=='complete'
    contract=REPORT/'HISTORY_PILOT_CONTRACT.json';c=json.loads(contract.read_text())
    assert completion['contract_sha256']==file_sha256(contract)
    order=['frozen']+c['arms'];matrices={};summaries={};sources={}
    episodes=sorted({x['episode_id'] for x in c['evaluation']['cases']})
    noises=sorted({x['flow_seed'] for x in c['evaluation']['cases']})
    for arm in order:
        p=RUN/'evaluate'/arm/'summary.json';s=json.loads(p.read_text());sources[str(p)]=file_sha256(p)
        assert s['contract_sha256']==file_sha256(contract)
        assert [r['case'] for r in s['outcomes']]==c['evaluation']['cases']
        matrix=np.empty((len(episodes),len(noises)),dtype=float)
        for i,row in enumerate(s['outcomes']):
            case=row['case'];directory=RUN/'evaluate'/arm/f'case_{i:03d}'
            assert json.loads((directory/'outcome.json').read_text())==row
            with np.load(directory/'trace.npz') as trace:
                assert len(trace['actions'])==row['steps'] and np.isfinite(trace['actions']).all()
                assert np.abs(trace['actions']).max()<=1 and (directory/'video.mp4').stat().st_size>0
            matrix[episodes.index(case['episode_id']),noises.index(case['flow_seed'])]=int(row['success'])
        matrices[arm]=matrix
        summaries[arm]=dict(successes=int(matrix.sum()),cases=int(matrix.size),rate=float(matrix.mean()),
            noise_successes={str(noise):int(matrix[:,i].sum()) for i,noise in enumerate(noises)})
    contrasts={}
    for prefix in ('original','history'):
        contrasts[prefix+'_rich_minus_ordinary']=grouped_comparison(matrices[prefix+'_rich'],matrices[prefix+'_ordinary'])
    for arm in c['arms']:contrasts[arm+'_minus_frozen']=grouped_comparison(matrices[arm],matrices['frozen'])
    interaction=grouped_comparison(matrices['history_rich']-matrices['history_ordinary'],matrices['original_rich']-matrices['original_ordinary'])
    evidence=REPORT/'history_pilot_results';evidence.mkdir(exist_ok=False)
    result=dict(arms=summaries,contrasts=contrasts,architecture_supervision_interaction=interaction,
        contract_sha256=file_sha256(contract),sources=sources,
        limitations=['One adaptation seed; no independent pretraining replicas',
            '24 reused development episodes with source-pretraining exposure; not fresh confirmation',
            'Paired descriptive bootstrap intervals are conditional, unadjusted for multiple comparisons'])
    write_new(evidence/'summary.json',result)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    colors=['#657184','#b77d19','#2867a8','#b77d19','#2867a8']
    bars=a.barh(np.arange(5),[100*summaries[x]['rate'] for x in order],color=colors)
    for i,(arm,bar) in enumerate(zip(order,bars)):
        if arm.startswith('history'):bar.set_hatch('//')
        a.text(min(99,100*summaries[arm]['rate']+1),i,f"{summaries[arm]['successes']}/48",va='center')
    a.set_yticks(range(5),[LABELS[x] for x in order]);a.invert_yaxis();a.set_xlim(0,112)
    a.set_xticks([0,25,50,75,100]);a.set_xlabel('Task success (%)');a.set_title('Matched development success')
    for i,prefix in enumerate(('original','history')):
        m=contrasts[prefix+'_rich_minus_ordinary'];x=m['difference']*100;lo,hi=np.array(m['interval'])*100
        b.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',color='#2867a8',capsize=5)
        b.annotate(f'{x:+.1f} pp',(x,i),xytext=(0,16),textcoords='offset points',ha='center')
    b.axvline(0,color='#657184',linewidth=1);b.axvline(5,color='#b77d19',linestyle='--',label='Screening target: +5 pp')
    b.set_yticks([0,1],['Original architecture','History architecture']);b.set_ylim(-.6,1.6)
    b.set_xlabel('Rich minus ordinary (percentage points)');b.set_title('Paired episode bootstrap: 95% intervals');b.legend(loc='lower right')
    fig.suptitle('Action-history pilot: one adaptation seed, 24 development starts × 2 flow seeds',fontsize=13)
    fig.savefig(evidence/'task_success.png',dpi=150);plt.close(fig)
    lines=['# Matched action-history pilot results','',
        'All four fixed ten-pass fits and all 240 declared development rollouts completed. No paid jobs ran. This is exploratory development evidence, not fresh confirmation.','',
        '![Matched task success and paired richer-supervision differences](history_pilot_results/task_success.png)','',
        '| Arm | Successes / 48 | Rate |','|---|---:|---:|']
    for arm in order:
        s=summaries[arm];lines.append(f"| {LABELS[arm]} | {s['successes']} | {100*s['rate']:.1f}% |")
    lines+=['','## Matched richer-data effects','',
        '| Architecture | Rich minus ordinary | Descriptive paired 95% interval |','|---|---:|---:|']
    for prefix in ('original','history'):
        m=contrasts[prefix+'_rich_minus_ordinary'];lo,hi=m['interval']
        lines.append(f"| {prefix.title()} | {100*m['difference']:+.1f} pp | [{100*lo:+.1f}, {100*hi:+.1f}] pp |")
    lines+=['','The resampling unit is the episode: both flow seeds stay together. These are 24 starting situations, not 240 independent starts. Intervals are conditional on the single source checkpoint and adaptation seed and are not multiplicity-adjusted.',
        '', 'The five-percentage-point gate is a development screen only. A positive screen requires independent adaptation seeds and fresh locked confirmation before a reproducible improvement claim. Both the matched ordinary control and unchanged frozen reference remain necessary comparisons.',
        '', '## Execution and provenance','',
        'Each arm completed 26,600 updates and saw 106,400 ordinary examples. Rich arms additionally saw 77,910 corrective examples from all 113 fit correction traces. No development/audit corrections entered fitting. Only fixed pass-10 checkpoints were scored.',
        '', '[Exact metrics and source hashes](history_pilot_results/summary.json) · [Fixed contract](HISTORY_PILOT_CONTRACT.json). Full checkpoints, videos and traces remain outside Git under `artifacts/research_v2/history_pilot_execution_v1/`. The original negative paper stays frozen.']
    (REPORT/'HISTORY_PILOT_RESULTS_REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
