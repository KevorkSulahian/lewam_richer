"""Complete-cohort readback and selected FIT comparisons; never resubmit runs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.causal_branch import assert_prefix
from weight_space_repair.enriched_oracle import select_cases
from weight_space_repair.wsp_io import atomic_json


def main():
    here=Path(__file__).resolve().parent;c=json.loads((here/'LOCAL_CONTRACT.json').read_text());root=Path(c['output'])
    r=json.loads((root/'completion.json').read_text());assert r['status']=='complete' and not (root/'failure.json').exists()
    assert len(r['baseline_rows'])==128 and r['episodes']==128+3*len(r['rows'])<=224 and r['actions']<=89600
    for p,h in c['hashes'].items():assert sha256_file(p)==h,p
    locked=json.loads((root/'selection_lock.json').read_text())
    assert sha256_file(root/'selection.json')==locked['selection_sha256']
    assert sha256_file(root/'baseline_rows.json')==locked['baseline_rows_sha256']
    assert locked['intervention_episodes']==0
    assert select_cases(r['baseline_rows'])==r['selection']==json.loads((root/'selection.json').read_text())
    assert {(v['source'],v['index']) for v in r['rows']}=={(v['source'],v['index']) for v in r['selection']['selected']}
    verified=0
    for row in r['baseline_rows']:
        p=root/f"{row['source']}_{row['index']:03d}"/'baseline'
        for name,h in row['baseline']['hashes'].items():assert sha256_file(p/name)==h;verified+=1
    for row in r['rows']:
        p=root/f"{row['source']}_{row['index']:03d}"
        with np.load(p/'baseline/trace.npz') as z:ref={k:z[k] for k in z.files}
        for arm in ['replay','oracle','release_only']:
            o=row['outcomes'][arm]
            for name,h in o['hashes'].items():assert sha256_file(p/arm/name)==h;verified+=1
            assert o['trigger']==row['outcomes']['baseline']['trigger']
            with np.load(p/arm/'trace.npz') as z:
                candidate={k:z[k] for k in z.files}
                if arm=='replay':assert all(np.array_equal(ref[k],candidate[k]) for k in ref)
                else:assert_prefix(ref,candidate,o['trigger'])
            if arm=='replay':
                with np.load(p/'baseline/features.npz') as a,np.load(p/arm/'features.npz') as b:
                    assert all(np.array_equal(a[k],b[k]) for k in a.files)
    summary={}
    for source in ['original','rich']:
        base=[v for v in r['baseline_rows'] if v['source']==source];selected=[v for v in r['rows'] if v['source']==source]
        table={}
        for arm in ['baseline','oracle','release_only']:
            table[arm]=dict(cases=len(selected),successes=sum(v['outcomes'][arm]['success'] for v in selected),
                repairs=[v['index'] for v in selected if not v['outcomes']['baseline']['success'] and v['outcomes'][arm]['success']],
                regressions=[v['index'] for v in selected if v['outcomes']['baseline']['success'] and not v['outcomes'][arm]['success']])
        q=c['qualification'];specific=set(table['oracle']['repairs'])-set(table['release_only']['repairs'])
        covered=sum(v['role']=='preservation' for v in selected)>=2
        rule=(len(table['oracle']['repairs'])>=q['minimum_distinct_repairs'] and len(table['oracle']['regressions'])<=q['maximum_regressions'] and len(specific)>=q['minimum_repairs_not_shared_by_release_control'])
        summary[source]=dict(screened_cases=len(base),baseline_successes=sum(v['baseline']['success'] for v in base),
            triggered_failures=[v['index'] for v in base if not v['baseline']['success'] and v['baseline']['trigger'] is not None],
            triggered_successes=[v['index'] for v in base if v['baseline']['success'] and v['baseline']['trigger'] is not None],
            selected=table,oracle_specific_repairs=sorted(specific),causal_rule_passed=rule,preservation_coverage_sufficient=covered,
            qualified_for_target_design=rule and covered,
            halves={half:dict(cases=sum(v['half']==half for v in selected),repairs=[i for i in table['oracle']['repairs'] if (i<32)==(half=='fit')],regressions=[i for i in table['oracle']['regressions'] if (i<32)==(half=='fit')]) for half in ['fit','assessment']})
    final=dict(status='complete',summary=summary,selection=r['selection'],selected_outcomes=r['rows'],
        baseline_inventory=[dict(source=v['source'],index=v['index'],success=v['baseline']['success'],steps=v['baseline']['steps'],trigger=v['baseline']['trigger']) for v in r['baseline_rows']],
        episodes=r['episodes'],actions=r['actions'],seconds=r['seconds'],verified_artifacts=verified,full_replays=len(r['rows']),intervention_prefixes=2*len(r['rows']),
        api_calls=0,subscription_calls=0,paid_usd=0,real_candidates=0,independent_final_evaluation_episodes=0,
        selection_lock_sha256=sha256_file(root/'selection_lock.json'),completion_sha256=sha256_file(root/'completion.json'))
    atomic_json(here/'results.json',final)
    fig0,axs0=plt.subplots(1,2,figsize=(12,6))
    selected_ids={(v['source'],v['index']) for v in r['rows']}
    for ax,source in zip(axs0,['original','rich']):
        base=sorted([v for v in r['baseline_rows'] if v['source']==source],key=lambda v:v['index'])
        matrix=np.array([v['baseline']['success'] for v in base],dtype=int).reshape(8,8)
        ax.imshow(matrix,vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#f5c5b5','#b5d8e8']),aspect='equal')
        for v in base:
            i=v['index'];y,x=divmod(i,8);o=v['baseline']
            label=f"{i:03d}\n{'S' if o['success'] else 'F'}{'*' if o['trigger'] is not None else ''}"
            ax.text(x,y,label,ha='center',va='center',fontsize=8)
            if (source,i) in selected_ids:ax.add_patch(matplotlib.patches.Rectangle((x-.47,y-.47),.94,.94,fill=False,edgecolor='black',linewidth=1.5))
        ax.axhline(3.5,color='black',ls='--');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(source.capitalize())
    fig0.suptitle('All 128 baseline outcomes: S success / F failure; * trigger reached')
    fig0.text(.5,.01,'Each panel: 64 shared starts. Top half diagnostic fit; bottom half assessment. Outlined cells selected before intervention.',ha='center',fontsize=8)
    fig0.tight_layout(rect=(0,.04,1,.94));fig0.savefig(here/'screened_population.png',dpi=180)
    fig,axs=plt.subplots(1,2,figsize=(12,7))
    for ax,source in zip(axs,['original','rich']):
        rows=[v for v in r['rows'] if v['source']==source]
        if not rows:ax.text(.5,.5,'No eligible selected cases',ha='center');ax.set_axis_off();continue
        arms=['baseline','oracle','release_only'];matrix=np.array([[int(v['outcomes'][a]['success']) for a in arms] for v in rows])
        ax.imshow(matrix,vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#f5c5b5','#b5d8e8']),aspect='auto')
        for i in range(len(rows)):
            for j in range(3):ax.text(j,i,'S' if matrix[i,j] else 'F',ha='center',va='center')
        ax.set_yticks(range(len(rows)),[f"{v['index']:03d} {v['half']} / {v['role']}" for v in rows],fontsize=8)
        ax.set_xticks(range(3),['Baseline','Oracle','Release-only']);ax.set_title(source.capitalize())
    fig.suptitle('Selected FIT comparisons: S success / F failure')
    fig.text(.5,.015,'Selection used baseline outcomes only. These selected rates are not unselected generalization.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(here/'selected_outcomes.png',dpi=180)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
