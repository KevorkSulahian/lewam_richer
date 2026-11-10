"""Readback and reproducible static figures from the completed local screen."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.causal_branch import assert_prefix
from weight_space_repair.wsp_io import atomic_json

here=Path(__file__).resolve().parent;c=json.loads((here/'LOCAL_CONTRACT.json').read_text())
root=Path(c['output']);result=json.loads((root/'completion.json').read_text())
if result['status']!='complete':raise ValueError('screen not complete')
rows=result['rows'];arms=['noop','close','converse','coordinate_control']
labels=['No-op','Gripper +1','Gripper −1','Coordinate 4 +1']
records=[];timing=[];lines=[];verified=[]
for item,row in zip(c['cases'],rows):
    if (item['source'],item['index'])!=(row['source'],row['index']):raise ValueError('case order changed')
    if 'outcomes' not in row:raise ValueError('ineligible case; report needs explicit missing cell')
    with np.load(item['trace']) as z:ref={k:z[k] for k in z.files}
    event=item['event'];t=event['loss_action'];g=ref['actions'][:,6]
    opening=np.flatnonzero(g[t+1:]<-.5)
    timing.append(dict(source=item['source'],index=item['index'],loss_action=t,
        branch_action=event['branch_action'],gripper_at_loss=float(g[t]),
        next_opening=int(opening[0]+t+1) if len(opening) else None,
        next_opening_lag=int(opening[0]+1) if len(opening) else None))
    for arm in arms:
        path=root/f"{item['source']}_{item['index']:03d}"/arm/'trace.npz'
        if sha256_file(path)!=row['outcomes'][arm]['trace_sha256']:raise ValueError('trace changed')
        with np.load(path) as z:trace={k:z[k] for k in z.files}
        assert_prefix(ref,trace,event['branch_action'])
        if arm=='noop' and not all(np.array_equal(ref[k],trace[k]) for k in ref):raise ValueError('no-op drift')
        o=row['outcomes'][arm]
        if len(trace['actions'])!=o['steps']:raise ValueError('step mismatch')
        records.append(dict(source=item['source'],index=item['index'],arm=arm,
                            success=o['success'],steps=o['steps'],trace_sha256=o['trace_sha256']))
        verified.append(str(path))
    lines.append('| '+item['source']+' | '+str(item['index']).zfill(3)+' | '+' | '.join(
        ('Success' if row['outcomes'][a]['success'] else 'Failure')+f" ({row['outcomes'][a]['steps']})" for a in arms)+' |')
# One cell per actually executed case/arm; exact outcomes and action counts labelled.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(10,4.4))
values=np.array([[int(r['outcomes'][a]['success']) for a in arms] for r in rows])
ax.imshow(values,cmap=ListedColormap(['#e9edf1','#426b91']),vmin=0,vmax=1,aspect='auto')
ax.set_xticks(range(4),labels);ax.set_yticks(range(4),[f"{r['source'].capitalize()} · case {r['index']:03d}" for r in rows])
for i,r in enumerate(rows):
    for j,a in enumerate(arms):
        o=r['outcomes'][a];ax.text(j,i,('Success' if o['success'] else 'Failure')+f"\n{o['steps']} actions",
                                  ha='center',va='center',color='white' if o['success'] else '#23303d')
ax.set_title('Event-local interventions: all four source–case pairs',loc='left',pad=15)
fig.text(.02,.02,'Selected discovery cases; one flow draw. No-op verifies replay and is not a new independent baseline.',fontsize=9)
fig.tight_layout(rect=(0,.065,1,1));fig.savefig(here/'outcomes.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
for ax,item in zip(axes,[r for r in c['cases'] if r['index']==2]):
    with np.load(item['trace']) as z:action=z['actions'][:,6]
    with np.load(item['stages']) as z:grasp=z['flags'][:,0]
    t=item['event']['loss_action'];opening=np.flatnonzero(action[t+1:]<-.5);next_open=int(opening[0]+t+1)
    x=np.arange(min(200,len(action)))
    ax.plot(x,action[:len(x)],label='Gripper command',color='#426b91',linewidth=1.8)
    ax.step(x,grasp[:len(x)].astype(float),where='post',label='Post-action grasp proxy (0/1)',
            color='#ba7b31',linestyle='--',linewidth=1.2)
    ax.axvline(t,color='#333333',linewidth=1);ax.axvline(next_open,color='#666666',linewidth=1,linestyle=':')
    ax.axvspan(item['event']['branch_action'],item['event']['branch_action']+20,color='#426b91',alpha=.1)
    ax.set_ylim(-1.2,1.25);ax.set_ylabel('Command / proxy')
    ax.set_title(f"{item['source'].capitalize()} · case 002: loss at {t}, next strong opening at {next_open}",loc='left',fontsize=11)
axes[0].legend(loc='lower left',fontsize=9,ncol=2)
axes[-1].set_xlabel('Action index (source trajectory; stage proxy measured after action)')
fig.text(.02,.015,'Shaded: intervention window. Contact loss is a simulator proxy, not an established failure mechanism.',fontsize=9)
fig.tight_layout(rect=(0,.05,1,1));fig.savefig(here/'event_timing.png',dpi=160);plt.close(fig)
summary={}
for source in ('original','rich'):
    subset=[r for r in rows if r['source']==source]
    summary[source]={a:dict(repairs=sum(not r['outcomes']['noop']['success'] and r['outcomes'][a]['success'] for r in subset),
        regressions=sum(r['outcomes']['noop']['success'] and not r['outcomes'][a]['success'] for r in subset)) for a in arms[1:]}
atomic_json(here/'results.json',dict(status='complete',records=records,timing=timing,contrasts=summary,
    episodes=result['episodes'],simulator_actions=result['simulator_actions'],seconds=result['seconds'],
    source_completion_sha256=sha256_file(root/'completion.json')))
atomic_json(here/'readback.json',dict(trace_count=len(verified),full_noop_exact=4,all_branch_prefixes_exact=True,
    all_contract_hashes_unchanged=all(sha256_file(p)==h for p,h in c['hashes'].items()),
    completion_sha256=sha256_file(root/'completion.json'),report_new_simulator_actions=0,report_api_calls=0))
(here/'outcome_table.md').write_text('| Source | Case | No-op | Gripper +1 | Gripper −1 | Coordinate 4 +1 |\n|---|---:|---|---|---|---|\n'+'\n'.join(lines)+'\n')
print(json.dumps(dict(contrasts=summary,episodes=result['episodes'],actions=result['simulator_actions'],seconds=result['seconds']),indent=2))
