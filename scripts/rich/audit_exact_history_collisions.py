"""Independently confirm exact-history groups in raw pixels, memory and applied actions."""
import json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];ART=ROOT.parent/'artifacts/research_v2';BASE=ROOT/'experiments/rich_supervision/research_v2'
def main():
    records=json.loads((ART/'teacher_observability_audit_v1/records.json').read_text());groups=defaultdict(list)
    for r in records:groups[r['history_sha256']].append(r)
    groups=[g for g in groups.values() if len(g)>1];episodes=sorted({r['episode'] for g in groups for r in g});data={}
    for ep in episodes:
        p=ART/('paired_collection_full_v1' if ep in ('demo_118','demo_120') else 'paired_collection_full_v2')/ep
        rows={r['trajectory_step']:r for r in json.loads((p/'paired_rows.json').read_text())}
        with np.load(p/'trace.npz',allow_pickle=False) as z:data[ep]=(z['pixels'],rows)
    std=np.array(json.loads((ART/'information_cache_inputs_v1/lewam_config.json').read_text())['action_std'])
    details=[]
    for g in groups:
        first=g[0];p,rr=data[first['episode']];t=first['step'];reference=p[t-1:t+1,11:213,11:213];members=[]
        for r in g:
            p,rr=data[r['episode']];t=r['step'];assert np.array_equal(reference,p[t-1:t+1,11:213,11:213]);row=rr[t]
            members.append(row)
        actions=np.array([r['teacher_action'] for r in members]);normalized=actions/std
        pair_mse=np.mean((normalized[:,None,:]-normalized[None,:,:])**2,axis=-1)
        i,j=np.unravel_index(np.argmax(pair_mse),pair_mse.shape)
        before=[r['teacher_memory_before'] for r in members]
        fields=sorted(set().union(*(b.keys() for b in before)))
        changed=[k for k in fields if len({json.dumps(b.get(k),sort_keys=True) for b in before})>1]
        details.append(dict(rows=len(g),episode_ids=sorted({r['episode'] for r in g}),steps=[dict(episode=r['episode'],step=r['step']) for r in g],phase_before=sorted({r['phase_before'] for r in g}),changed_memory_fields=changed,state_hashes=len({r['state_sha256'] for r in members}),max_standardized_action_mse=float(pair_mse[i,j]),max_raw_command_difference=float(np.max(np.abs(actions[:,None,:]-actions[None,:,:]))),max_pair=[g[i],g[j]]))
    varying=[g for g in details if g['max_raw_command_difference']>1e-6];large=[g for g in details if g['max_standardized_action_mse']>=.01]
    result=dict(duplicate_groups=len(groups),duplicate_rows=sum(len(g) for g in groups),cross_episode_groups=sum(len(g['episode_ids'])>1 for g in details),varying_command_groups=len(varying),groups_mse_at_least_001=len(large),large_group_rows=sum(g['rows'] for g in large),large_group_episodes=len({ep for g in large for ep in g['episode_ids']}),large_groups_with_phase_change=sum(len(g['phase_before'])>1 for g in large),large_groups_with_memory_change=sum(bool(g['changed_memory_fields']) for g in large),large_groups_with_state_change=sum(g['state_hashes']>1 for g in large),largest_mse=max(g['max_standardized_action_mse'] for g in details),details=details,interpretation='Exact deterministic input-history collisions with different teacher targets; not proof of contradictory optimal actions, unrecoverable stochastic policies, or the cause of earlier learning failures. Threshold0.01 is descriptive, not an experiment gate.')
    p=BASE/'teacher_observability_results/exact_history_collisions.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='details'},indent=2))
if __name__=='__main__':main()
