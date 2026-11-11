"""Follow-up to the first-loss audit: compare a shared transport-stage anchor.

Descriptive sensitivity analysis chosen after seeing stage confounding, not a
preregistered test or a new set of independent cases. No simulator/model calls.
"""
import json
from pathlib import Path
import numpy as np
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json


def first_transport(flags,height,geometry,*,lift=.04,peg_distance=.06):
    for t in range(11,len(flags)):
        if (flags[t-3:t,0].all() and height[t-1]>=lift
                and np.linalg.norm(geometry[t-1,:2])>=peg_distance and not flags[t-1,1]):
            return t
    return None


def metrics(actions,geometry,t):
    g=geometry;t0=t-10
    obj=np.diff(g[t0-1:t,:3],axis=0)/.05
    hand=np.diff(g[t0-1:t,:3]+g[t0-1:t,3:6],axis=0)/.05
    return dict(hand_xy_speed_cm_s=float(np.linalg.norm(hand[:,:2],axis=1).mean()*100),
        relative_xy_speed_cm_s=float(np.linalg.norm((hand-obj)[:,:2],axis=1).mean()*100),
        hand_nut_xy_cm=float(np.linalg.norm(g[t-1,3:5])*100),
        nut_peg_xy_cm=float(np.linalg.norm(g[t-1,:2])*100),
        gripper_mean=float(actions[t0:t,6].mean()),
        translation_command_norm=float(np.linalg.norm(actions[t0:t,:3],axis=1).mean()))


def main():
    here=Path(__file__).resolve().parent;result=json.loads((here/'results.json').read_text())
    out=Path(json.loads((here/'readback.json').read_text())['raw_output'])/'phase_audit';out.mkdir(exist_ok=False)
    atomic_json(out/'design.json',dict(stage='descriptive_followup_after_stage_confound_observed',
        first_transport='previous3 grasp samples, latest height>=4cm, nut-peg XY>=6cm, not on peg',
        sensitivity_lift_cm=[2,4,6],sensitivity_peg_distance_cm=[3,6,9],
        windows='10 actions ending before anchor; same16physical starts, all32trajectories',
        inference=0,actions=0,paid_usd=0))
    roots={source:Path(next(p for p in result['input_hashes'] if p.endswith('/records.json') and
        ('new_rich' in p)==(source=='rich'))).parent for source in ['original','rich']}
    rows=[];sensitivity={}
    for row in result['rows']:
        root=roots[row['source']]/'episodes'/f"{row['index']:03d}"
        for path in [root/'trace.npz',root/'stages.npz']:
            assert sha256_file(path)==result['input_hashes'][str(path)]
        with np.load(root/'trace.npz') as z:actions=z['actions']
        with np.load(root/'stages.npz') as z:f,h,g=z['flags'],z['height'],z['geometry']
        t=first_transport(f,h,g)
        entry=dict(source=row['source'],index=row['index'],success=row['success'],anchor=t,
                   metrics=metrics(actions,g,t) if t is not None else None)
        if t is not None:
            entry.update(latest_height_cm=float(h[t-1]*100),
                source_loss_action=row['event']['action'] if row['event'] else None,
                loss_lag_actions=row['event']['action']-t if row['event'] else None)
        rows.append(entry)
        for lift in [2,4,6]:
            for distance in [3,6,9]:
                time=first_transport(f,h,g,lift=lift/100,peg_distance=distance/100)
                key=f'{lift}cm_lift_{distance}cm_peg'
                sensitivity.setdefault(key,[]).append(dict(source=row['source'],index=row['index'],
                    success=row['success'],anchor=time,metrics=metrics(actions,g,time) if time is not None else None))
    def groups(items):
        output={}
        for source in roots:
            for success in [False,True]:
                group=[r for r in items if r['source']==source and r['success']==success]
                valid=[r for r in group if r['metrics']]
                output[f'{source}_{"success" if success else "failure"}']=dict(total=len(group),eligible=len(valid),
                    medians={k:float(np.median([r['metrics'][k] for r in valid])) for k in valid[0]['metrics']} if valid else {})
        return output
    final=dict(rows=rows,groups=groups(rows),sensitivity={k:groups(v) for k,v in sensitivity.items()},
        methods='phase definition chosen after initial inspection; descriptive, no causal claim',
        code_sha256=sha256_file(__file__),api_calls=0,simulator_actions=0)
    atomic_json(out/'results.json',final);atomic_json(here/'phase_results.json',final)
    print(json.dumps(final['groups'],indent=2))

if __name__=='__main__':main()
