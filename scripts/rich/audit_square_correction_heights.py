"""Independent absolute-height/window audit; describe takeover states precisely."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_corrections import output_root,scene,corrective_starts
from lewam.rich_supervision.square_runtime import SquareRuntime
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from scripts.rich.qualify_square_corrections import restore_reference

def main():
    import h5py
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    root=output_root(a.storage);prepared=root/'prepared';manifest=json.loads((prepared/'manifest.json').read_text());assert manifest['status']=='passed'
    inventory=json.loads((prepared/'inventory.json').read_text());rows=[];maximum=0.;samples=0
    with h5py.File(a.storage/'datasets/square/ph/demo_v15.hdf5','r') as h:
        runtime=SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for r in inventory:
                path=Path(r['path']);assert file_sha256(path)==r['trace_sha256'];telemetry=json.loads(path.with_suffix('.json').read_text());take=r['takeover_step']
                group=h['data'][r['episode_id']];runtime.reset(group.attrs['model_file'],group['states'][0]);task=runtime.env.env;initial=float(scene(task)['nut'][2,3])
                close=int(np.flatnonzero(group['actions'][:,6]>0)[0]);settled=[]
                for state in group['states'][10:min(30,close)]:restore_reference(task,state);settled.append(float(scene(task)['nut'][2,3]))
                assert len(settled)>=5;rest=float(np.median(settled))
                with np.load(path) as t:
                    absolute=[];grasp=[]
                    for state in t['post_states']:
                        restore_reference(task,state);s=scene(task);absolute.append(float(s['nut'][2,3]));grasp.append(s['grasp'])
                    heights=np.asarray(absolute)-initial;reported=np.asarray([v['height'] for v in telemetry]);error=float(np.max(np.abs(heights-reported)));maximum=max(maximum,error)
                    assert error<1e-7 and np.max(heights[:take])<.04
                    starts=corrective_starts(heights,take,len(t['actions']));assert starts.tolist()==r['eligible_starts'];samples+=len(starts)
                    streak=0;lifted=False
                    for i in range(take):
                        streak=streak+1 if grasp[i] else 0
                        if i>=10 and streak>=3 and absolute[i]-rest>=.04:lifted=True
                    rows.append(dict(episode_id=r['episode_id'],flow_seed=r['flow_seed'],initial_height_m=initial,source_settled_height_m=rest,
                        initial_above_settled_cm=(initial-rest)*100,grasp_at_takeover=bool(grasp[take-1]),
                        takeover_above_settled_cm=(absolute[take-1]-rest)*100,sustained_grasp_and_4cm_lift_before_takeover=lifted,
                        maximum_initial_height_error_m=error,eligible_starts=len(starts),telemetry_sha256=file_sha256(path.with_suffix('.json'))))
        finally:runtime.close()
    assert samples==manifest['eligible_starts']
    out=root/'height_audit';out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'summary.json',dict(status='passed',traces=len(rows),eligible_starts=samples,maximum_height_error_m=maximum,records=rows,
        trigger='No native success and no4cm rise above original source initial pose by action120; not a proof of no grasp or no lift above the settled table pose',
        existing_grasp_at_takeover=sum(r['grasp_at_takeover'] for r in rows),
        previously_sustained_grasp_and_4cm_above_settled=sum(r['sustained_grasp_and_4cm_lift_before_takeover'] for r in rows),
        policy_inference_calls=0,new_rollouts=0,new_training_updates=0,training_selection_changed=False,source_script_sha256=file_sha256(__file__)))
    print((out/'summary.json').read_text(),flush=True)
if __name__=='__main__':main()
