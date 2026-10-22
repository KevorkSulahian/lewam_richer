"""Simulator-only diagnosis of the retained live/restored RGB gate failure."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import *
from lewam.rich_supervision.provenance import atomic_json


def main():
    import h5py,mujoco
    from PIL import Image,ImageDraw
    from lewam.rich_supervision.square_runtime import SquareRuntime
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    out=output_root(a.storage)/'restoration_diagnosis';out.mkdir(parents=True,exist_ok=False)
    split=json.loads((prepared_root(a.storage)/'split.json').read_text());records=[];shots=[]
    with h5py.File(a.storage/'datasets/square/ph/demo_v15.hdf5','r') as h:
        metadata=json.loads(h['data'].attrs['env_args']);live=SquareRuntime(metadata);shadow=SquareRuntime(metadata,seed=81001)
        for key in split['partitions']['train'][:2]:
            group=h['data'][key];states=np.asarray(group['states']);actions=np.asarray(group['actions']);xml=group.attrs['model_file']
            live.reset(xml,states[0]);shadow.reset(xml,states[0])
            for step,action in enumerate(actions):
                image,success=live.step(action)
                if step not in {0,len(actions)//2,len(actions)-1}:continue
                packed=live.state();desired=live.geometry();restored=shadow.reset(xml,packed,seed=81001)
                sim=shadow.env.env.sim;m=sim.model._model;d=sim.data._data
                forward_geometry=shadow.geometry();before=np.asarray(sim.data.body_xpos).copy()
                qpos=d.qpos.copy();mujoco.mj_integratePos(m,d.qpos,d.qvel,-m.opt.timestep);sim.forward();d.qpos[:]=qpos
                inverse=shadow.image();inverse_geometry=shadow.geometry()
                row=dict(episode_id=key,step=step,success=success,packed_state_exact=np.array_equal(packed,shadow.state()),
                    source_integrator=int(m.opt.integrator),lite_physics=live.env.env.lite_physics,
                    forward_rgb_mae=float(np.abs(image.astype(float)-restored).mean()),
                    inverse_rgb_mae=float(np.abs(image.astype(float)-inverse).mean()),
                    forward_geometry_max_error=float(np.max(np.abs(desired-forward_geometry))),
                    inverse_geometry_max_error=float(np.max(np.abs(desired-inverse_geometry))),
                    live_camera=np.asarray(live.env.env.sim.data.cam_xpos).tolist(),shadow_camera=np.asarray(sim.data.cam_xpos).tolist(),
                    live_state_sha256=array_hash(packed),restored_state_sha256=array_hash(shadow.state()))
                records.append(row);shots.append((key,step,image,restored,inverse));atomic_json(out/'progress.json',records)
        live.close();shadow.close()
    sheet=Image.new('RGB',(224*3,248*len(shots)),'white');draw=ImageDraw.Draw(sheet)
    for i,(key,step,*images) in enumerate(shots):
        for j,(label,image) in enumerate(zip(['Live','Restored forward','Restored inverse-Euler'],images)):
            sheet.paste(Image.fromarray(image),(224*j,248*i+24));draw.text((224*j+3,248*i+3),f'{key}:{step} {label}',fill='black')
    sheet.save(out/'restoration_contact_sheet.png')
    summary=dict(status='passed',scope='Unscored simulator diagnosis only; no fits, gate relaxation or scored policy retries',records=records)
    atomic_json(out/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
