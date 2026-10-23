"""TRAIN-only physical controller qualification; preserve every attempted trajectory."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_corrections import *
from lewam.rich_supervision.square import DATASET_SHA256,prepared_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now

def restore_reference(task,state):
    import mujoco
    m=task.sim.model._model;d=task.sim.data._data
    assert int(m.opt.integrator)==int(mujoco.mjtIntegrator.mjINT_EULER)
    task.sim.set_state_from_flattened(state);saved=d.qpos.copy()
    mujoco.mj_integratePos(m,d.qpos,d.qvel,-m.opt.timestep);task.sim.forward();d.qpos[:]=saved
    assert np.array_equal(task.sim.get_state().flatten(),state)

def reference(runtime,group):
    xml=group.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
    states=group['states'][:];actions=group['actions'][:];runtime.reset(xml,states[0]);task=runtime.env.env
    values=[]
    for state in states:
        restore_reference(task,state);values.append(scene(task))
    grasp=np.asarray([s['grasp'] for s in values]);nut=np.asarray([s['nut'] for s in values])
    sustained=np.flatnonzero(np.convolve(grasp.astype(int),np.ones(3,dtype=int),mode='valid')==3)
    assert len(sustained),'Source lacks sustained native grasp'
    gi=int(sustained[0]+2);close=int(np.flatnonzero(actions[:gi+1,6]>0)[0])
    lifted=np.flatnonzero((nut[:,2,3]-nut[0,2,3]>=.06)&(np.arange(len(nut))>gi))
    assert len(lifted),'Source lacks six-centimeter lift'
    li=int(lifted[0]);opened=np.flatnonzero((actions[:,6]<0)&(np.arange(len(actions))>li))
    assert len(opened),'Source lacks release';release=int(opened[0]-1)
    return dict(eef=np.asarray([s['eef'] for s in values]),nut=nut,peg=np.asarray([s['peg'] for s in values]),
        close_index=close,grasp_index=gi,lift_index=li,release_index=release),xml,states[0]

def attempt(runtime,ref,xml,initial,out,episode,kind,ordinal):
    import subprocess
    image=runtime.reset(xml,initial);task=runtime.env.env;corrector=Corrector(ref)
    prefix=out/f'{episode}_{kind}';states=[];post=[];actions=[];pixels=[image];telemetry=[];flags=[]
    z=scene(task)['nut'][2,3];miss_done=kind=='control';miss_left=0;miss_origin=None;displacement=0.;streak=0
    for step in range(HORIZON):
        before=scene(task);action,info=corrector.action(task)
        if not miss_done and corrector.phase=='approach' and corrector.index>=max(1,ref['close_index']-5):
            miss_done=True;miss_left=8;miss_origin=before['eef'][:3,3].copy()
        if miss_left:
            action=np.zeros(7,np.float32);action[ordinal%2]=.15*(1 if ordinal%4<2 else -1);action[6]=-1;miss_left-=1
            info['phase']='physical_miss'
        states.append(runtime.state());actions.append(action);image,success=runtime.step(action)
        after=scene(task);post.append(runtime.state());pixels.append(image);flags.append(success)
        info.update(native_success=success,native_grasp=after['grasp'],height=float(after['nut'][2,3]-z),
            hand_distance=float(np.linalg.norm(after['eef'][:3,3]-after['nut'][:3,3])))
        telemetry.append(info)
        if miss_origin is not None and miss_left==0:
            displacement=float(np.linalg.norm(after['eef'][:3,3]-miss_origin));miss_origin=None;corrector.reset()
        valid=bool(success and not after['grasp'] and corrector.open_ticks>=12 and info['hand_distance']>.08)
        streak=streak+1 if valid else 0
        if streak>=3 or corrector.retries>=3:break
    np.savez_compressed(str(prefix)+'.npz',states=np.asarray(states),post_states=np.asarray(post),actions=np.asarray(actions),
        success=np.asarray(flags),pixels=np.asarray(pixels))
    atomic_json(str(prefix)+'.json',telemetry)
    writer=subprocess.Popen(['ffmpeg','-v','error','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s','224x224','-r','20','-i','pipe:0',
        '-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(prefix)+'.mp4'],stdin=subprocess.PIPE)
    try:
        for frame in pixels:writer.stdin.write(frame.tobytes())
    finally:writer.stdin.close();assert writer.wait(timeout=30)==0
    return dict(episode_id=episode,kind=kind,qualified_success=streak>=3,native_success=any(flags),steps=len(actions),
        miss_displacement_m=displacement,retries=corrector.retries,final_phase=corrector.phase,final=telemetry[-1],
        trace_sha256=file_sha256(str(prefix)+'.npz'),video_sha256=file_sha256(str(prefix)+'.mp4'))

def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);p.add_argument('--version',default='engineering_v1');a=p.parse_args()
    out=output_root(a.storage)/'qualification'/a.version;out.mkdir(parents=True,exist_ok=True)
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    split=json.loads((prepared_root(a.storage)/'split.json').read_text());episodes=sorted(split['partitions']['train'])[:16]
    assert not set(episodes)&set(split['partitions']['validation']+split['partitions']['test'])
    atomic_json(out/'invocation.json',dict(created_at=utc_now(),script_sha256=file_sha256(__file__),helper_sha256=file_sha256(ROOT/'lewam/rich_supervision/square_corrections.py'),
        controller_sha256=controller_digest(),source_sha256=DATASET_SHA256,episodes=episodes,test_access=False,policy_inference_calls=0,new_training_updates=0))
    records=json.loads((out/'records.json').read_text()) if (out/'records.json').exists() else []
    with h5py.File(source,'r') as h:
        runtime=SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for ordinal,episode in enumerate(episodes):
                ref,xml,initial=reference(runtime,h['data'][episode]);np.savez_compressed(out/f'{episode}_reference.npz',**ref)
                for kind in ('control','miss'):
                    if any(r['episode_id']==episode and r['kind']==kind for r in records):continue
                    r=attempt(runtime,ref,xml,initial,out,episode,kind,ordinal);records.append(r)
                    atomic_json(out/'records.json',records);print(json.dumps(r),flush=True)
        finally:runtime.close()
    gate=qualification_gate(records);atomic_json(out/'gate.json',gate);print(json.dumps(gate),flush=True)
if __name__=='__main__':main()
