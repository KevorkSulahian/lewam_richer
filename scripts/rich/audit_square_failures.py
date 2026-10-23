"""Restore existing validation states only; never build a policy or execute actions."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_failure import *
from lewam.rich_supervision.square import DATASET_SHA256,prepared_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.replay import array_sha256

def decode_frame(path,index):
    command=['ffmpeg','-v','error','-threads','1','-i',str(path),'-vf',f'select=eq(n\\,{index})',
        '-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1']
    raw=subprocess.check_output(command,timeout=30)
    return np.frombuffer(raw,np.uint8).reshape(224,224,3)

def restore_snapshot(task,state):
    import mujoco
    m=task.sim.model._model;d=task.sim.data._data
    assert int(m.opt.integrator)==int(mujoco.mjtIntegrator.mjINT_EULER),'Unverified integration mode'
    task.sim.set_state_from_flattened(state)
    saved=d.qpos.copy()
    mujoco.mj_integratePos(m,d.qpos,d.qvel,-m.opt.timestep)
    task.sim.forward();d.qpos[:]=saved
    assert np.array_equal(task.sim.get_state().flatten(),state),'Restoration changed saved generalized state'

def main():
    import h5py,mujoco
    from lewam.rich_supervision.square_runtime import SquareRuntime
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
    out=output_root(a.storage);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(a.manifest.read_text());assert manifest['episodes']==600 and manifest['test_access'] is False
    assert manifest['audit_script_sha256']==file_sha256(Path(__file__))
    assert manifest['helper_sha256']==file_sha256(ROOT/'lewam/rich_supervision/square_failure.py')
    assert manifest['contract_sha256']==file_sha256(ROOT/'experiments/rich_supervision/SQUARE_FAILURE_AUDIT_RUN.md')
    assert importlib.metadata.version('mujoco')=='3.8.1' and importlib.metadata.version('robosuite')=='1.5.1'
    atomic_json(out/'invocation.json',dict(started_at=utc_now(),source_sha256=file_sha256(Path(__file__)),manifest_sha256=file_sha256(a.manifest),
        policy_inference_calls=0,new_rollouts=0,new_training_updates=0,gpu_requested=False))
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    split=json.loads((prepared_root(a.storage)/'split.json').read_text())
    allowed=split['partitions']['validation'];assert set(allowed)==set(manifest['episode_ids']) and len(allowed)==30
    methods=manifest['methods'];assert len(methods)==20
    rows=json.loads((out/'records.json').read_text()) if (out/'records.json').exists() else []
    done={(r['method'],r['episode_id']) for r in rows}
    assert len(done)==len(rows) and all(r['manifest_sha256']==file_sha256(a.manifest) for r in rows)
    quality=json.loads((out/'render_checks.json').read_text()) if (out/'render_checks.json').exists() else []
    started=time.monotonic();states_checked=0
    with h5py.File(source,'r') as h:
        metadata=json.loads(h['data'].attrs['env_args']);runtime=SquareRuntime(metadata)
        # Guard against accidental policy/action execution in this audit.
        runtime.step=lambda *args,**kwargs:(_ for _ in ()).throw(RuntimeError('Audit may not execute actions'))
        task=runtime.env.env
        task_file=Path(inspect.getsourcefile(type(task)))
        # The subclass can live in a registry; pin the actual task implementation too.
        import robosuite.environments.manipulation.nut_assembly as task_module
        atomic_json(out/'runtime.json',dict(packages={n:importlib.metadata.version(n) for n in ('mujoco','robosuite','robomimic','numpy')},
            backend=os.environ.get('MUJOCO_GL'),task_definition_sha256=file_sha256(task_module.__file__),
            task_definition_path=str(task_module.__file__),task_class_file_sha256=file_sha256(task_file),
            state_restoration='inverse final Euler integration for native cached geometry; generalized state unchanged',
            source_dataset_sha256=DATASET_SHA256,split_sha256=split['sha256']))
        for episode in allowed:
            group=h['data'][episode];xml=group.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
            xml_sha=hashlib.sha256(xml.encode()).hexdigest();initial=np.asarray(group['states'][0])
            runtime.reset(xml,initial);task=runtime.env.env
            nut=task.nuts[task.nut_id];assert nut.name=='SquareNut' and task.nut_id==0
            nut_id=task.obj_body_id[nut.name];peg_id=task.peg1_body_id
            arm=task.robots[0].arms[0];site=task.robots[0].eef_site_id[arm]
            initial_z=float(task.sim.data.body_xpos[nut_id,2])
            for method in methods:
                key=method['key'];record=next(r for r in method['records'] if r['episode_id']==episode)
                if (key,episode) in done:continue
                assert record['initial']['source_xml_sha256']==xml_sha
                prefix=a.storage/method['source_prefix'];trace_file=prefix/(episode+'.npz');video=prefix/(episode+'.mp4')
                assert file_sha256(trace_file)==record['trace_sha256'] and file_sha256(video)==record['video_sha256']
                with np.load(trace_file,allow_pickle=False) as trace:
                    assert len(trace['post_states'])==len(trace['success'])==record['steps']
                    assert bool(trace['success'].any())==record['success']
                    assert array_sha256(trace['states'][0])==record['initial']['state']
                    n=record['steps'];flags=np.zeros((n,4),bool);nut_xyz=np.empty((n,3));eef_xyz=np.empty((n,3));peg_xyz=np.empty((n,3))
                    near=np.zeros(n,bool);tilt=np.empty(n);yaw=np.empty(n)
                    primary=method['arm']=='vanilla' and method['pass_number']==120 and method['execute']==5
                    inspect_render=primary and (not record['success'] or episode in allowed[:4])
                    for i,state in enumerate(trace['post_states']):
                        restore_snapshot(task,state);data=task.sim.data
                        nut_xyz[i]=data.body_xpos[nut_id];peg_xyz[i]=data.body_xpos[peg_id];eef_xyz[i]=data.site_xpos[site]
                        dx=nut_xyz[i]-peg_xyz[i];near[i]=abs(dx[0])<.03 and abs(dx[1])<.03
                        grasp=bool(task._check_grasp(task.robots[0].gripper,nut.contact_geoms))
                        on_peg=bool(task.on_peg(nut_xyz[i],task.nut_id))
                        retreated=bool(1-np.tanh(10*np.linalg.norm(eef_xyz[i]-nut_xyz[i]))<.6)
                        success=bool(task._check_success());flags[i]=[grasp,on_peg,retreated,success]
                        if success!=bool(trace['success'][i]):
                            atomic_json(out/'restoration_failure.json',dict(method=key,episode_id=episode,step=i,expected=bool(trace['success'][i]),
                                restored=success,flags=flags[i].tolist(),source_trace_sha256=record['trace_sha256']))
                            raise ValueError('Saved native success flag did not reproduce; phase conclusions stopped')
                        assert success==bool(on_peg and retreated)
                        relative=np.asarray(data.body_xmat[peg_id]).reshape(3,3).T@np.asarray(data.body_xmat[nut_id]).reshape(3,3)
                        tilt[i]=np.degrees(np.arccos(np.clip(relative[2,2],-1,1)))
                        angle=np.arctan2(relative[1,0],relative[0,0]);yaw[i]=np.degrees(abs((angle+np.pi/4)%(np.pi/2)-np.pi/4))
                        if inspect_render and i in {0,n//2,n-1}:
                            restored=runtime.image();recorded=decode_frame(video,i+1)
                            quality.append(dict(method=key,episode_id=episode,step=i,rgb_mae_255=float(np.abs(restored.astype(float)-recorded).mean()),
                                recorded_frame=i+1,reference='Lossy recorded RGB, not raw pixel identity',source_video_sha256=record['video_sha256']))
                    height=nut_xyz[:,2]-initial_z;category=classify(flags,height,near)
                    assert (category=='success')==record['success']
                    first=lambda values:int(np.flatnonzero(values)[0]) if np.any(values) else None
                    feature=out/'features'/key/(episode+'.npz');feature.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(feature,flags=flags,nut_xyz=nut_xyz,eef_xyz=eef_xyz,peg_xyz=peg_xyz,
                        height=height,near_xy=near,tilt_deg=tilt,square_yaw_error_deg=yaw)
                    row=dict(method=key,episode_id=episode,arm=method['arm'],pass_number=method['pass_number'],execute=method['execute'],
                        flow_seed=method['flow_seed'],success=record['success'],steps=n,category=category,
                        category_sensitivity={str(cm):classify(flags,height,near,lift=cm/100) for cm in (2,4,6)},
                        ever_native_grasp=bool(flags[:,0].any()),max_grasp_streak=max_streak(flags[:,0]),
                        first_grasp=first(flags[:,0]),first_raise_4cm=first(height>=.04),first_near_peg=first(near),
                        first_peg_region=first(flags[:,1]),peak_height_step=int(np.argmax(height)),
                        nearest_peg_step=int(np.argmin(np.linalg.norm(nut_xyz[:,:2]-peg_xyz[:,:2],axis=1))),
                        max_raise_cm=float(height.max()*100),minimum_peg_xy_distance_cm=float(np.linalg.norm(nut_xyz[:,:2]-peg_xyz[:,:2],axis=1).min()*100),
                        final_grasp=bool(flags[-1,0]),final_on_peg=bool(flags[-1,1]),final_retreated=bool(flags[-1,2]),
                        final_eef_nut_distance_cm=float(np.linalg.norm(eef_xyz[-1]-nut_xyz[-1])*100),
                        final_tilt_deg=float(tilt[-1]),final_square_yaw_error_deg=float(yaw[-1]),
                        first100_action_changes=action_changes(trace['actions'],method['execute']),
                        source_trace_sha256=record['trace_sha256'],source_video_sha256=record['video_sha256'],
                        source_checkpoint_sha256=method['checkpoint_sha256'],source_xml_sha256=xml_sha,
                        feature_path=str(feature.relative_to(a.storage)),feature_sha256=file_sha256(feature),manifest_sha256=file_sha256(a.manifest))
                rows.append(row);done.add((key,episode));states_checked+=n
                atomic_json(out/'records.json',rows);atomic_json(out/'render_checks.json',quality)
                atomic_json(out/'progress.json',dict(completed_recordings=len(rows),target_recordings=600,episode_id=episode,updated_at=utc_now()))
            print(json.dumps(dict(episode_id=episode,completed=len(rows))),flush=True)
        runtime.close()
    errors=np.asarray([r['rgb_mae_255'] for r in quality]);assert len(errors)>=48
    render_gate=bool(np.median(errors)<5 and np.mean(errors<8)>=.9)
    atomic_json(out/'render_gate.json',dict(status='passed' if render_gate else 'failed',checks=len(errors),median_rgb_mae=float(np.median(errors)),
        fraction_below8=float(np.mean(errors<8)),maximum_rgb_mae=float(errors.max()),thresholds=dict(median_below5=True,fraction_below8_at_least=.9)))
    assert render_gate,'Recorded/restored RGB gate failed; do not publish phase conclusions'
    assert len(rows)==600 and len(done)==600 and sum(r['success'] for r in rows)==manifest['successes']
    atomic_json(out/'summary.json',dict(status='passed',completed_at=utc_now(),recordings=600,unique_starts=30,
        native_states_checked=sum(r['steps'] for r in rows),success_flags_exact=True,render_checks=len(quality),
        records_sha256=file_sha256(out/'records.json'),manifest_sha256=file_sha256(a.manifest),
        runtime_sha256=file_sha256(out/'runtime.json'),seconds=time.monotonic()-started,
        new_rollouts=0,policy_inference_calls=0,new_training_updates=0,test_access=False,
        categories_are_descriptive_not_causes=True))

if __name__=='__main__':main()
