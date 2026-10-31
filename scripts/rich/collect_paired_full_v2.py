"""Collect paired corrections on the fixed untouched FIT episodes, without training."""
import os,sys,json,time,shutil
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new
from lewam.rich_supervision.paired_corrections import PairRecorder
from lewam.rich_supervision.paired_collection_v2 import takeover_reason,handback_ready,collection_gate
OUT=ROOT.parent/'artifacts/research_v2/paired_collection_full_v2'


def write_progress(path,payload):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+'\n')
    os.replace(temporary,path)


def main():
    import torch,h5py
    from types import SimpleNamespace
    from lewam.rich_supervision.source_encoder_lock import build_arm
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square_corrections import scene
    from lewam.rich_supervision.rss_corrections import ProgressCorrector
    from lewam.rich_supervision.rss_reference import reference
    from lewam.eval.policy import LeWAMPolicy
    from lewam.train.utils import _IMG_MEAN,_IMG_STD
    contract_path=ROOT/'experiments/rich_supervision/research_v2/PAIRED_COLLECTION_FULL_V2_CONTRACT.json'
    contract=json.loads(contract_path.read_text());assert not contract['execution_started']
    assert shutil.disk_usage(OUT.parent).free>=contract['minimum_free_bytes']
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.set_num_interop_threads(4);torch.manual_seed(contract['adaptation_seed'])
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    cfg=json.loads((assets/'lewam_config.json').read_text())
    split_path=ROOT.parent/'artifacts/research_v2/information_cache_output_v1/split.json'
    fit=json.loads(split_path.read_text())['partitions']['fit'];episodes=sorted(fit)[10:]
    assert episodes==contract['episodes'] and len(episodes)==62
    assert not set(episodes)&set(contract['excluded_previous_qualification_episodes'])
    for p,h in contract['source_hashes'].items():assert file_sha256(ROOT/p)==h,p
    assert file_sha256(assets/'lewam_best.pt')==contract['checkpoint_sha256']
    assert file_sha256(assets/'lewam_config.json')==contract['config_sha256']
    assert file_sha256(split_path)==contract['split_sha256']
    dataset=ROOT.parent/'artifacts/square/source/demo_v15.hdf5'
    assert file_sha256(dataset)==contract['dataset_sha256']
    write_new(OUT/'invocation.json',dict(contract_sha256=file_sha256(contract_path),episodes=episodes,
        maximum_actions=contract['maximum_actions'],paid_jobs=0,training_updates=0))
    model,_=build_arm(cfg,torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True),'original_ordinary');model.eval()
    started=time.monotonic();summaries=[];total_actions=0
    with h5py.File(dataset,'r') as h5:
        runtime=SquareRuntime(json.loads(h5['data'].attrs['env_args']))
        try:
            for episode in episodes:
                case=OUT/episode;case.mkdir()
                write_new(case/'started.json',dict(episode=episode))
                demo=h5['data'][episode];ref,xml,initial=reference(runtime,demo)
                close=int(ref['close_index']);settled=float(np.median(ref['nut'][10:min(30,close),2,3]));assert np.isfinite(settled)
                np.savez_compressed(case/'teacher_reference.npz',**ref)
                image=runtime.reset(xml,initial,seed=contract['environment_seed'])
                policy=LeWAMPolicy(model.native,cfg,frameskip=5,action_dim=7,num_exec_actions=2,flow_seed=contract['flow_seed'])
                policy.set_env(SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7))))
                recorder=PairRecorder(case/'pairs',episode_id=episode,fit_episodes=fit,source_sha256=contract['checkpoint_sha256'])
                controller=None;active=False;used=False;history=[];rows=[];images=[image];states=[];post=[];actions=[]
                teacher_steps=0;handbacks=0;student_steps_after_handback=0;success=False;reason=None
                entry_distance=None;entry_grasp=False;draws=0;handback_steps=[]
                for step in range(contract['maximum_actions_per_episode']):
                    if time.monotonic()-started>contract['seconds_limit']:raise TimeoutError('Full collection time ceiling; no retry')
                    sc=scene(runtime.env.env);distance=float(np.linalg.norm((sc['nut'] if sc['grasp'] else sc['eef'])[:3,3]-(sc['peg'] if sc['grasp'] else sc['nut'])[:3,3]))
                    history.append(dict(grasp=bool(sc['grasp']),success=bool(sc['success']),distance=distance,
                        previous_grip=float(actions[-1][6]) if actions else 0.,height_above_settled=float(sc['nut'][2,3]-settled)))
                    trigger=takeover_reason(history) if not used else None
                    if trigger:
                        controller=ProgressCorrector(ref,runtime.env.env,[x['grasp'] for x in history],settled)
                        active=True;used=True;reason=trigger;entry_distance=distance;entry_grasp=bool(sc['grasp'])
                    if active:policy._action_buffer[0].clear()
                    if not policy._action_buffer[0]:draws+=1
                    pixels=torch.from_numpy(np.ascontiguousarray(image[11:213,11:213])).permute(2,0,1).cuda().float()[None]/255
                    with torch.no_grad():student=np.clip(policy.get_action({policy.view_keys[0]:(pixels-_IMG_MEAN.cuda())/_IMG_STD.cuda()}),-1,1).astype(np.float32)[0]
                    state=runtime.state();owner='student';handoff=False;memory_before=memory_after=None
                    if active:
                        owner='teacher';memory_before=__import__('lewam.rich_supervision.paired_corrections',fromlist=['controller_memory']).controller_memory(controller)
                        teacher,info=controller.action(runtime.env.env);teacher=np.clip(teacher,-1,1).astype(np.float32)
                        memory_after=__import__('lewam.rich_supervision.paired_corrections',fromlist=['controller_memory']).controller_memory(controller)
                        handoff=handback_ready(history,entry_grasp=entry_grasp,entry_distance=entry_distance,teacher_steps=teacher_steps)
                        oid=f'{episode}:{step}'
                        applied=recorder.begin(image=image,state=state,student=student,teacher=teacher,owner=owner,
                            reason=reason,memory_before=memory_before,memory_after=memory_after,observation_id=oid,
                            student_observation_id=oid,teacher_observation_id=oid,noise_seed=contract['flow_seed'],handback=handoff,
                            proposal_draw_index=draws-1)
                    else:applied=student.copy()
                    write_new(case/f'action_{step:04d}_intent.json',dict(step=step,owner=owner,applied=applied.tolist()))
                    states.append(state);actions.append(applied.copy())
                    image,success=runtime.step(applied);post.append(runtime.state());images.append(image)
                    if active:
                        row=recorder.acknowledge(applied=applied,post_state=post[-1],success=success)
                        row['trajectory_step']=step;row['entry_grasp']=entry_grasp;row['entry_distance']=entry_distance
                        row['teacher_steps_before']=teacher_steps;rows.append(row);teacher_steps+=1
                    if owner=='student' and handbacks:student_steps_after_handback+=1
                    if handoff:
                        active=False;handbacks+=1;handback_steps.append(step);policy._action_buffer[0].clear()
                    if success:break
                total_actions+=len(actions)
                np.savez_compressed(case/'trace.npz',states=np.asarray(states),post_states=np.asarray(post),actions=np.asarray(actions),pixels=np.asarray(images))
                write_new(case/'paired_rows.json',rows);write_new(case/'state_history.json',history)
                result=dict(episode=episode,steps=len(actions),success=bool(success),teacher_steps=teacher_steps,
                    handbacks=handbacks,handback_steps=handback_steps,student_steps_after_handback=student_steps_after_handback,trigger=reason)
                write_new(case/'outcome.json',result);summaries.append(result)
                write_progress(OUT/'progress.json',dict(completed=len(summaries),total_actions=total_actions,elapsed_seconds=time.monotonic()-started))
                print(json.dumps(result),flush=True)
            pairs=sum(x['teacher_steps'] for x in summaries);pair_episodes=sum(x['teacher_steps']>0 for x in summaries)
            operational=collection_gate(summaries)
            sample=pairs>=contract['gate']['minimum_pairs'] and pair_episodes>=contract['gate']['minimum_pair_episodes']
            passed=operational and sample and len(summaries)==len(episodes)
            write_new(OUT/'summary.json',dict(status='complete',outcomes=summaries,paired_rows=pairs,pair_episodes=pair_episodes,
                collection_gate_passed=passed,operational_gate_passed=operational,sample_gate_passed=sample,
                training_gate_passed=False,training_gate_reason='Independent pair/trace validation and frozen three-arm contract required',
                no_training=True,paid_jobs=0,total_actions=total_actions,elapsed_seconds=time.monotonic()-started))
        except BaseException as exc:
            if 'states' in locals():
                np.savez_compressed(OUT/'partial_trace.npz',states=np.asarray(states),post_states=np.asarray(post),actions=np.asarray(actions),pixels=np.asarray(images))
            write_new(OUT/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',completed=summaries,no_retry=True))
            raise
        finally:runtime.close()
if __name__=='__main__':main()
