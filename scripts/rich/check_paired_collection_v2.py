"""Four fixed fit episodes: bounded local paired-logging qualification, no training."""
import os,sys,json,time,hashlib
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new
from lewam.rich_supervision.paired_corrections import PairRecorder,controller_memory
from lewam.rich_supervision.paired_collection_v2 import takeover_reason,handback_ready,collection_gate
OUT=ROOT.parent/'artifacts/research_v2/paired_collection_qualification_v2'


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
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.set_num_interop_threads(4);torch.manual_seed(7)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    cfg=json.loads((assets/'lewam_config.json').read_text())
    split_path=ROOT.parent/'artifacts/research_v2/information_cache_output_v1/split.json'
    fit=json.loads(split_path.read_text())['partitions']['fit'];episodes=sorted(fit)[4:8]
    contract_path=ROOT/'experiments/rich_supervision/research_v2/PAIRED_COLLECTION_V2_CONTRACT.json'
    contract=json.loads(contract_path.read_text())
    assert episodes==contract['episodes']
    for p,h in contract['source_hashes'].items():assert file_sha256(ROOT/p)==h,p
    assert file_sha256(assets/'lewam_best.pt')==contract['checkpoint_sha256']
    assert file_sha256(assets/'lewam_config.json')==contract['config_sha256']
    assert file_sha256(split_path)==contract['split_sha256']
    dataset=ROOT.parent/'artifacts/square/source/demo_v15.hdf5'
    assert file_sha256(dataset)==contract['dataset_sha256']
    write_new(OUT/'invocation.json',dict(contract_sha256=file_sha256(contract_path),episodes=episodes,maximum_actions=1600,paid_jobs=0,training_updates=0))
    model,_=build_arm(cfg,torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True),'original_ordinary');model.eval()
    started=time.monotonic();summaries=[]
    with h5py.File(dataset,'r') as h5:
        runtime=SquareRuntime(json.loads(h5['data'].attrs['env_args']))
        try:
            for episode in episodes:
                case=OUT/episode;case.mkdir()
                write_new(case/'started.json',dict(episode=episode))
                demo=h5['data'][episode];ref,xml,initial=reference(runtime,demo)
                close=int(ref['close_index']);settled=float(np.median(ref['nut'][10:min(30,close),2,3]));assert np.isfinite(settled)
                np.savez_compressed(case/'teacher_reference.npz',**ref)
                image=runtime.reset(xml,initial,seed=20261031)
                policy=LeWAMPolicy(model.native,cfg,frameskip=5,action_dim=7,num_exec_actions=2,flow_seed=20261107)
                policy.set_env(SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7))))
                recorder=PairRecorder(case/'pairs',episode_id=episode,fit_episodes=fit,source_sha256=contract['checkpoint_sha256'])
                controller=None;active=False;used=False;history=[];agreement=0;rows=[];images=[image];states=[];post=[];actions=[];chunks=[]
                teacher_steps=0;handbacks=0;student_steps_after_handback=0;success=False;reason=None;entry_distance=None;entry_grasp=False;draws=0
                for step in range(400):
                    if time.monotonic()-started>contract['seconds_limit']:raise TimeoutError('Qualification time ceiling; no retry')
                    sc=scene(runtime.env.env);distance=float(np.linalg.norm((sc['nut'] if sc['grasp'] else sc['eef'])[:3,3]-(sc['peg'] if sc['grasp'] else sc['nut'])[:3,3]))
                    history.append(dict(grasp=bool(sc['grasp']),success=bool(sc['success']),distance=distance,previous_grip=float(actions[-1][6]) if actions else 0.,height_above_settled=float(sc['nut'][2,3]-settled)))
                    trigger=takeover_reason(history) if not used else None
                    if trigger:
                        controller=ProgressCorrector(ref,runtime.env.env,[x['grasp'] for x in history],settled)
                        active=True;used=True;reason=trigger;entry_distance=distance;entry_grasp=bool(sc['grasp'])
                    # Teacher-period proposals must be regenerated at this exact
                    # observation, not taken from the previous two-action buffer.
                    if active:policy._action_buffer[0].clear()
                    if not policy._action_buffer[0]:draws+=1
                    pixels=torch.from_numpy(np.ascontiguousarray(image[11:213,11:213])).permute(2,0,1).cuda().float()[None]/255
                    with torch.no_grad():student=np.clip(policy.get_action({policy.view_keys[0]:(pixels-_IMG_MEAN.cuda())/_IMG_STD.cuda()}),-1,1).astype(np.float32)[0]
                    state=runtime.state();owner='student';handoff=False;memory_before=memory_after=None
                    if active:
                        owner='teacher';memory_before=controller_memory(controller)
                        teacher,info=controller.action(runtime.env.env);teacher=np.clip(teacher,-1,1).astype(np.float32)
                        memory_after=controller_memory(controller)
                        agreement=agreement+1 if np.max(np.abs(student-teacher))<.1 else 0
                        recovered=bool(sc['grasp']) and (not entry_grasp or distance<entry_distance-.02)
                        handoff=handback_ready(history,entry_grasp=entry_grasp,entry_distance=entry_distance,teacher_steps=teacher_steps)
                        oid=f'{episode}:{step}'
                        applied=recorder.begin(image=image,state=state,student=student,teacher=teacher,owner=owner,
                            reason=reason,memory_before=memory_before,memory_after=memory_after,observation_id=oid,
                            student_observation_id=oid,teacher_observation_id=oid,noise_seed=20261107,handback=handoff,proposal_draw_index=draws-1)
                    else:applied=student.copy()
                    write_new(case/f'action_{step:04d}_intent.json',dict(step=step,owner=owner,applied=applied.tolist()))
                    states.append(state);actions.append(applied.copy())
                    image,success=runtime.step(applied);post.append(runtime.state());images.append(image)
                    if active:
                        row=recorder.acknowledge(applied=applied,post_state=post[-1],success=success);row['trajectory_step']=step;row['entry_grasp']=entry_grasp;row['entry_distance']=entry_distance;row['teacher_steps_before']=teacher_steps;rows.append(row);teacher_steps+=1
                    if owner=='student' and handbacks:student_steps_after_handback+=1
                    if handoff:
                        active=False;handbacks+=1;policy._action_buffer[0].clear()
                    if success:break
                np.savez_compressed(case/'trace.npz',states=np.asarray(states),post_states=np.asarray(post),actions=np.asarray(actions),pixels=np.asarray(images))
                write_new(case/'paired_rows.json',rows)
                write_new(case/'state_history.json',history)
                result=dict(episode=episode,steps=len(actions),success=bool(success),teacher_steps=teacher_steps,handbacks=handbacks,student_steps_after_handback=student_steps_after_handback,trigger=reason)
                write_new(case/'outcome.json',result);summaries.append(result)
                print(json.dumps(result),flush=True)
            pairs=sum(x['teacher_steps'] for x in summaries);pair_episodes=sum(x['teacher_steps']>0 for x in summaries)
            # Engineering completeness plus a minimum nontrivial recording sample.
            # This is not evidence that teacher preference predicts better outcomes.
            passed=collection_gate(summaries)
            write_new(OUT/'summary.json',dict(status='complete',outcomes=summaries,paired_rows=pairs,pair_episodes=pair_episodes,
                collection_gate_passed=passed,gate='at least20 pairs in2episodes; each intervened episode returns to student for5actions or reaches success after at least1student action',
                training_gate_passed=passed,training_gate_reason='Engineering qualification only; matched experiment requires a full fit-only collection and frozen training contract',
                no_training=True,paid_jobs=0,elapsed_seconds=time.monotonic()-started))
        except BaseException as exc:
            if 'states' in locals():
                np.savez_compressed(OUT/'partial_trace.npz',states=np.asarray(states),post_states=np.asarray(post),actions=np.asarray(actions),pixels=np.asarray(images))
            write_new(OUT/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',completed=summaries,no_retry=True))
            raise
        finally:runtime.close()
if __name__=='__main__':main()
