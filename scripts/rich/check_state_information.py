"""CPU-only native wiring check on two recorded TRAIN histories. No fitting/rollout.

Requires existing Torch/MuJoCo dependencies. Prepared locally; not authorized to
launch paid compute merely because this script exists.
"""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.state_information import CausalStateHistory,TrainStateStatistics,VERSION
from lewam.rich_supervision.square_corrections import SOURCE_SHA,CONFIG_SHA,source_root,scene


def scene_observation(task):
    current=scene(task);robot=task.robots[0];grippers=robot.gripper
    gripper=grippers[robot.arms[0]] if isinstance(grippers,dict) else grippers
    joints=[task.sim.model.joint_name2id(name) for name in gripper.joints]
    assert len(joints)==2 and all(int(task.sim.model.jnt_type[j]) in (2,3) for j in joints)
    qpos=np.asarray([task.sim.data.qpos[task.sim.model.jnt_qposadr[j]] for j in joints])
    qvel=np.asarray([task.sim.data.qvel[task.sim.model.jnt_dofadr[j]] for j in joints])
    return dict(eef_pose=current['eef'],nut_pose=current['nut'],peg_pose=current['peg'],
        arm_qpos=np.asarray(robot._joint_positions),arm_qvel=np.asarray(robot._joint_velocities),
        gripper_qpos=qpos,gripper_qvel=qvel,grasp=current['grasp'])


def main():
    import h5py,torch
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square import prepared_root,DATASET_SHA256,array_hash
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.rich_supervision.state_conditioning import StateConditioner
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists(),'Single-use native engineering result'
    torch.set_num_threads(8);torch.set_num_interop_threads(4);torch.use_deterministic_algorithms(True);torch.manual_seed(20261025)
    checkpoint=source_root(a.storage);weights=checkpoint/'lewam_best.pt';config_path=checkpoint/'lewam_config.json'
    assert file_sha256(weights)==SOURCE_SHA and file_sha256(config_path)==CONFIG_SHA
    config=json.loads(config_path.read_text());assert config['history_len']==2 and config['history_stride']==1 and config['goal_type']=='none'
    base=build_model(config).cpu().eval();original=torch.load(weights,map_location='cpu',weights_only=True);base.load_state_dict(original,strict=True)
    for parameter in base.parameters():parameter.requires_grad_(False)
    source_state_hash=state_hash(base.state_dict());prepared=prepared_root(a.storage);split=json.loads((prepared/'split.json').read_text())
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    train=sorted(split['partitions']['train'])[:2];assert len(train)==2
    inventory={r['episode_id']:r for r in split['episodes']};pixels=np.load(prepared/'pixels.npy',mmap_mode='r');images=[];states=[];masks=[];identities=[]
    with h5py.File(source,'r') as h:
        runtime=SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for episode in train:
                group=h['data'][episode];assert len(group['actions'])>=4
                runtime.reset(group.attrs['model_file'],group['states'][0]);history=CausalStateHistory();history.reset(episode)
                for step in range(3):
                    runtime.restore(group['states'][step]);features,pad=history.observe(episode,step,scene_observation(runtime.env.env))
                    if step<2:history.record_action(np.asarray(group['actions'][step]))
                assert not pad.any()
                offset=inventory[episode]['offset'];images.append(np.asarray(pixels[offset+1:offset+3,:,11:213,11:213]).copy())
                states.append(features);masks.append(pad);identities.append(dict(episode_id=episode,history_steps=[1,2],maximum_input_step=2,
                    state_feature_sha256=array_hash(features),image_sha256=array_hash(images[-1])))
        finally:runtime.close()
    features=np.stack(states);stats=TrainStateStatistics.fit(features.reshape(-1,59),[ep for ep in train for _ in range(2)],set(split['partitions']['train']))
    privileged=torch.from_numpy(stats.transform(features));pad=torch.from_numpy(np.stack(masks))
    from lewam.train.utils import _IMG_MEAN,_IMG_STD
    image=torch.from_numpy(np.stack(images)).float().reshape(-1,3,202,202)
    with torch.no_grad():visual=base.encode((image/255-_IMG_MEAN)/_IMG_STD).reshape(2,2,base.z_dim)
    adapter=StateConditioner(base.z_dim).cpu();initial={k:v.clone() for k,v in adapter.state_dict().items()}
    noise=torch.randn(2,base.num_actions_pred,base.action_raw_dim)
    with torch.no_grad():
        baseline=base.predict_actions(visual,pad,action_noise=noise.clone())
        zero_initialized=base.predict_actions(adapter(visual,privileged,pad),pad,action_noise=noise.clone())
    assert torch.equal(baseline,zero_initialized),'Zero adapter must reproduce the original actions exactly'
    predicted=base.predict_actions(adapter(visual,privileged,pad),pad,action_noise=noise.clone())
    direction=torch.linspace(-1,1,predicted.numel()).reshape_as(predicted);(predicted*direction).sum().backward()
    head_gradient=float(adapter.adapter[-1].weight.grad.norm());assert np.isfinite(head_gradient) and head_gradient>1e-10
    assert all(p.grad is None for p in base.parameters())
    with torch.no_grad():adapter.adapter[-1].weight.copy_(torch.randn_like(adapter.adapter[-1].weight)*.01)
    adapter.zero_grad(set_to_none=True);live=privileged.clone().requires_grad_(True)
    predicted=base.predict_actions(adapter(visual,live,pad),pad,action_noise=noise.clone());(predicted*direction).sum().backward()
    input_gradient=float(live.grad.norm());assert np.isfinite(input_gradient) and input_gradient>1e-10
    with torch.no_grad():
        ablated=base.predict_actions(adapter(visual,torch.zeros_like(privileged),pad),pad,action_noise=noise.clone())
        effect=float((predicted-ablated).abs().max());assert effect>1e-7
        masked=pad.clone();masked[0,0]=True;altered=privileged.clone();altered[0,0]+=100
        first=base.predict_actions(adapter(visual,privileged,masked),masked,action_noise=noise.clone())
        second=base.predict_actions(adapter(visual,altered,masked),masked,action_noise=noise.clone());assert torch.equal(first,second)
    adapter.load_state_dict(initial,strict=True)
    assert state_hash(base.state_dict())==source_state_hash and all(p.grad is None for p in base.parameters())
    atomic_json(a.output,dict(status='passed_native_cpu_wiring_only',created_at=utc_now(),feature_version=VERSION,source_sha256=SOURCE_SHA,
        config_sha256=CONFIG_SHA,source_state_sha256=source_state_hash,zero_adapter_actions_exact=True,
        adapter_initial_gradient_norm=head_gradient,temporary_nonzero_adapter_input_gradient_norm=input_gradient,
        temporary_nonzero_adapter_action_effect=effect,masked_history_state_effect=0,identities=identities,
        statistics_rows=stats.rows,statistics_train_episodes=stats.episodes,source_weights_unchanged=True,
        optimizer_updates=0,simulator_actions_executed=0,closed_loop_rollouts=0,deployable_checkpoints_saved=False,
        meaningful_improvement_tested=False,limitation='Engineering dependency check only; not proof that extra state improves task success.'))


if __name__=='__main__':main()
