"""Fixed new-TRAIN source shard; all matched control/disturbance attempts retained."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import random
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.self_recovery import paired_gate, validate_trace, make_policy
from lewam.rich_supervision.preservation_study import RUN_ID
from lewam.rich_supervision.recovery import REFERENCE_RUN, require_training_episode
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from lewam.rich_supervision.replay import seeded_base_initializer, array_sha256
from lewam.rich_supervision.splits import validate_split
from scripts.rich.validate_recovery_expert import VideoWriter, controller


def main():
    import torch
    import h5py
    import hdf5plugin
    from robosuite.environments.base import MujocoEnv
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    from lewam.eval.loaders import load_lewam
    from lewam.rich_supervision.matched import verify_checkpoint
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--shard',type=int,choices=(0,1),required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    split = json.loads((args.storage/'q/q-prepare-20261019-v4/split.json').read_text()); validate_split(split)
    dataset = args.storage/'datasets/toolhang.h5'
    if file_sha256(dataset) != split['dataset_sha256']: raise ValueError('Dataset SHA differs')
    phase_file = args.storage/'results/rich_supervision/modal'/REFERENCE_RUN/'coverage_duration/labels/episodes.json'
    phases = {r['episode_id']: r for r in json.loads(phase_file.read_text()) if r['partition'] == 'train'}
    full_plan=json.loads(args.plan.read_text());assert len(full_plan)==160
    plan=[row for row in full_plan if row['index']//20==args.shard]
    assert len(plan)==80 and len({r['episode_id'] for r in plan})==20
    for case in plan:require_training_episode(split,case['episode_id'])
    atomic_json(args.output/'plan.json', plan)
    policy_name, checkpoint_dir, checkpoint_sha = verify_checkpoint(args.storage, 'frozen')
    torch.set_num_threads(8); torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    random.seed(73000); np.random.seed(73000); torch.manual_seed(73000); torch.cuda.manual_seed_all(73000)
    model, config = load_lewam(policy_name); model = model.cuda().eval().requires_grad_(False)
    if config['goal_type'] != 'none' or config['fs'] != 5: raise ValueError('Unexpected frozen config')
    MujocoEnv.__init__ = seeded_base_initializer(MujocoEnv.__init__, lambda: 0, 73000)
    env = RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'))
    records = []; controls = {}
    try:
        with h5py.File(dataset, 'r') as h:
            for case in plan:
                info = require_training_episode(split, case['episode_id']); start = case['start_step']
                source_state = np.asarray(h['state'][info['offset']+start])
                source_action = np.asarray(h['action'][info['offset']+start])
                env.set_state(source_state); task = env.env.env
                if bool(task._check_success()): raise ValueError('Starting state already successful')
                ctrl = controller(task)
                noise_trace = []
                policy = make_policy(model, config, f"{case['episode_id']}/start-{start}", case['flow_seed'], noise_trace)
                policy.set_env(SimpleNamespace(num_envs=1, action_space=SimpleNamespace(shape=(1, 7))))
                frames, states, actions, raw_actions, flags, interventions = [], [], [], [], [], []
                initial_position = task.sim.data.site_xpos[env._eef_site].copy()
                writer = VideoWriter(args.output/f"{case['label']}.mp4")
                frame = np.ascontiguousarray(env.render()); writer.append_data(frame)
                initial_rgb_sha = array_sha256(frame)
                def execute(raw, intervention):
                    nonlocal frame
                    raw = np.asarray(raw, float)
                    if raw.shape != (7,) or not np.isfinite(raw).all(): raise ValueError('Nonfinite policy output')
                    executed = np.clip(raw, -1, 1)
                    frames.append(frame.copy()); states.append(np.asarray(env.env.get_state()['states']).copy())
                    actions.append(executed); raw_actions.append(raw); interventions.append(intervention)
                    # Same native task/physics; do not stop at the first transient success.
                    env.step(executed)
                    flags.append(bool(env.env.is_success()['task'])); frame = np.ascontiguousarray(env.render())
                    if len(flags)%4 == 0 or flags[-1]: writer.append_data(frame)
                if case['perturbed']:
                    pulse = np.zeros(7); index = case['index']
                    pulse[index%2] = .25*(-1 if index%4 >= 2 else 1); pulse[6] = source_action[6]
                    for _ in range(4): execute(pulse, True)
                displacement = float(np.linalg.norm(task.sim.data.site_xpos[env._eef_site]-initial_position))
                early_success = any(flags)
                with torch.no_grad():
                    for _ in range(case['budget']):
                        action = policy.get_action({'pixels': frame[None, None]})[0]
                        execute(action, False)
                        if len(flags) >= 3 and all(flags[-3:]) and not any(interventions[-3:]): break
                writer.append_data(frame); writer.close()
                trace = dict(rgb=np.asarray(frames), states=np.asarray(states), actions=np.asarray(actions),
                    raw_actions=np.asarray(raw_actions), native_success=np.asarray(flags),
                    intervention=np.asarray(interventions), post_final_state=np.asarray(env.env.get_state()['states']),
                    post_final_rgb=frame, start_state=source_state)
                success = validate_trace(trace, case['perturbed'])
                if not np.array_equal(trace['states'][0], source_state): raise ValueError('Restored source differs')
                key = (case['episode_id'], case['flow_seed'], start)
                if not case['perturbed']: controls[key] = success
                path = args.output/f"{case['label']}.npz"; np.savez_compressed(path, **trace)
                atomic_json(args.output/f"{case['label']}_noise.json", noise_trace)
                record = dict(**case, source_partition='train', native_success=success,
                    persistent_success=success, finite_actions=True, max_action_absolute=float(np.abs(actions).max()),
                    control_success=controls[key], disturbance_eef_displacement_m=displacement,
                    success_before_correction=early_success, steps=len(actions), ever_native_success=any(flags),
                    clipped_components=int(np.count_nonzero(np.asarray(raw_actions) != np.asarray(actions))),
                    start_state_sha256=array_sha256(source_state), initial_rgb_sha256=initial_rgb_sha,
                    trace_sha256=file_sha256(path), video_sha256=file_sha256(args.output/f"{case['label']}.mp4"),
                    noise_sha256=file_sha256(args.output/f"{case['label']}_noise.json"),
                    controller_ref_frame=ctrl.input_ref_frame, lite_physics=bool(task.lite_physics))
                records.append(record); atomic_json(args.output/'attempts.json', records)
                print(json.dumps({'completed': len(records), 'label': case['label'], 'success': success}), flush=True)
    finally:
        env.close()
    gate = paired_gate(records)
    summary = dict(status='passed' if gate['passed'] else 'generator_gate_failed', run_id=RUN_ID,
        generator='frozen_P_success_filtered_self_imitation', generator_is_independent_expert=False,
        checkpoint_sha256=checkpoint_sha, config_sha256=file_sha256(checkpoint_dir/'lewam_config.json'),
        split_sha256=split['sha256'], dataset_sha256=split['dataset_sha256'], phase_source_sha256=file_sha256(phase_file),
        attempts=len(records),shard=args.shard,plan_sha256=file_sha256(args.plan),records=records, recovery_gate=gate, training=False, test_evaluated=False,
        pretraining_overlap=True, source_sha256=file_sha256(Path(__file__)))
    atomic_json(args.output/'summary.json', summary)
    print(json.dumps({'status': summary['status'], 'gate': gate}), flush=True)


if __name__ == '__main__': main()
