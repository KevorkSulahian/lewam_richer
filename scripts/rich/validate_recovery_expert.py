"""Execute and retain demonstration-guided correction attempts on training episodes."""
from pathlib import Path
import argparse
import json
import random
import subprocess
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.recovery import REFERENCE_RUN, require_training_episode, expert_gate
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from lewam.rich_supervision.replay import seeded_base_initializer
from lewam.rich_supervision.splits import validate_split


class VideoWriter:
    def __init__(self, path):
        self.process = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s', '224x224', '-r', '5', '-i', 'pipe:0', '-an',
            '-c:v', 'libx264', '-crf', '22', '-threads', '1', '-movflags', '+faststart', str(path)],
            stdin=subprocess.PIPE)

    def append_data(self, frame):
        frame = np.asarray(frame, np.uint8)
        assert frame.shape == (224, 224, 3)
        self.process.stdin.write(frame.tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0: raise RuntimeError('Expert recording encoder failed')


def controller(task):
    candidates = task.robots[0].composite_controller.part_controllers.values()
    return next(c for c in candidates if getattr(c, 'input_type', None) == 'delta' and c.control_dim == 6)


def tracking_action(raw, reference_position, reference_rotation, actual_position, actual_rotation, ctrl):
    """Same delta-OSC units as deployment, with privileged training-only pose feedback."""
    from scipy.spatial.transform import Rotation
    scale = (np.asarray(ctrl.output_max)-np.asarray(ctrl.output_min))/2
    assert np.allclose(ctrl.input_min, -1) and np.allclose(ctrl.input_max, 1)
    assert np.allclose(ctrl.output_min, -np.asarray(ctrl.output_max))
    origin = np.eye(3) if ctrl.input_ref_frame == 'world' else np.asarray(ctrl.origin_ori)
    assert origin.shape == (3, 3) and np.all(scale > 0)
    action = np.asarray(raw, float).copy()
    action[:3] += origin.T@(reference_position-actual_position)/scale[:3]
    desired = Rotation.from_rotvec(action[3:6]*scale[3:6]).as_matrix()@origin.T@reference_rotation
    action[3:6] = Rotation.from_matrix(desired@(origin.T@actual_rotation).T).as_rotvec()/scale[3:6]
    return np.clip(action, -1, 1)


def main():
    import h5py
    import hdf5plugin
    import mujoco
    import inspect
    from robosuite.environments.base import MujocoEnv
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    audit = json.loads((args.audit/'summary.json').read_text()); assert audit['status'] == 'passed'
    split = json.loads((args.storage/'q/q-prepare-20261019-v4/split.json').read_text()); validate_split(split)
    dataset = args.storage/'datasets/toolhang.h5'
    assert file_sha256(dataset) == split['dataset_sha256']
    metadata = json.loads((args.storage/'results/rich_supervision/modal'/REFERENCE_RUN/'coverage_duration/labels/episodes.json').read_text())
    by_id = {r['episode_id']: r for r in metadata if r['partition'] == 'train'}
    ids = sorted(split['partitions']['train'])[:8]
    category = audit['target_category']
    np.random.seed(72000); random.seed(72000)
    MujocoEnv.__init__ = seeded_base_initializer(MujocoEnv.__init__, lambda: 0, 72000)
    env = RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'))
    records = []; controls = {}
    with h5py.File(dataset, 'r') as h:
        for index, episode_id in enumerate(ids):
            info = require_training_episode(split, episode_id); phases = by_id[episode_id]['positive_steps']
            key = 'tool_finger_contact' if category in ('never_tool_grasp', 'hanging_incomplete') else 'assembled'
            if not phases[key]: raise ValueError('Selected training demonstration has no target-stage reference')
            start = max(0, phases[key][0]-(12 if key == 'tool_finger_contact' else 60))
            states = np.asarray(h['state'][info['offset']:info['offset']+info['length']])
            actions = np.asarray(h['action'][info['offset']:info['offset']+info['length']])
            env.set_state(states[start]); task = env.env.env
            pose_data = mujoco.MjData(env._fk_model); reference_positions = []; reference_rotations = []
            for state in states:
                pose_data.qpos[:] = state[1:1+env._fk_model.nq]
                pose_data.qvel[:] = state[1+env._fk_model.nq:]
                mujoco.mj_forward(env._fk_model, pose_data)
                reference_positions.append(pose_data.site_xpos[env._eef_site].copy())
                reference_rotations.append(pose_data.site_xmat[env._eef_site].reshape(3, 3).copy())
            for method, disturbed in [('raw', False), ('raw', True), ('tracking', False), ('tracking', True)]:
                label = f'{episode_id}_{method}_{"disturbed" if disturbed else "control"}'
                env.set_state(states[start]); task = env.env.env; ctrl = controller(task)
                assert ctrl.input_ref_frame in ('world', 'base') and ctrl.impedance_mode == 'fixed'
                # Original demonstration's initial arm posture, not an outcome-tuned reference.
                arm_indices = np.asarray(task.robots[0]._ref_joint_pos_indexes)
                ctrl.update_initial_joints(states[0][1:1+task.sim.model.nq][arm_indices])
                actual_states = []; actual_actions = []; flags = []; intervention = []
                initial_success = bool(task._check_success()); assert not initial_success
                initial_pos = task.sim.data.site_xpos[env._eef_site].copy()
                writer = VideoWriter(args.output/f'{label}.mp4')
                writer.append_data(env.render())
                def execute(action, is_intervention):
                    action = np.asarray(action, float)
                    if action.shape != (7,) or not np.isfinite(action).all() or np.abs(action).max() > 1.000001:
                        raise ValueError('Invalid expert action')
                    actual_states.append(np.asarray(env.env.get_state()['states']).copy())
                    actual_actions.append(action.copy()); intervention.append(is_intervention)
                    env.env.step(action)
                    success = bool(env.env.is_success()['task']); flags.append(success)
                    if len(flags)%4 == 0 or success: writer.append_data(env.render())
                    return success
                if disturbed:
                    pulse = np.zeros(7); pulse[index%2] = .25*(-1 if index%4 >= 2 else 1); pulse[6] = actions[start, 6]
                    for _ in range(4): execute(np.clip(pulse, -1, 1), True)
                displacement = float(np.linalg.norm(task.sim.data.site_xpos[env._eef_site]-initial_pos))
                early_success = any(flags)
                success = False
                for step in range(start, len(states)-1):
                    action = np.clip(actions[step], -1, 1)
                    if method == 'tracking':
                        action = tracking_action(action, reference_positions[step], reference_rotations[step],
                            task.sim.data.site_xpos[env._eef_site].copy(),
                            task.sim.data.site_xmat[env._eef_site].reshape(3, 3).copy(), ctrl)
                    execute(action, False)
                    success = len(flags) >= 3 and all(flags[-3:]) and not any(intervention[-3:])
                    if success: break
                if not success: writer.append_data(env.render())
                writer.close()
                trace = args.output/f'{label}.npz'
                np.savez_compressed(trace, states=np.asarray(actual_states), actions=np.asarray(actual_actions),
                    post_final_state=np.asarray(env.env.get_state()['states']), native_success=np.asarray(flags),
                    intervention=np.asarray(intervention), start_state=states[start])
                if not disturbed: controls[(episode_id, method)] = success
                record = {'episode_id': episode_id, 'method': method, 'perturbed': disturbed,
                    'start_step': start, 'native_success': success, 'steps': len(flags),
                    'finite_actions': bool(np.isfinite(actual_actions).all()),
                    'max_action_absolute': float(np.abs(actual_actions).max()),
                    'control_success': controls.get((episode_id, method), False),
                    'disturbance_eef_displacement_m': displacement, 'initial_success': initial_success,
                    'success_before_correction': early_success, 'persistent_success': success,
                    'source_partition': 'train', 'trace_sha256': file_sha256(trace),
                    'video_sha256': file_sha256(args.output/f'{label}.mp4'), 'label': label,
                    'lite_physics': bool(task.lite_physics), 'controller_ref_frame': ctrl.input_ref_frame,
                    'controller_output_max': np.asarray(ctrl.output_max).tolist()}
                records.append(record); atomic_json(args.output/'attempts.json', records)
                print(json.dumps(record), flush=True)
    gate = expert_gate([r for r in records if r['method'] == 'tracking'])
    atomic_json(args.output/'summary.json', {'status': 'passed' if gate['passed'] else 'expert_gate_failed',
        'expert_gate': gate, 'records': records, 'target_category': category, 'attempts': len(records),
        'source_sha256': file_sha256(Path(__file__)), 'split_sha256': split['sha256'],
        'dataset_sha256': split['dataset_sha256'], 'audit_sha256': file_sha256(args.audit/'summary.json'),
        'task_definition_sha256': file_sha256(Path(inspect.getsourcefile(type(task)))),
        'training': False, 'test_evaluated': False, 'validation_corrections_used': False,
        'scope': 'Perturbed training-demonstration continuations, not actual learner failures; privileged state-feedback expert is training-only; no state restoration after attempt start.'})
    env.close()


if __name__ == '__main__': main()
