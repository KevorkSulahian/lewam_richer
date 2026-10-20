"""Retrospective stage diagnostics, never used to control or score a live rollout."""
from pathlib import Path
import argparse
import inspect
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from lewam.rich_supervision.replay import array_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    outcome = json.loads((args.trace_dir / 'outcome.json').read_text())
    trace_path = args.trace_dir / 'traces.npz'
    assert file_sha256(trace_path) == outcome['trace_sha256']
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    env = RoboMimicGCEnv(str(ROOT / 'assets/robomimic_toolhang_env_meta.json'))
    # Build the XML-backed simulator once. No actions/controllers are executed here;
    # all per-start poses live in the restored free-joint state. Rebuilding the
    # entire renderer/model on every start dominated the initial time-limited job.
    with np.load(trace_path) as trace:
        env.set_state(trace['initial_state_0'])
    task = env.env.env
    task_file = Path(inspect.getsourcefile(type(task)))
    expected_task = outcome['source_sha256'].get('task_definition')
    if expected_task: assert file_sha256(task_file) == expected_task
    names = ['frame_grasp', 'tool_grasp', 'assembled', 'tool_hanging']
    with np.load(trace_path) as trace:
        masks = trace['execution_masks']
        # NPZ members are decompressed on every __getitem__, so materialize once.
        post_states = trace['post_states']
        phases = np.zeros((*masks.shape, len(names)), bool)
        image_matches = []
        records = []
        for index in range(20):
            task.sim.set_state_from_flattened(trace[f'initial_state_{index}'])
            task.sim.forward()
            actual_rgb = np.asarray(env.render())
            image_matches.append(array_sha256(actual_rgb) == array_sha256(trace[f'initial_rgb_{index}']))
            steps = np.flatnonzero(masks[:, index])
            for step in steps:
                task.sim.set_state_from_flattened(post_states[step, index])
                task.sim.forward()
                phases[step, index] = [
                    bool(task._check_grasp(task.robots[0].gripper, task.frame.contact_geoms)),
                    bool(task._check_grasp(task.robots[0].gripper, task.tool.contact_geoms)),
                    bool(task._check_frame_assembled()), bool(task._check_tool_on_frame()),
                ]
            values = phases[steps, index]
            first = {name: (int(steps[np.flatnonzero(values[:, j])[0]]) if values[:, j].any() else None)
                     for j, name in enumerate(names)}
            final = dict(zip(names, map(bool, values[-1])))
            native_success = bool(outcome['full_result']['episode_successes'][index])
            category = ('success' if native_success else
                        'never_assembled' if not values[:, 2].any() else
                        'assembly_lost' if not final['assembled'] else 'hanging_incomplete')
            records.append({'index': index, 'executed': len(steps), 'first_action_index': first,
                'ever': dict(zip(names, map(bool, values.any(axis=0)))), 'final': final,
                'native_success': native_success, 'failure_category': category,
                'reconstructed_final_success': final['assembled'] and final['tool_hanging'],
                'assembled_steps': int(values[:, 2].sum()),
                'initial_rgb_matches_saved': image_matches[-1]})
            atomic_json(args.output / 'progress.json', {'completed_starts': index + 1,
                'initial_rgb_matches': sum(image_matches)})
            print(json.dumps({'completed_starts': index + 1, 'initial_rgb_match': image_matches[-1]}), flush=True)
    np.savez_compressed(args.output / 'phases.npz', phases=phases, execution_masks=masks)
    atomic_json(args.output / 'summary.json', {'status': 'passed', 'records': records,
        'phase_names': names, 'initial_rgb_matches': sum(image_matches),
        'terminal_success_agreement': sum(r['native_success'] == r['reconstructed_final_success'] for r in records),
        'trace_sha256': outcome['trace_sha256'], 'task_definition_sha256': file_sha256(task_file),
        'phase_sha256': file_sha256(args.output / 'phases.npz'),
        'methods': 'Saved float64 post-action qpos/qvel/time restored without stepping; sim.forward recomputes geometry/contacts. Bilateral finger contact is a grasp proxy. Native scores remain authoritative.',
        'training': False, 'test_evaluated': False})
    print(json.dumps({'status': 'passed', 'initial_rgb_matches': sum(image_matches),
        'terminal_success_agreement': sum(r['native_success'] == r['reconstructed_final_success'] for r in records)}))


if __name__ == '__main__': main()
