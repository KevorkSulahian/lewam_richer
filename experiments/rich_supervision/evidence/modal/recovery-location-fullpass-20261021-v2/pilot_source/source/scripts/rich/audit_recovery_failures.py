"""Reconstruct stages of existing controlled frozen recordings without stepping."""
from pathlib import Path
import argparse
import inspect
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.recovery import REFERENCE_RUN, PHASE_NAMES, FAILURE_NAMES, failure_category
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from lewam.rich_supervision.replay import array_sha256, seeded_base_initializer
from lewam.rich_supervision.recovery import restore_native_contact_state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--native-cache', action='store_true')
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    from robosuite.environments.base import MujocoEnv
    MujocoEnv.__init__ = seeded_base_initializer(MujocoEnv.__init__, lambda: 0, 71000)
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    env = RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'))
    source = args.storage/'results/rich_supervision/modal'/REFERENCE_RUN/'coverage_duration/evaluations'
    summaries = {}; all_records = []
    for seed in (70007, 170007):
        folder = source/f'frozen_{seed}_r0'
        outcome = json.loads((folder/'outcome.json').read_text())
        assert outcome['status'] == 'passed' and not outcome['test_evaluated']
        assert file_sha256(folder/'traces.npz') == outcome['trace_sha256']
        with np.load(folder/'traces.npz') as trace:
            masks = trace['execution_masks']; post = trace['post_states']
            if not summaries: env.set_state(trace['initial_0_state'])
            task = env.env.env
            assert file_sha256(Path(inspect.getsourcefile(type(task)))) == outcome['source_sha256']['task_definition']
            phases = np.zeros((*masks.shape, 4), bool); records = []
            for i, episode_id in enumerate(outcome['episode_ids']):
                task.sim.set_state_from_flattened(trace[f'initial_{i}_state']); task.sim.forward()
                restored = np.asarray(env.render()); saved = trace[f'initial_{i}_rgb']
                initial_match = array_sha256(restored) == array_sha256(saved)
                image_error = np.abs(restored.astype(float)-saved.astype(float))
                steps = np.flatnonzero(masks[:, i])
                for step in steps:
                    if args.native_cache: restore_native_contact_state(task, post[step, i])
                    else:
                        task.sim.set_state_from_flattened(post[step, i]); task.sim.forward()
                    phases[step, i] = [task._check_grasp(task.robots[0].gripper, task.frame.contact_geoms),
                        task._check_grasp(task.robots[0].gripper, task.tool.contact_geoms),
                        task._check_frame_assembled(), task._check_tool_on_frame()]
                values = phases[steps, i]; success = outcome['episode_successes'][i]
                row = {'index': i, 'episode_id': episode_id, 'flow_seed': seed,
                    'executed': len(steps), 'native_success': success,
                    'category': failure_category(values, success),
                    'ever': dict(zip(PHASE_NAMES, map(bool, values.any(axis=0)))),
                    'final': dict(zip(PHASE_NAMES, map(bool, values[-1]))),
                    'first': {name: int(steps[np.flatnonzero(values[:, j])[0]]) if values[:, j].any() else None
                              for j, name in enumerate(PHASE_NAMES)},
                    'initial_rgb_matches': initial_match,
                    'initial_rgb_mae_255': float(image_error.mean()),
                    'initial_rgb_max_error_255': float(image_error.max()),
                    'initial_rgb_shape_dtype': [str(restored.shape), str(restored.dtype), str(saved.shape), str(saved.dtype)],
                    'terminal_success_agrees': bool(values[-1, 2] and values[-1, 3]) == success}
                records.append(row)
                atomic_json(args.output/f'records_{seed}.json', records)
                atomic_json(args.output/'progress.json', {'seed': seed, 'completed': len(records)})
                if not initial_match:
                    from PIL import Image
                    if not (args.output/f'initial_mismatch_{seed}.png').exists():
                        Image.fromarray(np.concatenate([saved, restored], axis=1)).save(args.output/f'initial_mismatch_{seed}.png')
                print(json.dumps({'seed': seed, 'episode': episode_id, 'category': row['category'],
                                  'rgb_mae': row['initial_rgb_mae_255'],
                                  'terminal_success_agrees': row['terminal_success_agrees']}), flush=True)
            target = args.output/f'phases_{seed}.npz'
            np.savez_compressed(target, phases=phases, execution_masks=masks)
            summaries[str(seed)] = {'records': records, 'trace_sha256': outcome['trace_sha256'],
                'phases_sha256': file_sha256(target), 'counts': {key: sum(r['category'] == key for r in records)
                    for key in ('success', *FAILURE_NAMES)}}
            all_records.extend(records)
    totals = {key: sum(r['category'] == key for r in all_records) for key in FAILURE_NAMES}
    target = max(FAILURE_NAMES, key=lambda key: totals[key])
    passed = all(r['initial_rgb_matches'] and r['terminal_success_agrees'] for r in all_records)
    atomic_json(args.output/'summary.json', {'status': 'passed' if passed else 'failed', 'source_run': REFERENCE_RUN,
        'seeds': summaries, 'failure_counts': totals, 'target_category': target, 'unique_starts': 30,
        'recordings': 60, 'new_rollouts': 0, 'training': False, 'test_evaluated': False,
        'method': 'Native pre-integration Euler cache reconstruction, no live stepping' if args.native_cache else 'Ordinary forward of packed state',
        'native_cache': args.native_cache,
        'selection': 'Highest failure count across the two declared frozen seeds; ties follow fixed failure-name order.',
        'task_definition_sha256': file_sha256(Path(inspect.getsourcefile(type(task))))})
    env.close()
    if not passed: raise RuntimeError('Restoration verification failed; inspect saved per-record diagnostics')


if __name__ == '__main__': main()
