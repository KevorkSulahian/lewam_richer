"""Replay two stored action streams to locate the terminal reconstruction mismatch."""
from pathlib import Path
import argparse
import json
import random
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from lewam.rich_supervision.recovery import REFERENCE_RUN
from lewam.rich_supervision.replay import seeded_base_initializer, array_sha256
from scripts.rich.diagnose_replay import controller_values, HIDDEN


def contacts(task):
    m = task.sim.model; d = task.sim.data
    return [{'geom1': m.geom_id2name(c.geom1), 'geom2': m.geom_id2name(c.geom2), 'distance': float(c.dist)}
            for c in d.contact[:d.ncon]]


def main():
    import torch
    torch.set_num_threads(8); torch.set_num_interop_threads(4)
    from robosuite.environments.base import MujocoEnv
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--flow-seed', type=int, choices=(70007, 170007))
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    index_box = [0]
    MujocoEnv.__init__ = seeded_base_initializer(MujocoEnv.__init__, lambda: index_box[0], 71000)
    results = []
    for seed, index in [(70007, 7), (170007, 29)]:
        if args.flow_seed is not None and seed != args.flow_seed: continue
        folder = args.storage/'results/rich_supervision/modal'/REFERENCE_RUN/f'coverage_duration/evaluations/frozen_{seed}_r0'
        outcome = json.loads((folder/'outcome.json').read_text())
        assert file_sha256(folder/'traces.npz') == outcome['trace_sha256']
        index_box[0] = index
        np.random.seed(71000+index); random.seed(71000+index)
        env = RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'))
        np.random.seed(71000+index); random.seed(71000+index); env.reset()
        with np.load(folder/'traces.npz') as trace:
            env.set_state(trace[f'initial_{index}_state']); task = env.env.env
            current = {'state': np.asarray(env.env.get_state()['states']), 'rgb': env.render(),
                       **{f'controller_{k}': v for k, v in controller_values(env).items()}}
            current.update({f'hidden_{k}': np.asarray(getattr(task.sim.data, k)) for k in HIDDEN if hasattr(task.sim.data, k)})
            initial = {name: bool(np.array_equal(value, trace[f'initial_{index}_{name}'])) for name, value in current.items()}
            max_delta = 0.; first_difference = None; first_difference_magnitude = None; native = False
            actions = trace['actions']; post = trace['post_states']; mask = trace['execution_masks'][:, index]
            for step in np.flatnonzero(mask):
                env.step(actions[step, index])
                state = np.asarray(env.env.get_state()['states'])
                error = float(np.abs(state-post[step, index]).max()); max_delta = max(max_delta, error)
                if error != 0 and first_difference is None:
                    first_difference = int(step); first_difference_magnitude = error
            native = bool(task._check_success()); before = contacts(task)
            packed = np.asarray(env.env.get_state()['states']).copy()
            geometry_before = {key: np.asarray(getattr(task.sim.data, key)).copy() for key in ('site_xpos', 'geom_xpos')}
            task.sim.forward()
            refreshed = bool(task._check_success()); after = contacts(task)
            row = {'flow_seed': seed, 'index': index, 'episode_id': outcome['episode_ids'][index],
                'initial_fields_equal': initial, 'max_packed_state_difference': max_delta,
                'first_packed_state_difference': first_difference, 'executed': int(mask.sum()),
                'first_packed_state_difference_magnitude': first_difference_magnitude,
                'native_before_forward': native, 'native_after_forward': refreshed,
                'original_native_success': outcome['episode_successes'][index],
                'packed_state_unchanged_by_forward': bool(np.array_equal(packed, env.env.get_state()['states'])),
                'geometry_change_by_forward': {key: float(np.abs(value-getattr(task.sim.data, key)).max()) for key, value in geometry_before.items()},
                'contacts_before': before, 'contacts_after': after}
            results.append(row); atomic_json(args.output/'results.json', results)
            print(json.dumps({k: v for k, v in row.items() if not k.startswith('contacts')}), flush=True)
        env.close()
    passed = all(all(r['initial_fields_equal'].values()) and r['max_packed_state_difference'] == 0
        and r['native_before_forward'] and not r['native_after_forward'] and r['packed_state_unchanged_by_forward'] for r in results)
    atomic_json(args.output/'summary.json', {'status': 'passed' if passed else 'failed', 'records': results,
        'new_policy_evaluations': 0, 'training': False, 'test_evaluated': False,
        'meaning': 'Only exact full stored-action replay followed by a pure forward refresh can establish the observed cache mismatch.'})
    if not passed: raise RuntimeError('Exact terminal-cache diagnosis not established')


if __name__ == '__main__': main()
