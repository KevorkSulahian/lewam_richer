"""Prove Euler contact-cache reconstruction against exact recorded-action replay."""
from pathlib import Path
import argparse
import json
import random
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.recovery import REFERENCE_RUN, restore_native_contact_state
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from lewam.rich_supervision.replay import seeded_base_initializer


def main():
    import torch
    torch.set_num_threads(8); torch.set_num_interop_threads(4)
    from robosuite.environments.base import MujocoEnv
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    MujocoEnv.__init__ = seeded_base_initializer(MujocoEnv.__init__, lambda: 7, 71000)
    np.random.seed(71007); random.seed(71007)
    env = RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'))
    np.random.seed(71007); random.seed(71007); env.reset()
    source = args.storage/'results/rich_supervision/modal'/REFERENCE_RUN/'coverage_duration/evaluations'
    original = source/'frozen_70007_r0'; outcome = json.loads((original/'outcome.json').read_text())
    assert file_sha256(original/'traces.npz') == outcome['trace_sha256']
    with np.load(original/'traces.npz') as trace:
        env.set_state(trace['initial_7_state']); task = env.env.env
        mask = trace['execution_masks'][:, 7]; actions = trace['actions']; post = trace['post_states']
        maximum = 0.
        for step in np.flatnonzero(mask):
            env.step(actions[step, 7])
            maximum = max(maximum, float(np.abs(env.env.get_state()['states']-post[step, 7]).max()))
        native = bool(task._check_success()); state = np.asarray(env.env.get_state()['states']).copy()
        live_geometry = {name: np.asarray(getattr(task.sim.data, name)).copy() for name in ('geom_xpos', 'site_xpos', 'geom_xmat', 'site_xmat')}
        live_contacts = [(int(c.geom1), int(c.geom2)) for c in task.sim.data.contact[:task.sim.data.ncon]]
        restore_native_contact_state(task, state)
        errors = {name: float(np.abs(value-getattr(task.sim.data, name)).max()) for name, value in live_geometry.items()}
        recovered = bool(task._check_success())
        recovered_contacts = [(int(c.geom1), int(c.geom2)) for c in task.sim.data.contact[:task.sim.data.ncon]]
        state_equal = bool(np.array_equal(state, env.env.get_state()['states']))
        task.sim.forward(); ordinary = bool(task._check_success())
        proof = {'full_action_replay_max_state_error': maximum, 'executed': int(mask.sum()),
            'native_success': native, 'recovered_cached_success': recovered, 'ordinary_forward_success': ordinary,
            'cached_geometry_max_errors': errors, 'contact_pairs_equal': live_contacts == recovered_contacts,
            'packed_state_exact_after_reconstruction': state_equal,
            'timestep': float(task.sim.model.opt.timestep), 'integrator': int(task.sim.model.opt.integrator)}
    other = source/'frozen_170007_r0'; other_outcome = json.loads((other/'outcome.json').read_text())
    assert file_sha256(other/'traces.npz') == other_outcome['trace_sha256']
    with np.load(other/'traces.npz') as trace:
        mask = trace['execution_masks'][:, 29]; state = trace['post_states'][np.flatnonzero(mask)[-1], 29]
        restore_native_contact_state(task, state)
        second = {'native_success': other_outcome['episode_successes'][29],
            'reconstructed_cached_success': bool(task._check_success()),
            'packed_state_exact': bool(np.array_equal(state, env.env.get_state()['states']))}
    passed = maximum == 0 and native and recovered and not ordinary and state_equal
    passed = passed and max(errors.values()) < 1e-12 and live_contacts == recovered_contacts
    passed = passed and second['native_success'] and second['reconstructed_cached_success'] and second['packed_state_exact']
    atomic_json(args.output/'summary.json', {'status': 'passed' if passed else 'failed', 'exact_replay_proof': proof,
        'second_original_terminal': second, 'source_sha256': file_sha256(Path(__file__)),
        'helper_sha256': file_sha256(ROOT/'lewam/rich_supervision/recovery.py'),
        'new_policy_evaluations': 0, 'training': False, 'test_evaluated': False,
        'primary_source': 'https://github.com/google-deepmind/mujoco/blob/3.8.1/src/engine/engine_forward.c',
        'scope': 'Inverse one semi-implicit Euler position update recovers native step1 geometry; ordinary qpos-forward reports a different time within the last 2ms step.'})
    if not passed: raise RuntimeError('Native cache reconstruction proof failed')


if __name__ == '__main__': main()
