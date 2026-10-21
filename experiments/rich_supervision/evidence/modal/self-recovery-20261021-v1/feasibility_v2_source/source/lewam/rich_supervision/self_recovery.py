"""Training-only, success-filtered frozen-policy continuation contracts."""
import numpy as np
from .recovery import expert_gate, require_training_episode

RUN_ID = 'self-recovery-20261021-v1'
FLOW_SEEDS = (70007, 170007)


def attempt_plan(split, phases):
    rows = []
    for index, episode_id in enumerate(sorted(split['partitions']['train'])[:8]):
        episode = require_training_episode(split, episode_id)
        start = max(0, phases[episode_id]['positive_steps']['assembled'][0]-60)
        for seed in FLOW_SEEDS:
            for disturbed in (False, True):
                rows.append(dict(episode_id=episode_id, index=index, flow_seed=seed,
                    perturbed=disturbed, start_step=start, budget=min(800, 2*(episode['length']-start)+120),
                    label=f'{episode_id}_{seed}_{"disturbed" if disturbed else "control"}'))
    return rows


def paired_gate(records):
    """Never borrow a successful control from a different noise seed/start."""
    controls = {(r['episode_id'], r['flow_seed'], r['start_step']): r for r in records if not r['perturbed']}
    if len(controls)*2 != len(records):
        raise ValueError('Expected one control per disturbed attempt')
    for record in records:
        key = (record['episode_id'], record['flow_seed'], record['start_step'])
        control = controls[key]
        if record['start_state_sha256'] != control['start_state_sha256']:
            raise ValueError('Paired source states differ')
        if record['control_success'] != control['native_success']:
            raise ValueError('Paired control outcome differs')
    return expert_gate(records)


def validate_trace(trace, disturbed):
    actions, states, rgb = trace['actions'], trace['states'], trace['rgb']
    flags, mask = trace['native_success'], trace['intervention']
    count = len(actions)
    if not (len(states) == len(rgb) == len(flags) == len(mask) == count):
        raise ValueError('Pre-action frames, states and actions must align')
    if actions.shape != (count, 7) or rgb.shape != (count, 224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError('Invalid action/image shape or units')
    if not np.isfinite(actions).all() or not np.isfinite(states).all() or np.abs(actions).max() > 1.000001:
        raise ValueError('Invalid executed actions or states')
    expected = np.arange(count) < (4 if disturbed else 0)
    if mask.dtype != bool or flags.dtype != bool or not np.array_equal(mask, expected):
        raise ValueError('Disturbance mask differs')
    np.testing.assert_allclose(np.diff(states[:, 0]), .05, atol=1e-10, rtol=0)
    np.testing.assert_allclose(trace['post_final_state'][0]-states[-1, 0], .05, atol=1e-10, rtol=0)
    return count >= 3 and bool(flags[-3:].all()) and not bool(mask[-3:].any())


def make_policy(model, config, episode_id, flow_seed, noise_trace):
    """Native policy handles transforms/history/normalization; isolate each replan draw."""
    from lewam.eval.policy import LeWAMPolicy
    from lewam.eval.episodes import img_transform
    from .coverage import episode_action_noise
    from .replay import array_sha256

    class RecoveryPolicy(LeWAMPolicy):
        def _propose(self, info_dict, replan, history, history_pad):
            if replan != [0] or self.goal_type != 'none':
                raise ValueError('Expected one goal-free training continuation')
            noise, seeds = episode_action_noise(self.model, [episode_id], flow_seed,
                                                [len(noise_trace)], self.device)
            actions = self.model.predict_actions(history, history_pad, action_noise=noise)
            noise_trace.append(dict(seed=seeds[0], history_pad=history_pad.cpu().tolist(),
                history_sha256=array_sha256(history.cpu().numpy()),
                noise_sha256=array_sha256(noise.cpu().numpy()),
                proposal_sha256=array_sha256(actions.cpu().numpy())))
            return actions[:, :self.num_exec_actions]

    return RecoveryPolicy(model, config, frameskip=config['fs'], action_dim=config['action_raw_dim'],
                          transform={'pixels': img_transform(224)}, flow_seed=flow_seed)
