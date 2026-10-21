"""Recovery-study contracts; no simulator, Torch or account access at import."""
import numpy as np

RUN_ID = 'recovery-20261021-v1'
REFERENCE_RUN = 'coverage-duration-20261020-v1'
PHASE_NAMES = ('frame_grasp', 'tool_grasp', 'assembled', 'tool_hanging')
FAILURE_NAMES = ('never_frame_grasp', 'frame_not_inserted', 'assembly_lost',
                 'never_tool_grasp', 'hanging_incomplete')


def failure_category(flags, native_success):
    """Exclusive descriptive stage, with native success taking precedence."""
    flags = np.asarray(flags)
    if flags.ndim != 2 or flags.shape[1] != 4 or not len(flags) or flags.dtype != bool:
        raise ValueError('Expected nonempty boolean (time, four phases) array')
    if native_success:
        return 'success'
    ever = flags.any(axis=0)
    if not ever[2]:
        return 'frame_not_inserted' if ever[0] else 'never_frame_grasp'
    if not flags[-1, 2]:
        return 'assembly_lost'
    return 'hanging_incomplete' if ever[1] else 'never_tool_grasp'


def require_training_episode(split, episode_id):
    """Reject validation/test corrections even though pretraining saw the pool."""
    if episode_id not in split['partitions']['train']:
        raise ValueError('Recovery training may use training episodes only')
    return next(row for row in split['episodes'] if row['episode_id'] == episode_id)


def expert_gate(records, minimum=4):
    """Require verified success on genuine perturbed states across demonstrations."""
    successful = {r['episode_id'] for r in records
                  if r['perturbed'] and r['native_success'] and r['finite_actions']
                  and r['max_action_absolute'] <= 1.000001 and r['control_success']
                  and r['disturbance_eef_displacement_m'] >= .005
                  and not r['success_before_correction'] and r['persistent_success']}
    return {'passed': len(successful) >= minimum, 'successful_training_demos': sorted(successful),
            'required_distinct_training_demos': minimum}


def restore_native_contact_state(task, state):
    """Restore Euler step1 geometry alongside the exact post-step2 packed state.

    Native lite_physics caches geometry before final Euler position integration.
    This is for offline diagnostics only; never call inside a live policy rollout.
    """
    import mujoco
    model = task.sim.model._model; data = task.sim.data._data
    if not task.lite_physics or int(model.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_EULER):
        raise ValueError('Unverified simulator integration mode')
    task.sim.set_state_from_flattened(state)
    qpos = data.qpos.copy()
    mujoco.mj_integratePos(model, data.qpos, data.qvel, -model.opt.timestep)
    task.sim.forward()
    # Match native cache semantics without changing the recorded generalized state.
    data.qpos[:] = qpos
