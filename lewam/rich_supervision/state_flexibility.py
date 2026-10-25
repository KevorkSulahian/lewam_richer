"""Frozen-versus-final-block input comparison: deterministic, NumPy-only contracts."""
import numpy as np
from .splits import validate_split, content_hash
from .state_learning import select_adaptation_groups
from .transforms import stable_seed

RUN_ID = 'state-flexibility-v1'
FIT_EPISODES = 80
HOLDOUT_EPISODES = 20
WINDOWS_PER_EPISODE = 12
PASSES = 10
BATCH_SIZE = 16
EVALUATION_DRAWS = 4
CONDITIONS = ('frozen_image_only', 'frozen_image_state', 'block_image_only', 'block_image_state')


def _take_groups(groups, count):
    chosen = []
    remaining = count
    for group in groups:
        if len(group) <= remaining:
            chosen.append(group)
            remaining -= len(group)
        if remaining == 0:
            return chosen
    raise ValueError('Cannot satisfy fixed episode count without splitting duplicate groups')


def select_groups(split, seed=20261025):
    validate_split(split)
    prior = select_adaptation_groups(split)
    prior_ids = set(prior['fit_episodes'] + prior['holdout_episodes'])
    train = set(split['partitions']['train'])
    groups = [tuple(sorted(g)) for g in split['groups'] if set(g) <= train]
    groups.sort(key=lambda g: (stable_seed(seed, g, 'state-flexibility-groups'), g))
    holdout = _take_groups([g for g in groups if not set(g) & prior_ids], HOLDOUT_EPISODES)
    held_ids = {key for group in holdout for key in group}
    fit = _take_groups([g for g in groups if not set(g) & held_ids], FIT_EPISODES)
    fit_ids = {key for group in fit for key in group}
    record = dict(run_id=RUN_ID, source_split_sha256=split['sha256'], selection_seed=seed,
        fit_groups=[list(g) for g in fit], holdout_groups=[list(g) for g in holdout],
        fit_episodes=sorted(fit_ids), holdout_episodes=sorted(held_ids),
        reserved_train_episodes=sorted(train-fit_ids-held_ids),
        prior_smoke_selection_sha256=prior['sha256'],
        prior_smoke_examples_excluded_from_holdout=True,
        validation_or_test_used=False, pretrained_source_has_seen_both_groups=True,
        holdout_scope='Held out from these four adaptation fits, not from source pretraining')
    assert not fit_ids & held_ids and not prior_ids & held_ids
    record['sha256'] = content_hash(record)
    return record


def window_starts(length):
    if not isinstance(length, (int, np.integer)) or isinstance(length, bool) or length < 18:
        raise ValueError('Need twelve distinct starts with real history and five valid actions')
    starts = np.linspace(1, length-6, WINDOWS_PER_EPISODE).astype(np.int64)
    assert len(set(starts.tolist())) == WINDOWS_PER_EPISODE
    return starts


def epoch_batches(count, epoch, seed=7):
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1:
        raise ValueError('Invalid fitting-window count')
    if not isinstance(epoch, int) or isinstance(epoch, bool) or not 0 <= epoch < PASSES:
        raise ValueError('Invalid pass')
    order = np.random.default_rng(stable_seed(seed, epoch, 'state-flexibility-order')).permutation(count)
    return [order[start:start+BATCH_SIZE] for start in range(0, count, BATCH_SIZE)]


def parameter_allowed(name, depth, final_block):
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1 or not isinstance(final_block, bool):
        raise ValueError('Invalid model depth/block condition')
    return name.startswith('action_out.') or (final_block and name.startswith(f'blocks.{depth-1}.'))


def contrasts(episode_losses):
    """Exploratory paired contrasts, never a task-success or universal-capacity claim."""
    if set(episode_losses) != set(CONDITIONS):
        raise ValueError('All four matched conditions required')
    losses = {key: np.asarray(value, dtype=float) for key, value in episode_losses.items()}
    if any(value.shape != (HOLDOUT_EPISODES,) or not np.isfinite(value).all() or np.any(value < 0)
           for value in losses.values()):
        raise ValueError('Need one finite mean action-flow loss per holdout episode')
    frozen = losses['frozen_image_state'] - losses['frozen_image_only']
    block = losses['block_image_state'] - losses['block_image_only']
    interaction = block-frozen
    return dict(frozen_state_minus_image=float(frozen.mean()), block_state_minus_image=float(block.mean()),
        interaction=float(interaction.mean()), interaction_per_episode=interaction.tolist(),
        negative_interaction_means='Unfreezing favored the state-input contrast under this fixed recipe',
        improved_task_success_established=False, architecture_capacity_established=False,
        automatic_next_stage=False)


def validate_approval(approval):
    required = dict(run_id=RUN_ID, status='approved', user_explicitly_approved=True,
        budget_usd=2.0, cpu_only=True, cpu_cores=8, memory_gib=16,
        execution_seconds=10800, startup_seconds=600, gpu_allowed=False,
        fits=4, passes_per_fit=PASSES, fit_episodes=FIT_EPISODES,
        holdout_episodes=HOLDOUT_EPISODES, windows_per_episode=WINDOWS_PER_EPISODE,
        retries_allowed=0, simulator_actions_allowed=0,
        deployable_checkpoints_allowed=False, recovery_checkpoints_allowed=True, automatic_next_stage=False)
    if any(approval.get(k) != v or type(approval.get(k)) is not type(v) for k, v in required.items()):
        raise ValueError('Fresh explicit $2.00 approval for exactly this four-fit CPU check is required')
