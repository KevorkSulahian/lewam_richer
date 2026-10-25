import json
from pathlib import Path
import numpy as np
import pytest
from lewam.rich_supervision.state_flexibility import *
from lewam.rich_supervision.splits import grouped_split
from lewam.rich_supervision.state_learning import select_adaptation_groups

ROOT = Path(__file__).resolve().parents[2] / 'experiments/rich_supervision'


def original():
    return json.loads((ROOT/'evidence/modal/square-from-scratch-20261022-v1/preparation_v2/split.json').read_text())


def test_selection_has_exact_counts_and_excludes_previous_diagnostic_from_holdout():
    split = original()
    selected = select_groups(split)
    assert selected == select_groups(split)
    assert selected == json.loads((ROOT/'STATE_FLEXIBILITY_SELECTION.json').read_text())
    fit, held = set(selected['fit_episodes']), set(selected['holdout_episodes'])
    old = select_adaptation_groups(split)
    assert len(fit) == 80 and len(held) == 20
    assert not fit & held and not held & set(old['fit_episodes']+old['holdout_episodes'])
    assert fit | held | set(selected['reserved_train_episodes']) == set(split['partitions']['train'])
    assert selected['pretrained_source_has_seen_both_groups']


def test_duplicate_groups_are_never_split():
    records = [dict(episode_id=f'demo_{i}', initial_state_sha256=str(i//2),
                    initial_rgb_sha256=str(i//2), trajectory_sha256=str(i)) for i in range(280)]
    split = grouped_split(records, 'synthetic', counts=dict(train=240, validation=20, test=20))
    chosen = select_groups(split)
    for group in split['groups']:
        for role in ('fit_episodes', 'holdout_episodes', 'reserved_train_episodes'):
            assert not set(group) & set(chosen[role]) or set(group) <= set(chosen[role])


def test_full_pass_coverage_and_repeated_exposure_are_matched():
    visits = np.zeros(960, int)
    total_updates = 0
    for epoch in range(PASSES):
        batches = epoch_batches(960, epoch)
        assert all(len(batch) == BATCH_SIZE for batch in batches)
        order = np.concatenate(batches)
        assert sorted(order.tolist()) == list(range(960))
        assert np.array_equal(order, np.concatenate(epoch_batches(960, epoch)))
        visits[order] += 1
        total_updates += len(batches)
    assert np.all(visits == 10) and visits.sum() == 9600 and total_updates == 600
    assert len(epoch_batches(17, 0)[-1]) == 1
    with pytest.raises(ValueError): epoch_batches(960, 10)
    with pytest.raises(ValueError): epoch_batches(True, 0)


def test_windows_and_freeze_boundary():
    assert len(set(window_starts(132))) == 12
    assert window_starts(132)[0] == 1 and window_starts(132)[-1] == 126
    with pytest.raises(ValueError): window_starts(17)
    assert parameter_allowed('action_out.1.weight', 4, False)
    assert parameter_allowed('blocks.3.qkv_action.weight', 4, True)
    assert not parameter_allowed('blocks.3.qkv_action.weight', 4, False)
    for name in ('blocks.2.qkv_action.weight', 'blocks.30.qkv_action.weight', 'encoder.weight', 'tau_proj.weight'):
        assert not parameter_allowed(name, 4, True)


def test_primary_interaction_separates_unfreezing_from_state_input():
    losses = dict(frozen_image_only=[1.]*20, frozen_image_state=[1.2]*20,
                  block_image_only=[.9]*20, block_image_state=[.8]*20)
    result = contrasts(losses)
    assert result['interaction'] == pytest.approx(-.3)
    assert not result['improved_task_success_established'] and not result['automatic_next_stage']
    with pytest.raises(ValueError): contrasts({k:v for k,v in losses.items() if k!='block_image_only'})


def test_budget_guard_rejects_old_pending_and_broader_authority():
    pending = dict(json.loads((ROOT/'STATE_FLEXIBILITY_APPROVAL.json').read_text()), status='pending_explicit_budget', user_explicitly_approved=False)
    with pytest.raises(ValueError): validate_approval(pending)
    with pytest.raises(ValueError): validate_approval(json.loads((ROOT/'STATE_LEARNING_APPROVAL.json').read_text()))
    approved = dict(pending, status='approved', user_explicitly_approved=True)
    validate_approval(approved)
    for key, value in [('budget_usd',1.), ('gpu_allowed',True), ('fits',5), ('passes_per_fit',20),
                       ('fit_episodes',100), ('retries_allowed',1), ('execution_seconds',7200),
                       ('automatic_next_stage',True), ('cpu_only',1), ('status','consumed_complete')]:
        with pytest.raises(ValueError): validate_approval(dict(approved, **{key:value}))
