import numpy as np
import pytest
from lewam.rich_supervision.state_learning import *
from lewam.rich_supervision.splits import grouped_split


def split():
    episodes=[dict(episode_id=f'demo_{i}',initial_state_sha256=str(i//2),initial_rgb_sha256=str(i//2),trajectory_sha256=str(i)) for i in range(28)]
    return grouped_split(episodes,'data',counts=dict(train=20,validation=4,test=4))


def test_group_selection_is_deterministic_train_only_and_never_splits_duplicates():
    s=split();a=select_adaptation_groups(s);assert a==select_adaptation_groups(s)
    assert set(a['fit_episodes']+a['holdout_episodes'])<=set(s['partitions']['train'])
    assert not set(a['fit_episodes'])&set(a['holdout_episodes'])
    for group in s['groups']:
        for partition in ('fit_episodes','holdout_episodes'):
            assert not set(group)&set(a[partition]) or set(group)<=set(a[partition])
    assert a['pretrained_source_has_seen_both_groups']


def test_windows_match_native_terminal_and_do_not_cross_episode():
    raw=np.arange(20*7,dtype=np.float32).reshape(20,7)
    starts=window_starts(20);assert len(starts)==len(set(starts))==4
    first,valid=action_window(raw,int(starts[0]));assert valid.sum()==10 and np.array_equal(first,raw[1:11])
    last,valid=action_window(raw,int(starts[-1]));assert valid.sum()==5
    assert np.array_equal(last[:5],raw[14:19]) and not last[5:].any()
    for bad in (0,15,20):
        with pytest.raises(ValueError):action_window(raw,bad)
    with pytest.raises(ValueError):window_starts(5)


def test_matched_batches_do_not_depend_on_arm():
    for step in (0,63,127):
        a=batch_indices(16,step);assert np.array_equal(a,batch_indices(16,step)) and len(set(a))==8
    with pytest.raises(ValueError):batch_indices(16,128)


def test_offline_loss_reduction_cannot_be_reported_as_task_success():
    rows={arm:dict(train_before=1.,train_after=.4,adaptation_holdout_before=1.,adaptation_holdout_after=.9) for arm in ARMS}
    result=summarize_learning(rows);assert result['arms']['image_state']['train_fractional_reduction']==.6
    assert not result['automatic_next_stage'] and not result['improved_task_success_established']
    assert not result['universal_no_information_benefit_proved']
    del rows['image_only']
    with pytest.raises(ValueError):summarize_learning(rows)


def test_frozen_real_selection_and_exposure_budget():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/'experiments/rich_supervision'
    original=json.loads((root/'evidence/modal/square-from-scratch-20261022-v1/preparation_v2/split.json').read_text())
    selected=json.loads((root/'STATE_LEARNING_SELECTION.json').read_text())
    assert selected==select_adaptation_groups(original)
    assert len(selected['fit_episodes'])==4 and len(selected['holdout_episodes'])==2
    inventory={r['episode_id']:r for r in original['episodes']}
    assert sum(len(window_starts(inventory[e]['length'])) for e in selected['fit_episodes'])==16
    coverage=np.zeros(16,int)
    for step in range(UPDATES):coverage[batch_indices(16,step)]+=1
    assert coverage.sum()==1024 and coverage.min()==49 and coverage.max()==80
    for count,step in ((True,0),(16,False),(1.5,0)):
        with pytest.raises(ValueError):batch_indices(count,step)
    for start in (True,1.5):
        with pytest.raises(ValueError):action_window(np.zeros((20,7)),start)


def test_paid_learning_requires_fresh_exact_scope_and_rejects_consumed_preflight():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/'experiments/rich_supervision'
    pending=dict(json.loads((root/'STATE_LEARNING_APPROVAL.json').read_text()),status='pending_explicit_budget',user_explicitly_approved=False)
    with pytest.raises(ValueError):validate_compute_approval(pending)
    consumed=json.loads((root/'STATE_INFORMATION_PREFLIGHT_APPROVAL.json').read_text())
    with pytest.raises(ValueError):validate_compute_approval(consumed)
    approved=dict(pending,status='approved',user_explicitly_approved=True)
    validate_compute_approval(approved)
    for key,value in [('budget_usd',1.),('gpu_allowed',True),('retries_allowed',1),
                      ('updates_per_arm',256),('status','consumed_complete'),
                      ('execution_seconds',1800),('automatic_next_stage',True),
                      ('cpu_only',1),('deployable_checkpoints_allowed',True)]:
        with pytest.raises(ValueError):validate_compute_approval(dict(approved,**{key:value}))
