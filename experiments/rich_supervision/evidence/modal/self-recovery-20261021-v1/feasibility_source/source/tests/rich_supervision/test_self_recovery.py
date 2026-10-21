from copy import deepcopy
import numpy as np
import pytest
from lewam.rich_supervision.self_recovery import paired_gate, validate_trace, attempt_plan


def test_matched_gate_does_not_borrow_controls_between_seeds():
    rows = []
    for i in range(4):
        for seed in (1, 2):
            for disturbed in (False, True):
                rows.append(dict(episode_id=str(i), flow_seed=seed, start_step=10,
                    perturbed=disturbed, native_success=(seed == 1) != disturbed,
                    control_success=seed == 1, start_state_sha256=str(i), finite_actions=True,
                    max_action_absolute=1., disturbance_eef_displacement_m=.02,
                    success_before_correction=False, persistent_success=True))
    assert not paired_gate(rows)['passed']
    for r in rows:
        r['native_success'] = r['control_success'] = True
    assert paired_gate(rows)['passed']
    rows[-1]['start_state_sha256'] = 'different'
    with pytest.raises(ValueError, match='source states'): paired_gate(rows)


def trace():
    states = np.zeros((8, 5)); states[:, 0] = np.arange(8)*.05
    return dict(actions=np.zeros((8, 7)), states=states, rgb=np.zeros((8, 224, 224, 3), np.uint8),
        native_success=np.array([False]*5+[True]*3), intervention=np.array([True]*4+[False]*4),
        post_final_state=np.array([.4, 0, 0, 0, 0]))


def test_trace_checks_alignment_disturbance_and_persistence():
    t = trace(); assert validate_trace(t, True)
    t['native_success'][-2] = False; assert not validate_trace(t, True)
    t['rgb'] = t['rgb'][1:]
    with pytest.raises(ValueError, match='align'): validate_trace(t, True)


def test_trace_rejects_unbounded_actions_and_invented_time():
    t = trace(); t['actions'][0, 0] = 1.01
    with pytest.raises(ValueError, match='executed'): validate_trace(t, True)
    t = trace(); t['states'][3, 0] = 10
    with pytest.raises(AssertionError): validate_trace(t, True)


def test_plan_is_train_only_and_exactly_paired():
    ids = [f'episode_{i:05d}' for i in range(9)]
    split = dict(partitions={'train': ids[:8], 'validation': ids[8:]},
        episodes=[dict(episode_id=e, length=500) for e in ids])
    phases = {e: dict(positive_steps={'assembled': [300]}) for e in ids}
    rows = attempt_plan(split, phases)
    assert len(rows) == 32 and len({r['label'] for r in rows}) == 32
    assert {r['episode_id'] for r in rows} == set(ids[:8])
    assert all(r['start_step'] == 240 and r['budget'] == 640 for r in rows)
