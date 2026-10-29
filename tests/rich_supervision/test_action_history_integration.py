"""Native loader and policy boundary checks; no simulator actions."""
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from lewam.train.datasets import TrajectoryDataset
from lewam.rich_supervision.action_history_data import ActionHistoryDataset
from lewam.rich_supervision.executed_action_history import recorded_action_history


def test_indexed_loader_preserves_episode_boundaries_and_native_tuple():
    raw = np.arange(84, dtype=np.float32).reshape(12, 7)
    frames = torch.arange(12).reshape(12, 1)
    starts = torch.tensor([0, 5, 6, 8, 10])
    boundaries = torch.tensor([0, 0, 6, 6, 6])
    native = TrajectoryDataset(frames, torch.tensor(raw).half(), starts, boundaries,
        torch.tensor([5, 0, 5, 3, 1]), torch.arange(5), 3, 2, 2, 1, 1, 'none', 10)
    wrapped = ActionHistoryDataset(native, raw, np.zeros(7), np.ones(7))
    for i in range(len(native)):
        item = wrapped[i]
        for a, b in zip(item['native'], native[i]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        boundary, start = int(boundaries[i]), int(starts[i])
        expected = recorded_action_history(raw[boundary:], start-boundary, np.zeros(7), np.ones(7), 3, 2)
        for a, b in zip(item['executed_history'], expected):
            np.testing.assert_array_equal(a.numpy(), b)


def test_policy_acknowledgments_partial_chunks_and_individual_resets():
    from types import SimpleNamespace
    from lewam.rich_supervision.action_history_policy import ActionHistoryPolicy
    from lewam.rich_supervision.action_history_model import ActionHistoryLeWAM
    from lewam.rich_supervision.research_program import resolve_config
    import json
    from pathlib import Path
    cfg = json.loads((Path(__file__).parents[2]/'experiments/rich_supervision/research_v2/base_model.json').read_text())
    cfg.update(img_size=32, encoder_backbone='resnet18', z_dim=16, proj_hidden=32,
        d_model=16, depth=1, action_mean=[0.]*7, action_std=[1.]*7)
    torch.set_num_threads(2)
    model = ActionHistoryLeWAM(resolve_config(cfg, {'id':'history_test'}), 7).eval()
    policy = ActionHistoryPolicy(model, cfg, frameskip=5, action_dim=7, num_exec_actions=2)
    policy.set_env(SimpleNamespace(num_envs=2, action_space=SimpleNamespace(shape=(2,7))))
    info = {policy.view_keys[0]: torch.randn(2,3,32,32)}
    for step in range(4):
        command = policy.get_action(info)
        with pytest.raises(ValueError): policy.get_action(info)
        applied = np.clip(command, -.2, .2)
        if step == 0:
            def failed(_): raise RuntimeError('step failed')
            with pytest.raises(RuntimeError): policy.step_and_acknowledge(failed, applied)
            assert len(policy.pending) == 2
        policy.step_and_acknowledge(lambda _: 'accepted', applied)
        for i in range(2):
            values, valid = policy.executed.at_observation(i, step+1)
            np.testing.assert_array_equal(values[-1], applied[i])
            assert valid[-1]
    policy._flush_env(0)
    assert not policy.executed.at_observation(0,0)[1].any()
    assert policy.executed.at_observation(1,4)[1].all()
    policy.get_action(info)
    with pytest.raises(ValueError): policy.acknowledge_executed(0, np.zeros((2,7)))
