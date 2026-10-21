import pytest
torch = pytest.importorskip('torch')
from lewam.rich_supervision.coverage import episode_action_noise


def test_actual_noise_does_not_shift_when_another_episode_stops_or_order_changes():
    class Model:
        def sample_action_noise(self, count, device, generator):
            return torch.randn(count, 10, 7, device=device, generator=generator)
    model = Model()
    full, _ = episode_action_noise(model, ['a', 'b', 'c'], 70007, [7, 7, 7], 'cpu')
    stopped, _ = episode_action_noise(model, ['c', 'a'], 70007, [7, 7], 'cpu')
    assert torch.equal(full[2], stopped[0]) and torch.equal(full[0], stopped[1])
    next_replan, _ = episode_action_noise(model, ['c'], 70007, [8], 'cpu')
    assert not torch.equal(full[2], next_replan[0])
