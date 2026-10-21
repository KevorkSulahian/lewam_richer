from types import SimpleNamespace
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from lewam.rich_supervision.self_recovery import make_policy


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.anchor = torch.nn.Parameter(torch.zeros(1)); self.z_dim = 3

    def encode(self, pixels): return pixels.mean((-1, -2))

    def sample_action_noise(self, batch, device, generator):
        return torch.randn(batch, 10, 7, device=device, generator=generator)

    def predict_actions(self, history, history_pad, action_noise):
        return action_noise


def test_native_adapter_uses_correct_images_history_chunks_units_and_reset():
    config = dict(action_mean=[.1]*7, action_std=[.2]*7, history_len=2, history_stride=1,
        num_actions_pred=10, goal_type='none', fs=5, action_raw_dim=7)
    model = Model(); traces = []
    policy = make_policy(model, config, 'training_episode', 70007, traces)
    proxy = SimpleNamespace(num_envs=1, action_space=SimpleNamespace(shape=(1, 7)))
    policy.set_env(proxy)
    image = np.full((1, 1, 224, 224, 3), 128, np.uint8)
    prepared = policy._prepare_info({'pixels': image})['pixels']
    assert prepared.shape == (1, 1, 3, 224, 224)
    expected = (torch.tensor(128/255)-torch.tensor([.485, .456, .406]))/torch.tensor([.229, .224, .225])
    torch.testing.assert_close(prepared[0, 0, :, 0, 0], expected)
    actions = [policy.get_action({'pixels': image}) for _ in range(6)]
    assert len(traces) == 2
    assert traces[0]['history_pad'] == [[True, False]]
    assert traces[1]['history_pad'] == [[False, False]]
    generator = torch.Generator().manual_seed(traces[0]['seed'])
    noise = model.sample_action_noise(1, 'cpu', generator).numpy()
    np.testing.assert_allclose(actions[0], noise[:, 0]*.2+.1, atol=1e-7)
    repeat_trace = []; repeat = make_policy(model, config, 'training_episode', 70007, repeat_trace)
    repeat.set_env(proxy)
    np.testing.assert_array_equal(repeat.get_action({'pixels': image}), actions[0])
    assert repeat_trace[0] == traces[0]
    # Native offscreen render returns a vertically flipped, negative-stride view.
    rendered = image[:, :, ::-1]
    assert any(s < 0 for s in rendered.strides)
    repeat_trace = []; repeat = make_policy(model, config, 'training_episode', 70007, repeat_trace)
    repeat.set_env(proxy)
    np.testing.assert_array_equal(repeat.get_action({'pixels': np.ascontiguousarray(rendered)}), actions[0])
