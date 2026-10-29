"""Opt-in executed-action conditioning; legacy checkpoint identity is unchanged."""
import torch
from torch import nn

from .research_models import ResearchLeWAM

VERSION = 'lewam-executed-action-history-v1'


class ActionHistoryLeWAM(ResearchLeWAM):
    """Fuse aligned normalized previous commands into visual history only.

    Public callers supply (actions[B,T,A], valid[B,T]) through the explicitly
    named executed_history argument. The internal sensors slot is only a shared
    implementation hook; this class does not claim proprioceptive observations.
    """
    def __init__(self, resolved, action_dim):
        if resolved['extension']['sensor_dim']:
            raise ValueError('Action-history pilot does not combine sensor factors')
        super().__init__(resolved)
        if type(action_dim) is not int or action_dim <= 0:
            raise ValueError('Positive action dimension required')
        if action_dim != resolved['model']['action_raw_dim']:
            raise ValueError('History action dimension must match the native command dimension')
        self.action_dim = action_dim
        self.action_projection = nn.Linear(action_dim+1, self.native.z_dim, bias=False)
        nn.init.zeros_(self.action_projection.weight)

    def condition_history(self, visual, history_pad, sensors=None):
        if not isinstance(sensors, tuple) or len(sensors) != 2:
            raise ValueError('Executed actions and validity mask required')
        actions, valid = sensors
        if (actions.shape != (*history_pad.shape, self.action_dim)
                or valid.shape != history_pad.shape or valid.dtype != torch.bool
                or not actions.is_floating_point()):
            raise ValueError('Aligned floating actions and boolean validity required')
        active = valid & ~history_pad
        if not torch.isfinite(actions[active]).all():
            raise ValueError('Nonfinite valid executed actions')
        clean = torch.where(active[..., None], actions, torch.zeros_like(actions))
        inputs = torch.cat([clean, active[..., None].to(actions.dtype)], dim=-1)
        return visual+self.action_projection(inputs)[:, None]

    def predict_actions(self, images, history_pad, *, executed_history, **kwargs):
        return self.native.predict_actions(
            self.encode_history(images, history_pad, executed_history), history_pad, **kwargs)

    def loss_terms(self, batch, **kwargs):
        if 'sensors' in batch:
            raise ValueError('Use executed_history, not sensors')
        mapped = dict(batch, sensors=batch['executed_history'])
        return super().loss_terms(mapped, **kwargs)

    def checkpoint(self):
        result = super().checkpoint()
        result.update(version=VERSION, action_dim=self.action_dim)
        return result

    def load_research_checkpoint(self, checkpoint):
        if (checkpoint.get('version') != VERSION
                or checkpoint.get('action_dim') != self.action_dim
                or checkpoint.get('architecture_sha256') != self.resolved['architecture_sha256']):
            raise ValueError('Action-history checkpoint architecture mismatch')
        self.load_state_dict(checkpoint['state_dict'], strict=True)
