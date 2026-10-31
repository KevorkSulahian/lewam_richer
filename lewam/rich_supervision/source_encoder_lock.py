"""Full source encoder lock; preserve native state-dict names and downstream training."""
from .research_models import ResearchLeWAM
from .research_program import resolve_config
import torch


class SourceEncoderLock(ResearchLeWAM):
    def train(self, mode=True):
        super().train(mode)
        self.native.encoder.eval()
        return self


def build_arm(cfg, source_state, arm, *, device='cuda'):
    if arm not in ('original_ordinary', 'original_rich'):
        raise ValueError('Encoder lock supports original ordinary/rich only')
    model = SourceEncoderLock(resolve_config(cfg, {'id': 'matched_history_pilot'}))
    model.native.load_state_dict(source_state, strict=True)
    model.native.encoder.crop_size = None
    model.native.encoder.requires_grad_(False)
    model.to(device).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=1e-5, weight_decay=1e-4)
    return model, optimizer


def assert_encoder_equal(model, source_state):
    for key, value in model.native.encoder.state_dict().items():
        source = source_state['encoder.' + key]
        if not torch.equal(value.detach().cpu(), source.detach().cpu()):
            raise ValueError('Source encoder changed: ' + key)
    if any(p.requires_grad or p.grad is not None for p in model.native.encoder.parameters()):
        raise ValueError('Encoder unexpectedly trainable or has gradients')
