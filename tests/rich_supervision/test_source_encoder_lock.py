"""The full encoder lock must survive optimizer steps and parent mode changes."""
import pytest

torch = pytest.importorskip('torch')
from lewam.rich_supervision.source_encoder_lock import SourceEncoderLock, assert_encoder_equal


def make_model():
    model = SourceEncoderLock.__new__(SourceEncoderLock)
    torch.nn.Module.__init__(model)
    model.resolved = {"extension": {"encoder_trainability": "native"}}
    model.native = torch.nn.Module()
    model.native.encoder = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3))
    model.head = torch.nn.Linear(3, 1)
    model.native.encoder.requires_grad_(False)
    return model


def test_full_lock_updates_downstream_only_and_survives_reload():
    model = make_model()
    state = {('encoder.' + k): v.clone() for k,v in model.native.encoder.state_dict().items()}
    before = model.head.weight.detach().clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    for _ in range(3):
        model.train()
        assert not model.native.encoder.training
        optimizer.zero_grad()
        model.head(model.native.encoder(torch.ones(4,3))).square().mean().backward()
        optimizer.step()
        assert_encoder_equal(model,state)
    assert not torch.equal(before,model.head.weight)
    other=make_model();other.load_state_dict(model.state_dict(),strict=True);other.train()
    assert not other.native.encoder.training
    assert_encoder_equal(other,state)


def test_lock_check_detects_buffer_mutation():
    model=make_model()
    state={('encoder.'+k):v.clone() for k,v in model.native.encoder.state_dict().items()}
    model.native.encoder[1].running_mean.add_(1)
    with pytest.raises(ValueError,match='Source encoder changed'):
        assert_encoder_equal(model,state)
