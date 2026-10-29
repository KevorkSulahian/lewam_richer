"""Real Torch CPU checks on synthetic tensors; not simulator/data validation."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
from lewam.rich_supervision.research_models import (
    ResearchLeWAM, SensorFusion, SpatialReadout, capture_representations,
)
from lewam.rich_supervision.research_program import resolve_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def small_cpu_threads():
    old = torch.get_num_threads(); torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def config():
    cfg = json.loads((ROOT/'experiments/rich_supervision/research_v2/base_model.json').read_text())
    cfg.update(img_size=32, encoder_backbone='resnet18', z_dim=16, proj_hidden=32, d_model=16, depth=1)
    return cfg


def build(variant=None):
    pytest.importorskip('stable_pretraining')
    return ResearchLeWAM(resolve_config(config(), variant or dict(id='baseline')))


def batch():
    return dict(images=torch.randn(2,1,2,3,32,32), history_pad=torch.tensor([[True,False],[False,False]]),
        future_images=torch.randn(2,1,1,3,32,32), future_valid=torch.ones(2,1,dtype=torch.bool),
        actions=torch.randn(2,10,7), action_valid=torch.ones(2,10,dtype=torch.bool))


def test_executed_history_native_parity_gradients_masks_and_reload():
    from lewam.rich_supervision.action_history_model import ActionHistoryLeWAM
    original = build().eval()
    model = ActionHistoryLeWAM(original.resolved, 7).eval()
    model.native.load_state_dict(original.native.state_dict(), strict=True)
    data = batch()
    executed = torch.randn(2, 2, 7)
    valid = torch.tensor([[False, True], [True, True]])
    noise = torch.randn(2, 10, 7)
    expected = original.predict_actions(data['images'], data['history_pad'], action_noise=noise)
    actual = model.predict_actions(data['images'], data['history_pad'],
        executed_history=(executed, valid), action_noise=noise)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    weights = dict(action=1, world=1, regularization=0)
    torch.manual_seed(19)
    baseline, _ = original.loss_terms(data, sigreg=None, weights=weights)
    torch.manual_seed(19)
    loss, _ = model.loss_terms(dict(data, executed_history=(executed, valid)), sigreg=None, weights=weights)
    torch.testing.assert_close(loss, baseline, atol=0, rtol=0)
    loss.backward()
    assert model.action_projection.weight.grad.abs().sum() > 0
    with torch.no_grad(): model.action_projection.weight.fill_(.1)
    visual = torch.randn(2, 1, 2, model.native.z_dim)
    reference = model.condition_history(visual, data['history_pad'], (executed, valid))
    changed = executed.clone(); changed[0, 0] = float('nan')
    torch.testing.assert_close(reference, model.condition_history(visual, data['history_pad'], (changed, valid)), atol=0, rtol=0)
    changed = executed.clone(); changed[:, 1] += 10
    altered = model.condition_history(visual, data['history_pad'], (changed, valid))
    torch.testing.assert_close(reference[:, :, 0], altered[:, :, 0], atol=0, rtol=0)
    assert not torch.equal(reference[:, :, 1], altered[:, :, 1])
    restored = ActionHistoryLeWAM(original.resolved, 7).eval()
    restored.load_research_checkpoint(model.checkpoint())
    torch.testing.assert_close(model.predict_actions(data['images'], data['history_pad'], executed_history=(executed, valid), action_noise=noise),
        restored.predict_actions(data['images'], data['history_pad'], executed_history=(executed, valid), action_noise=noise), atol=0, rtol=0)
    with pytest.raises(ValueError): restored.load_research_checkpoint(original.checkpoint())


@pytest.mark.parametrize('mode,tokens,width', [('keypoints',1,8),('average',1,3),('grid',4,3)])
def test_spatial_readout_shapes_order_and_gradients(mode,tokens,width):
    pool=SpatialReadout(3,mode=mode,keypoints=4,grid_size=2)
    values=torch.arange(48,dtype=torch.float).reshape(1,3,4,4).requires_grad_()
    result=pool(values)
    assert result.shape==(1,tokens,width)
    if mode=='grid':
        torch.testing.assert_close(result[0,:,0],torch.tensor([2.5,4.5,10.5,12.5]))
    result.sum().backward(); assert values.grad is not None and values.grad.abs().sum()>0


@pytest.mark.parametrize('mode',['concat','token_attention'])
def test_sensor_fusion_is_initially_exact_masked_and_causal(mode):
    fusion=SensorFusion(8,3,mode)
    visual=torch.randn(2,2,4,8,requires_grad=True); sensors=torch.randn(2,4,3)
    mask=torch.tensor([[True,False,False,False],[False,False,False,False]])
    initial=fusion(visual,sensors,mask)
    torch.testing.assert_close(initial,visual,rtol=0,atol=0)
    initial.sum().backward(); assert fusion.output.weight.grad.abs().sum()>0
    with torch.no_grad(): fusion.output.weight.fill_(.1)
    reference=fusion(visual,sensors,mask)
    changed=sensors.clone(); changed[:,3]+=10
    actual=fusion(visual,changed,mask)
    torch.testing.assert_close(reference[:,:,:3],actual[:,:,:3],rtol=0,atol=0)
    torch.testing.assert_close(reference[0,:,0],visual[0,:,0],rtol=0,atol=0)
    assert not torch.allclose(reference[:,:,3],actual[:,:,3])
    with pytest.raises(ValueError): fusion(visual,sensors[:,:3],mask)


def test_spatial_views_expand_history_and_future_masks_and_checkpoint_identity():
    model=build(dict(id='grid',extension=dict(pooling='grid',grid_size=2))).eval()
    b=batch(); history=model.encode_history(b['images'],b['history_pad'])
    assert history.shape==(2,8,16)
    masks=model.native._build_attn_mask(b['history_pad'])
    indices=model.native.token_indices['hist']
    for logical_view in range(4):
        assert torch.isneginf(masks[0,0,:,indices[logical_view*2]]).all()
    loss,terms=model.loss_terms(b,sigreg=None,weights=dict(action=1,world=1,regularization=0))
    assert torch.isfinite(loss) and set(terms)=={'action','world'}
    loss.backward()
    assert model.native.encoder.trunk[0].weight.grad.abs().sum()>0
    fresh=build(dict(id='grid',extension=dict(pooling='grid',grid_size=2))).eval()
    fresh.load_research_checkpoint(model.checkpoint())
    torch.testing.assert_close(model.encode_history(b['images'],b['history_pad']),fresh.encode_history(b['images'],b['history_pad']),rtol=0,atol=0)
    with pytest.raises(ValueError): build().load_research_checkpoint(model.checkpoint())


def test_auxiliary_disabled_parity_and_enabled_gradients_with_capture_cleanup():
    model=build(dict(id='aux',extension=dict(auxiliary_dim=3))).eval(); b=batch()
    b.update(auxiliary_target=torch.ones(2,3),auxiliary_valid=torch.ones(2,3,dtype=torch.bool))
    torch.manual_seed(19)
    loss,_=model.loss_terms(b,sigreg=None,weights=dict(action=1,world=1,regularization=0),auxiliary_weight=0)
    loss.backward(); gradients={name:p.grad.clone() for name,p in model.native.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True); b['auxiliary_target'].fill_(float('nan'))
    torch.manual_seed(19)
    repeat,_=model.loss_terms(b,sigreg=None,weights=dict(action=1,world=1,regularization=0),auxiliary_weight=0)
    repeat.backward(); torch.testing.assert_close(loss,repeat,rtol=0,atol=0)
    for name,p in model.native.named_parameters():
        if name in gradients: torch.testing.assert_close(p.grad,gradients[name],rtol=0,atol=0)
    assert model.auxiliary.weight.grad is None
    b['auxiliary_target'].fill_(1); model.zero_grad(set_to_none=True)
    with capture_representations(model) as captured:
        enabled,_=model.loss_terms(b,sigreg=None,weights=dict(action=1,world=1,regularization=0),auxiliary_weight=.1)
    assert {'trunk','preprojector','latent','transformer_0'}<=set(captured)
    assert not model.native.encoder._forward_hooks
    enabled.backward(); assert model.auxiliary.weight.grad.abs().sum()>0


def test_frozen_visual_buffers_stay_fixed_but_projection_trains():
    model=build(dict(id='frozen',extension=dict(encoder_trainability='frozen'))).train()
    buffers={k:v.clone() for k,v in model.native.encoder.trunk.named_buffers()}
    assert all(not p.requires_grad for p in model.native.encoder.trunk.parameters())
    assert all(p.requires_grad for p in model.native.encoder.projector.parameters())
    b=batch(); loss,_=model.loss_terms(b,sigreg=None,weights=dict(action=1,world=1,regularization=0)); loss.backward()
    for key,value in model.native.encoder.trunk.named_buffers(): torch.testing.assert_close(value,buffers[key],rtol=0,atol=0)


def test_native_default_objective_parity_and_inference_ignores_clean_future_actions():
    model=build().eval(); b=batch()
    images=b['images'].transpose(1,2).reshape(-1,3,32,32)
    future=b['future_images'].transpose(1,2).reshape(-1,3,32,32)
    z=model.native.encode(torch.cat([images,future])); hist=z[:4].reshape(2,2,16); target=z[4:].reshape(2,1,16)
    torch.manual_seed(8)
    a,s=model.native.loss(hist,b['history_pad'],b['actions'],b['action_valid'],target,b['future_valid'])
    torch.manual_seed(8)
    loss,_=model.loss_terms(b,sigreg=None,weights=dict(action=1,world=1,regularization=0))
    torch.testing.assert_close(loss,a+s,rtol=0,atol=0)
    torch.manual_seed(99); one=model.predict_actions(b['images'],b['history_pad'])
    b['actions'].fill_(100); b['future_images'].fill_(100)
    torch.manual_seed(99); two=model.predict_actions(b['images'],b['history_pad'])
    torch.testing.assert_close(one,two,rtol=0,atol=0)
