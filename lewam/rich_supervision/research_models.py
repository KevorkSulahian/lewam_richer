"""Opt-in LeWAM research adapters. Native model files/defaults stay unchanged.

Images supplied here are already normalized, [B, physical_views, time, C, H, W].
Spatial grid cells become logical views, retaining native history/state masking.
Sensor fusion uses only the matching history timestep, never future targets.
"""
from __future__ import annotations
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .research_program import VERSION


class SpatialReadout(nn.Module):
    def __init__(self, channels=512, *, mode='keypoints', keypoints=32, grid_size=1):
        super().__init__()
        if mode not in {'keypoints', 'average', 'grid'} or min(channels, keypoints, grid_size) < 1:
            raise ValueError('Invalid spatial readout')
        self.mode, self.grid_size, self.keypoints = mode, grid_size, keypoints
        self.kp_conv = nn.Conv2d(channels, keypoints, 1) if mode == 'keypoints' else None
        self.feature_dim = 2*keypoints if mode == 'keypoints' else channels
        self.tokens = grid_size**2 if mode == 'grid' else 1

    def forward(self, maps):
        if maps.ndim != 4:
            raise ValueError('Spatial maps must be [N,C,H,W]')
        if self.mode == 'keypoints':
            maps = self.kp_conv(maps); n, k, h, w = maps.shape
            weights = maps.flatten(2).softmax(-1)
            xs = torch.linspace(-1, 1, w, device=maps.device, dtype=maps.dtype).repeat(h)
            ys = torch.linspace(-1, 1, h, device=maps.device, dtype=maps.dtype).repeat_interleave(w)
            return torch.cat([(weights*xs).sum(-1), (weights*ys).sum(-1)], -1)[:, None]
        size = self.grid_size if self.mode == 'grid' else 1
        return F.adaptive_avg_pool2d(maps, (size, size)).flatten(2).transpose(1, 2)


class ResearchResNet(nn.Module):
    def __init__(self, original, extension, z_dim, hidden):
        super().__init__()
        from lewam.models.module import MLP
        self.trunk, self.crop_size = original.trunk, original.crop_size
        # Native crop implementation remains bound to the original module's mode.
        self._crop_function = type(original).crop
        mode = extension['pooling'] if extension['pooling'] != 'native' else 'keypoints'
        self.readout = SpatialReadout(mode=mode, keypoints=extension['keypoints'], grid_size=extension['grid_size'])
        if mode == 'keypoints' and extension['keypoints'] == 32:
            self.readout.kp_conv.load_state_dict(original.kp_conv.state_dict())
        if mode == 'keypoints' and extension['keypoints'] == 32 and extension['projector_norm'] == 'native':
            self.projector = original.projector
        else:
            norm = nn.LayerNorm if extension['projector_norm'] == 'layernorm' else nn.BatchNorm1d
            self.projector = MLP(self.readout.feature_dim, hidden, z_dim, norm_fn=norm, norm_first=False)

    def features(self, pixels):
        if self.crop_size:
            pixels = self._crop_function(self, pixels)
        return self.readout(self.trunk(pixels))

    def forward(self, pixels):
        features = self.features(pixels)
        n, k, f = features.shape
        return self.projector(features.reshape(n*k, f)).reshape(n, k, -1)


class SensorFusion(nn.Module):
    """Zero-initialized residual for exact disabled/initial baseline preservation."""
    def __init__(self, z_dim, sensor_dim, mode='concat'):
        super().__init__()
        if mode not in {'concat', 'token_attention'} or sensor_dim < 1:
            raise ValueError('Invalid sensor fusion')
        self.mode, self.sensor_dim = mode, sensor_dim
        if mode == 'concat':
            self.input = nn.Linear(z_dim+sensor_dim, z_dim)
        else:
            self.sensor_tokens = nn.Linear(1, z_dim)
            self.sensor_positions = nn.Parameter(torch.zeros(sensor_dim, z_dim))
            nn.init.normal_(self.sensor_positions, std=.02)
            self.query = nn.Linear(z_dim, z_dim)
        self.output = nn.Linear(z_dim, z_dim)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def forward(self, visual, sensors, history_pad):
        # [B,V,T,Z], [B,T,P], [B,T]
        if visual.ndim != 4 or sensors.shape != (visual.shape[0], visual.shape[2], self.sensor_dim):
            raise ValueError('Sensor history must align with visual history')
        if history_pad.shape != sensors.shape[:2] or history_pad.dtype != torch.bool:
            raise ValueError('Boolean history mask required')
        if sensors.device != visual.device or history_pad.device != visual.device or sensors.dtype != visual.dtype or not torch.isfinite(sensors).all():
            raise ValueError('Sensor dtype/device/finiteness mismatch')
        if self.mode == 'concat':
            expanded = sensors[:, None].expand(-1, visual.shape[1], -1, -1)
            hidden = F.silu(self.input(torch.cat([visual, expanded], -1)))
        else:
            tokens = self.sensor_tokens(sensors[..., None])+self.sensor_positions
            q = self.query(visual)
            scores = torch.einsum('bvtz,btpz->bvtp', q, tokens)/(visual.shape[-1]**.5)
            hidden = torch.einsum('bvtp,btpz->bvtz', scores.softmax(-1), tokens)
        residual = self.output(hidden).masked_fill(history_pad[:, None, :, None], 0)
        return visual+residual


class AdaptableDINO(nn.Module):
    """Remove the frozen encoder's no_grad boundary only for explicit adaptation."""
    def __init__(self, original):
        super().__init__()
        self.vit, self.projector = original.vit, original.projector

    def features(self, pixels):
        return self.vit(pixels)

    def forward(self, pixels):
        return self.projector(self.features(pixels))


def configure_trainability(encoder, mode):
    if mode == 'native':
        return
    # DINO's native features() uses no_grad: unfreezing it requires another adapter,
    # so fail rather than silently marking dead parameters trainable.
    if hasattr(encoder, 'vit') and type(encoder).__name__ == 'DINOv3Encoder' and mode != 'frozen':
        raise ValueError('DINO adaptation needs a gradient-enabled encoder implementation')
    for p in encoder.parameters():
        p.requires_grad_(mode == 'full')
    if mode == 'last_block':
        if hasattr(encoder, 'trunk'):
            tail = encoder.trunk[-1]
        elif isinstance(encoder, AdaptableDINO):
            tail = encoder.vit.blocks[-1]
        else:
            raise ValueError('Last-block adaptation requires ResNet or DINO')
        for p in tail.parameters(): p.requires_grad_(True)
    # Projection/readout remain trainable even with a frozen visual backbone.
    for name in ('projector', 'readout', 'kp_conv'):
        module = getattr(encoder, name, None)
        if module is not None:
            for p in module.parameters(): p.requires_grad_(True)


class ResearchLeWAM(nn.Module):
    def __init__(self, resolved):
        super().__init__()
        from lewam.models.lewam import LeWAM
        if resolved['extension']['version'] != VERSION:
            raise ValueError('Unsupported research checkpoint version')
        self.resolved = resolved
        self.native = LeWAM(resolved['model'])
        ext, cfg = resolved['extension'], resolved['model']
        if ext['pooling'] != 'native' or ext['projector_norm'] != 'native':
            self.native.encoder = ResearchResNet(self.native.encoder, ext, cfg['z_dim'], cfg['proj_hidden'])
        if type(self.native.encoder).__name__ == 'DINOv3Encoder' and ext['encoder_trainability'] in {'last_block', 'full'}:
            self.native.encoder = AdaptableDINO(self.native.encoder)
        configure_trainability(self.native.encoder, ext['encoder_trainability'])
        self.fusion = SensorFusion(cfg['z_dim'], ext['sensor_dim'], ext['sensor_fusion']) if ext['sensor_dim'] else None
        self.auxiliary = nn.Linear(cfg['z_dim'], ext['auxiliary_dim']) if ext['auxiliary_dim'] else None
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        policy = self.resolved['extension']['encoder_trainability']
        if policy in {'frozen', 'last_block'}:
            encoder = self.native.encoder
            for name in ('trunk', 'vit'):
                module = getattr(encoder, name, None)
                if module is not None: module.eval()
        return self

    def encode_images(self, images):
        if images.ndim != 6 or images.shape[1] != self.resolved['physical_views']:
            raise ValueError('Expected normalized images[B,physical_views,time,C,H,W]')
        b, v, t, c, h, w = images.shape
        if c != 3 or not images.is_floating_point() or not torch.isfinite(images).all():
            raise ValueError('Finite normalized floating-point RGB images required')
        z = self.native.encode(images.reshape(b*v*t, c, h, w))
        k = self.resolved['tokens_per_view']
        # Preserve view -> spatial cell -> time order, matching native mask repeats.
        return z.reshape(b, v, t, k, -1).permute(0, 1, 3, 2, 4).reshape(b, v*k, t, -1)

    def encode_history(self, images, history_pad, sensors=None):
        if images.shape[2] != self.native.history_len:
            raise ValueError('Wrong history length')
        if history_pad.shape != (images.shape[0], self.native.history_len) or history_pad.dtype != torch.bool:
            raise ValueError('Boolean aligned history mask required')
        visual = self.encode_images(images)
        if self.fusion is not None:
            if sensors is None: raise ValueError('Configured sensors are required at deployment too')
            visual = self.fusion(visual, sensors, history_pad)
        elif sensors is not None:
            raise ValueError('Unexpected sensor inputs')
        return visual.flatten(1, 2)

    def predict_actions(self, images, history_pad, sensors=None, **kwargs):
        return self.native.predict_actions(self.encode_history(images, history_pad, sensors), history_pad, **kwargs)

    def loss_terms(self, batch, *, sigreg, weights=None, auxiliary_weight=0.):
        """Explicit batch keys avoid altering the legacy dataset tuple interface.

        Images already normalized; action targets already in checkpoint units.
        Temporal and spatial transforms must be matched by the data producer.
        """
        weights = dict(action=1., world=1., regularization=.04) if weights is None else weights
        if set(weights) != {'action', 'world', 'regularization'} or any(v < 0 or not torch.isfinite(torch.tensor(v)) for v in weights.values()):
            raise ValueError('Finite nonnegative native objective weights required')
        if auxiliary_weight < 0 or not torch.isfinite(torch.tensor(auxiliary_weight)):
            raise ValueError('Finite nonnegative auxiliary weight required')
        images, future_images = batch['images'], batch['future_images']
        b, v, t, c, h, w = images.shape
        if t != self.native.history_len or v != self.resolved['physical_views'] or future_images.shape[:3] != (b, v, self.native.num_states_pred):
            raise ValueError('History/future image layout mismatch')
        if batch['history_pad'].shape != (b,t) or batch['history_pad'].dtype != torch.bool or batch['future_valid'].shape != (b,self.native.num_states_pred):
            raise ValueError('Aligned history/future masks required')
        if c != 3 or not images.is_floating_point() or not future_images.is_floating_point() or not torch.isfinite(images).all() or not torch.isfinite(future_images).all():
            raise ValueError('Finite normalized RGB histories and future targets required')
        # Match native joint image encoding, including projector BN and crop RNG.
        history_flat = images.transpose(1, 2).reshape(-1, c, h, w)
        future_flat = future_images.transpose(1, 2).reshape(-1, c, h, w)
        z = self.native.encode(torch.cat([history_flat, future_flat]))
        k = self.resolved['tokens_per_view']; z_dim = self.native.z_dim
        def arrange(values, time):
            return values.reshape(b, time, v, k, z_dim).permute(0, 2, 3, 1, 4).reshape(b, v*k, time, z_dim)
        history = arrange(z[:b*t*v], t)
        if self.fusion is not None:
            if 'sensors' not in batch: raise ValueError('Configured sensors are required')
            history = self.fusion(history, batch['sensors'], batch['history_pad'])
        elif batch.get('sensors') is not None:
            raise ValueError('Unexpected sensor inputs')
        history = history.flatten(1, 2)
        future = arrange(z[b*t*v:], self.native.num_states_pred).flatten(1, 2)
        valid = batch['future_valid'].repeat(1, self.native.num_views)
        action, world = self.native.loss(history, batch['history_pad'], batch['actions'], batch['action_valid'], future, valid)
        terms = dict(action=action, world=world)
        total = weights['action']*action+weights['world']*world
        if weights['regularization']:
            project = self.native.sigreg_proj if self.native.sigreg_proj_dim else lambda x: x
            if self.native.sigreg_grouped:
                groups = [history[:, i] for i in range(history.shape[1])]+[future[:, i] for i in range(future.shape[1])]
                reg = torch.stack([sigreg(project(g).unsqueeze(0)) for g in groups]).mean()
            else:
                reg = sigreg(project(torch.cat([history[:, -1], future.reshape(-1, future.shape[-1])])).unsqueeze(0))
            total = total+weights['regularization']*reg; terms['regularization'] = reg
        if auxiliary_weight:
            if self.auxiliary is None: raise ValueError('No auxiliary head configured')
            target, mask = batch['auxiliary_target'], batch['auxiliary_valid']
            prediction = self.auxiliary(history[:, self.native.history_len-1])
            if target.shape != prediction.shape or mask.shape != target.shape or mask.dtype != torch.bool or not mask.any() or not torch.isfinite(target[mask]).all():
                raise ValueError('Aligned finite masked auxiliary targets required')
            aux = (prediction[mask]-target[mask]).square().mean()
            total = total+auxiliary_weight*aux; terms['auxiliary'] = aux
        return total, terms

    def checkpoint(self):
        return dict(version=VERSION, architecture_sha256=self.resolved['architecture_sha256'],
                    resolved=self.resolved, state_dict=self.state_dict())

    def load_research_checkpoint(self, checkpoint):
        if checkpoint.get('version') != VERSION or checkpoint.get('architecture_sha256') != self.resolved['architecture_sha256']:
            raise ValueError('Checkpoint architecture mismatch; no implicit conversion')
        self.load_state_dict(checkpoint['state_dict'], strict=True)


@contextmanager
def capture_representations(model):
    """Capture one explicit caller-controlled forward; no inference or RNG changes."""
    native = model.native if isinstance(model, ResearchLeWAM) else model
    captured, handles = {}, []
    def save(name):
        def hook(module, args, output):
            if not torch.is_tensor(output): raise ValueError(f'Non-tensor representation: {name}')
            captured[name] = output.detach().clone()
        return hook
    encoder = native.encoder
    for name in ('trunk', 'kp_conv', 'readout'):
        module = getattr(encoder, name, None)
        if module is not None: handles.append(module.register_forward_hook(save(name)))
    def before_projector(module, args): captured['preprojector'] = args[0].detach().clone()
    handles.append(encoder.projector.register_forward_pre_hook(before_projector))
    handles.append(encoder.register_forward_hook(save('latent')))
    for i, block in enumerate(native.blocks): handles.append(block.register_forward_hook(save(f'transformer_{i}')))
    try:
        yield captured
    finally:
        for handle in handles: handle.remove()
