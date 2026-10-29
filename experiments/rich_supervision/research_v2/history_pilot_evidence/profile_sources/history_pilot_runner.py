"""Local deterministic runner. Importing this module starts no work.

The caller supplies hash-validated data/model construction and the fixed run
identity. Completed checkpoints cannot be restarted as unfinished work.
"""
import os
import time
from pathlib import Path
import torch
from .history_pilot import ARMS, epoch_schedule


def build_arm(cfg, source_state, arm, *, device='cuda'):
    """Four explicit arms, strict common initialization and fixed optimizer."""
    from .research_program import resolve_config
    from .research_models import ResearchLeWAM
    from .action_history_model import ActionHistoryLeWAM
    if arm not in ARMS: raise ValueError('Unknown pilot arm')
    resolved = resolve_config(cfg,{'id':'matched_history_pilot'})
    model = (ActionHistoryLeWAM(resolved,cfg['action_raw_dim'])
             if arm.startswith('history_') else ResearchLeWAM(resolved))
    model.native.load_state_dict(source_state,strict=True)
    model.native.encoder.crop_size = None  # fixed center crop supplied by PilotData
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
    return model,optimizer


def native_objective(sigreg):
    def loss(model,batch):
        # The ordinary architecture intentionally ignores the additional input.
        return model.loss_terms(batch,sigreg=sigreg)[0]
    return loss


def atomic_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as handle:
        torch.save(value, handle); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def run_arm(model, optimizer, get_batch, loss_function, *, arm, identity, output,
            ordinary_count, corrective_count, passes=10, batch_size=4, seed=7,
            seconds_limit=3600, max_updates=None, resume=False, checkpoint_every=100):
    """Train to a fixed endpoint; checkpoint periodically and at every pass/stop.

    get_batch(source, indices) must preserve schedule order. Loss is the ordinary
    native objective plus a unit-weight corrective native objective when present.
    Ordinary RNG is reset independently of the corrective forward in every arm.
    max_updates exists for interruption/recovery engineering tests only.
    A crash may discard fewer than checkpoint_every uncommitted updates; recovery
    replays from the saved cursor. Data preprocessing must be deterministic.
    """
    if arm not in ARMS or passes <= 0 or seconds_limit <= 0 or checkpoint_every <= 0:
        raise ValueError('Invalid fixed run contract')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(identity=identity,arm=arm,ordinary_count=ordinary_count,
        corrective_count=corrective_count,passes=passes,batch_size=batch_size,seed=seed,
        checkpoint_every=checkpoint_every)
    per_pass = len(epoch_schedule(ordinary_count,corrective_count,batch_size,seed,0))
    total = passes*per_pass
    cursor, counts = 0, dict(ordinary=0,corrective=0)
    if path.exists():
        if not resume: raise ValueError('Existing run requires explicit resume')
        saved = torch.load(path,map_location='cpu',weights_only=False)
        if saved['spec'] != spec: raise ValueError('Resume contract mismatch')
        cursor, counts = saved['cursor'], saved['counts']
        if cursor >= total: raise ValueError('Completed fit must not be relaunched')
        model.load_state_dict(saved['model'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
    elif resume:
        raise ValueError('Missing recovery checkpoint')
    model.train()
    tick = time.monotonic(); completed = 0; pending = None
    for epoch in range(cursor//per_pass,passes):
        schedule = epoch_schedule(ordinary_count,corrective_count,batch_size,seed,epoch)
        for index,(ordinary,corrective) in enumerate(schedule):
            step = epoch*per_pass+index
            if step < cursor: continue
            if time.monotonic()-tick >= seconds_limit or (max_updates is not None and completed >= max_updates):
                if pending is not None: atomic_checkpoint(path,pending)
                return dict(status='stopped_at_checkpoint',cursor=cursor,total=total,counts=counts)
            optimizer.zero_grad(set_to_none=True)
            # Loading may use RNG; seed only after constructing each batch.
            ordinary_batch = get_batch('ordinary',ordinary)
            torch.manual_seed(seed+step*2)
            ordinary_loss = loss_function(model,ordinary_batch)
            if not torch.isfinite(ordinary_loss): raise ValueError('Nonfinite ordinary objective')
            ordinary_loss.backward()
            corrective_loss = None
            if arm.endswith('_rich') and corrective:
                corrective_batch = get_batch('corrective',corrective)
                torch.manual_seed(seed+step*2+1)
                corrective_loss = loss_function(model,corrective_batch)
                if not torch.isfinite(corrective_loss): raise ValueError('Nonfinite corrective objective')
                corrective_loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            cursor = step+1; completed += 1
            counts['ordinary'] += len(ordinary)
            if corrective_loss is not None: counts['corrective'] += len(corrective)
            pending = dict(spec=spec,cursor=cursor,counts=dict(counts),
                model=model.state_dict(),optimizer=optimizer.state_dict(),
                last=dict(ordinary=float(ordinary_loss.detach()),
                    corrective=None if corrective_loss is None else float(corrective_loss.detach()),
                    preclip_norm=float(norm)))
            if cursor % checkpoint_every == 0 or cursor % per_pass == 0 or cursor == total:
                atomic_checkpoint(path,pending)
    assert counts['ordinary'] == ordinary_count*passes
    assert counts['corrective'] == (corrective_count*passes if arm.endswith('_rich') else 0)
    return dict(status='complete_fixed_endpoint',cursor=cursor,total=total,counts=counts)
