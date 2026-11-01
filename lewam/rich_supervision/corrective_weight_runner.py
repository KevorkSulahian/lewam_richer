"""Versioned corrective-weight runner derived from the frozen local runner. Importing this module starts no work.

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
    import tempfile
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='wb',dir=path.parent,prefix=path.name+'.',suffix='.partial',delete=False) as handle:
        temporary = Path(handle.name)
        torch.save(value, handle); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def run_arm(*args, **kwargs):
    """Hold an exclusive local lock for the entire fit/resume operation."""
    import fcntl
    path=Path(kwargs['output']);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(path.suffix+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run_arm(*args,**kwargs)


def _run_arm(model, optimizer, get_batch, loss_function, *, arm, identity, output,
            ordinary_count, corrective_count, passes=10, batch_size=4, seed=7,
            seconds_limit=3600, max_updates=None, resume=False, checkpoint_every=100, corrective_weight=1.0):
    """Train to a fixed endpoint; checkpoint periodically and at every pass/stop.

    get_batch(source, indices) must preserve schedule order. Loss is the ordinary
    native objective plus a unit-weight corrective native objective when present.
    Ordinary RNG is reset independently of the corrective forward in every arm.
    max_updates exists for interruption/recovery engineering tests only.
    A crash may discard fewer than checkpoint_every uncommitted updates; recovery
    replays from the saved cursor. Data preprocessing must be deterministic.
    """
    if not isinstance(corrective_weight,(int,float)) or not 0 <= corrective_weight <= 1:
        raise ValueError('Corrective weight must be finite and in [0,1]')
    if (arm not in ARMS or type(passes) is not int or passes <= 0
            or seconds_limit <= 0 or type(checkpoint_every) is not int or checkpoint_every <= 0):
        raise ValueError('Invalid fixed run contract')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(identity=identity,arm=arm,ordinary_count=ordinary_count,
        corrective_count=corrective_count,passes=passes,batch_size=batch_size,seed=seed,
        checkpoint_every=checkpoint_every,corrective_weight=corrective_weight)
    per_pass = len(epoch_schedule(ordinary_count,corrective_count,batch_size,seed,0))
    total = passes*per_pass
    cursor, counts, metrics = 0, dict(ordinary=0,corrective=0), []
    if path.exists():
        if not resume: raise ValueError('Existing run requires explicit resume')
        saved = torch.load(path,map_location='cpu',weights_only=False)
        if saved['spec'] != spec: raise ValueError('Resume contract mismatch')
        cursor, counts = saved['cursor'], saved['counts']
        metrics = saved['metrics']
        if cursor >= total: raise ValueError('Completed fit must not be relaunched')
        if type(cursor) is not int or cursor < 0 or len(metrics)!=cursor:
            raise ValueError('Invalid recovery cursor/metric ledger')
        expected=dict(ordinary=0,corrective=0)
        for e in range(cursor//per_pass+1):
            for i,(ordinary,corrective) in enumerate(epoch_schedule(ordinary_count,corrective_count,batch_size,seed,e)):
                if e*per_pass+i>=cursor:break
                expected['ordinary']+=len(ordinary)
                if arm.endswith('_rich'):expected['corrective']+=len(corrective)
        if counts!=expected or [row['update'] for row in metrics]!=list(range(1,cursor+1)):
            raise ValueError('Recovery coverage ledger mismatch')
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
                (corrective_weight * corrective_loss).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            cursor = step+1; completed += 1
            counts['ordinary'] += len(ordinary)
            if corrective_loss is not None: counts['corrective'] += len(corrective)
            metrics.append(dict(update=cursor,ordinary=float(ordinary_loss.detach()),
                corrective=None if corrective_loss is None else float(corrective_loss.detach()),
                preclip_norm=float(norm),ordinary_examples=len(ordinary),
                corrective_examples=len(corrective) if corrective_loss is not None else 0))
            pending = dict(spec=spec,cursor=cursor,counts=dict(counts),
                model=model.state_dict(),optimizer=optimizer.state_dict(),
                metrics=metrics)
            if cursor % checkpoint_every == 0 or cursor % per_pass == 0 or cursor == total:
                atomic_checkpoint(path,pending)
    assert counts['ordinary'] == ordinary_count*passes
    assert counts['corrective'] == (corrective_count*passes if arm.endswith('_rich') else 0)
    return dict(status='complete_fixed_endpoint',cursor=cursor,total=total,counts=counts)
