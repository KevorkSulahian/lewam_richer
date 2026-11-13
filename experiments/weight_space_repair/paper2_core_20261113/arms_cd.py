"""Arms C and D for Paper 2 (local GPU, zero paid). Recipe frozen by commit before any run.

C: action_out.1.bias mean-residual calibration. Per source, 3 replicas, each on a disjoint
   third of the ordinary TRAIN demonstration episodes (FIT cache), 512 windows, fixed noise.
D: gradient adaptation of the same 36-tensor E/F support only. Native flow-matching action
   loss (world/regularization weights 0) + 1.0 x action-flow preservation to the frozen source
   on a disjoint anchor episode set. AdamW (wd 0), 500 steps, batch 64, clip 1.0, constant LR.
   Per source, 3 seeds x LR {1e-5, 3e-5, 1e-4}; per seed the LR with the lowest held-out
   action loss (512 fixed windows on held-out episodes) is selected. No rollout outcome is used.
Episode split (sorted ordinary episode ids, index mod 5): 0-2 fit, 3 anchor, 4 held-out.
C thirds: index mod 3 over the same sorted ids.

Usage (from lewam/): arms_cd.py OUTPUT_DIR
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lewam.models.module import SIGReg
from lewam.rich_supervision.history_pilot_cache import CachedPilotData
from lewam.rich_supervision.rss_training import freeze_running_statistics
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.native import configure
from weight_space_repair.retrain import make_models, preservation
from weight_space_repair.wsp_io import atomic_json
from weight_space_repair.wsp_store import PatchLimits, WeightStore

HERE = Path(__file__).resolve().parent
ART = HERE.parents[2].parent / 'artifacts/research_v2'
CACHE = ART / 'history_pilot_fit_cache_v1'
LRS = (1e-5, 3e-5, 1e-4)
STEPS, BATCH, WINDOWS = 500, 64, 512
if os.environ.get('ARMS_CD_SMOKE'):  # plumbing check only; output must go to scratch, never used as an arm
    STEPS, WINDOWS, LRS = 3, 64, LRS[:1]
NATIVE_ONLY = dict(action=1., world=0., regularization=0.)


def splits(data):
    rows = data.rows['ordinary']
    episodes = sorted({case for case, _ in rows})
    rank = {e: i for i, e in enumerate(episodes)}
    pick = lambda f: [i for i, (case, _) in enumerate(rows) if f(rank[case])]
    return dict(fit=pick(lambda k: k % 5 < 3), anchor=pick(lambda k: k % 5 == 3), heldout=pick(lambda k: k % 5 == 4),
                thirds=[pick(lambda k, r=r: k % 3 == r) for r in range(3)], episodes=len(episodes))


def fixed(indices, n, seed):
    return sorted(np.random.default_rng(seed).choice(indices, size=min(n, len(indices)), replace=False).tolist())


@torch.no_grad()
def residual_mean(model, data, indices):
    """Mean of (target - prediction) per action dimension over valid chunk steps, fixed noise."""
    total, count = torch.zeros(7, device='cuda'), torch.zeros(7, device='cuda')
    model.eval()
    for k in range(0, len(indices), BATCH):
        batch = data('ordinary', indices[k:k + BATCH])
        gen = torch.Generator(device='cuda').manual_seed(20261113 + k)
        noise = torch.randn(batch['actions'].shape, generator=gen, device='cuda')
        pred = model.predict_actions(batch['images'], batch['history_pad'], action_noise=noise)
        valid = batch['action_valid'].float()[..., None]
        total += ((batch['actions'].float() - pred) * valid).sum((0, 1))
        count += valid.sum((0, 1)).expand(7)
    return (total / count).cpu()


@torch.no_grad()
def heldout_loss(model, data, indices, sigreg):
    model.eval()
    values = []
    for k in range(0, len(indices), BATCH):
        torch.manual_seed(777 + k)
        _, terms = model.loss_terms(data('ordinary', indices[k:k + BATCH]), sigreg=sigreg, weights=NATIVE_ONLY)
        values.append(float(terms['action']))
    return float(np.mean(values))


def store_for(spec, support, limits):
    return WeightStore(Path(spec['checkpoint']), expected_sha256=spec['checkpoint_sha256'], editable=support,
                       limits=PatchLimits(**limits))


def run_c(spec, support, limits, data, s, out):
    rows = []
    for r in range(3):
        model, _, _ = make_models(data.cfg, spec['checkpoint'])
        mean = residual_mean(model, data, fixed(s['thirds'][r], WINDOWS, 100 + r))
        store = store_for(spec, support, limits)
        bias = store.load_original('action_out.1.bias')
        store.save_edit('action_out.1.bias', (bias.double() + mean.double()).to(bias.dtype))
        manifest = store.export(out / f'C_r{r}')
        rows.append(dict(replica=r, residual_mean=mean.tolist(), stats=manifest['stats']))
        del model
    return rows


def run_d(spec, support, data, s, out, sigreg):
    d_limits = dict(max_changed_parameters=1778119, max_fraction=1.0, max_abs_delta=5.0, max_l2_delta=53.0)
    heldout = fixed(s['heldout'], WINDOWS, 5)
    rows = []
    for seed in range(3):
        candidates = []
        for lr in LRS:
            model, teacher, source = make_models(data.cfg, spec['checkpoint'])
            named = dict(model.native.named_parameters())
            for p in model.parameters():
                p.requires_grad_(False)
            trainable = [named[n] for n in support]
            for p in trainable:
                p.requires_grad_(True)
            optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
            rng = np.random.default_rng(1000 * seed + 7)
            before = heldout_loss(model, data, heldout, sigreg)
            started = time.monotonic()
            for step in range(STEPS):
                model.train(); freeze_running_statistics(model); optimizer.zero_grad(set_to_none=True)
                batch = data('ordinary', sorted(rng.choice(s['fit'], BATCH, replace=False).tolist()))
                torch.manual_seed(seed * 100000 + step)
                loss, terms = model.loss_terms(batch, sigreg=sigreg, weights=NATIVE_ONLY)
                anchor = preservation(model, teacher, data('ordinary', sorted(rng.choice(s['anchor'], BATCH, replace=False).tolist())))
                (loss + 1.0 * anchor).backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
            after = heldout_loss(model, data, heldout, sigreg)
            state = {n: named[n].detach().cpu().clone() for n in support}
            candidates.append(dict(lr=lr, heldout_before=before, heldout_after=after, seconds=time.monotonic() - started,
                                   state=state))
            print(json.dumps(dict(arm='D', source=spec['source'], seed=seed, lr=lr, heldout_before=before,
                                  heldout_after=after)), flush=True)
            del model, teacher
            torch.cuda.empty_cache()
        best = min(candidates, key=lambda c: c['heldout_after'])
        store = store_for(spec, support, d_limits)
        try:
            for n, t in best['state'].items():
                store.save_edit(n, t)
            manifest = store.export(out / f'D_s{seed}')
            status = 'exported'
        except ValueError as exc:
            manifest, status = None, f'not exportable within D limits: {exc}'
        rows.append(dict(seed=seed, selected_lr=best['lr'], status=status, d_limits=d_limits,
                         candidates=[{k: v for k, v in c.items() if k != 'state'} for c in candidates],
                         stats=manifest and manifest['stats']))
    return rows


def main(out):
    configure()
    torch.use_deterministic_algorithms(False)  # training kernels; evaluation stays deterministic
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    setup = json.loads((HERE / 'rendered_prompts/SETUP.json').read_text())
    cfg = json.loads(Path(setup['config']).read_text())
    data = CachedPilotData(CACHE, cfg)
    s = splits(data)
    sigreg = SIGReg().cuda()
    atomic_json(out / 'intent.json', dict(script_sha256=sha256_file(__file__), splits={k: len(v) for k, v in s.items()
        if k != 'thirds' and k != 'episodes'}, thirds=[len(t) for t in s['thirds']], episodes=s['episodes'], paid_usd=0))
    result = {}
    for source in ('original', 'rich'):
        spec = dict(setup['sessions'][f'{source}_E'], source=source)
        result[source] = dict(C=run_c(spec, setup['support'], setup['limits'], data, s, out / source))
        atomic_json(out / 'results.json', result)
        result[source]['D'] = run_d(spec, setup['support'], data, s, out / source, sigreg)
        atomic_json(out / 'results.json', result)
    atomic_json(out / 'completion.json', dict(status='complete', results_sha256=sha256_file(out / 'results.json')))


if __name__ == '__main__':
    main(sys.argv[1])
