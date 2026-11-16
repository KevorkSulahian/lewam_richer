"""Closed-form distillation of the original checkpoint's action velocity into the rich policy (dev only; local, $0).

No gradients and no optimizer: each candidate is one regularized least-squares solve on recorded dev decisions.

For every recorded replan of the acting rich policy we integrate the rich flow ODE from the recorded noise and, at each
of the 8 flow steps, compare the rich velocity with the original model's velocity at the same noisy actions and flow
time (original history latents from the lockstep shadow). Candidates (fixed in REGRESSION_REPAIR_PLAN.md):
  head: action_out.1.weight and .bias; keys = the head's LayerNorm output per action slot (+1 for the bias);
        values = v_orig - v_rich.
  down: blocks.3.mlp_action.3.weight restricted to the 256 hidden units with the largest key energy on the fit set
        (256 x 192 = 49,152 entries, under the 65,536 entry limit the LLM editors also face); keys = post-GELU hidden
        activations of the action slots; values = the minimum-norm residual change that moves the velocity to the
        original's under the head linearised at the current residual, divided by the AdaLN MLP gate.
  ridge lambda in {1e-3, 1e-2, 1e-1} x trace(K^T K) / dim.
Offline score on held-out dev starts: mean squared distance between the edited rich chunk and the original chunk
(each integrated along its own ODE from the same noise), relative to the unedited rich chunk's distance.

Usage (from lewam/, PYTHONPATH=.:experiments/weight_space_repair): fit_distill.py COLLECT_DIR[,DIR2] OUT_DIR FIT_LAST HOLD_LAST
  fit starts 0..FIT_LAST of every listed directory; held-out offline starts FIT_LAST+1..HOLD_LAST of the first one.
  Replay error is only meaningful for unedited-rich collections (edited rollouts are replayed with rich weights).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from collect_dev import sources  # noqa: E402

LAMBDAS = (1e-3, 1e-2, 1e-1)
TOP_UNITS = 256


def episodes(collect, first, last):
    """collect: one directory or several joined by commas (refresh refits use the union)."""
    for folder in str(collect).split(','):
        for i in range(first, last + 1):
            p = Path(folder) / f'{i:03d}' / 'replans.npz'
            if p.exists():
                with np.load(p) as d:
                    yield i, {k: d[k] for k in d.files}


class Taps:
    """Forward hooks on the rich model: head LN output, block-3 MLP hidden, block-3 action gate, final residual."""
    def __init__(self, model):
        self.m, self.d = model, {}
        n_act = model.num_actions_pred
        blk = model.blocks[-1]
        self.h = [
            model.action_out[0].register_forward_hook(lambda m, i, o: self.d.__setitem__('ln', o)),
            model.action_out[0].register_forward_hook(lambda m, i, o: self.d.__setitem__('r', i[0])),
            blk.mlp_action[3].register_forward_hook(lambda m, i, o: self.d.__setitem__('hid', i[0][:, -n_act:])),
            blk.ada_action.register_forward_hook(lambda m, i, o: self.d.__setitem__('gate', o.chunk(6, dim=-1)[5])),
        ]

    def close(self):
        for h in self.h:
            h.remove()


def velocity(model, z, pad, x, tau):
    B = z.shape[0]
    zero_clean = torch.zeros(B, model.n_clean_actions, model.action_raw_dim, device=z.device)
    zero_state = torch.zeros(B, model.n_state_tokens, model.z_dim, device=z.device)
    v, _ = model.forward_mot(z, pad, zero_clean, x, zero_state, tau, torch.ones(B, device=z.device))
    return v


def integrate(model, z, pad, noise):
    x = noise
    for i in range(model.n_flow_steps):
        tau = torch.full((z.shape[0],), i / model.n_flow_steps, device=z.device)
        x = x + velocity(model, z, pad, x, tau) / model.n_flow_steps
    return x


def batches(ep, size=128):
    n = len(ep['z'])
    for s in range(0, n, size):
        yield {k: torch.from_numpy(v[s:s + size]).cuda() for k, v in ep.items() if k != 'step'}


def head_pullback(model, r, e):
    """Minimum-norm residual change dr with J dr = e, J = W_head @ dLN/dr at r. r: (N,192), e: (N,7)."""
    ln = model.action_out[0]
    mu, var = r.mean(-1, keepdim=True), r.var(-1, unbiased=False, keepdim=True)
    sig = (var + ln.eps).sqrt()
    n = (r - mu) / sig
    d = r.shape[-1]
    A = model.action_out[1].weight * ln.weight  # (7,192): W diag(gamma)
    # J = A/sig (I - 11^T/d - n n^T/d)
    Aj = A[None] - A.sum(-1)[None, :, None] / d - (A[None] @ n[:, :, None]) * n[:, None, :] / d
    J = Aj / sig[:, :, None]
    JJt = J @ J.transpose(1, 2) + 1e-6 * torch.eye(J.shape[1], device=J.device)
    return (J.transpose(1, 2) @ torch.linalg.solve(JJt, e[:, :, None]))[..., 0]


def accumulate(rich, orig, collect, first, last):
    taps = Taps(rich)
    acc = dict(KhK=0, KhV=0, KdK=0, KdV=0, energy=0, rows=0, max_chunk_err=0.0)
    with torch.inference_mode():
        for _, ep in episodes(collect, first, last):
            for b in batches(ep):
                x = b['noise']
                for i in range(rich.n_flow_steps):
                    tau = torch.full((x.shape[0],), i / rich.n_flow_steps, device=x.device)
                    v_r = velocity(rich, b['z'], b['pad'], x, tau)
                    t = dict(taps.d)
                    v_o = velocity(orig, b['z_orig'], b['pad_orig'], x, tau)
                    e = (v_o - v_r).reshape(-1, 7).double()
                    ln = t['ln'].reshape(-1, t['ln'].shape[-1]).double()
                    kh = torch.cat([ln, torch.ones(len(ln), 1, device=ln.device, dtype=ln.dtype)], 1)
                    acc['KhK'] = acc['KhK'] + kh.T @ kh; acc['KhV'] = acc['KhV'] + kh.T @ e
                    r = t['r'].reshape(-1, t['r'].shape[-1]).double()
                    dr = head_pullback(rich, r.float(), e.float()).double()
                    gate = t['gate'][:, None, :].expand(-1, rich.num_actions_pred, -1).reshape(-1, r.shape[-1]).double()
                    safe = torch.where(gate >= 0, gate.clamp(min=1e-3), gate.clamp(max=-1e-3))  # avoid dividing by ~0 gates
                    target = dr / safe
                    hid = t['hid'].reshape(-1, t['hid'].shape[-1]).double()
                    acc['KdK'] = acc['KdK'] + hid.T @ hid; acc['KdV'] = acc['KdV'] + hid.T @ target
                    acc['energy'] = acc['energy'] + hid.square().sum(0)
                    acc['rows'] += len(e)
                    x = x + v_r / rich.n_flow_steps
                acc['max_chunk_err'] = max(acc['max_chunk_err'], float((x - b['chunk']).abs().max()))
    taps.close()
    return acc


def solve(KtK, KtV, lam_rel):
    dim = KtK.shape[0]
    lam = lam_rel * torch.trace(KtK) / dim
    return torch.linalg.solve(KtK + lam * torch.eye(dim, device=KtK.device, dtype=KtK.dtype), KtV)  # (dim, out)


def candidates(rich, acc):
    out = {}
    for lam in LAMBDAS:
        X = solve(acc['KhK'], acc['KhV'], lam)  # (193,7)
        out[f'head_l{lam:g}'] = {'action_out.1.weight': X[:-1].T.float(), 'action_out.1.bias': X[-1].float()}
        units = torch.argsort(acc['energy'], descending=True)[:TOP_UNITS]
        KdK = acc['KdK'][units][:, units]; KdV = acc['KdV'][units]
        Y = solve(KdK, KdV, lam)  # (256,192)
        delta = torch.zeros_like(rich.blocks[-1].mlp_action[3].weight, dtype=torch.float64)
        delta[:, units] = Y.T
        out[f'down_l{lam:g}'] = {f'blocks.{len(rich.blocks) - 1}.mlp_action.3.weight': delta.float()}
    return out


def apply(model, deltas, sign=1.0):
    sd = model.state_dict()
    with torch.no_grad():
        for k, d in deltas.items():
            sd[k].add_(sign * d.to(sd[k].device))


def offline_score(rich, orig, deltas, collect, first, last):
    num = den = 0.0
    with torch.inference_mode():
        for _, ep in episodes(collect, first, last):
            for b in batches(ep):
                c_o = integrate(orig, b['z_orig'], b['pad_orig'], b['noise'])
                c_r = integrate(rich, b['z'], b['pad'], b['noise'])
                apply(rich, deltas); c_e = integrate(rich, b['z'], b['pad'], b['noise']); apply(rich, deltas, -1.0)
                num += float((c_e - c_o).square().sum()); den += float((c_r - c_o).square().sum())
    return num / den


def main(collect, out, fit_last, hold_last):
    from weight_space_repair.native import configure
    from weight_space_repair.wsp_io import atomic_json
    from weight_space_repair.wsp_store import PatchLimits, WeightStore
    from lewam.models.lewam import build_model
    configure()
    torch.use_deterministic_algorithms(False)  # fitting only; rollouts stay deterministic
    contract, rich_spec, orig_spec = sources()
    cfg = json.loads(Path(contract['config']).read_text())

    def load(spec):
        store = WeightStore(spec['checkpoint'], expected_sha256=spec['checkpoint_sha256'], editable=contract['support'],
                            limits=PatchLimits(**contract['limits']))
        m = build_model(cfg).cuda().eval().requires_grad_(False)
        m.load_state_dict({k: store.load(k) for k in store.names}, strict=True)
        return m, store

    rich, _ = load(rich_spec); orig, _ = load(orig_spec)
    fit_last, hold_last = int(fit_last), int(hold_last)
    acc = accumulate(rich, orig, collect, 0, fit_last)
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    results = dict(fit_starts=[0, fit_last], heldout_starts=[fit_last + 1, hold_last], rows=acc['rows'],
                   replay_max_abs_chunk_error=acc['max_chunk_err'], candidates={})
    for name, deltas in candidates(rich, acc).items():
        score = offline_score(rich, orig, deltas, str(collect).split(',')[0], fit_last + 1, hold_last)
        store = WeightStore(rich_spec['checkpoint'], expected_sha256=rich_spec['checkpoint_sha256'],
                            editable=contract['support'], limits=PatchLimits(**contract['limits']))
        row = dict(heldout_relative_chunk_error=score)
        try:
            for k, d in deltas.items():
                base = store.load_original(k)
                store.save_edit(k, (base.double() + d.double().cpu()).to(base.dtype))
            row['stats'] = store.export(out / name)['stats']
            row['patch'] = str(out / name)
        except Exception as exc:  # e.g. limit violation: recorded, candidate dropped
            row['error'] = f'{type(exc).__name__}: {exc}'
        results['candidates'][name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != 'stats'}), flush=True)
    atomic_json(out / 'fit_results.json', results)


if __name__ == '__main__':
    main(*sys.argv[1:5])
