"""New FIT-only rich continuation, never a recreation of historical checkpoint bytes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from lewam.models.lewam import build_model
from lewam.models.module import SIGReg
from lewam.rich_supervision.history_pilot import epoch_schedule, population
from lewam.rich_supervision.history_pilot_cache import CachedPilotData
from lewam.rich_supervision.history_pilot_runner import atomic_checkpoint
from lewam.rich_supervision.provenance import atomic_json
from lewam.rich_supervision.research_models import ResearchLeWAM
from lewam.rich_supervision.research_program import resolve_config
from lewam.rich_supervision.rss_training import freeze_running_statistics, bn_state
from lewam.rich_supervision.reproducibility import state_hash
from .checkpoints import load_state_dict, sha256_file
from .native import configure


def audit(c):
    if c["paid_cap_usd"] != 0 or c["passes"] != 5 or c["maximum_seconds"] > 3600:
        raise ValueError("only the fixed five-pass local training scope is supported")
    for path, expected in c["hashes"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"training input/source hash mismatch: {path}")
    root = Path(c["cache"])
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["inventory"] != json.loads(Path(c["inventory"]).read_text()):
        raise ValueError("cache inventory differs from independently verified training inventory")
    split = json.loads(Path(c["information_contract"]).read_text())["split"]["partitions"]
    fit = set(split["fit"])
    if fit & (set(split["development"]) | set(split["audit"])):
        raise ValueError("FIT/held-out partition overlap")
    cfg = json.loads(Path(c["config"]).read_text())
    if manifest["status"] != "complete_fit_cache" or manifest["config"] != cfg:
        raise ValueError("cache/config mismatch")
    counts = dict(ordinary=0, corrective=0)
    checks = json.loads(Path(c["trace_checks"]).read_text())
    source_checks = {(r["takeover_id"], r["arm"]): r for r in checks}
    for row in manifest["inventory"]:
        if row["episode_id"] not in fit:
            raise ValueError("held-out episode in training inventory")
        case = row.get("case_id", row["episode_id"])
        for name, expected in manifest["shards"][case]["files"].items():
            if sha256_file(root / case / name) != expected:
                raise ValueError(f"FIT shard corrupted: {case}/{name}")
        if row["source"] == "corrective":
            if row["first_start"] != int(case.split("_t")[1].split("_")[0]):
                raise ValueError("learner-prefix target")
            raw = Path(c["raw_corrections"]) / (case + ".npz")
            if sha256_file(raw) != row["trace_sha256"]:
                raise ValueError("corrective source trace identity mismatch")
            if not row["joint_success"]:
                continue  # Explicitly excluded by the new joint-success-only contract.
            if any(not source_checks[(case, arm)]["strict_completion"] for arm in ("reset", "progress")):
                raise ValueError("joint-success metadata disagrees with native qualification receipt")
            if source_checks[(case, "progress")]["trace_sha256"] != row["trace_sha256"]:
                raise ValueError("joint-success progress receipt hash mismatch")
        counts[row["source"]] += row["starts"]
    if counts != c["rows"]:
        raise ValueError("FIT population differs from fixed contract")
    return cfg, manifest


def preservation(model, teacher, batch):
    """Deterministic deployment-mode action-flow velocity matching on ordinary FIT only."""
    current = model.native
    prior = model.training; model.eval()
    try:
        z = model.encode_history(batch["images"], batch["history_pad"])
        with torch.no_grad():
            images = batch["images"].flatten(0, 2)
            reference = teacher.encode(images).reshape_as(z)
        target = batch["actions"].float(); n = len(target)
        noise = torch.randn_like(target)
        tau = current._sample_flow_time(n, current.flow_alpha_act, target.device)
        noisy = torch.lerp(noise, target, tau[:, None, None])
        clean = torch.zeros(n, current.n_clean_actions, 7, device=target.device)
        states = torch.zeros(n, current.n_state_tokens, current.z_dim, device=target.device)
        args = (batch["history_pad"], clean, noisy, states, tau, torch.ones(n, device=target.device))
        prediction, _ = current.forward_mot(z, *args)
        with torch.no_grad():
            baseline, _ = teacher.forward_mot(reference, *args)
        return current._masked_mse(prediction, baseline, batch["action_valid"])
    finally:
        model.train(prior); freeze_running_statistics(model)


def make_models(cfg, checkpoint):
    source = load_state_dict(checkpoint)
    model = ResearchLeWAM(resolve_config(cfg, {"id": "paper2_new_rich_fit"})).cuda()
    model.native.load_state_dict(source, strict=True); model.native.encoder.crop_size = None
    teacher = build_model(cfg).cuda().eval().requires_grad_(False)
    teacher.load_state_dict(source, strict=True); teacher.encoder.crop_size = None
    freeze_running_statistics(model)
    return model, teacher, source


def backward(model, teacher, sigreg, data, ordinary, corrective, seed, weight):
    model.train(); freeze_running_statistics(model); model.zero_grad(set_to_none=True)
    batch = data("ordinary", ordinary)
    torch.manual_seed(seed)
    loss, _ = model.loss_terms(batch, sigreg=sigreg)
    value = float(loss.detach()); loss.backward()
    torch.manual_seed(seed+1)
    anchor = preservation(model, teacher, batch)
    preserved = float(anchor.detach()); (weight*anchor).backward()
    other = None
    if corrective:
        torch.manual_seed(seed+2)
        correction, _ = model.loss_terms(data("corrective", corrective), sigreg=sigreg)
        other = float(correction.detach()); correction.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if not np.isfinite([value, preserved, float(norm), other if other is not None else 0]).all():
        raise ValueError("nonfinite new-rich objective/gradient")
    return dict(ordinary=value, corrective=other, preservation=preserved, preclip_norm=float(norm))


def train(contract_path):
    c = json.loads(Path(contract_path).read_text())
    cfg, manifest = audit(c)
    output = Path(c["output"]); output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "intent.json", dict(contract=c, contract_sha256=sha256_file(contract_path),
        identity="NEW Paper2 FIT-rich s7 p5; not historical D_s7_w5", paid_usd=0))
    for path in c["source_files"]:
        dest = output / "source" / Path(path).relative_to(Path(c["repository"]))
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, dest)
    data = CachedPilotData(c["cache"], cfg)
    data.inventory = [r for r in data.inventory if r["source"] == "ordinary" or r["joint_success"]]
    data.rows = {s: population(data.inventory, s) for s in ("ordinary", "corrective")}
    if {s: len(rows) for s, rows in data.rows.items()} != c["rows"]:
        raise ValueError("filtered training population differs from contract")
    model, teacher, source = make_models(cfg, c["checkpoint"])
    bn_hash = state_hash(bn_state(model.native)); sigreg = SIGReg().cuda()
    started = time.monotonic(); cursor = 0; history = []; ledger = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], weight_decay=1e-4)
    counts = {s: np.zeros(n, np.int16) for s, n in c["rows"].items()}
    steps = math.ceil(c["rows"]["ordinary"] / c["batch_size"])
    def save():
        atomic_checkpoint(output / "latest.pt", dict(model=model.native.state_dict(), optimizer=optimizer.state_dict(),
            cursor=cursor, counts=counts, history=history, ledger=ledger,
            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
            contract_sha256=sha256_file(contract_path)))
    try:
        # Two warmups and two zero-update timing profiles, then restore source state.
        torch.cuda.reset_peak_memory_stats(); timings = []
        for i in range(4):
            tick = time.monotonic()
            result = backward(model, teacher, sigreg, data, list(range(c["batch_size"])),
                list(range(c["batch_size"])), c["seed"]+i, c["preservation_weight"])
            torch.cuda.synchronize(); timings.append(time.monotonic()-tick)
            if result["preservation"] > 1e-10:
                raise ValueError("preservation is nonzero at identical source weights")
        if any(p.grad is not None for p in teacher.parameters()):
            raise ValueError("teacher received gradients")
        if state_hash(bn_state(model.native)) != bn_hash:
            raise ValueError("source BN running statistics changed in preflight")
        peak = torch.cuda.max_memory_allocated()
        model.native.load_state_dict(source, strict=True); model.zero_grad(set_to_none=True)
        estimate = max(timings[-2:])*steps*c["passes"]*1.25
        atomic_json(output / "preflight.json", dict(status="passed", optimizer_updates=0,
            preservation_zero_at_source=True, teacher_gradients_absent=True, bn_exact=True,
            profile_seconds=timings, projected_training_seconds=estimate, peak_gpu_bytes=peak))
        if estimate > c["maximum_seconds"]:
            raise TimeoutError("profile exceeds fixed training runtime; no updates started")
        for epoch in range(c["passes"]):
            before = {s: x.copy() for s, x in counts.items()}; metrics = []
            for j, (ordinary, corrective) in enumerate(epoch_schedule(c["rows"]["ordinary"],
                    c["rows"]["corrective"], c["batch_size"], c["seed"], epoch)):
                if time.monotonic()-started > c["maximum_seconds"]:
                    save(); raise TimeoutError("training cap reached; partial weights preserved")
                rate = c["learning_rate"]*min(1., (cursor+1)/(2*steps))
                optimizer.param_groups[0]["lr"] = rate
                result = backward(model, teacher, sigreg, data, ordinary, corrective,
                    c["seed"]+cursor*3, c["preservation_weight"])
                optimizer.step(); cursor += 1
                counts["ordinary"][ordinary] += 1; counts["corrective"][corrective] += 1
                metrics.append(result); ledger.append(dict(update=cursor, pass_number=epoch+1,
                    ordinary_indices=ordinary, corrective_indices=corrective))
                if cursor % 50 == 0:
                    save(); atomic_json(output / "status.json", dict(stage="training", updates=cursor,
                        total_updates=steps*c["passes"], active_pass=epoch+1, seconds=time.monotonic()-started))
                    print(json.dumps(dict(update=cursor, active_pass=epoch+1, **result)), flush=True)
            for s in counts:
                if not np.all(counts[s]-before[s] == 1) or not np.all(counts[s] == epoch+1):
                    raise ValueError("incomplete or repeated source row within a pass")
            if state_hash(bn_state(model.native)) != bn_hash:
                raise ValueError("source BN statistics drifted")
            history.append(dict(pass_number=epoch+1, updates=cursor,
                ordinary_loss=float(np.mean([r["ordinary"] for r in metrics])),
                corrective_loss=float(np.mean([r["corrective"] for r in metrics if r["corrective"] is not None])),
                preservation_loss=float(np.mean([r["preservation"] for r in metrics]))))
            save(); atomic_json(output / "history.json", history)
        atomic_checkpoint(output / "lewam_pass5.pt", model.native.state_dict())
        copied = build_model(cfg).cpu(); copied.load_state_dict(load_state_dict(output / "lewam_pass5.pt"), strict=True)
        if any(not torch.equal(v.cpu(), copied.state_dict()[k]) for k,v in model.native.state_dict().items()):
            raise ValueError("final native strict reload differs")
        if sha256_file(c["checkpoint"]) != c["hashes"][c["checkpoint"]]:
            raise ValueError("original checkpoint bytes changed")
        result = dict(status="complete", identity="paper2_new_fit_rich_s7_p5", passes=5, updates=cursor,
            source_checkpoint_sha256=c["hashes"][c["checkpoint"]],
            checkpoint_sha256=sha256_file(output / "lewam_pass5.pt"),
            contract_sha256=sha256_file(contract_path), bn_running_statistics_exact=True,
            native_reload_exact=True, counts={s: dict(minimum=int(x.min()), maximum=int(x.max()), presentations=int(x.sum())) for s,x in counts.items()},
            seconds=time.monotonic()-started, paid_usd=0, simulator_actions=0, llm_calls=0,
            historical_checkpoint_reproduced=False)
        atomic_json(output / "completion.json", result); atomic_json(output / "status.json", result)
        return result
    except BaseException as exc:
        if cursor: save()
        atomic_json(output / "failure.json", dict(status="incomplete", updates=cursor, error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        data.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--execute-local", action="store_true", required=True)
    a=p.parse_args(); configure(); print(json.dumps(train(a.contract), indent=2))
