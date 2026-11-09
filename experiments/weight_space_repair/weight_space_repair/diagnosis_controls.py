"""New fixed-noise random controls for pilot hypotheses; reuse saved zero effects."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from lewam.models.lewam import build_model
from lewam.rich_supervision.provenance import atomic_json
from .checkpoints import load_state_dict, sha256_file
from .llm_ready import encode_history
from .native import configure
from .offline_specificity import _cluster_bootstrap


def random_prediction(model, path, z, pad, noise, seed):
    """Match each sample's whole module-output norm, independently at each flow call."""
    generator = torch.Generator(device=z.device).manual_seed(seed)

    def hook(_module, _inputs, output):
        random = torch.randn(output.shape, dtype=output.dtype, device=output.device, generator=generator)
        dims = tuple(range(1, output.ndim))
        return random * (output.norm(dim=dims, keepdim=True)
                         / random.norm(dim=dims, keepdim=True).clamp_min(1e-12))

    handle = dict(model.named_modules())[path].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            return model.predict_actions(z, pad, action_noise=noise)
    finally:
        handle.remove()


def summarize(rows, direction):
    cases = sorted({r["case_index"] for r in rows})
    by = []
    for case in cases:
        group = [r for r in rows if r["case_index"] == case]
        by.append(dict(case_index=case, success=group[0]["success"],
                       zero=float(np.mean([r["zero"] for r in group])),
                       random=float(np.mean([np.mean(r["random"]) for r in group]))))
    fail = np.array([not r["success"] for r in by])
    zero = np.array([r["zero"] for r in by]); random = np.array([r["random"] for r in by])
    difference = zero-random
    ids = np.array(cases)
    ci = _cluster_bootstrap(difference[fail], ids[fail], difference[~fail], ids[~fail], 20261108)
    contrast = lambda a: float(a[fail].mean()-a[~fail].mean())
    resolved = ci[0] > 0 or ci[1] < 0
    observed = "positive" if ci[0] > 0 else "negative" if ci[1] < 0 else "unresolved"
    verdict = "no directional claim" if direction == "uncertain" else (
        "unresolved" if not resolved else "direction agrees" if direction == observed else "direction contradicted")
    return dict(cases=by, failure_cases=int(fail.sum()), success_cases=int((~fail).sum()),
        zero_failure_minus_success=contrast(zero), random_failure_minus_success=contrast(random),
        difference_of_contrasts=contrast(difference), ci95_case_bootstrap=ci,
        llm_prediction=direction, descriptive_direction_check=verdict,
        limitation="Same exposed discovery cases; selection on seen zero effects; CI is descriptive, not confirmatory. "
                   "Random replacement is an off-manifold sensitivity control, not a corrective intervention.")


def run(pilot, config, original_checkpoint, rich_checkpoint, original_run, rich_run):
    configure(); started = time.monotonic()
    if (pilot/"controls_started.json").exists():
        raise ValueError("controls already started; inspect retained results, never repeat")
    intent = json.loads((pilot/"intent.json").read_text())
    source = Path(intent["source_root"])
    if sha256_file(source/"evidence.json") != intent["evidence_sha256"]:
        raise ValueError("changed evidence")
    evidence = json.loads((source/"evidence.json").read_text())
    identities = json.loads((source/"model_identity_key.json").read_text())
    cfg = json.loads(config.read_text())
    recovery = json.loads((pilot/"exploratory_replies.json").read_text())
    for label, digest in recovery["receipt_hashes"].items():
        if sha256_file(pilot/f"{label}_result.json") != digest:
            raise ValueError("strict result changed after recovery")
    scope = [dict(label=r["label"], valid=r["valid"],
                  hypotheses=r["diagnosis"]["hypotheses"]) for r in recovery["results"]]
    atomic_json(pilot/"controls_started.json", dict(scope=scope, seed=20261108, draws=3,
        interpretation="exploratory follow-up of strict-invalid calls; no rerun or promotion",
        recovery_sha256=sha256_file(pilot/"exploratory_replies.json"),
        config_sha256=sha256_file(config), result_hashes={s["label"]:sha256_file(pilot/f"{s['label']}_result.json") for s in scope}))
    summaries = []; observations = []; exact = 0
    for selected, identity, checkpoint, root in zip(scope, ("original", "rich"),
            (original_checkpoint, rich_checkpoint), (original_run, rich_run)):
        if sha256_file(checkpoint) != identities[identity]["checkpoint_sha256"]:
            raise ValueError("checkpoint identity mismatch")
        hypotheses = selected["hypotheses"]
        if not selected["valid"] or not hypotheses:
            continue
        model = build_model(cfg).cuda().eval().requires_grad_(False)
        model.load_state_dict(load_state_dict(checkpoint), strict=True)
        own = evidence["models"][identity]
        sampled = [o for o in own["observations"] if o["trajectory_slot"] == own["self_trajectory_slot"]]
        diagnostics = {(d["case_index"], d["step"]): d for d in own["diagnostics"]
                       if d["trajectory_slot"] == own["self_trajectory_slot"]}
        for obs in sampled:
            trace_path = root/"episodes"/f"{obs['case_index']:03d}"/"trace.npz"
            if sha256_file(trace_path) != obs["input_trace_sha256"]:
                raise ValueError("trace identity mismatch")
            with np.load(trace_path) as trace:
                z, pad = encode_history(model, trace["rgb"], obs["step"], cfg)
                i = int(np.flatnonzero(trace["replan_step"] == obs["step"])[0])
                noise = torch.from_numpy(trace["noise"][i:i+1]).cuda()
            with torch.inference_mode():
                baseline = model.predict_actions(z, pad, action_noise=noise)
            if not np.array_equal(baseline.cpu().numpy(), np.asarray(obs["action_chunk"], dtype=np.float32)):
                raise ValueError("saved baseline prediction does not reproduce exactly")
            exact += 1
            diag = diagnostics[(obs["case_index"], obs["step"])]
            if not diag["state_out_negative_control"]["effect"]["exact"]:
                raise ValueError("saved negative control was not exact")
            for h in hypotheses:
                effects = []
                for draw in range(3):
                    # Same seed schedule across models/components supplies matched random draws.
                    seed = 20261108+obs["case_index"]*100000+obs["step"]*10+draw
                    prediction = random_prediction(model, h["component"], z, pad, noise, seed)
                    effects.append((prediction-baseline).norm().item()/max(baseline.norm().item(), torch.finfo(torch.float32).tiny))
                observations.append(dict(label=selected["label"], component=h["component"],
                    case_index=obs["case_index"], step=obs["step"], success=obs["trajectory_outcome"],
                    zero=diag["zero_ablation_effects"][h["component"]]["relative_l2"], random=effects))
        for h in hypotheses:
            rows = [r for r in observations if r["label"] == selected["label"] and r["component"] == h["component"]]
            result = dict(label=selected["label"], identity=identity, component=h["component"], claim=h["claim"],
                **summarize(rows, h["predicted_zero_minus_random_failure_contrast"]))
            summaries.append(result)
            atomic_json(pilot/f"controls_{selected['label']}_{h['component']}.json", result)
        if sha256_file(checkpoint) != identities[identity]["checkpoint_sha256"]:
            raise ValueError("source checkpoint changed")
        del model; torch.cuda.empty_cache()
    atomic_json(pilot/"control_observations.json", observations)
    result = dict(status="complete", seconds=time.monotonic()-started, summaries=summaries,
        exact_saved_predictions=exact, random_forward_predictions=len(observations)*3,
        zero_effects_reused=len(observations), simulator_actions=0, optimizer_updates=0, weight_edits=0,
        causal_repair_demonstrated=False)
    atomic_json(pilot/"controls_completion.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "summaries"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("pilot", "config", "original_checkpoint", "rich_checkpoint", "original_run", "rich_run"):
        parser.add_argument("--"+name.replace("_", "-"), type=Path, required=True)
    run(**vars(parser.parse_args()))
