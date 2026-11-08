"""Offline LLM-arm pilot: plain vs diagnostic proposals, scored at prediction level on the saved-frame bank.

Exploratory, exposed data, proxy target. Every attempt (valid or not) is logged; selection uses the
development partition only and evaluation numbers are reported for all attempts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lewam.models.lewam import build_model
from lewam.rich_supervision.provenance import file_sha256

from .checkpoints import apply_proposal, load_state_dict
from .llm_harness import ARMS, MODEL_ID, REASONING_EFFORT, build_prompt, propose
from .offline_specificity import (
    BUDGETS, CANDIDATE_SHA256, _eligible, _paired_ci, _score, _summarize_arm, ablation_controls, build_bank,
)


def _load(checkpoint: Path, config: Path, candidate_checkpoint: Path):
    from lewam.rich_supervision.spatial_residual import build_arm

    cfg = json.loads(config.read_text())
    frozen = build_model(cfg)
    frozen.load_state_dict(load_state_dict(checkpoint), strict=True)
    frozen.eval().requires_grad_(False)
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    candidate, _ = build_arm(cfg, source, mode="pooled", device="cpu")
    candidate.load_state_dict(torch.load(candidate_checkpoint, map_location="cpu", weights_only=False)["model"], strict=True)
    return cfg, frozen, candidate.native.eval().requires_grad_(False)


def _texts(bank: dict, ablation: dict) -> tuple[str, str]:
    dev_fail = (bank["partition"] == "development") & ~bank["frozen_success"]
    residual = (bank["candidate_action"] - bank["frozen_action"])[torch.as_tensor(dev_fail)]
    per_dim = residual.mean(dim=(0, 1)).tolist()
    spread = residual.std(dim=(0, 1)).tolist()
    failure = (
        "A visual robot policy for a Square nut-assembly task often fails. On development failure observations, "
        "the mean z-scored difference between an ordinary-continuation reference policy's action chunk and this "
        "network's chunk, per action dimension (7 dims, averaged over the 10-step chunk), is "
        f"{[round(v, 4) for v in per_dim]} with standard deviation {[round(v, 4) for v in spread]}. "
        "The reference did not demonstrate improved task success over the frozen policy; its predictions are a proxy, "
        "not verified correct actions. "
        "The output layer is action_out.1 (bias shape [7]); the action stream has 4 transformer blocks."
    )
    ranked = sorted(ablation, key=lambda c: -ablation[c]["zero_effect_development_failure_minus_success"])
    lines = [
        f"- {name}: zeroing its output changes actions {ablation[name]['zero_effect_development_failure_minus_success']:+.3f} "
        f"more (relative L2) on failure than on success observations (development partition)"
        for name in ranked
    ]
    diagnostic = ("Per-module ablation contrasts, largest first; effects are small and mostly comparable to a "
                  "random replacement control:\n" + "\n".join(lines))
    return failure, diagnostic


def run(checkpoint, config, candidate_checkpoint, panel, output: Path, *, attempts: int, per_group: int,
        seed: int, budget_name: str, codex_home: Path) -> dict:
    if file_sha256(candidate_checkpoint) != CANDIDATE_SHA256:
        raise ValueError("candidate checkpoint hash mismatch")
    records = json.loads((panel / "records.json").read_text())
    cfg, frozen, candidate = _load(checkpoint, config, candidate_checkpoint)
    bank = build_bank(frozen, candidate, cfg, records, panel, per_group, seed)
    ablation = ablation_controls(frozen, bank, seed)
    failure_text, diagnostic_text = _texts(bank, ablation)
    shapes = {name: list(p.shape) for name, p in _eligible(frozen).items()}
    budget = BUDGETS[budget_name]
    output.mkdir(parents=True, exist_ok=True)
    log = output / "attempts.jsonl"
    rows = []
    for arm in ARMS:
        prompt = build_prompt(arm, budget, shapes, failure_text, diagnostic_text if arm == "diagnostic" else None)
        for attempt in range(attempts):
            proposal = propose(arm, prompt, log, attempt=attempt, model_id=MODEL_ID,
                               reasoning_effort=REASONING_EFFORT, codex_home=codex_home)
            row = {"arm": arm, "attempt": attempt, "parsed": proposal is not None}
            if proposal is not None:
                path = output / "edited" / f"{arm}_{attempt}.pt"
                try:
                    manifest = apply_proposal(checkpoint, config, proposal, path, budget=budget)
                except ValueError as exc:
                    row.update(applied=False, rejection=str(exc))
                else:
                    model = build_model(cfg)
                    model.load_state_dict(load_state_dict(path), strict=True)
                    model.eval().requires_grad_(False)
                    score = _score(model, bank)
                    row.update(
                        applied=True, changed=manifest["changed_parameter_count"], delta_l2=manifest["delta_l2"],
                        development=_summarize_arm(score, bank, "development"),
                        evaluation=_summarize_arm(score, bank, "evaluation"),
                        evaluation_ci95=_paired_ci(score, bank, seed),
                    )
                    path.unlink()  # keep the manifest; checkpoints are reproducible from it
            rows.append(row)
    summary = {}
    for arm in ARMS:
        applied = [r for r in rows if r["arm"] == arm and r.get("applied")]
        best = max(applied, key=lambda r: r["development"]["specificity_gain_failure_minus_success"], default=None)
        summary[arm] = {
            "attempts": attempts, "parsed": sum(r["parsed"] for r in rows if r["arm"] == arm), "applied": len(applied),
            "selected_by_development": best,
        }
    result = {
        "schema_version": 1, "status": "complete", "model": MODEL_ID, "reasoning_effort": REASONING_EFFORT,
        "budget": budget_name, "attempts_per_arm": attempts, "seed": seed, "closed_loop": False,
        "interpretation": "exploratory offline pilot on exposed data with a proxy target; not a repair result",
        "checkpoint_sha256": file_sha256(checkpoint), "panel_records_sha256": file_sha256(panel / "records.json"),
        "summary": summary, "attempts_detail": rows,
    }
    with (output / "results.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "config", "candidate-checkpoint", "panel", "output", "codex-home"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument("--per-group", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--budget", choices=sorted(BUDGETS), default="small")
    a = parser.parse_args()
    result = run(a.checkpoint, a.config, a.candidate_checkpoint, a.panel, a.output, attempts=a.attempts,
                 per_group=a.per_group, seed=a.seed, budget_name=a.budget, codex_home=a.codex_home)
    print(json.dumps({arm: {k: v for k, v in s.items() if k != "selected_by_development"}
                      for arm, s in result["summary"].items()}, indent=2))


if __name__ == "__main__":
    main()
