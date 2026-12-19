"""Standalone CLI runner for a single audited LeWAM evaluation configuration.

Example:
  MUJOCO_GL=egl python -m experiments.world_model_audit.run_eval \
      --task pusht --policy lewam-pusht --audit-mode grad --seed 42 \
      --grad-steps 5 --grad-tr 0.01 --output results/pusht/grad_s5_tr0.01_seed42.json
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.world_model_audit.benchmarks import BENCHMARKS  # noqa: E402
from experiments.world_model_audit.planners import AuditedLeWAMPlanner, VALID_AUDIT_MODES  # noqa: E402
from experiments.world_model_audit.stream_dissection import perturb_stream_copy  # noqa: E402


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_eval_config(task: str, overrides: dict[str, Any] | None = None):
    cfg_dir = REPO_ROOT / "configs" / "eval"
    base_cfg = OmegaConf.load(cfg_dir / "base.yaml")
    task_cfg = OmegaConf.load(cfg_dir / f"{task}.yaml")
    cfg = OmegaConf.merge(base_cfg, task_cfg)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    return cfg


def extract_episode_successes(metrics: dict[str, Any], num_eval: int) -> list[bool]:
    if "episode_successes" in metrics:
        arr = np.asarray(metrics["episode_successes"]).reshape(-1)
        if len(arr) == num_eval:
            return [bool(x) for x in arr.tolist()]
    if "successes" in metrics:
        arr = np.asarray(metrics["successes"]).reshape(-1)
        if len(arr) == num_eval:
            return [bool(x) for x in arr.tolist()]
    raise ValueError(f"Could not extract {num_eval} episode successes from metrics keys={list(metrics.keys())}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one audited LeWAM evaluation configuration.")
    p.add_argument("--task", required=True, choices=sorted(BENCHMARKS.keys()))
    p.add_argument("--policy", required=True, help="Checkpoint dir name under $STABLEWM_HOME/checkpoints")
    p.add_argument("--seq-which", default="best", choices=("best", "latest"))
    p.add_argument("--audit-mode", required=True, choices=VALID_AUDIT_MODES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-eval", type=int, default=50)
    p.add_argument("--env-chunk-size", type=int, default=0, help="Max parallel envs per batch (0=auto by RAM)")
    p.add_argument("--long-horizon", action="store_true", help="Use pre-registered long-horizon offset & budget")
    p.add_argument("--goal-offset-steps", type=int, default=None)
    p.add_argument("--eval-budget", type=int, default=None)
    p.add_argument("--num-proposals", type=int, default=32)
    p.add_argument("--grad-steps", type=int, default=5)
    p.add_argument("--grad-tr", type=float, default=0.01)
    p.add_argument("--grad-lr", type=float, default=0.05)
    p.add_argument("--grad-all-k", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cem-iters", type=int, default=3)
    p.add_argument("--cem-elites", type=int, default=6)
    p.add_argument("--cem-std", type=float, default=0.5)
    p.add_argument("--steer-steps", type=int, default=20)
    p.add_argument("--steer-lr", type=float, default=0.02)
    p.add_argument("--steer-max-bias", type=float, default=0.3)
    p.add_argument("--exec-actions", type=int, default=5)
    p.add_argument("--gate-signal", default="surprise_1step")
    p.add_argument("--gate-threshold", type=float, default=float("inf"))
    p.add_argument("--gate-warmup-replans", type=int, default=1)
    p.add_argument("--random-gate-probs", type=str, default="", help="Comma-separated per-replan probabilities")
    p.add_argument("--random-gate-seed", type=int, default=0)
    p.add_argument("--tr-alpha", type=float, default=5.0)
    p.add_argument("--tr-scale", type=float, default=1.0)
    p.add_argument("--tr-high-surprise", type=float, default=None)
    p.add_argument("--tr-high-step-cap", type=int, default=None)
    p.add_argument("--ensemble-policy", type=str, default=None, help="Comma-separated extra checkpoint dir name(s) for M-member pessimistic_ensemble")
    p.add_argument("--ensemble-lambda", type=float, default=0.5)
    p.add_argument("--perturb-stream", default="none", choices=("none", "dynamics", "policy", "encoder"))
    p.add_argument("--perturb-sigma", type=float, default=0.0)
    p.add_argument("--perturb-seed", type=int, default=0)
    p.add_argument("--tag", type=str, default="", help="Experiment tag stored in result JSON")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--save-videos", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.skip_existing and args.output.is_file():
        print(f"[skip] {args.output} already exists", flush=True)
        return 0

    import stable_worldmodel as swm
    import stable_worldmodel.data.formats.hdf5  # noqa: F401
    from lewam import views
    from lewam.eval.episodes import get_dataset, img_transform, sample_eval_episodes
    from lewam.eval.loaders import load_lewam
    from scripts.eval_lewam import register_env

    spec = BENCHMARKS[args.task]
    goal_offset = args.goal_offset_steps or (spec.long_goal_offset_steps if args.long_horizon else spec.goal_offset_steps)
    eval_budget = args.eval_budget or (spec.long_eval_budget if args.long_horizon else spec.eval_budget)

    overrides: dict[str, Any] = {
        "seed": args.seed,
        "policy": args.policy,
        "seq_which": args.seq_which,
        "eval": {
            "num_eval": args.num_eval,
            "goal_offset_steps": goal_offset,
            "eval_budget": eval_budget,
            "exec_actions": args.exec_actions,
            "num_proposals": args.num_proposals,
            "grad_steps": args.grad_steps,
            "grad_tr": args.grad_tr,
            "grad_lr": args.grad_lr,
            "grad_all_k": args.grad_all_k,
        },
    }
    if args.long_horizon:
        overrides["eval"]["random_start"] = False
        overrides["eval"]["min_episode_len"] = goal_offset + 2

    cfg = load_eval_config(args.task, overrides)
    register_env(cfg.world.env_name)

    dataset = get_dataset(cfg.eval.dataset_name, list(cfg.dataset.keys_to_cache), cfg.cache_dir)
    episodes, starts, goal_offsets = sample_eval_episodes(
        dataset,
        cfg.eval.num_eval,
        cfg.seed,
        cfg.eval.goal_offset_steps,
        full_traj=cfg.eval.full_traj,
        random_start=cfg.eval.random_start,
        min_episode_len=cfg.eval.min_episode_len,
    )
    cfg.world.max_episode_steps = 2 * int(cfg.eval.eval_budget)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, model_cfg = load_lewam(cfg.policy, which=cfg.seq_which)
    model = model.to(device).eval().requires_grad_(False)

    perturb_info = None
    if args.perturb_stream != "none" and args.perturb_sigma > 0.0:
        model, p_sum = perturb_stream_copy(model, args.perturb_stream, args.perturb_sigma, seed=args.perturb_seed)
        model = model.to(device).eval().requires_grad_(False)
        perturb_info = {
            "stream": p_sum.stream,
            "sigma": p_sum.sigma,
            "seed": p_sum.seed,
            "n_tensors": p_sum.n_tensors,
            "n_params": p_sum.n_params,
            "realized_rel_norm": p_sum.realized_rel_norm,
            "untouched_max_diff": p_sum.untouched_max_diff,
        }

    ens_models: list[Any] = []
    if args.ensemble_policy:
        for ep_name in [x.strip() for x in args.ensemble_policy.split(",") if x.strip()]:
            em, _ = load_lewam(ep_name, which=cfg.seq_which)
            ens_models.append(em.to(device).eval().requires_grad_(False))

    frameskip = int(model_cfg["fs"])
    h0 = float(cfg.eval.goal_offset_steps) / frameskip
    transform = {"pixels": img_transform(cfg.eval.img_size), "goal": img_transform(cfg.eval.img_size)}
    rand_probs = [float(x) for x in args.random_gate_probs.split(",") if x.strip()] if args.random_gate_probs else None

    extra_views = views.extra_cameras(views.columns(model_cfg.get("views")))
    callables = OmegaConf.to_container(cfg.eval.callables, resolve=True)

    # Determine parallel env chunk size to prevent OOM on low-RAM hosts (e.g. 12 GB Colab T4)
    chunk_size = int(args.env_chunk_size)
    if chunk_size <= 0:
        chunk_size = args.num_eval
        if args.task in ("toolhang", "transport", "drawer"):
            try:
                import psutil
                ram_gb = psutil.virtual_memory().total / (1024 ** 3)
                if ram_gb < 24.0:
                    chunk_size = min(5, args.num_eval)
                    print(f"[mem] Host RAM {ram_gb:.1f} GiB < 24 GiB -> chunking {args.task} into batches of {chunk_size} envs", flush=True)
            except Exception:
                pass
    chunk_size = max(1, min(chunk_size, args.num_eval))

    successes: list[bool] = []
    traces: list[list[dict[str, Any]]] = []
    t0 = time.time()

    for batch_idx, start_i in enumerate(range(0, args.num_eval, chunk_size)):
        end_i = min(start_i + chunk_size, args.num_eval)
        sub_n = end_i - start_i
        sub_episodes = episodes[start_i:end_i]
        sub_starts = starts[start_i:end_i]

        policy = AuditedLeWAMPlanner(
            model=model,
            cfg=model_cfg,
            frameskip=frameskip,
            action_dim=int(model_cfg["action_raw_dim"]),
            h0=h0,
            transform=transform,
            flow_seed=cfg.seed + (0 if batch_idx == 0 else 10000 * batch_idx),
            audit_mode=args.audit_mode,
            num_proposals=args.num_proposals,
            rollout_steps=cfg.eval.rollout_steps,
            exec_actions_per_plan=args.exec_actions,
            plan_goal_time=cfg.eval.plan_goal_time,
            grad_steps=args.grad_steps,
            grad_lr=args.grad_lr,
            grad_clip=cfg.eval.grad_clip,
            grad_tr=args.grad_tr,
            grad_action_clip=cfg.eval.grad_action_clip,
            grad_all_k=args.grad_all_k,
            cem_iters=args.cem_iters,
            cem_elites=args.cem_elites,
            cem_std=args.cem_std,
            steer_steps=args.steer_steps,
            steer_lr=args.steer_lr,
            steer_max_bias=args.steer_max_bias,
            gate_signal=args.gate_signal,
            gate_threshold=args.gate_threshold,
            gate_warmup_replans=args.gate_warmup_replans,
            random_gate_probs=rand_probs,
            random_gate_seed=args.random_gate_seed + batch_idx,
            tr_alpha=args.tr_alpha,
            tr_scale=args.tr_scale,
            tr_high_surprise=args.tr_high_surprise,
            tr_high_step_cap=args.tr_high_step_cap,
            ensemble_models=ens_models if ens_models else None,
            ensemble_lambda=args.ensemble_lambda,
        )

        world_kwargs = OmegaConf.to_container(cfg.world, resolve=True)
        world_kwargs["num_envs"] = sub_n
        world = swm.World(
            **world_kwargs,
            image_shape=(224, 224),
            **({"extra_views": extra_views} if extra_views else {}),
        )
        world.set_policy(policy)

        tmp_vid_dir = Path(tempfile.mkdtemp(prefix="lewam_audit_vid_"))
        try:
            eval_kwargs: dict[str, Any] = dict(
                dataset=dataset,
                start_steps=sub_starts,
                goal_offset=cfg.eval.goal_offset_steps,
                eval_budget=cfg.eval.eval_budget,
                episodes_idx=sub_episodes,
                callables=callables,
            )
            sig = inspect.signature(world.evaluate)
            if "video" in sig.parameters:
                eval_kwargs["video"] = (
                    (args.output.parent / f"videos_{args.output.stem}_b{batch_idx}") if args.save_videos else tmp_vid_dir
                )
            metrics = world.evaluate(**eval_kwargs)
        finally:
            try:
                world.envs.close()
            except Exception:
                pass
            if not args.save_videos and tmp_vid_dir.exists():
                shutil.rmtree(tmp_vid_dir, ignore_errors=True)

        successes.extend(extract_episode_successes(metrics, sub_n))
        traces.extend(policy.get_traces())
        del world, policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    wall_s = time.time() - t0
    assert len(traces) == args.num_eval, f"Expected {args.num_eval} traces, got {len(traces)}"

    n_plan_calls = sum(1 for ep in traces for r in ep if r["plan_called"])
    n_total_replans = sum(len(ep) for ep in traces)
    mean_replan_ms = float(np.mean([r["replan_ms"] for ep in traces for r in ep])) if n_total_replans else 0.0

    episode_records = []
    for i in range(args.num_eval):
        episode_records.append({
            "env_idx": i,
            "dataset_episode": int(episodes[i]),
            "start_step": int(starts[i]),
            "success": bool(successes[i]),
            "num_replans": len(traces[i]),
            "replans": traces[i],
        })

    payload = {
        "tag": args.tag or f"{args.task}_{args.audit_mode}",
        "task": args.task,
        "policy": args.policy,
        "ensemble_policy": args.ensemble_policy,
        "audit_mode": args.audit_mode,
        "seed": int(args.seed),
        "num_eval": int(args.num_eval),
        "long_horizon": bool(args.long_horizon),
        "goal_offset_steps": int(goal_offset),
        "eval_budget": int(eval_budget),
        "frameskip": frameskip,
        "config": {
            "num_proposals": int(args.num_proposals),
            "grad_steps": int(args.grad_steps),
            "grad_tr": float(args.grad_tr),
            "grad_lr": float(args.grad_lr),
            "grad_all_k": bool(args.grad_all_k),
            "cem_iters": int(args.cem_iters),
            "cem_elites": int(args.cem_elites),
            "cem_std": float(args.cem_std),
            "steer_steps": int(args.steer_steps),
            "steer_lr": float(args.steer_lr),
            "steer_max_bias": float(args.steer_max_bias),
            "exec_actions": int(args.exec_actions),
            "gate_signal": args.gate_signal,
            "gate_threshold": args.gate_threshold if np.isfinite(args.gate_threshold) else None,
            "tr_alpha": float(args.tr_alpha),
            "tr_scale": float(args.tr_scale),
            "ensemble_lambda": float(args.ensemble_lambda),
        },
        "perturbation": perturb_info,
        "summary": {
            "success_count": int(sum(successes)),
            "num_eval": int(args.num_eval),
            "success_rate": float(np.mean(successes)),
            "wall_s": round(wall_s, 2),
            "total_replans": int(n_total_replans),
            "plan_calls": int(n_plan_calls),
            "plan_call_fraction": float(n_plan_calls / max(1, n_total_replans)),
            "mean_replan_ms": round(mean_replan_ms, 3),
        },
        "episodes": episode_records,
    }
    atomic_write_json(args.output, payload)
    print(
        f"[done] {args.task} {args.audit_mode} seed={args.seed} "
        f"SR={payload['summary']['success_rate']*100:.1f}% ({sum(successes)}/{args.num_eval}) "
        f"plan_frac={payload['summary']['plan_call_fraction']*100:.1f}% wall={wall_s:.1f}s -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
