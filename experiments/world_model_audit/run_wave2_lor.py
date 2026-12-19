"""Resumable 4-GPU Wave 2 orchestrator for Lor 4x L40S (ICWM 2027 Reviewer-Proof Upgrade).

Stages:
  1. transport : Complete 10/10 official LeWAM benchmarks (Block 1 on `transport`).
  2. planners  : Derivative-free CEM (iters 1,3,8) & SteerMPC (steps 5,20,40) across 6 tasks.
  3. s5_wave2  : Longest-first dynamic 4-GPU queue of 16 controlled training runs:
                 - drawer_long (25,000 updates): Default vs. No-SIGReg (proves persistence at 3.5x training)
                 - toolhang (40 epochs ~26.7k updates): Default, No-SIGReg, Multi-Step, IDM-Aux (2 seeds each)
                 - drawer (7,000 updates): Default x 4 seeds (M=4 Pessimistic Ensemble) + IDM-Aux x 2 seeds
                 followed by paired held-out evaluations on TEST_SEEDS=(0, 1).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.world_model_audit.analyse import analyse_directory, calibrate_from_seed42  # noqa: E402
from experiments.world_model_audit.benchmarks import BENCHMARKS, CALIBRATION_SEED, TEST_SEEDS  # noqa: E402
from experiments.world_model_audit.run_lor_suite import (  # noqa: E402
    JobSpec,
    cleanup_dataset,
    ensure_checkpoint,
    ensure_dataset,
    eval_cmd,
    run_block1_task,
    run_parallel_on_gpus,
)

PLANNER_FAMILY_TASKS: tuple[str, ...] = ("transport", "drawer", "puzzle", "reacher", "pusht", "toolhang")

PLANNER_FAMILY_CONFIGS: tuple[tuple[str, str, list[str]], ...] = (
    ("w2_cem_i1", "cem", ["--cem-iters", "1", "--cem-elites", "6"]),
    ("w2_cem_i3", "cem", ["--cem-iters", "3", "--cem-elites", "6"]),
    ("w2_cem_i8", "cem", ["--cem-iters", "8", "--cem-elites", "6"]),
    ("w2_steer_s5", "steer", ["--steer-steps", "5", "--steer-max-bias", "0.3"]),
    ("w2_steer_s20", "steer", ["--steer-steps", "20", "--steer-max-bias", "0.3"]),
    ("w2_steer_s40", "steer", ["--steer-steps", "40", "--steer-max-bias", "0.3"]),
)


def run_planners_stage(
    tasks: list[str],
    python_exe: str,
    stablewm_home: Path,
    results_dir: Path,
    gpu_ids: list[int],
    keep_tasks: set[str],
) -> None:
    for task in tasks:
        spec = BENCHMARKS[task]
        ensure_checkpoint(task, stablewm_home)
        ensure_dataset(task, stablewm_home)
        out_dir = results_dir / "wave2_planners" / task
        log_dir = results_dir / "logs" / "wave2_planners" / task
        jobs: list[JobSpec] = []
        for tag, mode, extra in PLANNER_FAMILY_CONFIGS:
            for seed in TEST_SEEDS:
                jobs.append(JobSpec(
                    name=f"w2_{task}_{tag}_s{seed}",
                    cmd=eval_cmd(
                        python_exe=python_exe, task=task, policy=spec.policy_name,
                        audit_mode=mode, seed=seed, output=out_dir / f"{tag}_seed{seed}.json",
                        tag=tag, extra=extra,
                    ),
                    log_path=log_dir / f"{tag}_seed{seed}.log",
                ))
        run_parallel_on_gpus(jobs, gpu_ids)
        if task not in keep_tasks:
            cleanup_dataset(task, stablewm_home)


def run_s5_wave2_stage(
    python_exe: str,
    stablewm_home: Path,
    results_dir: Path,
    gpu_ids: list[int],
    toolhang_epochs: int = 40,
    drawer_long_epochs: int = 50,
    drawer_long_steps: int = 500,
) -> None:
    w2_dir = results_dir / "wave2_s5"
    log_dir = results_dir / "logs" / "wave2_s5"

    drawer_h5 = ensure_dataset("drawer", stablewm_home)
    toolhang_h5 = ensure_dataset("toolhang", stablewm_home)

    # Dynamic 4-GPU training queue ordered LONGEST-FIRST so all 4 GPUs finish together (zero idle waste)
    train_specs: list[tuple[str, Path, int, int, int, list[str]]] = [
        # 1. Full-convergence drawer (25,000 updates = 3.6x Wave 1): Default vs. No-SIGReg
        ("w2_drawer_long_default_ts0", drawer_h5, 0, drawer_long_epochs, drawer_long_steps, ["train.w_reg=0.04", "model.num_states_pred=1"]),
        ("w2_drawer_long_nosigreg_ts0", drawer_h5, 0, drawer_long_epochs, drawer_long_steps, ["train.w_reg=0.0", "model.num_states_pred=1"]),
        # 2. Second benchmark: toolhang (40 full epochs ~26.7k updates, 4 variants x 2 seeds)
        ("w2_toolhang_default_ts0", toolhang_h5, 0, toolhang_epochs, 0, ["train.w_reg=0.04", "model.num_states_pred=1"]),
        ("w2_toolhang_default_ts1", toolhang_h5, 1, toolhang_epochs, 0, ["train.w_reg=0.04", "model.num_states_pred=1"]),
        ("w2_toolhang_nosigreg_ts0", toolhang_h5, 0, toolhang_epochs, 0, ["train.w_reg=0.0", "model.num_states_pred=1"]),
        ("w2_toolhang_nosigreg_ts1", toolhang_h5, 1, toolhang_epochs, 0, ["train.w_reg=0.0", "model.num_states_pred=1"]),
        ("w2_toolhang_multistep_ts0", toolhang_h5, 0, toolhang_epochs, 0, ["train.w_reg=0.04", "model.num_states_pred=2"]),
        ("w2_toolhang_multistep_ts1", toolhang_h5, 1, toolhang_epochs, 0, ["train.w_reg=0.04", "model.num_states_pred=2"]),
        ("w2_toolhang_idm0.1_ts0", toolhang_h5, 0, toolhang_epochs, 0, ["train.w_reg=0.04", "model.num_states_pred=1", "train.w_idm=0.1"]),
        ("w2_toolhang_idm0.1_ts1", toolhang_h5, 1, toolhang_epochs, 0, ["train.w_reg=0.04", "model.num_states_pred=1", "train.w_idm=0.1"]),
        # 3. Fast drawer 7k-step runs (25 ep x 280 = 7,000 updates, ~42 min each): 4 Default seeds (M=4) + 2 IDM-Aux seeds
        ("w2_drawer_default_ts0", drawer_h5, 0, 25, 280, ["train.w_reg=0.04", "model.num_states_pred=1"]),
        ("w2_drawer_default_ts1", drawer_h5, 1, 25, 280, ["train.w_reg=0.04", "model.num_states_pred=1"]),
        ("w2_drawer_default_ts2", drawer_h5, 2, 25, 280, ["train.w_reg=0.04", "model.num_states_pred=1"]),
        ("w2_drawer_default_ts3", drawer_h5, 3, 25, 280, ["train.w_reg=0.04", "model.num_states_pred=1"]),
        ("w2_drawer_idm0.1_ts0", drawer_h5, 0, 25, 280, ["train.w_reg=0.04", "model.num_states_pred=1", "train.w_idm=0.1"]),
        ("w2_drawer_idm0.1_ts1", drawer_h5, 1, 25, 280, ["train.w_reg=0.04", "model.num_states_pred=1", "train.w_idm=0.1"]),
    ]

    train_jobs: list[JobSpec] = []
    for run_name, h5_path, seed, epochs, steps_per_ep, overrides in train_specs:
        ckpt_dir = stablewm_home / "checkpoints" / run_name
        if (ckpt_dir / "lewam_best.pt").is_file() or (ckpt_dir / "collapse_killed").is_file():
            continue
        warmup = 3 if epochs <= 25 else 5
        cmd = [
            python_exe, "scripts/train_lewam.py", "--config-name", "gr",
            f"dataset_path={h5_path}",
            f"run_name={run_name}",
            f"seed={seed}",
            "data.source=h5", "data.load_in_ram=false", "data.num_workers=4",
            f"train.epochs={epochs}", f"train.warmup_epochs={warmup}",
            f"train.steps_per_epoch={steps_per_ep}",
            "train.precision=bf16", "resume=true",
        ] + overrides
        train_jobs.append(JobSpec(name=f"train_{run_name}", cmd=cmd, log_path=log_dir / f"train_{run_name}.log"))

    run_parallel_on_gpus(train_jobs, gpu_ids)

    # Calibrate S3b on seed=42 for drawer_long_default_ts0 and toolhang_default_ts0
    cal_jobs: list[JobSpec] = []
    cal_targets = [
        ("drawer", "w2_drawer_long_default_ts0", w2_dir / "drawer" / "w2_drawer_long_default_ts0_cal42.json"),
        ("toolhang", "w2_toolhang_default_ts0", w2_dir / "toolhang" / "w2_toolhang_default_ts0_cal42.json"),
    ]
    for tk, pol, out_p in cal_targets:
        if (stablewm_home / "checkpoints" / pol / "lewam_best.pt").is_file():
            cal_jobs.append(JobSpec(
                name=f"cal42_{pol}",
                cmd=eval_cmd(
                    python_exe=python_exe, task=tk, policy=pol, audit_mode="grad",
                    seed=CALIBRATION_SEED, output=out_p, tag=f"{pol}_cal42",
                    extra=["--grad-steps", "5", "--grad-tr", "0.01"],
                ),
                log_path=log_dir / f"cal42_{pol}.log",
            ))
    run_parallel_on_gpus(cal_jobs, gpu_ids)

    eval_jobs: list[JobSpec] = []

    def _has(pol: str) -> bool:
        return (stablewm_home / "checkpoints" / pol / "lewam_best.pt").is_file()

    # A. Drawer long (25k updates): Default vs. No-SIGReg + S3b Surprise-TR
    for var in ("default", "nosigreg"):
        pol = f"w2_drawer_long_{var}_ts0"
        if not _has(pol):
            continue
        for sfx, extra in (
            ("grad_s5_tr0.01", ["--grad-steps", "5", "--grad-tr", "0.01"]),
            ("grad_s15_tr0.0", ["--grad-steps", "15", "--grad-tr", "0.0"]),
            ("grad_s30_tr0.0", ["--grad-steps", "30", "--grad-tr", "0.0"]),
        ):
            for es in TEST_SEEDS:
                tag = f"w2_drawer_long_{var}_{sfx}"
                eval_jobs.append(JobSpec(
                    name=f"eval_{tag}_s{es}",
                    cmd=eval_cmd(
                        python_exe=python_exe, task="drawer", policy=pol, audit_mode="grad",
                        seed=es, output=w2_dir / "drawer" / f"{tag}_seed{es}.json", tag=tag, extra=extra,
                    ),
                    log_path=log_dir / f"eval_{tag}_seed{es}.log",
                ))
    cal_dr_long_p = w2_dir / "drawer" / "w2_drawer_long_default_ts0_cal42.json"
    if cal_dr_long_p.is_file() and _has("w2_drawer_long_default_ts0"):
        cal_dr = calibrate_from_seed42(json.loads(cal_dr_long_p.read_text(encoding="utf-8")))
        for steps in (15, 30):
            for es in TEST_SEEDS:
                tag = f"w2_drawer_long_default_surptr_s{steps}"
                eval_jobs.append(JobSpec(
                    name=f"eval_{tag}_s{es}",
                    cmd=eval_cmd(
                        python_exe=python_exe, task="drawer", policy="w2_drawer_long_default_ts0",
                        audit_mode="surprise_tr", seed=es, output=w2_dir / "drawer" / f"{tag}_seed{es}.json", tag=tag,
                        extra=[
                            "--grad-steps", str(steps), "--grad-tr", "0.01", "--tr-alpha", "5.0",
                            "--tr-scale", f"{cal_dr['tr_scale']:.8f}", "--tr-high-surprise", f"{cal_dr['tr_high_surprise']:.8f}",
                        ],
                    ),
                    log_path=log_dir / f"eval_{tag}_seed{es}.log",
                ))

    # B. Drawer 7k: IDM-Aux (2 seeds) + M=4 Pessimistic Latent Ensemble (ts0 + ts1,ts2,ts3)
    for ts in (0, 1):
        pol = f"w2_drawer_idm0.1_ts{ts}"
        if not _has(pol):
            continue
        for sfx, extra in (
            ("grad_s5_tr0.01", ["--grad-steps", "5", "--grad-tr", "0.01"]),
            ("grad_s15_tr0.0", ["--grad-steps", "15", "--grad-tr", "0.0"]),
        ):
            for es in TEST_SEEDS:
                tag = f"w2_drawer_idm0.1_ts{ts}_{sfx}"
                eval_jobs.append(JobSpec(
                    name=f"eval_{tag}_s{es}",
                    cmd=eval_cmd(
                        python_exe=python_exe, task="drawer", policy=pol, audit_mode="grad",
                        seed=es, output=w2_dir / "drawer" / f"{tag}_seed{es}.json", tag=tag, extra=extra,
                    ),
                    log_path=log_dir / f"eval_{tag}_seed{es}.log",
                ))

    m4_pols = [f"w2_drawer_default_ts{i}" for i in range(4)]
    if all(_has(p) for p in m4_pols):
        extra_str = ",".join(m4_pols[1:])
        for lam in (0.5, 1.0):
            for es in TEST_SEEDS:
                tag = f"w2_drawer_pess_ens_m4_lam{lam}_s15"
                eval_jobs.append(JobSpec(
                    name=f"eval_{tag}_s{es}",
                    cmd=eval_cmd(
                        python_exe=python_exe, task="drawer", policy=m4_pols[0],
                        audit_mode="pessimistic_ensemble", seed=es,
                        output=w2_dir / "drawer" / f"{tag}_seed{es}.json", tag=tag,
                        extra=["--ensemble-policy", extra_str, "--ensemble-lambda", str(lam), "--grad-steps", "15", "--grad-tr", "0.0"],
                    ),
                    log_path=log_dir / f"eval_{tag}_seed{es}.log",
                ))

    # C. Tool Hang (4 variants x 2 seeds + M=2 Pessimistic Ensemble + S3b Surprise-TR)
    for var in ("default", "nosigreg", "multistep", "idm0.1"):
        for ts in (0, 1):
            pol = f"w2_toolhang_{var}_ts{ts}"
            if not _has(pol):
                continue
            for sfx, extra in (
                ("grad_s5_tr0.01", ["--grad-steps", "5", "--grad-tr", "0.01"]),
                ("grad_s15_tr0.0", ["--grad-steps", "15", "--grad-tr", "0.0"]),
                ("grad_s30_tr0.0", ["--grad-steps", "30", "--grad-tr", "0.0"]),
            ):
                for es in TEST_SEEDS:
                    tag = f"w2_toolhang_{var}_ts{ts}_{sfx}"
                    eval_jobs.append(JobSpec(
                        name=f"eval_{tag}_s{es}",
                        cmd=eval_cmd(
                            python_exe=python_exe, task="toolhang", policy=pol, audit_mode="grad",
                            seed=es, output=w2_dir / "toolhang" / f"{tag}_seed{es}.json", tag=tag, extra=extra,
                        ),
                        log_path=log_dir / f"eval_{tag}_seed{es}.log",
                    ))
    if _has("w2_toolhang_default_ts0") and _has("w2_toolhang_default_ts1"):
        for es in TEST_SEEDS:
            tag = "w2_toolhang_pess_ens_m2_lam0.5_s15"
            eval_jobs.append(JobSpec(
                name=f"eval_{tag}_s{es}",
                cmd=eval_cmd(
                    python_exe=python_exe, task="toolhang", policy="w2_toolhang_default_ts0",
                    audit_mode="pessimistic_ensemble", seed=es,
                    output=w2_dir / "toolhang" / f"{tag}_seed{es}.json", tag=tag,
                    extra=["--ensemble-policy", "w2_toolhang_default_ts1", "--ensemble-lambda", "0.5", "--grad-steps", "15", "--grad-tr", "0.0"],
                ),
                log_path=log_dir / f"eval_{tag}_seed{es}.log",
            ))
    cal_th_p = w2_dir / "toolhang" / "w2_toolhang_default_ts0_cal42.json"
    if cal_th_p.is_file() and _has("w2_toolhang_default_ts0"):
        cal_th = calibrate_from_seed42(json.loads(cal_th_p.read_text(encoding="utf-8")))
        for steps in (15, 30):
            for es in TEST_SEEDS:
                tag = f"w2_toolhang_default_surptr_s{steps}"
                eval_jobs.append(JobSpec(
                    name=f"eval_{tag}_s{es}",
                    cmd=eval_cmd(
                        python_exe=python_exe, task="toolhang", policy="w2_toolhang_default_ts0",
                        audit_mode="surprise_tr", seed=es, output=w2_dir / "toolhang" / f"{tag}_seed{es}.json", tag=tag,
                        extra=[
                            "--grad-steps", str(steps), "--grad-tr", "0.01", "--tr-alpha", "5.0",
                            "--tr-scale", f"{cal_th['tr_scale']:.8f}", "--tr-high-surprise", f"{cal_th['tr_high_surprise']:.8f}",
                        ],
                    ),
                    log_path=log_dir / f"eval_{tag}_seed{es}.log",
                ))

    run_parallel_on_gpus(eval_jobs, gpu_ids)
    cleanup_dataset("drawer", stablewm_home)
    cleanup_dataset("toolhang", stablewm_home)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Orchestrate Wave 2 ICWM 2027 upgrades on Lor 4x L40S.")
    p.add_argument("--stage", required=True, choices=("transport", "planners", "s5_wave2", "all"))
    p.add_argument("--gpus", type=str, default="0,1,2,3")
    p.add_argument("--toolhang-epochs", type=int, default=40)
    p.add_argument("--drawer-long-epochs", type=int, default=50)
    p.add_argument("--drawer-long-steps", type=int, default=500)
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "experiments" / "world_model_audit" / "results")
    p.add_argument("--stablewm-home", type=Path, default=Path(os.environ.get("STABLEWM_HOME", "/tmp/stablewm")))
    p.add_argument("--python", type=str, default=sys.executable)
    args = p.parse_args(argv)

    os.environ["STABLEWM_HOME"] = str(args.stablewm_home)
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    if args.stage in ("transport", "all"):
        run_block1_task("transport", args.python, args.stablewm_home, args.results_dir, gpu_ids, keep_dataset=(args.stage == "all"))
        print(f"[wave2] transport complete ({(time.time() - t_start)/60:.1f} min elapsed)", flush=True)

    if args.stage in ("planners", "all"):
        keep = {"drawer", "toolhang"} if args.stage == "all" else set()
        run_planners_stage(list(PLANNER_FAMILY_TASKS), args.python, args.stablewm_home, args.results_dir, gpu_ids, keep_tasks=keep)
        print(f"[wave2] planners complete ({(time.time() - t_start)/60:.1f} min elapsed)", flush=True)

    if args.stage in ("s5_wave2", "all"):
        run_s5_wave2_stage(
            args.python, args.stablewm_home, args.results_dir, gpu_ids,
            toolhang_epochs=args.toolhang_epochs,
            drawer_long_epochs=args.drawer_long_epochs,
            drawer_long_steps=args.drawer_long_steps,
        )
        print(f"[wave2] s5_wave2 complete ({(time.time() - t_start)/60:.1f} min elapsed)", flush=True)

    analyse_directory(args.results_dir, args.results_dir / "summary_wave2.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
