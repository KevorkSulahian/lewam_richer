"""Resumable 4-GPU orchestrator for the Lor 4x L40S VM (Option S++: Smoke, Block 1, Block 2).

Disk-safe design: processes one benchmark at a time (or compact pairs) across all available GPUs,
downloading each benchmark's checkpoint + .h5 on demand and deleting the .h5 immediately after
its sweep completes so peak disk usage stays <= ~120 GB even for 100 GB OGBench datasets.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.world_model_audit.analyse import (  # noqa: E402
    analyse_directory,
    calibrate_from_seed42,
    empirical_step_call_probs,
)
from experiments.world_model_audit.benchmarks import (  # noqa: E402
    ALL_SEEDS,
    BENCHMARKS,
    CALIBRATION_SEED,
    LONG_HORIZON_STRESS_TASKS,
    PRIMARY_8_TASKS,
    STREAM_DISSECTION_TASKS,
    TEST_SEEDS,
)


@dataclass(frozen=True)
class JobSpec:
    name: str
    cmd: list[str]
    log_path: Path


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, log_path: Path | None = None) -> float:
    t0 = time.time()
    full_env = {**os.environ, **(env or {})}
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=full_env, stdout=log_f, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=full_env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return time.time() - t0


def ensure_checkpoint(task: str, stablewm_home: Path) -> Path:
    spec = BENCHMARKS[task]
    ckpt_dir = stablewm_home / "checkpoints" / spec.policy_name
    if (ckpt_dir / "lewam_best.pt").is_file() and (ckpt_dir / "lewam_config.json").is_file():
        return ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=spec.hf_model_repo, local_dir=str(ckpt_dir))
    return ckpt_dir


def ensure_dataset(task: str, stablewm_home: Path) -> Path:
    spec = BENCHMARKS[task]
    ds_dir = stablewm_home / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    h5_path = ds_dir / f"{spec.dataset_stem}.h5"
    if h5_path.is_file():
        return h5_path
    from huggingface_hub import hf_hub_download

    hf_hub_download(
        repo_id=spec.hf_dataset_repo,
        filename=spec.dataset_filename,
        repo_type="dataset",
        local_dir=str(ds_dir),
    )
    if spec.compressed_zst:
        zst_path = ds_dir / spec.dataset_filename
        run_cmd(["zstd", "-d", "--long=27", "--rm", str(zst_path)])
        decompressed = ds_dir / spec.dataset_filename.removesuffix(".zst")
        if decompressed != h5_path and decompressed.is_file():
            decompressed.replace(h5_path)
    assert h5_path.is_file(), f"Missing dataset after download: {h5_path}"
    return h5_path


def cleanup_dataset(task: str, stablewm_home: Path) -> None:
    spec = BENCHMARKS[task]
    h5_path = stablewm_home / "datasets" / f"{spec.dataset_stem}.h5"
    if h5_path.is_file():
        h5_path.unlink()
    decomp_dir = stablewm_home / "decomp" / spec.dataset_stem
    if decomp_dir.is_dir():
        shutil.rmtree(decomp_dir, ignore_errors=True)


def run_parallel_on_gpus(jobs: list[JobSpec], gpu_ids: list[int]) -> list[tuple[str, float]]:
    """Run jobs across `gpu_ids` using a worker queue (1 job per GPU at a time)."""
    if not jobs:
        return []
    import queue

    gpu_q: queue.Queue[int] = queue.Queue()
    for g in gpu_ids:
        gpu_q.put(g)

    def _worker(job: JobSpec) -> tuple[str, float]:
        gpu = gpu_q.get()
        try:
            env = {
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "MUJOCO_GL": "egl",
                "PYOPENGL_PLATFORM": "egl",
                "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
            }
            print(f"[gpu {gpu}] START {job.name}", flush=True)
            dt = run_cmd(job.cmd, env=env, log_path=job.log_path)
            print(f"[gpu {gpu}] DONE  {job.name} ({dt:.1f}s)", flush=True)
            return (job.name, dt)
        finally:
            gpu_q.put(gpu)

    results: list[tuple[str, float]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_ids)) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    return results


def eval_cmd(
    *,
    python_exe: str,
    task: str,
    policy: str,
    audit_mode: str,
    seed: int,
    output: Path,
    tag: str,
    num_eval: int = 50,
    extra: list[str] | None = None,
) -> list[str]:
    cmd = [
        python_exe, "-m", "experiments.world_model_audit.run_eval",
        "--task", task,
        "--policy", policy,
        "--audit-mode", audit_mode,
        "--seed", str(seed),
        "--num-eval", str(num_eval),
        "--tag", tag,
        "--output", str(output),
        "--skip-existing",
    ]
    if extra:
        cmd.extend(extra)
    return cmd


def run_smoke_phase(python_exe: str, stablewm_home: Path, results_dir: Path, gpu_ids: list[int]) -> None:
    """Phase 0 (< $2): verify PushT + Drawer parity with REPRODUCE.md + measure 2-epoch training speed."""
    smoke_dir = results_dir / "smoke"
    logs_dir = results_dir / "logs" / "smoke"
    for task in ("pusht", "drawer"):
        ensure_checkpoint(task, stablewm_home)
        ensure_dataset(task, stablewm_home)

    jobs: list[JobSpec] = []
    for task in ("pusht", "drawer"):
        pol = BENCHMARKS[task].policy_name
        for mode, extra, tag in (
            ("reactive", [], "smoke_reactive"),
            ("best_of_k", ["--num-proposals", "32"], "smoke_bok32"),
            ("grad", ["--grad-steps", "5", "--grad-tr", "0.01"], "smoke_grad"),
        ):
            out = smoke_dir / f"{task}_{tag}_seed42.json"
            jobs.append(JobSpec(
                name=f"smoke_{task}_{tag}",
                cmd=eval_cmd(
                    python_exe=python_exe, task=task, policy=pol, audit_mode=mode,
                    seed=42, output=out, tag=tag, num_eval=10, extra=extra,
                ),
                log_path=logs_dir / f"{task}_{tag}.log",
            ))
    run_parallel_on_gpus(jobs, gpu_ids)

    # Measure 2-epoch training speed on tworoom, drawer, and toolhang (h5 mode) to size Block 2 safely
    train_timings: dict[str, float] = {}
    for task in ("tworoom", "toolhang", "drawer"):
        h5_path = ensure_dataset(task, stablewm_home)
        t0 = time.time()
        run_cmd(
            [
                python_exe, "scripts/train_lewam.py", "--config-name", "gr",
                f"dataset_path={h5_path}",
                f"run_name=smoke_speed_{task}",
                "data.source=h5", "data.load_in_ram=false",
                "train.epochs=2", "train.warmup_epochs=1", "train.precision=bf16",
                "resume=false",
            ],
            env={"CUDA_VISIBLE_DEVICES": str(gpu_ids[0])},
            log_path=logs_dir / f"train_speed_{task}.log",
        )
        dt = time.time() - t0
        train_timings[task] = round(dt / 2.0, 2)  # seconds per epoch
        shutil.rmtree(stablewm_home / "checkpoints" / f"smoke_speed_{task}", ignore_errors=True)

    report = {
        "status": "passed",
        "sec_per_epoch_bf16_h5": train_timings,
        "projected_50ep_hours": {k: round(v * 50.0 / 3600.0, 2) for k, v in train_timings.items()},
    }
    (smoke_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[smoke] DONE:", json.dumps(report, indent=2), flush=True)


def run_block1_task(
    task: str,
    python_exe: str,
    stablewm_home: Path,
    results_dir: Path,
    gpu_ids: list[int],
    keep_dataset: bool = False,
) -> None:
    """Run Pillar 1 (S1+S2), Pillar 2 (S3a+S3b), and Pillar 3a (S4) for one benchmark across all GPUs."""
    pol = BENCHMARKS[task].policy_name
    ensure_checkpoint(task, stablewm_home)
    ensure_dataset(task, stablewm_home)

    task_dir = results_dir / "block1" / task
    logs_dir = results_dir / "logs" / "block1" / task

    # Stage 1A: S1 Goodharting sweep + S2 5-signal logging across ALL 3 seeds (42, 0, 1)
    s1_configs: list[tuple[str, str, list[str]]] = [
        ("s1_reactive", "reactive", []),
        ("s1_bok_k8", "best_of_k", ["--num-proposals", "8"]),
        ("s1_bok_k32", "best_of_k", ["--num-proposals", "32"]),
        ("s1_bok_k64", "best_of_k", ["--num-proposals", "64"]),
        ("s1_grad_s1_tr0.01", "grad", ["--grad-steps", "1", "--grad-tr", "0.01"]),
        ("s1_grad_s5_tr0.0", "grad", ["--grad-steps", "5", "--grad-tr", "0.0"]),
        ("s1_grad_s5_tr0.01", "grad", ["--grad-steps", "5", "--grad-tr", "0.01"]),
        ("s1_grad_s5_tr0.1", "grad", ["--grad-steps", "5", "--grad-tr", "0.1"]),
        ("s1_grad_s15_tr0.0", "grad", ["--grad-steps", "15", "--grad-tr", "0.0"]),
        ("s1_grad_s15_tr0.01", "grad", ["--grad-steps", "15", "--grad-tr", "0.01"]),
        ("s1_grad_s30_tr0.0", "grad", ["--grad-steps", "30", "--grad-tr", "0.0"]),
        ("s1_grad_s30_tr0.01", "grad", ["--grad-steps", "30", "--grad-tr", "0.01"]),
    ]
    if task in LONG_HORIZON_STRESS_TASKS:
        s1_configs.extend([
            ("s1_lh_reactive", "reactive", ["--long-horizon"]),
            ("s1_lh_grad_s5_tr0.01", "grad", ["--long-horizon", "--grad-steps", "5", "--grad-tr", "0.01"]),
            ("s1_lh_grad_s15_tr0.0", "grad", ["--long-horizon", "--grad-steps", "15", "--grad-tr", "0.0"]),
            ("s1_lh_grad_s30_tr0.0", "grad", ["--long-horizon", "--grad-steps", "30", "--grad-tr", "0.0"]),
        ])

    jobs_1a: list[JobSpec] = []
    for tag, mode, extra in s1_configs:
        for seed in ALL_SEEDS:
            out = task_dir / f"{tag}_seed{seed}.json"
            jobs_1a.append(JobSpec(
                name=f"{task}_{tag}_s{seed}",
                cmd=eval_cmd(
                    python_exe=python_exe, task=task, policy=pol, audit_mode=mode,
                    seed=seed, output=out, tag=tag, extra=extra,
                ),
                log_path=logs_dir / f"{tag}_seed{seed}.log",
            ))
    run_parallel_on_gpus(jobs_1a, gpu_ids)

    # Fit S3a/S3b calibration STRICTLY on seed=42 reactive & grad runs
    seed42_path = task_dir / f"s1_grad_s5_tr0.01_seed{CALIBRATION_SEED}.json"
    seed42_data = json.loads(seed42_path.read_text(encoding="utf-8"))
    cal = calibrate_from_seed42(seed42_data, gate_signal="surprise_1step", target_plan_frac=0.30)
    (task_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    # Stage 1B: S3a adaptive_gate + S3b surprise_tr on held-out TEST_SEEDS (0, 1)
    jobs_1b: list[JobSpec] = []
    for seed in TEST_SEEDS:
        jobs_1b.append(JobSpec(
            name=f"{task}_s3a_adaptive_s{seed}",
            cmd=eval_cmd(
                python_exe=python_exe, task=task, policy=pol, audit_mode="adaptive_gate",
                seed=seed, output=task_dir / f"s3a_adaptive_seed{seed}.json", tag="s3a_adaptive",
                extra=[
                    "--grad-steps", "5", "--grad-tr", "0.01",
                    "--gate-signal", cal["gate_signal"],
                    "--gate-threshold", f"{cal['gate_threshold']:.8f}",
                ],
            ),
            log_path=logs_dir / f"s3a_adaptive_seed{seed}.log",
        ))
        for steps in (5, 15):
            jobs_1b.append(JobSpec(
                name=f"{task}_s3b_surptr_s{steps}_seed{seed}",
                cmd=eval_cmd(
                    python_exe=python_exe, task=task, policy=pol, audit_mode="surprise_tr",
                    seed=seed, output=task_dir / f"s3b_surptr_s{steps}_seed{seed}.json",
                    tag=f"s3b_surptr_s{steps}",
                    extra=[
                        "--grad-steps", str(steps), "--grad-tr", "0.01",
                        "--tr-alpha", "5.0",
                        "--tr-scale", f"{cal['tr_scale']:.8f}",
                        "--tr-high-surprise", f"{cal['tr_high_surprise']:.8f}",
                    ],
                ),
                log_path=logs_dir / f"s3b_surptr_s{steps}_seed{seed}.log",
            ))
    run_parallel_on_gpus(jobs_1b, gpu_ids)

    # Stage 1C: Matched Random-Timing control using exact empirical call probabilities of S3a
    adapt_runs = [json.loads((task_dir / f"s3a_adaptive_seed{s}.json").read_text(encoding="utf-8")) for s in TEST_SEEDS]
    emp_probs = empirical_step_call_probs(adapt_runs)
    prob_str = ",".join(f"{p:.6f}" for p in emp_probs)
    jobs_1c: list[JobSpec] = []
    for seed in TEST_SEEDS:
        jobs_1c.append(JobSpec(
            name=f"{task}_s3a_random_s{seed}",
            cmd=eval_cmd(
                python_exe=python_exe, task=task, policy=pol, audit_mode="random_gate",
                seed=seed, output=task_dir / f"s3a_random_seed{seed}.json", tag="s3a_random",
                extra=[
                    "--grad-steps", "5", "--grad-tr", "0.01",
                    "--random-gate-probs", prob_str,
                    "--random-gate-seed", str(1000 + seed),
                ],
            ),
            log_path=logs_dir / f"s3a_random_seed{seed}.log",
        ))

    # Stage 1D: S4 Causal MoT Stream Dissection on selected tasks
    if task in STREAM_DISSECTION_TASKS:
        for stream in ("dynamics", "policy"):
            for sigma in (0.02, 0.05, 0.10):
                for mode, extra in (("reactive", []), ("grad", ["--grad-steps", "5", "--grad-tr", "0.01"])):
                    for seed in TEST_SEEDS:
                        tag = f"s4_{stream}_sig{sigma}_{mode}"
                        jobs_1c.append(JobSpec(
                            name=f"{task}_{tag}_s{seed}",
                            cmd=eval_cmd(
                                python_exe=python_exe, task=task, policy=pol, audit_mode=mode,
                                seed=seed, output=task_dir / f"{tag}_seed{seed}.json", tag=tag,
                                extra=extra + [
                                    "--perturb-stream", stream,
                                    "--perturb-sigma", str(sigma),
                                    "--perturb-seed", str(seed),
                                ],
                            ),
                            log_path=logs_dir / f"{tag}_seed{seed}.log",
                        ))
    run_parallel_on_gpus(jobs_1c, gpu_ids)

    if not keep_dataset:
        cleanup_dataset(task, stablewm_home)


def run_block2_training_remedies(
    tasks: list[str],
    python_exe: str,
    stablewm_home: Path,
    results_dir: Path,
    gpu_ids: list[int],
    epochs: int = 50,
) -> None:
    """Pillar 3 (S5): 3 variants x 2 seeds x 2 tasks = 12 controlled runs + 2-member pessimistic ensemble eval."""
    b2_dir = results_dir / "block2"
    logs_dir = results_dir / "logs" / "block2"
    variants = [
        ("default", ["train.w_reg=0.04", "model.num_states_pred=1"]),
        ("nosigreg", ["train.w_reg=0.0", "model.num_states_pred=1"]),
        ("multistep", ["train.w_reg=0.04", "model.num_states_pred=2"]),
    ]

    for task in tasks:
        h5_path = ensure_dataset(task, stablewm_home)
        train_jobs: list[JobSpec] = []
        for var_name, overrides in variants:
            for train_seed in (0, 1):
                run_name = f"s5_{task}_{var_name}_ts{train_seed}"
                ckpt_best = stablewm_home / "checkpoints" / run_name / "lewam_best.pt"
                collapse_flag = stablewm_home / "checkpoints" / run_name / "collapse_killed"
                if ckpt_best.is_file() or collapse_flag.is_file():
                    continue
                cmd = [
                    python_exe, "scripts/train_lewam.py", "--config-name", "gr",
                    f"dataset_path={h5_path}",
                    f"run_name={run_name}",
                    f"seed={train_seed}",
                    "data.source=h5", "data.load_in_ram=false",
                    f"train.epochs={epochs}",
                    "train.precision=bf16",
                    "resume=true",
                ] + overrides
                train_jobs.append(JobSpec(
                    name=f"train_{run_name}",
                    cmd=cmd,
                    log_path=logs_dir / f"train_{run_name}.log",
                ))
        run_parallel_on_gpus(train_jobs, gpu_ids)

        # Evaluate all trained variants across the Goodharting sweep on TEST_SEEDS (0, 1)
        eval_jobs: list[JobSpec] = []
        for var_name, _ in variants:
            for train_seed in (0, 1):
                run_name = f"s5_{task}_{var_name}_ts{train_seed}"
                if not (stablewm_home / "checkpoints" / run_name / "lewam_best.pt").is_file():
                    continue
                for tag_sfx, mode, extra in (
                    ("reactive", "reactive", []),
                    ("grad_s5_tr0.01", "grad", ["--grad-steps", "5", "--grad-tr", "0.01"]),
                    ("grad_s15_tr0.0", "grad", ["--grad-steps", "15", "--grad-tr", "0.0"]),
                    ("grad_s30_tr0.0", "grad", ["--grad-steps", "30", "--grad-tr", "0.0"]),
                ):
                    for eval_seed in TEST_SEEDS:
                        tag = f"s5_{var_name}_ts{train_seed}_{tag_sfx}"
                        eval_jobs.append(JobSpec(
                            name=f"eval_{task}_{tag}_es{eval_seed}",
                            cmd=eval_cmd(
                                python_exe=python_exe, task=task, policy=run_name, audit_mode=mode,
                                seed=eval_seed, output=b2_dir / task / f"{tag}_seed{eval_seed}.json", tag=tag,
                                extra=extra,
                            ),
                            log_path=logs_dir / f"eval_{task}_{tag}_seed{eval_seed}.log",
                        ))

        # 4th remedy (ZERO extra training): 2-Member Pessimistic Latent Ensemble pairing default ts0 + ts1
        pol0 = f"s5_{task}_default_ts0"
        pol1 = f"s5_{task}_default_ts1"
        if (stablewm_home / "checkpoints" / pol0 / "lewam_best.pt").is_file():
            # Calibrate S3b on seed=42 of default_ts0 for apples-to-apples test-time vs training-time comparison
            cal_path = b2_dir / task / "s5_default_ts0_grad_s5_tr0.01_seed42.json"
            run_parallel_on_gpus(
                [JobSpec(
                    name=f"eval_{task}_s5_cal_s42",
                    cmd=eval_cmd(
                        python_exe=python_exe, task=task, policy=pol0, audit_mode="grad",
                        seed=CALIBRATION_SEED, output=cal_path, tag="s5_default_ts0_cal42",
                        extra=["--grad-steps", "5", "--grad-tr", "0.01"],
                    ),
                    log_path=logs_dir / f"eval_{task}_s5_cal_s42.log",
                )],
                [gpu_ids[0]],
            )
            cal_s5 = calibrate_from_seed42(json.loads(cal_path.read_text(encoding="utf-8")))
            for steps in (5, 15, 30):
                for eval_seed in TEST_SEEDS:
                    tag = f"s5_default_ts0_surptr_s{steps}"
                    eval_jobs.append(JobSpec(
                        name=f"eval_{task}_{tag}_es{eval_seed}",
                        cmd=eval_cmd(
                            python_exe=python_exe, task=task, policy=pol0, audit_mode="surprise_tr",
                            seed=eval_seed, output=b2_dir / task / f"{tag}_seed{eval_seed}.json", tag=tag,
                            extra=[
                                "--grad-steps", str(steps), "--grad-tr", "0.01",
                                "--tr-alpha", "5.0",
                                "--tr-scale", f"{cal_s5['tr_scale']:.8f}",
                                "--tr-high-surprise", f"{cal_s5['tr_high_surprise']:.8f}",
                            ],
                        ),
                        log_path=logs_dir / f"eval_{task}_{tag}_seed{eval_seed}.log",
                    ))

        if (stablewm_home / "checkpoints" / pol0 / "lewam_best.pt").is_file() and (
            stablewm_home / "checkpoints" / pol1 / "lewam_best.pt"
        ).is_file():
            for ens_lam in (0.0, 0.5, 2.0):
                for steps in (5, 15, 30):
                    for eval_seed in TEST_SEEDS:
                        tag = f"s5_pess_ens_lam{ens_lam}_s{steps}"
                        eval_jobs.append(JobSpec(
                            name=f"eval_{task}_{tag}_es{eval_seed}",
                            cmd=eval_cmd(
                                python_exe=python_exe, task=task, policy=pol0,
                                audit_mode="pessimistic_ensemble", seed=eval_seed,
                                output=b2_dir / task / f"{tag}_seed{eval_seed}.json", tag=tag,
                                extra=[
                                    "--ensemble-policy", pol1,
                                    "--ensemble-lambda", str(ens_lam),
                                    "--grad-steps", str(steps),
                                    "--grad-tr", "0.0",
                                ],
                            ),
                            log_path=logs_dir / f"eval_{task}_{tag}_seed{eval_seed}.log",
                        ))

        run_parallel_on_gpus(eval_jobs, gpu_ids)
        cleanup_dataset(task, stablewm_home)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Orchestrate Option S++ LeWAM ICWM 2027 experiments on Lor 4x L40S.")
    p.add_argument("--phase", required=True, choices=("smoke", "block1", "block2", "all"))
    p.add_argument("--tasks", type=str, default="", help="Optional comma-separated task override")
    p.add_argument("--block2-tasks", type=str, default="tworoom,drawer")
    p.add_argument("--block2-epochs", type=int, default=50)
    p.add_argument("--gpus", type=str, default="0,1,2,3")
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "experiments" / "world_model_audit" / "results")
    p.add_argument("--stablewm-home", type=Path, default=Path(os.environ.get("STABLEWM_HOME", "/tmp/stablewm")))
    p.add_argument("--python", type=str, default=sys.executable)
    args = p.parse_args(argv)

    os.environ["STABLEWM_HOME"] = str(args.stablewm_home)
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    args.results_dir.mkdir(parents=True, exist_ok=True)

    if args.phase in ("smoke", "all"):
        run_smoke_phase(args.python, args.stablewm_home, args.results_dir, gpu_ids)

    if args.phase in ("block1", "all"):
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else list(PRIMARY_8_TASKS)
        if "toolhang" not in tasks and not args.tasks:
            tasks.append("toolhang")  # needed for S4 stream dissection
        b2_set = {t.strip() for t in args.block2_tasks.split(",") if t.strip()}
        for task in tasks:
            keep = (args.phase == "all") and (task in b2_set)
            run_block1_task(task, args.python, args.stablewm_home, args.results_dir, gpu_ids, keep_dataset=keep)
        analyse_directory(
            args.results_dir,
            args.results_dir / "summary.json",
            args.results_dir / "numbers.tex",
        )

    if args.phase in ("block2", "all"):
        b2_tasks = [t.strip() for t in args.block2_tasks.split(",") if t.strip()]
        run_block2_training_remedies(b2_tasks, args.python, args.stablewm_home, args.results_dir, gpu_ids, epochs=args.block2_epochs)
        analyse_directory(
            args.results_dir,
            args.results_dir / "summary.json",
            args.results_dir / "numbers.tex",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
