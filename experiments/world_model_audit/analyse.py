"""Pre-registered statistical analysis, out-of-sample calibration, and LaTeX macro generation.

Strict anti-leakage rules:
- All thresholds, surprise medians, and random-gate rates are calibrated ONLY on seed=42.
- All primary paper metrics and CIs are computed ONLY on held-out test seeds (0, 1).
- Within-task fixed-horizon AUROC is computed separately per task and averaged across eligible
  tasks (>= min_per_class successes and failures); pooled AUROC is never reported as within-task.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from experiments.world_model_audit.benchmarks import CALIBRATION_SEED, TEST_SEEDS


SIGNAL_NAMES: tuple[str, ...] = (
    "surprise_1step",
    "open_loop_drift",
    "cost_opt",
    "cost_warm",
    "cost_drop",
    "proposal_dispersion",
    "plan_policy_drift",
    "goal_dist_now",
)


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(a_success: list[bool], b_success: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test for paired binary outcomes (A minus B)."""
    assert len(a_success) == len(b_success)
    n01 = sum(1 for a, b in zip(a_success, b_success) if (not a) and b)  # B wins
    n10 = sum(1 for a, b in zip(a_success, b_success) if a and (not b))  # A wins
    n_disc = n01 + n10
    p_val = 1.0 if n_disc == 0 else float(binomtest(n10, n_disc, 0.5, alternative="two-sided").pvalue)
    return {"a_only": n10, "b_only": n01, "discordant": n_disc, "p_value": p_val}


def paired_bootstrap_ci(
    a_vals: list[float] | np.ndarray,
    b_vals: list[float] | np.ndarray,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(A - B)."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0
    diff = a - b
    mean_diff = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"diff": mean_diff, "ci_lo": float(lo), "ci_hi": float(hi)}


def auroc_mann_whitney(y_true_failure: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact rank-based AUROC where y_true_failure=1 is the positive class (failure)."""
    y = np.asarray(y_true_failure, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    # Rank with average tie handling
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(ranks[y].sum())
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def episode_fixed_horizon_score(episode: dict[str, Any], signal: str, horizon_calls: int) -> float | None:
    """Mean of `signal` over the first `horizon_calls` replans (zero length bias)."""
    vals = [
        float(r[signal])
        for r in episode["replans"][:horizon_calls]
        if r.get(signal) is not None and np.isfinite(r[signal])
    ]
    if not vals:
        return None
    return float(np.mean(vals))


def calibrate_online_threshold(
    cal_episodes: list[dict[str, Any]],
    signal: str,
    keep_ok_frac: float = 0.95,
    ma_window: int = 3,
) -> float:
    """Choose threshold tau on calibration episodes so >= keep_ok_frac of succeeding episodes never trigger."""
    ok_peaks: list[float] = []
    for ep in cal_episodes:
        if not ep["success"]:
            continue
        series = _causal_ma_series(ep["replans"], signal, ma_window=ma_window)
        finite = [x for x in series if x is not None]
        if finite:
            ok_peaks.append(max(finite))
    if not ok_peaks:
        return float("inf")
    return float(np.quantile(np.asarray(ok_peaks, dtype=np.float64), keep_ok_frac))


def _causal_ma_series(replans: list[dict[str, Any]], signal: str, ma_window: int = 3) -> list[float | None]:
    out: list[float | None] = []
    buf: list[float] = []
    for r in replans:
        v = r.get(signal)
        if v is not None and np.isfinite(v):
            buf.append(float(v))
            out.append(float(np.mean(buf[-ma_window:])))
        else:
            out.append(None)
    return out


def evaluate_online_alarm(
    test_episodes: list[dict[str, Any]],
    signal: str,
    threshold: float,
    ma_window: int = 3,
) -> dict[str, Any]:
    """Evaluate a fixed out-of-sample threshold on held-out episodes: ok kept & failing steps saved."""
    n_ok = sum(1 for ep in test_episodes if ep["success"])
    n_fail = sum(1 for ep in test_episodes if not ep["success"])
    ok_kept = 0
    fail_caught = 0
    total_fail_replans = 0
    saved_fail_replans = 0

    for ep in test_episodes:
        replans = ep["replans"]
        series = _causal_ma_series(replans, signal, ma_window=ma_window)
        trigger_idx = next((idx for idx, val in enumerate(series) if val is not None and val > threshold), None)
        if ep["success"]:
            if trigger_idx is None:
                ok_kept += 1
        else:
            L = len(replans)
            total_fail_replans += L
            if trigger_idx is not None:
                fail_caught += 1
                saved_fail_replans += max(0, L - (trigger_idx + 1))

    return {
        "threshold": threshold if np.isfinite(threshold) else None,
        "n_ok": n_ok,
        "n_fail": n_fail,
        "ok_kept_rate": float(ok_kept / n_ok) if n_ok else None,
        "fail_caught_rate": float(fail_caught / n_fail) if n_fail else None,
        "fail_steps_saved_rate": float(saved_fail_replans / total_fail_replans) if total_fail_replans else None,
    }


def evaluate_timer_alarm(cal_episodes: list[dict[str, Any]], test_episodes: list[dict[str, Any]], keep_ok_frac: float = 0.95) -> dict[str, Any]:
    """Mandatory timer baseline: trigger when replan_idx exceeds the keep_ok_frac quantile of cal OK lengths."""
    ok_lens = [len(ep["replans"]) for ep in cal_episodes if ep["success"]]
    tau_len = float(np.quantile(ok_lens, keep_ok_frac)) if ok_lens else float("inf")
    n_ok = sum(1 for ep in test_episodes if ep["success"])
    n_fail = sum(1 for ep in test_episodes if not ep["success"])
    ok_kept = sum(1 for ep in test_episodes if ep["success"] and len(ep["replans"]) <= tau_len)
    total_fail = sum(len(ep["replans"]) for ep in test_episodes if not ep["success"])
    saved_fail = 0
    caught = 0
    for ep in test_episodes:
        if ep["success"]:
            continue
        L = len(ep["replans"])
        if L > tau_len:
            caught += 1
            saved_fail += max(0, L - int(math.floor(tau_len)) - 1)
    return {
        "threshold_replans": tau_len if np.isfinite(tau_len) else None,
        "ok_kept_rate": float(ok_kept / n_ok) if n_ok else None,
        "fail_caught_rate": float(caught / n_fail) if n_fail else None,
        "fail_steps_saved_rate": float(saved_fail / total_fail) if total_fail else None,
    }


def calibrate_from_seed42(
    seed42_result: dict[str, Any],
    gate_signal: str = "surprise_1step",
    target_plan_frac: float = 0.30,
) -> dict[str, Any]:
    """Fit S3a gate threshold and S3b surprise scale strictly on seed=42 episodes."""
    episodes = seed42_result["episodes"]
    all_sig = [
        float(r[gate_signal])
        for ep in episodes
        for r in ep["replans"]
        if r["replan_idx"] >= 1 and r.get(gate_signal) is not None and np.isfinite(r[gate_signal])
    ]
    all_surp = [
        float(r["surprise_1step"])
        for ep in episodes
        for r in ep["replans"]
        if r.get("surprise_1step") is not None and np.isfinite(r["surprise_1step"])
    ]
    gate_thresh = float(np.quantile(all_sig, 1.0 - target_plan_frac)) if all_sig else float("inf")
    surp_med = float(np.median(all_surp)) if all_surp else 1.0
    surp_p90 = float(np.quantile(all_surp, 0.90)) if all_surp else 2.0

    # Empirical per-replan trigger probability on seed=42 for matched Random-Timing
    max_r = max((len(ep["replans"]) for ep in episodes), default=1)
    step_probs: list[float] = []
    for k in range(max_r):
        vals_k = [
            float(ep["replans"][k][gate_signal])
            for ep in episodes
            if len(ep["replans"]) > k
            and ep["replans"][k].get(gate_signal) is not None
            and np.isfinite(ep["replans"][k][gate_signal])
        ]
        if k == 0 or not vals_k:
            step_probs.append(0.0)
        else:
            step_probs.append(float(np.mean([v > gate_thresh for v in vals_k])))

    return {
        "task": seed42_result["task"],
        "calibration_seed": CALIBRATION_SEED,
        "gate_signal": gate_signal,
        "target_plan_frac": target_plan_frac,
        "gate_threshold": gate_thresh,
        "tr_scale": max(surp_med, 1e-6),
        "tr_high_surprise": surp_p90,
        "seed42_step_probs": step_probs,
    }


def empirical_step_call_probs(adaptive_results: list[dict[str, Any]]) -> list[float]:
    """Compute exact per-replan-index empirical planning rate from adaptive_gate runs (for matched random_gate)."""
    episodes = [ep for res in adaptive_results for ep in res["episodes"]]
    max_r = max((len(ep["replans"]) for ep in episodes), default=1)
    probs: list[float] = []
    for k in range(max_r):
        called = [1.0 if ep["replans"][k]["plan_called"] else 0.0 for ep in episodes if len(ep["replans"]) > k]
        probs.append(float(np.mean(called)) if called else 0.0)
    return probs


def within_task_early_warning_summary(
    results_by_task_seed: dict[tuple[str, int], dict[str, Any]],
    horizon_calls: int = 4,
    min_per_class: int = 3,
) -> dict[str, Any]:
    """Compute strictly out-of-sample within-task AUROC and online alarm metrics across tasks."""
    tasks = sorted({t for t, _ in results_by_task_seed})
    per_signal_aurocs: dict[str, list[float]] = {sig: [] for sig in SIGNAL_NAMES}
    per_task_detail: dict[str, Any] = {}

    for task in tasks:
        if (task, CALIBRATION_SEED) not in results_by_task_seed:
            continue
        cal_eps = results_by_task_seed[(task, CALIBRATION_SEED)]["episodes"]
        test_eps = []
        for s in TEST_SEEDS:
            if (task, s) in results_by_task_seed:
                test_eps.extend(results_by_task_seed[(task, s)]["episodes"])
        if not test_eps:
            continue

        n_ok = sum(1 for ep in test_eps if ep["success"])
        n_fail = len(test_eps) - n_ok
        task_info: dict[str, Any] = {"n_test": len(test_eps), "n_ok": n_ok, "n_fail": n_fail, "signals": {}}
        task_info["timer_alarm"] = evaluate_timer_alarm(cal_eps, test_eps)

        for sig in SIGNAL_NAMES:
            y_fail = np.array([not ep["success"] for ep in test_eps], dtype=bool)
            scores = np.array([
                episode_fixed_horizon_score(ep, sig, horizon_calls) if episode_fixed_horizon_score(ep, sig, horizon_calls) is not None else np.nan
                for ep in test_eps
            ], dtype=np.float64)
            auroc = auroc_mann_whitney(y_fail, scores) if (n_ok >= min_per_class and n_fail >= min_per_class) else None
            tau = calibrate_online_threshold(cal_eps, sig, keep_ok_frac=0.95)
            alarm = evaluate_online_alarm(test_eps, sig, tau)
            task_info["signals"][sig] = {"within_task_auroc": auroc, "online_alarm": alarm}
            if auroc is not None:
                per_signal_aurocs[sig].append(auroc)
        per_task_detail[task] = task_info

    macro_auroc = {
        sig: (float(np.mean(vals)) if vals else None)
        for sig, vals in per_signal_aurocs.items()
    }
    return {"horizon_calls": horizon_calls, "macro_within_task_auroc": macro_auroc, "per_task": per_task_detail}


def write_latex_macros(summary: dict[str, Any], out_tex: Path) -> None:
    """Emit auto-generated LaTeX macros so paper prose never hand-types numbers."""
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Auto-generated by experiments/world_model_audit/analyse.py -- DO NOT EDIT BY HAND"]

    def _safe_name(s: str) -> str:
        return "".join(ch for ch in s.title() if ch.isalpha())

    for key, val in sorted(summary.get("flat_macros", {}).items()):
        macro = _safe_name(key)
        if not macro:
            continue
        lines.append(f"\\newcommand{{\\audit{macro}}}{{{val}}}")
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_all_results(results_dir: Path) -> list[dict[str, Any]]:
    loaded = []
    for path in sorted(results_dir.rglob("*.json")):
        if path.name in ("summary.json", "calibration.json", "smoke_report.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "episodes" in data and "task" in data:
            data["_path"] = str(path)
            loaded.append(data)
    return loaded


def analyse_directory(results_dir: Path, out_json: Path, out_tex: Path | None = None) -> dict[str, Any]:
    all_runs = load_all_results(results_dir)
    by_tag_task_seed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for run in all_runs:
        by_tag_task_seed[(run["tag"], run["task"], int(run["seed"]))] = run

    # Aggregate held-out test success rate per (tag, task)
    table_rows = []
    tags = sorted({t for t, _, _ in by_tag_task_seed})
    for tag in tags:
        tasks = sorted({tk for tg, tk, _ in by_tag_task_seed if tg == tag})
        for task in tasks:
            test_eps = []
            for s in TEST_SEEDS:
                if (tag, task, s) in by_tag_task_seed:
                    test_eps.extend(by_tag_task_seed[(tag, task, s)]["episodes"])
            if not test_eps:
                continue
            k = sum(1 for ep in test_eps if ep["success"])
            n = len(test_eps)
            lo, hi = wilson_ci(k, n)
            plan_frac = float(np.mean([
                r["plan_called"] for ep in test_eps for r in ep["replans"]
            ])) if any(ep["replans"] for ep in test_eps) else 0.0
            cost_opts = [r["cost_opt"] for ep in test_eps for r in ep["replans"] if r.get("cost_opt") is not None]
            cost_drops = [r["cost_drop"] for ep in test_eps for r in ep["replans"] if r.get("cost_drop") is not None]
            table_rows.append({
                "tag": tag,
                "task": task,
                "n_test": n,
                "success_count": k,
                "success_rate": k / n,
                "wilson_lo": lo,
                "wilson_hi": hi,
                "plan_call_fraction": plan_frac,
                "mean_cost_opt": float(np.mean(cost_opts)) if cost_opts else None,
                "mean_cost_drop": float(np.mean(cost_drops)) if cost_drops else None,
            })

    # Within-task early warning on default grad_steps=5, grad_tr=0.01 runs
    default_grad = {
        (tk, sd): r
        for (tg, tk, sd), r in by_tag_task_seed.items()
        if tg == "s1_grad_s5_tr0.01"
    }
    ew_h4 = within_task_early_warning_summary(default_grad, horizon_calls=4) if default_grad else {}
    ew_h2 = within_task_early_warning_summary(default_grad, horizon_calls=2) if default_grad else {}

    summary = {
        "num_result_files": len(all_runs),
        "table_rows": table_rows,
        "early_warning_h2": ew_h2,
        "early_warning_h4": ew_h4,
        "flat_macros": {
            "numRuns": str(len(all_runs)),
            "numTasks": str(len({r["task"] for r in all_runs})),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if out_tex is not None:
        write_latex_macros(summary, out_tex)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyse LeWAM world-model audit results.")
    p.add_argument("--results-dir", required=True, type=Path)
    p.add_argument("--out-json", required=True, type=Path)
    p.add_argument("--out-tex", type=Path, default=None)
    args = p.parse_args(argv)
    summary = analyse_directory(args.results_dir, args.out_json, args.out_tex)
    print(f"[analyse] loaded {summary['num_result_files']} runs -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
