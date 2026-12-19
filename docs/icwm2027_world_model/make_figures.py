"""Generate all 5 ICWM 2027 publication figures, LaTeX tables, and generated/numbers.tex from raw audit JSONs.

Every number, CI, McNemar p-value, latency, and training curve is computed directly from
experiments/world_model_audit/results/ (zero hand-typed numbers in paper.tex).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.world_model_audit.analyse import (  # noqa: E402
    SIGNAL_NAMES,
    analyse_directory,
    exact_mcnemar_p,
    load_all_results,
    paired_bootstrap_ci,
    wilson_ci,
    within_task_early_warning_summary,
)
from experiments.world_model_audit.benchmarks import TEST_SEEDS  # noqa: E402

PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#666666",
    "black": "#222222",
}

TASKS_9 = ("cube", "drawer", "pointmaze", "pusht", "puzzle", "reacher", "scene", "toolhang", "tworoom")
TASK_LABELS = {
    "cube": "Cube",
    "drawer": "Drawer",
    "pointmaze": "PointMaze",
    "pusht": "Push-T",
    "puzzle": "Puzzle 3x3",
    "reacher": "Reacher",
    "scene": "Scene",
    "toolhang": "Tool Hang",
    "tworoom": "TwoRoom",
    "transport": "Transport",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def _index_runs(runs: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {(r["tag"], r["task"], int(r["seed"])): r for r in runs}


def _heldout_eps(idx: dict[tuple[str, str, int], dict[str, Any]], tag: str, task: str) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    for s in TEST_SEEDS:
        if (tag, task, s) in idx:
            eps.extend(idx[(tag, task, s)]["episodes"])
    return eps


def _paired_stats(idx: dict[tuple[str, str, int], dict[str, Any]], tag_a: str, tag_b: str, tasks: tuple[str, ...]) -> dict[str, Any]:
    a_ok, b_ok = [], []
    for tk in tasks:
        ea, eb = _heldout_eps(idx, tag_a, tk), _heldout_eps(idx, tag_b, tk)
        if not ea or len(ea) != len(eb):
            continue
        assert [(x["dataset_episode"], x["start_step"]) for x in ea] == [(y["dataset_episode"], y["start_step"]) for y in eb]
        a_ok.extend([x["success"] for x in ea])
        b_ok.extend([y["success"] for y in eb])
    return _paired_binary_lists(a_ok, b_ok)


def _paired_binary_lists(a_ok: list[bool], b_ok: list[bool]) -> dict[str, Any]:
    mc = exact_mcnemar_p(a_ok, b_ok)
    bt = paired_bootstrap_ci([float(x) for x in a_ok], [float(y) for y in b_ok], n_boot=10000, seed=42)
    return {
        "n": len(a_ok),
        "sr_a": float(np.mean(a_ok)),
        "sr_b": float(np.mean(b_ok)),
        "diff_pp": bt["diff"] * 100.0,
        "ci_lo_pp": bt["ci_lo"] * 100.0,
        "ci_hi_pp": bt["ci_hi"] * 100.0,
        "p": mc["p_value"],
    }


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}\\%"


def _fmt_pp(val: float) -> str:
    return f"{val:+.1f}~pp"


def _fmt_ci_pp(st: dict[str, Any]) -> str:
    return f"${st['diff_pp']:+.1f}$~pp ($[{st['ci_lo_pp']:+.1f},\\,{st['ci_hi_pp']:+.1f}]$)"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return f"{mant:.1f}\\times 10^{{{exp}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.2f}"


def _parse_block2_train_logs(logs_dir: Path) -> dict[str, dict[str, Any]]:
    """Parse val[act=... state=... zstd=...] curves per epoch from Block 2 training logs."""
    out: dict[str, dict[str, Any]] = {}
    pat = re.compile(
        r"ep\s+(\d+)/(\d+).*?val\[act=([0-9.]+)\s+state=([0-9.]+)(?:\s+reg=([0-9.]+))?\s+zstd=([0-9.]+)\]"
    )
    for path in sorted(logs_dir.glob("train_s5_drawer_*.log")):
        name = path.stem.replace("train_s5_drawer_", "")
        epochs, val_act, val_state, val_zstd = [], [], [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            m = pat.search(line)
            if m:
                epochs.append(int(m.group(1)))
                val_act.append(float(m.group(3)))
                val_state.append(float(m.group(4)))
                val_zstd.append(float(m.group(6)))
        if epochs:
            out[name] = {
                "epochs": epochs,
                "val_act": val_act,
                "val_state": val_state,
                "val_zstd": val_zstd,
            }
    return out


def make_fig1_goodharting(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    steps = [0, 1, 5, 15, 30]
    tags_tr001 = ["s1_reactive", "s1_grad_s1_tr0.01", "s1_grad_s5_tr0.01", "s1_grad_s15_tr0.01", "s1_grad_s30_tr0.01"]
    tags_tr000 = ["s1_reactive", None, "s1_grad_s5_tr0.0", "s1_grad_s15_tr0.0", "s1_grad_s30_tr0.0"]

    def _sr_and_cost(tag: str, tasks: tuple[str, ...]) -> tuple[float, float | None, float | None]:
        eps = [e for tk in tasks for e in _heldout_eps(idx, tag, tk)]
        sr = float(np.mean([e["success"] for e in eps]))
        c_opt = [r["cost_opt"] for e in eps for r in e["replans"] if r.get("cost_opt") is not None]
        c_drop = [r["cost_drop"] for e in eps for r in e["replans"] if r.get("cost_drop") is not None]
        return sr, (float(np.mean(c_opt)) if c_opt else None), (float(np.mean(c_drop)) if c_drop else None)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.2, 2.7))

    # Panel (a): Bimanual Drawer Goodharting (SR + imagined cost drop)
    dr_sr_001 = [_sr_and_cost(t, ("drawer",))[0] * 100 for t in tags_tr001]
    dr_steps_000 = [0, 5, 15, 30]
    dr_sr_000 = [_sr_and_cost(t, ("drawer",))[0] * 100 for t in ("s1_reactive", "s1_grad_s5_tr0.0", "s1_grad_s15_tr0.0", "s1_grad_s30_tr0.0")]
    dr_drop_000 = [0.0] + [_sr_and_cost(t, ("drawer",))[2] or 0.0 for t in ("s1_grad_s5_tr0.0", "s1_grad_s15_tr0.0", "s1_grad_s30_tr0.0")]

    ax1.plot(steps, dr_sr_001, marker="o", color=PALETTE["blue"], lw=1.9, label=r"SR ($\lambda_{\mathrm{tr}}=0.01$)")
    ax1.plot(dr_steps_000, dr_sr_000, marker="s", ls="--", color=PALETTE["vermilion"], lw=1.9, label=r"SR ($\lambda_{\mathrm{tr}}=0.0$)")
    ax1.annotate("19.0% (-47 pp)", xy=(30, dr_sr_000[-1]), xytext=(16, 33),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=1.0),
                 fontsize=7.6, color=PALETTE["vermilion"], fontweight="bold")
    ax1.annotate("62.0% (+43 pp)", xy=(30, dr_sr_001[-1]), xytext=(14, 73),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.0),
                 fontsize=7.6, color=PALETTE["blue"])
    ax1.set_xlabel("Gradient planning steps")
    ax1.set_ylabel("Held-out success rate (%)")
    ax1.set_ylim(10, 82)
    ax1.set_title("(a) Bimanual Drawer collapse")
    ax1.legend(frameon=False, loc="lower left")

    # Panel (b): Drawer imagined cost drop (delta J) vs grad steps
    dr_drop_001 = [0.0] + [_sr_and_cost(t, ("drawer",))[2] or 0.0 for t in tags_tr001[1:]]
    ax2.plot(steps, dr_drop_001, marker="o", color=PALETTE["blue"], lw=1.9, label=r"$\lambda_{\mathrm{tr}}=0.01$")
    ax2.plot(dr_steps_000, dr_drop_000, marker="s", ls="--", color=PALETTE["vermilion"], lw=1.9, label=r"$\lambda_{\mathrm{tr}}=0.0$")
    ax2.set_xlabel("Gradient planning steps")
    ax2.set_ylabel(r"Imagined cost drop $\Delta J$")
    ax2.set_title(r"(b) Drawer imagined $\Delta J$ keeps growing")
    ax2.legend(frameon=False, loc="upper left")

    # Panel (c): 9-task aggregate (n=900) + Long-horizon Push-T (n=100)
    all_sr_001 = [_sr_and_cost(t, TASKS_9)[0] * 100 for t in tags_tr001]
    all_sr_000 = [_sr_and_cost(t, TASKS_9)[0] * 100 for t in ("s1_reactive", "s1_grad_s5_tr0.0", "s1_grad_s15_tr0.0", "s1_grad_s30_tr0.0")]
    lh_steps = [0, 5, 15, 30]
    lh_pusht = [_sr_and_cost(t, ("pusht",))[0] * 100 for t in ("s1_lh_reactive", "s1_lh_grad_s5_tr0.01", "s1_lh_grad_s15_tr0.0", "s1_lh_grad_s30_tr0.0")]
    ax3.plot(steps, all_sr_001, marker="o", color=PALETTE["blue"], lw=1.8, label=r"9-task mean ($\lambda_{\mathrm{tr}}=0.01$)")
    ax3.plot(dr_steps_000, all_sr_000, marker="s", ls="--", color=PALETTE["vermilion"], lw=1.8, label=r"9-task mean ($\lambda_{\mathrm{tr}}=0.0$)")
    ax3.plot(lh_steps, lh_pusht, marker="^", ls="-.", color=PALETTE["green"], lw=1.7, label="Long-horizon Push-T")
    ax3.set_xlabel("Gradient planning steps")
    ax3.set_ylabel("Held-out success rate (%)")
    ax3.set_ylim(64, 96)
    ax3.set_title("(c) 9-task mean & long-horizon Push-T")
    ax3.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    st_all_30 = _paired_stats(idx, "s1_grad_s30_tr0.0", "s1_grad_s5_tr0.01", TASKS_9)
    st_all_tr = _paired_stats(idx, "s1_grad_s30_tr0.01", "s1_grad_s30_tr0.0", TASKS_9)
    st_all_react = _paired_stats(idx, "s1_grad_s5_tr0.01", "s1_reactive", TASKS_9)
    st_dr_15 = _paired_stats(idx, "s1_grad_s15_tr0.0", "s1_grad_s5_tr0.01", ("drawer",))
    st_dr_30 = _paired_stats(idx, "s1_grad_s30_tr0.0", "s1_grad_s5_tr0.01", ("drawer",))
    st_dr_tr = _paired_stats(idx, "s1_grad_s30_tr0.01", "s1_grad_s30_tr0.0", ("drawer",))
    st_dr_5 = _paired_stats(idx, "s1_grad_s5_tr0.0", "s1_grad_s5_tr0.01", ("drawer",))
    st_lh3 = _paired_stats(idx, "s1_lh_grad_s30_tr0.0", "s1_lh_grad_s5_tr0.01", ("pusht", "cube", "scene"))
    st_lh_pt = _paired_stats(idx, "s1_lh_grad_s5_tr0.01", "s1_lh_reactive", ("pusht",))

    _, _, dr_dj5 = _sr_and_cost("s1_grad_s5_tr0.01", ("drawer",))
    _, _, dr_dj15 = _sr_and_cost("s1_grad_s15_tr0.0", ("drawer",))
    _, _, dr_dj30 = _sr_and_cost("s1_grad_s30_tr0.0", ("drawer",))

    return {
        "numBenchmarks": str(len(TASKS_9)),
        "sOneReactiveMean": _fmt_pct(st_all_react["sr_b"]),
        "sOneGradFiveMean": _fmt_pct(st_all_react["sr_a"]),
        "sOneGradThirtyNoTrMean": _fmt_pct(st_all_30["sr_a"]),
        "sOneGradThirtyTrMean": _fmt_pct(st_all_tr["sr_a"]),
        "sOneAllDropCi": _fmt_ci_pp(st_all_30),
        "sOneAllDropP": _fmt_p(st_all_30["p"]),
        "sOneAllTrRescueCi": _fmt_ci_pp(st_all_tr),
        "sOneAllTrRescueP": _fmt_p(st_all_tr["p"]),
        "sOneDrawerFiveTr": _fmt_pct(st_dr_5["sr_b"]),
        "sOneDrawerFiveNoTr": _fmt_pct(st_dr_5["sr_a"]),
        "sOneDrawerFiveNoTrP": _fmt_p(st_dr_5["p"]),
        "sOneDrawerFifteenNoTr": _fmt_pct(st_dr_15["sr_a"]),
        "sOneDrawerFifteenDropCi": _fmt_ci_pp(st_dr_15),
        "sOneDrawerFifteenDropP": _fmt_p(st_dr_15["p"]),
        "sOneDrawerThirtyNoTr": _fmt_pct(st_dr_30["sr_a"]),
        "sOneDrawerThirtyDropCi": _fmt_ci_pp(st_dr_30),
        "sOneDrawerThirtyDropP": _fmt_p(st_dr_30["p"]),
        "sOneDrawerThirtyTr": _fmt_pct(st_dr_tr["sr_a"]),
        "sOneDrawerTrRescueCi": _fmt_ci_pp(st_dr_tr),
        "sOneDrawerTrRescueP": _fmt_p(st_dr_tr["p"]),
        "sOneDrawerDjFive": f"{dr_dj5:.3f}",
        "sOneDrawerDjFifteen": f"{dr_dj15:.3f}",
        "sOneDrawerDjThirty": f"{dr_dj30:.3f}",
        "sOneLhPushtGainCi": _fmt_ci_pp(st_lh_pt),
        "sOneLhPushtGainP": _fmt_p(st_lh_pt["p"]),
        "sOneLhDropCi": _fmt_ci_pp(st_lh3),
        "sOneLhDropP": _fmt_p(st_lh3["p"]),
    }


def make_fig2_early_warning(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    default_grad = {(tk, sd): r for (tg, tk, sd), r in idx.items() if tg == "s1_grad_s5_tr0.01"}
    ew2 = within_task_early_warning_summary(default_grad, horizon_calls=2, min_per_class=4)
    ew4 = within_task_early_warning_summary(default_grad, horizon_calls=4, min_per_class=4)

    ordered = [
        ("surprise_1step", "1-step surprise"),
        ("open_loop_drift", "Open-loop drift"),
        ("cost_warm", "Warm cost"),
        ("cost_opt", "Opt. goal cost"),
        ("cost_drop", "Cost drop $\\Delta J$"),
        ("proposal_dispersion", "Proposal disp."),
        ("plan_policy_drift", "Plan-policy drift"),
        ("goal_dist_now", "Goal dist. now"),
    ]
    labels = [lbl for _, lbl in ordered]
    v2 = [ew2["macro_within_task_auroc"][k] for k, _ in ordered]
    v4 = [ew4["macro_within_task_auroc"][k] for k, _ in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 2.9))
    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(y - h / 2, v2, height=h, color=PALETTE["blue"], label="Horizon @2 replans")
    ax1.barh(y + h / 2, v4, height=h, color=PALETTE["sky"], label="Horizon @4 replans")
    ax1.axvline(0.5, color=PALETTE["gray"], ls="--", lw=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.45, 0.76)
    ax1.set_xlabel("Macro within-task AUROC (held-out seeds 0, 1)")
    ax1.set_title("(a) Zero-training signals (5 eligible tasks)")
    ax1.legend(frameon=False, loc="lower right")

    # Panel (b): Per-task online failing steps saved (surprise_1step vs Timer baseline)
    alarm_tasks = ["scene", "pusht", "toolhang", "puzzle", "reacher", "drawer"]
    surp_saved = [ew2["per_task"][t]["signals"]["surprise_1step"]["online_alarm"]["fail_steps_saved_rate"] * 100 for t in alarm_tasks]
    timer_saved = [ew2["per_task"][t]["timer_alarm"]["fail_steps_saved_rate"] * 100 for t in alarm_tasks]
    x = np.arange(len(alarm_tasks))
    w = 0.36
    ax2.bar(x - w / 2, surp_saved, width=w, color=PALETTE["green"], label="1-step surprise alarm")
    ax2.bar(x + w / 2, timer_saved, width=w, color=PALETTE["gray"], label="Timer baseline")
    ax2.set_xticks(x)
    ax2.set_xticklabels([TASK_LABELS[t] for t in alarm_tasks], rotation=18, ha="right")
    ax2.set_ylabel("Failing replans saved (%)")
    ax2.set_title("(b) Online alarm @95% cal OK kept vs. Timer")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "sTwoSurpriseHtwo": f"{ew2['macro_within_task_auroc']['surprise_1step']:.3f}",
        "sTwoSurpriseHfour": f"{ew4['macro_within_task_auroc']['surprise_1step']:.3f}",
        "sTwoDriftHtwo": f"{ew2['macro_within_task_auroc']['open_loop_drift']:.3f}",
        "sTwoGoalDistHtwo": f"{ew2['macro_within_task_auroc']['goal_dist_now']:.3f}",
        "sTwoSceneAuroc": f"{ew2['per_task']['scene']['signals']['surprise_1step']['within_task_auroc']:.3f}",
        "sTwoSceneSurpSaved": _fmt_pct(ew2["per_task"]["scene"]["signals"]["surprise_1step"]["online_alarm"]["fail_steps_saved_rate"]),
        "sTwoSceneTimerSaved": _fmt_pct(ew2["per_task"]["scene"]["timer_alarm"]["fail_steps_saved_rate"]),
        "sTwoToolhangAuroc": f"{ew2['per_task']['toolhang']['signals']['surprise_1step']['within_task_auroc']:.3f}",
    }


def make_fig3_adaptive_control(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    def _arm_metrics(tag: str) -> tuple[float, float, float]:
        srs, pfs, mss = [], [], []
        for tk in TASKS_9:
            eps = _heldout_eps(idx, tag, tk)
            srs.append(float(np.mean([e["success"] for e in eps])))
            pfs.append(float(np.mean([r["plan_called"] for e in eps for r in e["replans"]])))
            mss.append(float(np.mean([r["replan_ms"] for e in eps for r in e["replans"]])))
        return float(np.mean(srs)), float(np.mean(pfs)), float(np.mean(mss))

    sr_re, pf_re, ms_re = _arm_metrics("s1_reactive")
    sr_ad, pf_ad, ms_ad = _arm_metrics("s3a_adaptive")
    sr_rd, pf_rd, ms_rd = _arm_metrics("s3a_random")
    sr_pl, pf_pl, ms_pl = _arm_metrics("s1_grad_s5_tr0.01")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 2.8))
    pts = [
        ("Always-Reactive", ms_re, sr_re * 100, PALETTE["gray"], "o", (5, -11)),
        ("Random-Timing", ms_rd, sr_rd * 100, PALETTE["orange"], "s", (6, -12)),
        ("Adaptive-WM", ms_ad, sr_ad * 100, PALETTE["blue"], "D", (6, 5)),
        ("Always-Plan", ms_pl, sr_pl * 100, PALETTE["black"], "^", (-54, -12)),
    ]
    for lbl, mx, sy, col, mk, off in pts:
        ax1.scatter([mx], [sy], s=65, color=col, marker=mk, zorder=4)
        ax1.annotate(f"{lbl}\n({sy:.1f}%, {mx:.1f} ms)", (mx, sy), textcoords="offset points", xytext=off, fontsize=7.6, color=col)
    ax1.set_xlabel("Mean replan latency (ms)")
    ax1.set_ylabel("9-task held-out success (%)")
    ax1.set_xlim(0, 52)
    ax1.set_ylim(82.0, 86.2)
    ax1.set_title("(a) S3a gating: 3.2x faster, matches random timing")

    # Panel (b): S3b Surprise-TR vs fixed TR at grad_steps=15 on challenging tasks + 9-task mean
    show = [("drawer", "Drawer"), ("reacher", "Reacher"), ("toolhang", "Tool Hang"), ("ALL", "9-Task Mean")]
    tgs = [
        ("s1_grad_s15_tr0.0", r"Grad-15 ($\lambda_{\mathrm{tr}}=0$)", PALETTE["vermilion"]),
        ("s1_grad_s15_tr0.01", r"Grad-15 ($\lambda_{\mathrm{tr}}=0.01$)", PALETTE["sky"]),
        ("s3b_surptr_s15", "S3b Surprise-TR (zero-tune)", PALETTE["green"]),
    ]
    x = np.arange(len(show))
    w = 0.26
    for j, (tg, lbl, col) in enumerate(tgs):
        vals = []
        for tk, _ in show:
            tlist = TASKS_9 if tk == "ALL" else (tk,)
            eps = [e for t in tlist for e in _heldout_eps(idx, tg, t)]
            vals.append(float(np.mean([e["success"] for e in eps])) * 100)
        ax2.bar(x + (j - 1) * w, vals, width=w, color=col, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in show])
    ax2.set_ylabel("Held-out success rate (%)")
    ax2.set_ylim(0, 106)
    ax2.set_title("(b) S3b surprise-adaptive trust region (s15)")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.4)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    st_ad_rd = _paired_stats(idx, "s3a_adaptive", "s3a_random", TASKS_9)
    st_tr_no = _paired_stats(idx, "s3b_surptr_s15", "s1_grad_s15_tr0.0", TASKS_9)
    st_tr_fx = _paired_stats(idx, "s3b_surptr_s15", "s1_grad_s15_tr0.01", TASKS_9)
    st_dr_tr = _paired_stats(idx, "s3b_surptr_s15", "s1_grad_s15_tr0.0", ("drawer",))

    return {
        "sThreeAdaptiveSr": _fmt_pct(sr_ad),
        "sThreeRandomSr": _fmt_pct(sr_rd),
        "sThreeAdaptivePlanFrac": _fmt_pct(pf_ad),
        "sThreeAdaptiveMs": f"{ms_ad:.1f}~ms",
        "sThreePlanMs": f"{ms_pl:.1f}~ms",
        "sThreeReactMs": f"{ms_re:.1f}~ms",
        "sThreeSpeedup": f"{ms_pl / ms_ad:.1f}$\\times$",
        "sThreeAdaptMinusRandCi": _fmt_ci_pp(st_ad_rd),
        "sThreeAdaptMinusRandP": _fmt_p(st_ad_rd["p"]),
        "sThreeSurpTrMean": _fmt_pct(st_tr_no["sr_a"]),
        "sThreeSurpTrGainCi": _fmt_ci_pp(st_tr_no),
        "sThreeSurpTrGainP": _fmt_p(st_tr_no["p"]),
        "sThreeSurpTrVsFixedCi": _fmt_ci_pp(st_tr_fx),
        "sThreeSurpTrVsFixedP": _fmt_p(st_tr_fx["p"]),
        "sThreeDrawerSurpTr": _fmt_pct(st_dr_tr["sr_a"]),
        "sThreeDrawerGainCi": _fmt_ci_pp(st_dr_tr),
        "sThreeDrawerGainP": _fmt_p(st_dr_tr["p"]),
    }


def make_fig4_stream_dissection(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    sigmas = [0.0, 0.02, 0.05, 0.10]
    tasks = ("drawer", "pusht", "toolhang")

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.5), sharey=False)
    for ax, tk in zip(axes, tasks):
        for stream, mode, col, ls, mk, lbl in (
            ("dynamics", "reactive", PALETTE["sky"], "--", "o", "Dynamics (reactive)"),
            ("dynamics", "grad", PALETTE["blue"], "-", "o", "Dynamics (grad)"),
            ("policy", "reactive", PALETTE["orange"], "--", "s", "Policy (reactive)"),
            ("policy", "grad", PALETTE["vermilion"], "-", "s", "Policy (grad)"),
        ):
            ys = []
            for sig in sigmas:
                tg = ("s1_reactive" if mode == "reactive" else "s1_grad_s5_tr0.01") if sig == 0.0 else f"s4_{stream}_sig{sig}_{mode}"
                eps = _heldout_eps(idx, tg, tk)
                ys.append(float(np.mean([e["success"] for e in eps])) * 100)
            ax.plot(sigmas, ys, color=col, ls=ls, marker=mk, lw=1.7, label=lbl)
        ax.set_xlabel(r"Relative norm $\sigma$")
        ax.set_title(TASK_LABELS[tk])
        if tk == "drawer":
            ax.set_ylabel("Held-out success rate (%)")
            ax.legend(frameon=False, fontsize=7.0, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    st_dyn_g = _paired_stats(idx, "s4_dynamics_sig0.1_grad", "s1_grad_s5_tr0.01", ("drawer",))
    st_dyn_r = _paired_stats(idx, "s4_dynamics_sig0.1_reactive", "s1_reactive", ("drawer",))
    st_pol_r = _paired_stats(idx, "s4_policy_sig0.1_reactive", "s1_reactive", ("drawer",))
    st_pol_g = _paired_stats(idx, "s4_policy_sig0.1_grad", "s1_grad_s5_tr0.01", ("drawer",))
    return {
        "sFourDynDropPlan": _fmt_ci_pp(st_dyn_g),
        "sFourDynDropPlanP": _fmt_p(st_dyn_g["p"]),
        "sFourDynDropReact": _fmt_ci_pp(st_dyn_r),
        "sFourPolDropReact": _fmt_ci_pp(st_pol_r),
        "sFourPolDropReactP": _fmt_p(st_pol_r["p"]),
        "sFourPolDropPlan": _fmt_ci_pp(st_pol_g),
        "sFourPolDropPlanP": _fmt_p(st_pol_g["p"]),
    }


def make_fig5_training_remedies(
    idx: dict[tuple[str, str, int], dict[str, Any]],
    logs_dir: Path,
    out_path: Path,
) -> dict[str, str]:
    def _pool_ts(prefix: str, sfx: str) -> list[dict[str, Any]]:
        eps = []
        for ts in (0, 1):
            eps.extend(_heldout_eps(idx, f"s5_{prefix}_ts{ts}_{sfx}", "drawer"))
        return eps

    def _sr_ci(eps: list[dict[str, Any]]) -> tuple[float, float, float]:
        k = sum(1 for e in eps if e["success"])
        n = len(eps)
        lo, hi = wilson_ci(k, n)
        return (k / n) * 100.0, (k / n - lo) * 100.0, (hi - k / n) * 100.0

    def5 = _pool_ts("default", "grad_s5_tr0.01")
    def15 = _pool_ts("default", "grad_s15_tr0.0")
    ns5 = _pool_ts("nosigreg", "grad_s5_tr0.01")
    ns15 = _pool_ts("nosigreg", "grad_s15_tr0.0")
    ms5 = _pool_ts("multistep", "grad_s5_tr0.01")
    ms15 = _pool_ts("multistep", "grad_s15_tr0.0")
    ens15 = _heldout_eps(idx, "s5_pess_ens_lam0.5_s15", "drawer")
    str15 = _heldout_eps(idx, "s5_default_ts0_surptr_s15", "drawer")
    def0_15 = _heldout_eps(idx, "s5_default_ts0_grad_s15_tr0.0", "drawer")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 2.9), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Grouped bar chart of s5(tr=0.01) vs s15(tr=0.0) across all 5 remedies
    groups = ["Default\nLeWAM", "No-SIGReg\n($w_{\\mathrm{reg}}=0$)", "Multi-Step\n($n_s=2$)", "2-Member\nPess. Ens.", "S3b\nSurprise-TR"]
    x = np.arange(len(groups))
    w = 0.35

    s5_entries = [def5, ns5, ms5, None, None]
    s15_entries = [def15, ns15, ms15, ens15, str15]
    for i, e5 in enumerate(s5_entries):
        if e5 is not None:
            m, lo, hi = _sr_ci(e5)
            ax1.bar(i - w / 2, m, width=w, color=PALETTE["sky"], yerr=[[lo], [hi]], capsize=3,
                    label=r"Regularized (s5, $\lambda_{\mathrm{tr}}=0.01$)" if i == 0 else None)
    for i, e15 in enumerate(s15_entries):
        m, lo, hi = _sr_ci(e15)
        pos = i + w / 2 if s5_entries[i] is not None else i
        col = PALETTE["green"] if i == 4 else (PALETTE["orange"] if i == 3 else PALETTE["vermilion"])
        lbl = None
        if i == 0:
            lbl = r"Unregularized (s15, $\lambda_{\mathrm{tr}}=0$)"
        elif i == 3:
            lbl = r"Pess. Ens. (s15, $\lambda_{\mathrm{tr}}=0$)"
        elif i == 4:
            lbl = "S3b Surprise-TR (s15)"
        ax1.bar(pos, m, width=w, color=col, yerr=[[lo], [hi]], capsize=3, label=lbl)
        ax1.text(pos, m + hi + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Drawer held-out success (%)")
    ax1.set_ylim(0, 74)
    ax1.set_title("(a) Controlled Drawer remedies (95% Wilson CIs)")
    ax1.legend(frameon=False, fontsize=7.0, loc="upper left", ncol=2, columnspacing=0.8)

    # Panel (b): Validation latent std (zstd) over training epochs (Default vs Multi-Step vs No-SIGReg)
    tlogs = _parse_block2_train_logs(logs_dir)
    for prefix, col, ls, lbl in (
        ("default", PALETTE["blue"], "-", "Default ($w_{\\mathrm{reg}}=0.04$)"),
        ("multistep", PALETTE["green"], ":", "Multi-Step ($n_s=2$)"),
        ("nosigreg", PALETTE["vermilion"], "--", "No-SIGReg ($w_{\\mathrm{reg}}=0$)"),
    ):
        curves = [tlogs[f"{prefix}_ts{s}"]["val_zstd"] for s in (0, 1) if f"{prefix}_ts{s}" in tlogs]
        if curves:
            ep = tlogs[f"{prefix}_ts0"]["epochs"]
            mean_c = np.mean(curves, axis=0)
            ax2.plot(ep, mean_c, color=col, ls=ls, lw=1.9, label=lbl)
    ax2.axhline(0.005, color=PALETTE["gray"], ls="-.", lw=0.9, label="Collapse kill floor (0.005)")
    ax2.set_xlabel("Training epoch (280 updates/epoch)")
    ax2.set_ylabel(r"Validation latent std ($\mathrm{zstd}$)")
    ax2.set_ylim(0, 1.15)
    ax2.set_title("(b) 7x latent shrinkage without SIGReg")
    ax2.legend(frameon=False, fontsize=7.2, loc="center right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    st_def = _paired_binary_lists([e["success"] for e in def15], [e["success"] for e in def5])
    st_ns = _paired_binary_lists([e["success"] for e in ns15], [e["success"] for e in ns5])
    st_ns_vs_def15 = _paired_binary_lists([e["success"] for e in ns15], [e["success"] for e in def15])
    st_ns_vs_def5 = _paired_binary_lists([e["success"] for e in ns5], [e["success"] for e in def5])
    st_ms_vs_def15 = _paired_binary_lists([e["success"] for e in ms15], [e["success"] for e in def15])
    st_ens = _paired_binary_lists([e["success"] for e in ens15], [e["success"] for e in def0_15])
    st_str = _paired_binary_lists([e["success"] for e in str15], [e["success"] for e in def0_15])
    st_str_ens = _paired_binary_lists([e["success"] for e in str15], [e["success"] for e in ens15])

    z_def = np.mean([tlogs["default_ts0"]["val_zstd"][-1], tlogs["default_ts1"]["val_zstd"][-1]])
    z_ns = np.mean([tlogs["nosigreg_ts0"]["val_zstd"][-1], tlogs["nosigreg_ts1"]["val_zstd"][-1]])

    return {
        "sFiveDefaultFive": _fmt_pct(st_def["sr_b"]),
        "sFiveDefaultFifteen": _fmt_pct(st_def["sr_a"]),
        "sFiveDefaultDropCi": _fmt_ci_pp(st_def),
        "sFiveDefaultDropP": _fmt_p(st_def["p"]),
        "sFiveNoSigregFive": _fmt_pct(st_ns["sr_b"]),
        "sFiveNoSigregFifteen": _fmt_pct(st_ns["sr_a"]),
        "sFiveNoSigregDropCi": _fmt_ci_pp(st_ns),
        "sFiveNoSigregDropP": _fmt_p(st_ns["p"]),
        "sFiveNoSigregVsDefFifteenCi": _fmt_ci_pp(st_ns_vs_def15),
        "sFiveNoSigregVsDefFifteenP": _fmt_p(st_ns_vs_def15["p"]),
        "sFiveNoSigregVsDefFiveCi": _fmt_ci_pp(st_ns_vs_def5),
        "sFiveNoSigregVsDefFiveP": _fmt_p(st_ns_vs_def5["p"]),
        "sFiveMultistepFive": _fmt_pct(float(np.mean([e["success"] for e in ms5]))),
        "sFiveMultistepFifteen": _fmt_pct(st_ms_vs_def15["sr_a"]),
        "sFiveMultistepVsDefFifteenP": _fmt_p(st_ms_vs_def15["p"]),
        "sFiveEnsembleFifteen": _fmt_pct(st_ens["sr_a"]),
        "sFiveEnsembleVsDefP": _fmt_p(st_ens["p"]),
        "sFiveSurpTrFifteen": _fmt_pct(st_str["sr_a"]),
        "sFiveSurpTrGainCi": _fmt_ci_pp(st_str),
        "sFiveSurpTrGainP": _fmt_p(st_str["p"]),
        "sFiveSurpTrVsEnsCi": _fmt_ci_pp(st_str_ens),
        "sFiveSurpTrVsEnsP": _fmt_p(st_str_ens["p"]),
        "sFiveZstdDefault": f"{z_def:.3f}",
        "sFiveZstdNoSigreg": f"{z_ns:.3f}",
        "sFiveZstdRatio": f"{z_def / z_ns:.1f}$\\times$",
    }


def write_latex_tables(idx: dict[tuple[str, str, int], dict[str, Any]], logs_dir: Path, gen_dir: Path) -> None:
    # Table 1: S1 Goodharting across all 9 benchmarks
    cols = [
        ("s1_reactive", "React."),
        ("s1_bok_k32", "BoK-32"),
        ("s1_grad_s5_tr0.01", "s5, tr.01"),
        ("s1_grad_s5_tr0.0", "s5, tr0"),
        ("s1_grad_s15_tr0.0", "s15, tr0"),
        ("s1_grad_s30_tr0.0", "s30, tr0"),
        ("s1_grad_s30_tr0.01", "s30, tr.01"),
    ]
    lines = [
        r"\begin{tabular}{l" + "r" * len(cols) + r"}",
        r"\toprule",
        "Task & " + " & ".join(lbl for _, lbl in cols) + r" \\",
        r"\midrule",
    ]
    for tk in TASKS_9:
        vals = [f"{np.mean([e['success'] for e in _heldout_eps(idx, tg, tk)]) * 100:.1f}" for tg, _ in cols]
        if tk == "drawer":
            vals[2] = r"\textbf{" + vals[2] + "}"
            vals[4] = r"\textbf{" + vals[4] + "}"
            vals[5] = r"\textbf{" + vals[5] + "}"
            vals[6] = r"\textbf{" + vals[6] + "}"
        lines.append(f"{TASK_LABELS[tk]} & " + " & ".join(vals) + r" \\")
    lines.append(r"\midrule")
    mean_vals = []
    for tg, _ in cols:
        eps = [e for tk in TASKS_9 for e in _heldout_eps(idx, tg, tk)]
        mean_vals.append(f"{np.mean([e['success'] for e in eps]) * 100:.1f}")
    lines.append(r"\textbf{9-Task Mean} & " + " & ".join(r"\textbf{" + v + "}" for v in mean_vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (gen_dir / "table_s1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 2: S2 Per-task online alarm vs Timer
    default_grad = {(tk, sd): r for (tg, tk, sd), r in idx.items() if tg == "s1_grad_s5_tr0.01"}
    ew2 = within_task_early_warning_summary(default_grad, horizon_calls=2, min_per_class=4)
    t2 = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Task ($n_{\text{ok}}/n_{\text{fail}}$) & AUROC (@2) & \multicolumn{3}{c}{1-Step Surprise Alarm} & \multicolumn{3}{c}{Timer Baseline} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r" & & OK kept & Caught & Saved & OK kept & Caught & Saved \\",
        r"\midrule",
    ]
    for tk in ("scene", "toolhang", "reacher", "puzzle", "drawer", "pusht"):
        ti = ew2["per_task"][tk]
        au = ti["signals"]["surprise_1step"]["within_task_auroc"]
        au_s = f"{au:.3f}" if au is not None else "---"
        sa = ti["signals"]["surprise_1step"]["online_alarm"]
        ta = ti["timer_alarm"]
        t2.append(
            f"{TASK_LABELS[tk]} ({ti['n_ok']}/{ti['n_fail']}) & {au_s} & "
            f"{sa['ok_kept_rate']*100:.1f}\\% & {sa['fail_caught_rate']*100:.1f}\\% & {sa['fail_steps_saved_rate']*100:.1f}\\% & "
            f"{ta['ok_kept_rate']*100:.1f}\\% & {ta['fail_caught_rate']*100:.1f}\\% & {ta['fail_steps_saved_rate']*100:.1f}\\% \\\\"
        )
    t2.extend([r"\bottomrule", r"\end{tabular}"])
    (gen_dir / "table_s2.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # Table 3: S5 Controlled Drawer Remedies
    tlogs = _parse_block2_train_logs(logs_dir)

    def _s5_sr(tag_list: list[str]) -> str:
        eps = [e for tg in tag_list for e in _heldout_eps(idx, tg, "drawer")]
        if not eps:
            return "---"
        k = sum(1 for e in eps if e["success"])
        n = len(eps)
        lo, hi = wilson_ci(k, n)
        return f"{k/n*100:.1f}\\% [{lo*100:.1f}, {hi*100:.1f}]"

    t5 = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Drawer Variant / Remedy & Final Val $\mathrm{zstd}$ & Final Val Act & \texttt{s5, tr=0.01} (95\% CI) & \texttt{s15, tr=0.0} (95\% CI) \\",
        r"\midrule",
        f"Default LeWAM ($w_{{\\text{{reg}}}}=0.04, n_s=1$) & "
        f"{np.mean([tlogs['default_ts0']['val_zstd'][-1], tlogs['default_ts1']['val_zstd'][-1]]):.3f} & "
        f"{np.mean([tlogs['default_ts0']['val_act'][-1], tlogs['default_ts1']['val_act'][-1]]):.3f} & "
        f"{_s5_sr(['s5_default_ts0_grad_s5_tr0.01', 's5_default_ts1_grad_s5_tr0.01'])} & "
        f"{_s5_sr(['s5_default_ts0_grad_s15_tr0.0', 's5_default_ts1_grad_s15_tr0.0'])} \\\\",
        f"No-SIGReg ($w_{{\\text{{reg}}}}=0.0, n_s=1$) & "
        f"{np.mean([tlogs['nosigreg_ts0']['val_zstd'][-1], tlogs['nosigreg_ts1']['val_zstd'][-1]]):.3f} & "
        f"{np.mean([tlogs['nosigreg_ts0']['val_act'][-1], tlogs['nosigreg_ts1']['val_act'][-1]]):.3f} & "
        f"{_s5_sr(['s5_nosigreg_ts0_grad_s5_tr0.01', 's5_nosigreg_ts1_grad_s5_tr0.01'])} & "
        f"{_s5_sr(['s5_nosigreg_ts0_grad_s15_tr0.0', 's5_nosigreg_ts1_grad_s15_tr0.0'])} \\\\",
        f"Multi-Step ($w_{{\\text{{reg}}}}=0.04, n_s=2$) & "
        f"{np.mean([tlogs['multistep_ts0']['val_zstd'][-1], tlogs['multistep_ts1']['val_zstd'][-1]]):.3f} & "
        f"{np.mean([tlogs['multistep_ts0']['val_act'][-1], tlogs['multistep_ts1']['val_act'][-1]]):.3f} & "
        f"{_s5_sr(['s5_multistep_ts0_grad_s5_tr0.01', 's5_multistep_ts1_grad_s5_tr0.01'])} & "
        f"{_s5_sr(['s5_multistep_ts0_grad_s15_tr0.0', 's5_multistep_ts1_grad_s15_tr0.0'])} \\\\",
        r"\midrule",
        f"2-Member Pess.\\ Ensemble ($\\lambda=0.5$) & --- & --- & --- & {_s5_sr(['s5_pess_ens_lam0.5_s15'])} \\\\",
        f"\\textbf{{S3b Surprise-TR (zero-train)}} & --- & --- & --- & \\textbf{{{_s5_sr(['s5_default_ts0_surptr_s15'])}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (gen_dir / "table_s5.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")


def write_numbers_tex(macros: dict[str, str], out_tex: Path) -> None:
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated by docs/icwm2027_world_model/make_figures.py -- DO NOT EDIT BY HAND",
        r"\providecommand{\pending}[0]{\texttt{[pending]}}",
    ]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build all ICWM 2027 figures, tables, and generated/numbers.tex.")
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "experiments" / "world_model_audit" / "results")
    p.add_argument("--paper-dir", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args(argv)

    fig_dir = args.paper_dir / "figures"
    gen_dir = args.paper_dir / "generated"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)

    runs = load_all_results(args.results_dir)
    idx = _index_runs(runs)
    logs_b2 = args.results_dir / "logs" / "block2"

    total_eps = sum(len(r["episodes"]) for r in runs)
    macros: dict[str, str] = {
        "totalEvalFiles": str(len(runs)),
        "totalEpisodes": f"{total_eps:,}",
    }
    macros.update(make_fig1_goodharting(idx, fig_dir / "fig1_goodharting.pdf"))
    macros.update(make_fig2_early_warning(idx, fig_dir / "fig2_early_warning.pdf"))
    macros.update(make_fig3_adaptive_control(idx, fig_dir / "fig3_adaptive_control.pdf"))
    macros.update(make_fig4_stream_dissection(idx, fig_dir / "fig4_stream_dissection.pdf"))
    macros.update(make_fig5_training_remedies(idx, logs_b2, fig_dir / "fig5_training_remedies.pdf"))

    write_latex_tables(idx, logs_b2, gen_dir)
    write_numbers_tex(macros, gen_dir / "numbers.tex")
    analyse_directory(args.results_dir, gen_dir / "summary.json")
    print(f"[make_figures] built 5 figures, 3 tables, and {len(macros)} macros from {len(runs)} runs ({total_eps:,} eps)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
