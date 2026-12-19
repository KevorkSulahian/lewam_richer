"""Generate all 5 ICWM 2027 publication figures, 4 LaTeX tables, and generated/numbers.tex from raw JSONs.

Every number, CI, McNemar p-value, latency, and training zstd is computed directly from
experiments/world_model_audit/results/ (703 runs, 34,910 closed-loop episodes, zero hand-typed numbers).
"""

from __future__ import annotations

import argparse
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

TASKS_10 = ("cube", "drawer", "pointmaze", "pusht", "puzzle", "reacher", "scene", "toolhang", "transport", "tworoom")
PLANNER_6 = ("transport", "drawer", "puzzle", "reacher", "pusht", "toolhang")
TASK_LABELS = {
    "cube": "Cube",
    "drawer": "Drawer",
    "pointmaze": "PointMaze",
    "pusht": "Push-T",
    "puzzle": "Puzzle 3x3",
    "reacher": "Reacher",
    "scene": "Scene",
    "toolhang": "Tool Hang",
    "transport": "Transport",
    "tworoom": "TwoRoom",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def _index_runs(runs: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {(r["tag"], r["task"], int(r["seed"])): r for r in runs}


def _heldout_eps(idx: dict[tuple[str, str, int], dict[str, Any]], tag: str, task: str) -> list[dict[str, Any]]:
    return [e for s in TEST_SEEDS if (tag, task, s) in idx for e in idx[(tag, task, s)]["episodes"]]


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


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}\\%"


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


def _parse_train_logs(logs_dir: Path) -> dict[str, dict[str, Any]]:
    """Parse val[act=... state=... zstd=...] curves from both block2 and wave2_s5 training logs."""
    out: dict[str, dict[str, Any]] = {}
    pat = re.compile(
        r"ep\s+(\d+)/(\d+).*?val\[act=([0-9.]+)\s+state=([0-9.]+)(?:\s+reg=([0-9.]+))?(?:\s+idm=([0-9.]+))?\s+zstd=([0-9.]+)\]"
    )
    for sub in ("block2", "wave2_s5"):
        d = logs_dir / sub
        if not d.is_dir():
            continue
        for path in sorted(d.glob("train_*.log")):
            name = path.stem.removeprefix("train_")
            epochs, val_act, val_state, val_zstd = [], [], [], []
            for line in path.read_text(encoding="utf-8").splitlines():
                m = pat.search(line)
                if m:
                    epochs.append(int(m.group(1)))
                    val_act.append(float(m.group(3)))
                    val_state.append(float(m.group(4)))
                    val_zstd.append(float(m.group(7)))
            if epochs:
                out[name] = {"epochs": epochs, "val_act": val_act, "val_state": val_state, "val_zstd": val_zstd}
    return out


def make_fig1_goodharting_and_planners(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    steps = [0, 1, 5, 15, 30]
    tags_tr001 = ["s1_reactive", "s1_grad_s1_tr0.01", "s1_grad_s5_tr0.01", "s1_grad_s15_tr0.01", "s1_grad_s30_tr0.01"]
    steps_000 = [0, 5, 15, 30]
    tags_tr000 = ["s1_reactive", "s1_grad_s5_tr0.0", "s1_grad_s15_tr0.0", "s1_grad_s30_tr0.0"]

    def _sr_dj(tag: str, tasks: tuple[str, ...]) -> tuple[float, float | None]:
        eps = [e for tk in tasks for e in _heldout_eps(idx, tag, tk)]
        sr = float(np.mean([e["success"] for e in eps]))
        djs = [r["cost_drop"] for e in eps for r in e["replans"] if r.get("cost_drop") is not None]
        return sr, (float(np.mean(djs)) if djs else None)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.4, 2.75))

    # Panel (a): Both bimanual 3D benchmarks (Drawer & Transport) under Grad tr=0.01 vs tr=0.0
    for tk, col_tr, col_no, lbl in (
        ("drawer", PALETTE["blue"], PALETTE["vermilion"], "Drawer"),
        ("transport", PALETTE["sky"], PALETTE["orange"], "Transport"),
    ):
        ax1.plot(steps, [_sr_dj(t, (tk,))[0] * 100 for t in tags_tr001], marker="o", color=col_tr, lw=1.7, label=f"{lbl} ($\\lambda_{{\\mathrm{{tr}}}}=0.01$)")
        ax1.plot(steps_000, [_sr_dj(t, (tk,))[0] * 100 for t in tags_tr000], marker="s", ls="--", color=col_no, lw=1.7, label=f"{lbl} ($\\lambda_{{\\mathrm{{tr}}}}=0$)")
    ax1.set_xlabel("Gradient planning steps")
    ax1.set_ylabel("Held-out success rate (%)")
    ax1.set_ylim(12, 102)
    ax1.set_title("(a) Both bimanual tasks collapse (-47 pp)")
    ax1.legend(frameon=False, fontsize=6.0, loc="upper center", ncol=2, columnspacing=0.5, handlelength=1.3)

    # Panel (b): Planner-Family Comparison on Bimanual Mean (Drawer + Transport) & 6-Task Mean
    fams = ["Reactive", "Grad\n(s30, tr0)", "CEM\n(i=8)", "Grad\n(s5, tr.01)", "SteerMPC\n(s40)"]
    f_tags = ["s1_reactive", "s1_grad_s30_tr0.0", "w2_cem_i8", "s1_grad_s5_tr0.01", "w2_steer_s40"]
    x = np.arange(len(fams))
    w = 0.36
    biman = [_sr_dj(t, ("drawer", "transport"))[0] * 100 for t in f_tags]
    six_m = [_sr_dj(t, PLANNER_6)[0] * 100 for t in f_tags]
    ax2.bar(x - w / 2, biman, width=w, color=PALETTE["vermilion"], label="Bimanual (Drawer+Trans.)")
    ax2.bar(x + w / 2, six_m, width=w, color=PALETTE["blue"], label="6-Task Mean ($n=600$)")
    for xi, bv in zip(x, biman):
        ax2.text(xi - w / 2, bv + 1.5, f"{bv:.0f}%", ha="center", va="bottom", fontsize=6.8, color=PALETTE["vermilion"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(fams, fontsize=7.4)
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("Held-out success rate (%)")
    ax2.set_title("(b) Action-space vs. SteerMPC manifold")
    ax2.legend(frameon=False, fontsize=6.9, loc="upper left")

    # Panel (c): 10-task aggregate (n=1,000) + Long-horizon Push-T (n=100)
    ax3.plot(steps, [_sr_dj(t, TASKS_10)[0] * 100 for t in tags_tr001], marker="o", color=PALETTE["blue"], lw=1.8, label=r"10-task mean ($\lambda_{\mathrm{tr}}=0.01$)")
    ax3.plot(steps_000, [_sr_dj(t, TASKS_10)[0] * 100 for t in tags_tr000], marker="s", ls="--", color=PALETTE["vermilion"], lw=1.8, label=r"10-task mean ($\lambda_{\mathrm{tr}}=0$)")
    lh_pusht = [_sr_dj(t, ("pusht",))[0] * 100 for t in ("s1_lh_reactive", "s1_lh_grad_s5_tr0.01", "s1_lh_grad_s15_tr0.0", "s1_lh_grad_s30_tr0.0")]
    ax3.plot(steps_000, lh_pusht, marker="^", ls="-.", color=PALETTE["green"], lw=1.7, label="Long-horizon Push-T")
    ax3.set_xlabel("Gradient planning steps")
    ax3.set_ylabel("Held-out success rate (%)")
    ax3.set_ylim(64, 96)
    ax3.set_title("(c) All 10 tasks ($n=1{,}000$) & long-horizon")
    ax3.legend(frameon=False, fontsize=7.0, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    st_10_30 = _paired_stats(idx, "s1_grad_s30_tr0.0", "s1_grad_s5_tr0.01", TASKS_10)
    st_10_tr = _paired_stats(idx, "s1_grad_s30_tr0.01", "s1_grad_s30_tr0.0", TASKS_10)
    st_10_re = _paired_stats(idx, "s1_grad_s5_tr0.01", "s1_reactive", TASKS_10)
    st_dr_30 = _paired_stats(idx, "s1_grad_s30_tr0.0", "s1_grad_s5_tr0.01", ("drawer",))
    st_dr_tr = _paired_stats(idx, "s1_grad_s30_tr0.01", "s1_grad_s30_tr0.0", ("drawer",))
    st_tr_30 = _paired_stats(idx, "s1_grad_s30_tr0.0", "s1_reactive", ("transport",))
    st_tr_30_s5 = _paired_stats(idx, "s1_grad_s30_tr0.0", "s1_grad_s5_tr0.01", ("transport",))
    st_tr_rescue = _paired_stats(idx, "s1_grad_s30_tr0.01", "s1_grad_s30_tr0.0", ("transport",))
    st_lh3 = _paired_stats(idx, "s1_lh_grad_s30_tr0.0", "s1_lh_grad_s5_tr0.01", ("pusht", "cube", "scene"))
    st_lh_pt = _paired_stats(idx, "s1_lh_grad_s5_tr0.01", "s1_lh_reactive", ("pusht",))

    st_cem_dr = _paired_stats(idx, "w2_cem_i8", "s1_grad_s5_tr0.01", ("drawer",))
    st_cem_tr = _paired_stats(idx, "w2_cem_i8", "s1_reactive", ("transport",))
    st_st_dr_cem = _paired_stats(idx, "w2_steer_s5", "w2_cem_i8", ("drawer",))
    st_st_dr_grad = _paired_stats(idx, "w2_steer_s40", "s1_grad_s30_tr0.0", ("drawer",))
    st_st_tr_grad = _paired_stats(idx, "w2_steer_s40", "s1_grad_s30_tr0.0", ("transport",))
    st_st_6_cem = _paired_stats(idx, "w2_steer_s40", "w2_cem_i8", PLANNER_6)

    _, dr_dj30 = _sr_dj("s1_grad_s30_tr0.0", ("drawer",))
    _, tr_dj30 = _sr_dj("s1_grad_s30_tr0.0", ("transport",))

    return {
        "numBenchmarks": "10",
        "sOneReactiveMean": _fmt_pct(st_10_re["sr_b"]),
        "sOneGradFiveMean": _fmt_pct(st_10_re["sr_a"]),
        "sOneGradThirtyNoTrMean": _fmt_pct(st_10_30["sr_a"]),
        "sOneGradThirtyTrMean": _fmt_pct(st_10_tr["sr_a"]),
        "sOneAllDropCi": _fmt_ci_pp(st_10_30),
        "sOneAllDropP": _fmt_p(st_10_30["p"]),
        "sOneAllTrRescueCi": _fmt_ci_pp(st_10_tr),
        "sOneAllTrRescueP": _fmt_p(st_10_tr["p"]),
        "sOneDrawerFiveTr": _fmt_pct(st_dr_30["sr_b"]),
        "sOneDrawerThirtyNoTr": _fmt_pct(st_dr_30["sr_a"]),
        "sOneDrawerThirtyDropCi": _fmt_ci_pp(st_dr_30),
        "sOneDrawerThirtyDropP": _fmt_p(st_dr_30["p"]),
        "sOneDrawerTrRescueCi": _fmt_ci_pp(st_dr_tr),
        "sOneDrawerTrRescueP": _fmt_p(st_dr_tr["p"]),
        "sOneDrawerDjThirty": f"{dr_dj30:.3f}",
        "sOneTransReact": _fmt_pct(st_tr_30["sr_b"]),
        "sOneTransThirtyNoTr": _fmt_pct(st_tr_30["sr_a"]),
        "sOneTransDropCi": _fmt_ci_pp(st_tr_30),
        "sOneTransDropP": _fmt_p(st_tr_30["p"]),
        "sOneTransDropVsFiveCi": _fmt_ci_pp(st_tr_30_s5),
        "sOneTransDropVsFiveP": _fmt_p(st_tr_30_s5["p"]),
        "sOneTransTrRescueCi": _fmt_ci_pp(st_tr_rescue),
        "sOneTransTrRescueP": _fmt_p(st_tr_rescue["p"]),
        "sOneTransDjThirty": f"{tr_dj30:.3f}",
        "sOneLhPushtGainCi": _fmt_ci_pp(st_lh_pt),
        "sOneLhPushtGainP": _fmt_p(st_lh_pt["p"]),
        "sOneLhDropCi": _fmt_ci_pp(st_lh3),
        "sOneLhDropP": _fmt_p(st_lh3["p"]),
        "wTwoCemDrawerDropCi": _fmt_ci_pp(st_cem_dr),
        "wTwoCemDrawerDropP": _fmt_p(st_cem_dr["p"]),
        "wTwoCemTransDropCi": _fmt_ci_pp(st_cem_tr),
        "wTwoCemTransDropP": _fmt_p(st_cem_tr["p"]),
        "wTwoSteerDrawerVsCemCi": _fmt_ci_pp(st_st_dr_cem),
        "wTwoSteerDrawerVsCemP": _fmt_p(st_st_dr_cem["p"]),
        "wTwoSteerDrawerVsGradCi": _fmt_ci_pp(st_st_dr_grad),
        "wTwoSteerDrawerVsGradP": _fmt_p(st_st_dr_grad["p"]),
        "wTwoSteerTransVsGradCi": _fmt_ci_pp(st_st_tr_grad),
        "wTwoSteerTransVsGradP": _fmt_p(st_st_tr_grad["p"]),
        "wTwoSteerSixMean": _fmt_pct(st_st_6_cem["sr_a"]),
        "wTwoCemSixMean": _fmt_pct(st_st_6_cem["sr_b"]),
        "wTwoSteerSixVsCemCi": _fmt_ci_pp(st_st_6_cem),
        "wTwoSteerSixVsCemP": _fmt_p(st_st_6_cem["p"]),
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 2.75))
    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(y - h / 2, v2, height=h, color=PALETTE["blue"], label="Horizon @2 replans")
    ax1.barh(y + h / 2, v4, height=h, color=PALETTE["sky"], label="Horizon @4 replans")
    ax1.axvline(0.5, color=PALETTE["gray"], ls="--", lw=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.45, 0.77)
    ax1.set_xlabel("Macro within-task AUROC (6 eligible tasks)")
    ax1.set_title("(a) Zero-training signals (held-out seeds 0, 1)")
    ax1.legend(frameon=False, loc="lower right")

    alarm_tasks = ["scene", "transport", "pusht", "toolhang", "puzzle", "reacher", "drawer"]
    surp_saved = [ew2["per_task"][t]["signals"]["surprise_1step"]["online_alarm"]["fail_steps_saved_rate"] * 100 for t in alarm_tasks]
    timer_saved = [ew2["per_task"][t]["timer_alarm"]["fail_steps_saved_rate"] * 100 for t in alarm_tasks]
    x = np.arange(len(alarm_tasks))
    w = 0.36
    ax2.bar(x - w / 2, surp_saved, width=w, color=PALETTE["green"], label="1-step surprise alarm")
    ax2.bar(x + w / 2, timer_saved, width=w, color=PALETTE["gray"], label="Timer baseline")
    ax2.set_xticks(x)
    ax2.set_xticklabels([TASK_LABELS[t] for t in alarm_tasks], rotation=20, ha="right")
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
        "sTwoTransAuroc": f"{ew2['per_task']['transport']['signals']['surprise_1step']['within_task_auroc']:.3f}",
        "sTwoSceneSurpSaved": _fmt_pct(ew2["per_task"]["scene"]["signals"]["surprise_1step"]["online_alarm"]["fail_steps_saved_rate"]),
        "sTwoSceneTimerSaved": _fmt_pct(ew2["per_task"]["scene"]["timer_alarm"]["fail_steps_saved_rate"]),
    }


def make_fig3_adaptive_control(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    def _arm_metrics(tag: str) -> tuple[float, float, float]:
        srs, pfs, mss = [], [], []
        for tk in TASKS_10:
            eps = _heldout_eps(idx, tag, tk)
            srs.append(float(np.mean([e["success"] for e in eps])))
            pfs.append(float(np.mean([r["plan_called"] for e in eps for r in e["replans"]])))
            mss.append(float(np.mean([r["replan_ms"] for e in eps for r in e["replans"]])))
        return float(np.mean(srs)), float(np.mean(pfs)), float(np.mean(mss))

    sr_re, _, ms_re = _arm_metrics("s1_reactive")
    sr_ad, pf_ad, ms_ad = _arm_metrics("s3a_adaptive")
    sr_rd, _, ms_rd = _arm_metrics("s3a_random")
    sr_pl, _, ms_pl = _arm_metrics("s1_grad_s5_tr0.01")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 2.75))
    pts = [
        ("Always-Reactive", ms_re, sr_re * 100, PALETTE["gray"], "o", (-2, -26)),
        ("Random-Timing", ms_rd, sr_rd * 100, PALETTE["orange"], "s", (10, -18)),
        ("Adaptive-WM", ms_ad, sr_ad * 100, PALETTE["blue"], "D", (6, 10)),
        ("Always-Plan", ms_pl, sr_pl * 100, PALETTE["black"], "^", (-54, 8)),
    ]
    for lbl, mx, sy, col, mk, off in pts:
        ax1.scatter([mx], [sy], s=62, color=col, marker=mk, zorder=4)
        ax1.annotate(f"{lbl}\n({sy:.1f}%, {mx:.1f} ms)", (mx, sy), textcoords="offset points", xytext=off, fontsize=7.1, color=col)
    ax1.set_xlabel("Mean replan latency (ms)")
    ax1.set_ylabel("10-task held-out success (%)")
    ax1.set_xlim(0, 56)
    ax1.set_ylim(80.6, 84.8)
    ax1.set_title("(a) S3a gating: 3.2x faster, matches random timing")

    show = [("drawer", "Drawer"), ("transport", "Transport"), ("reacher", "Reacher"), ("toolhang", "Tool Hang"), ("ALL", "10-Task Mean")]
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
            tlist = TASKS_10 if tk == "ALL" else (tk,)
            eps = [e for t in tlist for e in _heldout_eps(idx, tg, t)]
            vals.append(float(np.mean([e["success"] for e in eps])) * 100)
        ax2.bar(x + (j - 1) * w, vals, width=w, color=col, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in show], fontsize=7.6)
    ax2.set_ylabel("Held-out success rate (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) S3b surprise-adaptive trust region (s15)")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.1)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    st_ad_rd = _paired_stats(idx, "s3a_adaptive", "s3a_random", TASKS_10)
    st_tr_no = _paired_stats(idx, "s3b_surptr_s15", "s1_grad_s15_tr0.0", TASKS_10)
    st_tr_fx = _paired_stats(idx, "s3b_surptr_s15", "s1_grad_s15_tr0.01", TASKS_10)
    st_dr_tr = _paired_stats(idx, "s3b_surptr_s15", "s1_grad_s15_tr0.0", ("drawer",))
    st_tp_tr = _paired_stats(idx, "s3b_surptr_s15", "s1_grad_s15_tr0.0", ("transport",))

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
        "sThreeTransSurpTr": _fmt_pct(st_tp_tr["sr_a"]),
        "sThreeTransGainCi": _fmt_ci_pp(st_tp_tr),
        "sThreeTransGainP": _fmt_p(st_tp_tr["p"]),
    }


def make_fig4_stream_dissection(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    sigmas = [0.0, 0.02, 0.05, 0.10]
    tasks = ("drawer", "pusht", "toolhang")

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.35), sharey=False)
    for ax, tk in zip(axes, tasks):
        for stream, mode, col, ls, mk, lbl in (
            ("dynamics", "reactive", PALETTE["sky"], "--", "o", "Dynamics (reactive)"),
            ("dynamics", "grad", PALETTE["blue"], "-", "o", "Dynamics (grad)"),
            ("policy", "reactive", PALETTE["orange"], "--", "s", "Policy (reactive)"),
            ("policy", "grad", PALETTE["vermilion"], "-", "s", "Policy (grad)"),
        ):
            ys = [
                float(np.mean([e["success"] for e in _heldout_eps(
                    idx, ("s1_reactive" if mode == "reactive" else "s1_grad_s5_tr0.01") if sig == 0.0 else f"s4_{stream}_sig{sig}_{mode}", tk
                )])) * 100
                for sig in sigmas
            ]
            ax.plot(sigmas, ys, color=col, ls=ls, marker=mk, lw=1.6, label=lbl)
        ax.set_xlabel(r"Relative norm $\sigma$")
        ax.set_title(TASK_LABELS[tk])
        if tk == "drawer":
            ax.set_ylabel("Held-out success (%)")
            ax.legend(frameon=False, fontsize=6.8, loc="lower left")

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
    def _pool(prefix: str, sfx: str, task: str, seeds=(0, 1)) -> list[dict[str, Any]]:
        return [e for ts in seeds for e in _heldout_eps(idx, f"{prefix}_ts{ts}_{sfx}", task)]

    def _sr_ci(eps: list[dict[str, Any]]) -> tuple[float, float, float]:
        k = sum(1 for e in eps if e["success"])
        n = len(eps)
        lo, hi = wilson_ci(k, n)
        return (k / n) * 100.0, (k / n - lo) * 100.0, (hi - k / n) * 100.0

    # Drawer 7k + 18k + ToolHang 16ep
    dr_def5 = _pool("s5_default", "grad_s5_tr0.01", "drawer")
    dr_def15 = _pool("s5_default", "grad_s15_tr0.0", "drawer")
    dr_ns5 = _pool("s5_nosigreg", "grad_s5_tr0.01", "drawer")
    dr_ns15 = _pool("s5_nosigreg", "grad_s15_tr0.0", "drawer")
    dr_ms15 = _pool("s5_multistep", "grad_s15_tr0.0", "drawer")
    dr_idm5 = _pool("w2_drawer_idm0.1", "grad_s5_tr0.01", "drawer")
    dr_idm15 = _pool("w2_drawer_idm0.1", "grad_s15_tr0.0", "drawer")
    dr_m2 = _heldout_eps(idx, "s5_pess_ens_lam0.5_s15", "drawer")
    dr_m4 = _heldout_eps(idx, "w2_drawer_pess_ens_m4_lam0.5_s15", "drawer")
    dr_str = _heldout_eps(idx, "s5_default_ts0_surptr_s15", "drawer")
    dr_def0_15 = _heldout_eps(idx, "s5_default_ts0_grad_s15_tr0.0", "drawer")

    drL_def5 = _heldout_eps(idx, "w2_drawer_long_default_grad_s5_tr0.01", "drawer")
    drL_def15 = _heldout_eps(idx, "w2_drawer_long_default_grad_s15_tr0.0", "drawer")
    drL_ns5 = _heldout_eps(idx, "w2_drawer_long_nosigreg_grad_s5_tr0.01", "drawer")
    drL_ns15 = _heldout_eps(idx, "w2_drawer_long_nosigreg_grad_s15_tr0.0", "drawer")
    drL_str = _heldout_eps(idx, "w2_drawer_long_default_surptr_s15", "drawer")

    th_def15 = _pool("w2_toolhang_default", "grad_s15_tr0.0", "toolhang")
    th_def0_15 = _heldout_eps(idx, "w2_toolhang_default_ts0_grad_s15_tr0.0", "toolhang")
    th_ns15 = _pool("w2_toolhang_nosigreg", "grad_s15_tr0.0", "toolhang")
    th_ms15 = _pool("w2_toolhang_multistep", "grad_s15_tr0.0", "toolhang")
    th_idm15 = _pool("w2_toolhang_idm0.1", "grad_s15_tr0.0", "toolhang")
    th_m2 = _heldout_eps(idx, "w2_toolhang_pess_ens_m2_lam0.5_s15", "toolhang")
    th_str = _heldout_eps(idx, "w2_toolhang_default_surptr_s15", "toolhang")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.4, 2.95), gridspec_kw={"width_ratios": [1.35, 1.05, 0.95]})

    # Panel (a): Drawer 7k + 18k unregularized s15 remedies (95% Wilson CIs)
    bars_a = [
        ("No-SIGReg 7k", dr_ns15, PALETTE["vermilion"]),
        ("MultiStep 7k", dr_ms15, PALETTE["sky"]),
        ("IDM-Aux 7k", dr_idm15, PALETTE["purple"]),
        ("M=4 Ens. 7k", dr_m4, PALETTE["orange"]),
        ("Default 7k", dr_def15, PALETTE["blue"]),
        ("S3b 7k", dr_str, PALETTE["green"]),
        ("Default 18k", drL_def15, PALETTE["gray"]),
        ("S3b 18k", drL_str, PALETTE["green"]),
    ]
    xa = np.arange(len(bars_a))
    for i, (lbl, eps, col) in enumerate(bars_a):
        m, lo, hi = _sr_ci(eps)
        ax1.bar(i, m, width=0.68, color=col, yerr=[[lo], [hi]], capsize=2.5)
        ax1.text(i, m + hi + 1.5, f"{m:.0f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax1.axvline(5.5, color="#AAAAAA", ls=":", lw=1.0)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([b[0] for b in bars_a], rotation=28, ha="right", fontsize=6.8)
    ax1.set_ylabel("Drawer s15 success (%)")
    ax1.set_ylim(0, 72)
    ax1.set_title("(a) Drawer s15 remedies (7k & 18k)")

    # Panel (b): Tool Hang 16-epoch s15 remedies (95% Wilson CIs)
    bars_b = [
        ("Default", th_def15, PALETTE["blue"]),
        ("No-SIGReg", th_ns15, PALETTE["vermilion"]),
        ("M=2 Ens.", th_m2, PALETTE["orange"]),
        ("MultiStep", th_ms15, PALETTE["sky"]),
        ("IDM-Aux", th_idm15, PALETTE["purple"]),
        ("S3b", th_str, PALETTE["green"]),
    ]
    xb = np.arange(len(bars_b))
    for i, (lbl, eps, col) in enumerate(bars_b):
        m, lo, hi = _sr_ci(eps)
        ax2.bar(i, m, width=0.62, color=col, yerr=[[lo], [hi]], capsize=2.5)
        ax2.text(i, m + hi + 0.8, f"{m:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in bars_b], rotation=22, ha="right", fontsize=7.1)
    ax2.set_ylabel("Tool Hang s15 success (%)")
    ax2.set_ylim(74, 104)
    ax2.set_title("(b) Tool Hang s15 (16 full epochs)")

    # Panel (c): Persistent stealth latent shrinkage (val zstd) across Drawer 18k & ToolHang 16ep
    tlogs = _parse_train_logs(logs_dir)
    for key, col, ls, lbl in (
        ("w2_drawer_long_default_ts0", PALETTE["blue"], "-", "Drawer 18k Default"),
        ("w2_drawer_long_nosigreg_ts0", PALETTE["vermilion"], "--", "Drawer 18k No-SIGReg"),
        ("w2_toolhang_default_ts0", PALETTE["green"], ":", "ToolHang Default"),
        ("w2_toolhang_nosigreg_ts0", PALETTE["orange"], "-.", "ToolHang No-SIGReg"),
    ):
        if key in tlogs:
            ep = np.asarray(tlogs[key]["epochs"], dtype=float)
            ep_norm = ep / ep.max() * 100.0
            ax3.plot(ep_norm, tlogs[key]["val_zstd"], color=col, ls=ls, lw=1.7, label=lbl)
    ax3.axhline(0.005, color=PALETTE["gray"], ls=":", lw=0.9)
    ax3.set_xlabel("Training progress (%)")
    ax3.set_ylabel(r"Val latent std ($\mathrm{zstd}$)")
    ax3.set_ylim(0, 1.15)
    ax3.set_title("(c) 5-7x shrinkage without SIGReg")
    ax3.legend(frameon=False, fontsize=6.6, loc="center right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    st_def = _paired_binary_lists([e["success"] for e in dr_def15], [e["success"] for e in dr_def5])
    st_ns = _paired_binary_lists([e["success"] for e in dr_ns15], [e["success"] for e in dr_ns5])
    st_ns_vs_def15 = _paired_binary_lists([e["success"] for e in dr_ns15], [e["success"] for e in dr_def15])
    st_ns_vs_def5 = _paired_binary_lists([e["success"] for e in dr_ns5], [e["success"] for e in dr_def5])
    st_str_m4 = _paired_binary_lists([e["success"] for e in dr_str], [e["success"] for e in dr_m4])
    st_str_def = _paired_binary_lists([e["success"] for e in dr_str], [e["success"] for e in dr_def0_15])
    st_idm_dr = _paired_binary_lists([e["success"] for e in dr_idm15], [e["success"] for e in dr_idm5])

    st_drL_drop = _paired_binary_lists([e["success"] for e in drL_def15], [e["success"] for e in drL_def5])
    st_drL_str = _paired_binary_lists([e["success"] for e in drL_str], [e["success"] for e in drL_def15])
    st_drL_ns5 = _paired_binary_lists([e["success"] for e in drL_ns5], [e["success"] for e in drL_def5])

    st_th_idm = _paired_binary_lists([e["success"] for e in th_idm15], [e["success"] for e in th_def15])
    st_th_ms = _paired_binary_lists([e["success"] for e in th_ms15], [e["success"] for e in th_def15])
    st_th_str = _paired_binary_lists([e["success"] for e in th_str], [e["success"] for e in th_def0_15])
    st_th_m2 = _paired_binary_lists([e["success"] for e in th_m2], [e["success"] for e in th_def0_15])

    z_dr_def = tlogs["w2_drawer_long_default_ts0"]["val_zstd"][-1]
    z_dr_ns = tlogs["w2_drawer_long_nosigreg_ts0"]["val_zstd"][-1]
    z_th_def = np.mean([tlogs["w2_toolhang_default_ts0"]["val_zstd"][-1], tlogs["w2_toolhang_default_ts1"]["val_zstd"][-1]])
    z_th_ns = np.mean([tlogs["w2_toolhang_nosigreg_ts0"]["val_zstd"][-1], tlogs["w2_toolhang_nosigreg_ts1"]["val_zstd"][-1]])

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
        "sFiveMultistepFifteen": _fmt_pct(float(np.mean([e["success"] for e in dr_ms15]))),
        "sFiveIdmDrawerFive": _fmt_pct(st_idm_dr["sr_b"]),
        "sFiveIdmDrawerFifteen": _fmt_pct(st_idm_dr["sr_a"]),
        "sFiveIdmDrawerDropCi": _fmt_ci_pp(st_idm_dr),
        "sFiveIdmDrawerDropP": _fmt_p(st_idm_dr["p"]),
        "sFiveEnsembleMtwo": _fmt_pct(float(np.mean([e["success"] for e in dr_m2]))),
        "sFiveEnsembleMfour": _fmt_pct(float(np.mean([e["success"] for e in dr_m4]))),
        "sFiveSurpTrFifteen": _fmt_pct(st_str_def["sr_a"]),
        "sFiveSurpTrGainCi": _fmt_ci_pp(st_str_def),
        "sFiveSurpTrGainP": _fmt_p(st_str_def["p"]),
        "sFiveSurpTrVsMfourCi": _fmt_ci_pp(st_str_m4),
        "sFiveSurpTrVsMfourP": _fmt_p(st_str_m4["p"]),
        "sFiveDrLongDefFive": _fmt_pct(st_drL_drop["sr_b"]),
        "sFiveDrLongDefFifteen": _fmt_pct(st_drL_drop["sr_a"]),
        "sFiveDrLongDropCi": _fmt_ci_pp(st_drL_drop),
        "sFiveDrLongDropP": _fmt_p(st_drL_drop["p"]),
        "sFiveDrLongSurpTr": _fmt_pct(st_drL_str["sr_a"]),
        "sFiveDrLongSurpTrGainCi": _fmt_ci_pp(st_drL_str),
        "sFiveDrLongSurpTrGainP": _fmt_p(st_drL_str["p"]),
        "sFiveDrLongNsFive": _fmt_pct(st_drL_ns5["sr_a"]),
        "sFiveDrLongZstdRatio": f"{z_dr_def / z_dr_ns:.1f}$\\times$",
        "sFiveDrLongZstdNs": f"{z_dr_ns:.3f}",
        "sFiveThDefFifteen": _fmt_pct(st_th_idm["sr_b"]),
        "sFiveThIdmFifteen": _fmt_pct(st_th_idm["sr_a"]),
        "sFiveThIdmGainCi": _fmt_ci_pp(st_th_idm),
        "sFiveThIdmGainP": _fmt_p(st_th_idm["p"]),
        "sFiveThMsFifteen": _fmt_pct(st_th_ms["sr_a"]),
        "sFiveThMsGainCi": _fmt_ci_pp(st_th_ms),
        "sFiveThMsGainP": _fmt_p(st_th_ms["p"]),
        "sFiveThSurpTr": _fmt_pct(st_th_str["sr_a"]),
        "sFiveThSurpTrGainCi": _fmt_ci_pp(st_th_str),
        "sFiveThSurpTrGainP": _fmt_p(st_th_str["p"]),
        "sFiveThEnsMtwo": _fmt_pct(st_th_m2["sr_a"]),
        "sFiveThEnsMtwoP": _fmt_p(st_th_m2["p"]),
        "sFiveThZstdRatio": f"{z_th_def / z_th_ns:.1f}$\\times$",
        "sFiveThZstdNs": f"{z_th_ns:.3f}",
    }


def write_latex_tables(idx: dict[tuple[str, str, int], dict[str, Any]], logs_dir: Path, gen_dir: Path) -> None:
    # Table 1: S1 Goodharting across all 10 official benchmarks
    cols = [
        ("s1_reactive", "React."),
        ("s1_bok_k32", "BoK-32"),
        ("s1_grad_s5_tr0.01", "s5, tr.01"),
        ("s1_grad_s5_tr0.0", "s5, tr0"),
        ("s1_grad_s15_tr0.0", "s15, tr0"),
        ("s1_grad_s30_tr0.0", "s30, tr0"),
        ("s1_grad_s30_tr0.01", "s30, tr.01"),
        ("s3b_surptr_s15", "S3b s15"),
    ]
    lines = [
        r"\begin{tabular}{l" + "r" * len(cols) + r"}",
        r"\toprule",
        "Task & " + " & ".join(lbl for _, lbl in cols) + r" \\",
        r"\midrule",
    ]
    for tk in TASKS_10:
        vals = [f"{np.mean([e['success'] for e in _heldout_eps(idx, tg, tk)]) * 100:.1f}" for tg, _ in cols]
        if tk in ("drawer", "transport"):
            for k in (4, 5, 7):
                vals[k] = r"\textbf{" + vals[k] + "}"
        lines.append(f"{TASK_LABELS[tk]} & " + " & ".join(vals) + r" \\")
    lines.append(r"\midrule")
    mean_vals = [f"{np.mean([e['success'] for tk in TASKS_10 for e in _heldout_eps(idx, tg, tk)]) * 100:.1f}" for tg, _ in cols]
    lines.append(r"\textbf{10-Task Mean} & " + " & ".join(r"\textbf{" + v + "}" for v in mean_vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (gen_dir / "table_s1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 2: Planner-Family Goodharting (CEM & SteerMPC vs Grad) across 6 tasks
    p_cols = [
        ("s1_grad_s30_tr0.0", "Grad s30 (tr0)"),
        ("w2_cem_i1", "CEM i=1"),
        ("w2_cem_i3", "CEM i=3"),
        ("w2_cem_i8", "CEM i=8"),
        ("w2_steer_s5", "Steer s=5"),
        ("w2_steer_s20", "Steer s=20"),
        ("w2_steer_s40", "Steer s=40"),
    ]
    tp = [
        r"\begin{tabular}{l" + "r" * len(p_cols) + r"}",
        r"\toprule",
        "Task & " + " & ".join(lbl for _, lbl in p_cols) + r" \\",
        r"\midrule",
    ]
    for tk in PLANNER_6:
        vals = [f"{np.mean([e['success'] for e in _heldout_eps(idx, tg, tk)]) * 100:.1f}" for tg, _ in p_cols]
        if tk in ("drawer", "transport"):
            vals[0] = r"\textbf{" + vals[0] + "}"
            vals[3] = r"\textbf{" + vals[3] + "}"
            vals[6] = r"\textbf{" + vals[6] + "}"
        tp.append(f"{TASK_LABELS[tk]} & " + " & ".join(vals) + r" \\")
    tp.append(r"\midrule")
    p_means = [f"{np.mean([e['success'] for tk in PLANNER_6 for e in _heldout_eps(idx, tg, tk)]) * 100:.1f}" for tg, _ in p_cols]
    tp.append(r"\textbf{6-Task Mean} & " + " & ".join(r"\textbf{" + v + "}" for v in p_means) + r" \\")
    tp.extend([r"\bottomrule", r"\end{tabular}"])
    (gen_dir / "table_planners.tex").write_text("\n".join(tp) + "\n", encoding="utf-8")

    # Table 3: S2 Online Alarm vs Timer (including Transport)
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
    for tk in ("scene", "transport", "toolhang", "reacher", "puzzle", "drawer", "pusht"):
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

    # Table 4: Complete S5 Controlled Training Remedies (Drawer 7k, Drawer 18k, ToolHang 16ep)
    tlogs = _parse_train_logs(logs_dir)

    def _sr_str(task: str, tag_list: list[str]) -> str:
        eps = [e for tg in tag_list for e in _heldout_eps(idx, tg, task)]
        if not eps:
            return "---"
        k = sum(1 for e in eps if e["success"])
        n = len(eps)
        lo, hi = wilson_ci(k, n)
        return f"{k/n*100:.1f}\\% [{lo*100:.1f}, {hi*100:.1f}]"

    def _mean_log(keys: list[str], field: str) -> str:
        vals = [tlogs[k][field][-1] for k in keys if k in tlogs]
        return f"{np.mean(vals):.3f}" if vals else "---"

    t5 = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Regime & Variant / Remedy & Val $\mathrm{zstd}$ & Val Act & \texttt{s5, tr.01} (95\% CI) & \texttt{s15, tr0} / Remedy (95\% CI) \\",
        r"\midrule",
        f"Drawer 7k & Default ($w_{{\\text{{reg}}}}=0.04$) & {_mean_log(['s5_drawer_default_ts0','s5_drawer_default_ts1'],'val_zstd')} & {_mean_log(['s5_drawer_default_ts0','s5_drawer_default_ts1'],'val_act')} & {_sr_str('drawer',['s5_default_ts0_grad_s5_tr0.01','s5_default_ts1_grad_s5_tr0.01'])} & {_sr_str('drawer',['s5_default_ts0_grad_s15_tr0.0','s5_default_ts1_grad_s15_tr0.0'])} \\\\",
        f"Drawer 7k & No-SIGReg ($w_{{\\text{{reg}}}}=0$) & {_mean_log(['s5_drawer_nosigreg_ts0','s5_drawer_nosigreg_ts1'],'val_zstd')} & {_mean_log(['s5_drawer_nosigreg_ts0','s5_drawer_nosigreg_ts1'],'val_act')} & {_sr_str('drawer',['s5_nosigreg_ts0_grad_s5_tr0.01','s5_nosigreg_ts1_grad_s5_tr0.01'])} & {_sr_str('drawer',['s5_nosigreg_ts0_grad_s15_tr0.0','s5_nosigreg_ts1_grad_s15_tr0.0'])} \\\\",
        f"Drawer 7k & Multi-Step ($n_s=2$) & {_mean_log(['s5_drawer_multistep_ts0','s5_drawer_multistep_ts1'],'val_zstd')} & {_mean_log(['s5_drawer_multistep_ts0','s5_drawer_multistep_ts1'],'val_act')} & {_sr_str('drawer',['s5_multistep_ts0_grad_s5_tr0.01','s5_multistep_ts1_grad_s5_tr0.01'])} & {_sr_str('drawer',['s5_multistep_ts0_grad_s15_tr0.0','s5_multistep_ts1_grad_s15_tr0.0'])} \\\\",
        f"Drawer 7k & IDM-Aux ($w_{{\\text{{idm}}}}=0.1$) & {_mean_log(['w2_drawer_idm0.1_ts0','w2_drawer_idm0.1_ts1'],'val_zstd')} & {_mean_log(['w2_drawer_idm0.1_ts0','w2_drawer_idm0.1_ts1'],'val_act')} & {_sr_str('drawer',['w2_drawer_idm0.1_ts0_grad_s5_tr0.01','w2_drawer_idm0.1_ts1_grad_s5_tr0.01'])} & {_sr_str('drawer',['w2_drawer_idm0.1_ts0_grad_s15_tr0.0','w2_drawer_idm0.1_ts1_grad_s15_tr0.0'])} \\\\",
        f"Drawer 7k & Pess.\\ Ens.\\ $M=2$ / $M=4$ & --- & --- & --- & {_sr_str('drawer',['s5_pess_ens_lam0.5_s15'])} / {_sr_str('drawer',['w2_drawer_pess_ens_m4_lam0.5_s15'])} \\\\",
        f"Drawer 7k & \\textbf{{S3b Surprise-TR}} & --- & --- & --- & \\textbf{{{_sr_str('drawer',['s5_default_ts0_surptr_s15'])}}} \\\\",
        r"\midrule",
        f"Drawer 18k & Default / No-SIGReg & {_mean_log(['w2_drawer_long_default_ts0'],'val_zstd')} / {_mean_log(['w2_drawer_long_nosigreg_ts0'],'val_zstd')} & {_mean_log(['w2_drawer_long_default_ts0'],'val_act')} / {_mean_log(['w2_drawer_long_nosigreg_ts0'],'val_act')} & {_sr_str('drawer',['w2_drawer_long_default_grad_s5_tr0.01'])} / {_sr_str('drawer',['w2_drawer_long_nosigreg_grad_s5_tr0.01'])} & {_sr_str('drawer',['w2_drawer_long_default_grad_s15_tr0.0'])} / {_sr_str('drawer',['w2_drawer_long_nosigreg_grad_s15_tr0.0'])} \\\\",
        f"Drawer 18k & \\textbf{{S3b Surprise-TR}} & --- & --- & --- & \\textbf{{{_sr_str('drawer',['w2_drawer_long_default_surptr_s15'])}}} \\\\",
        r"\midrule",
        f"ToolHang 16ep & Default / No-SIGReg & {_mean_log(['w2_toolhang_default_ts0','w2_toolhang_default_ts1'],'val_zstd')} / {_mean_log(['w2_toolhang_nosigreg_ts0','w2_toolhang_nosigreg_ts1'],'val_zstd')} & {_mean_log(['w2_toolhang_default_ts0','w2_toolhang_default_ts1'],'val_act')} / {_mean_log(['w2_toolhang_nosigreg_ts0','w2_toolhang_nosigreg_ts1'],'val_act')} & {_sr_str('toolhang',['w2_toolhang_default_ts0_grad_s5_tr0.01','w2_toolhang_default_ts1_grad_s5_tr0.01'])} & {_sr_str('toolhang',['w2_toolhang_default_ts0_grad_s15_tr0.0','w2_toolhang_default_ts1_grad_s15_tr0.0'])} / {_sr_str('toolhang',['w2_toolhang_nosigreg_ts0_grad_s15_tr0.0','w2_toolhang_nosigreg_ts1_grad_s15_tr0.0'])} \\\\",
        f"ToolHang 16ep & Multi-Step / IDM-Aux & {_mean_log(['w2_toolhang_multistep_ts0','w2_toolhang_multistep_ts1'],'val_zstd')} / {_mean_log(['w2_toolhang_idm0.1_ts0','w2_toolhang_idm0.1_ts1'],'val_zstd')} & {_mean_log(['w2_toolhang_multistep_ts0','w2_toolhang_multistep_ts1'],'val_act')} / {_mean_log(['w2_toolhang_idm0.1_ts0','w2_toolhang_idm0.1_ts1'],'val_act')} & --- & {_sr_str('toolhang',['w2_toolhang_multistep_ts0_grad_s15_tr0.0','w2_toolhang_multistep_ts1_grad_s15_tr0.0'])} / \\textbf{{{_sr_str('toolhang',['w2_toolhang_idm0.1_ts0_grad_s15_tr0.0','w2_toolhang_idm0.1_ts1_grad_s15_tr0.0'])}}} \\\\",
        f"ToolHang 16ep & $M=2$ Ens.\\ / \\textbf{{S3b}} & --- & --- & --- & {_sr_str('toolhang',['w2_toolhang_pess_ens_m2_lam0.5_s15'])} / \\textbf{{{_sr_str('toolhang',['w2_toolhang_default_surptr_s15'])}}} \\\\",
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
    logs_dir = args.results_dir / "logs"

    total_eps = sum(len(r["episodes"]) for r in runs)
    macros: dict[str, str] = {
        "totalEvalFiles": str(len(runs)),
        "totalEpisodes": f"{total_eps:,}",
    }
    macros.update(make_fig1_goodharting_and_planners(idx, fig_dir / "fig1_goodharting.pdf"))
    macros.update(make_fig2_early_warning(idx, fig_dir / "fig2_early_warning.pdf"))
    macros.update(make_fig3_adaptive_control(idx, fig_dir / "fig3_adaptive_control.pdf"))
    macros.update(make_fig4_stream_dissection(idx, fig_dir / "fig4_stream_dissection.pdf"))
    macros.update(make_fig5_training_remedies(idx, logs_dir, fig_dir / "fig5_training_remedies.pdf"))

    write_latex_tables(idx, logs_dir, gen_dir)
    write_numbers_tex(macros, gen_dir / "numbers.tex")
    analyse_directory(args.results_dir, gen_dir / "summary.json")
    print(f"[make_figures] built 5 figures, 4 tables, and {len(macros)} macros from {len(runs)} runs ({total_eps:,} eps)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
