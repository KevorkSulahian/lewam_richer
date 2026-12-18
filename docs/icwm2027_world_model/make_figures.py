"""Generate all 5 ICWM 2027 publication figures and generated/numbers.tex from audit JSON results.

Works in two modes:
- Skeleton mode (before GPU results land): writes clean placeholder figures and [pending] macros
  so paper.tex compiles cleanly end-to-end.
- Data mode (once Lor + Colab result JSONs are copied into experiments/world_model_audit/results/):
  computes every figure, CI, McNemar p-value, and LaTeX macro directly from raw JSONs.
"""

from __future__ import annotations

import argparse
import json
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
from experiments.world_model_audit.benchmarks import BENCHMARKS, CALIBRATION_SEED, TEST_SEEDS  # noqa: E402

# Colorblind-safe Okabe-Ito palette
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

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def _placeholder_fig(out_path: Path, title: str, subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.02, 0.06), 0.96, 0.88, fill=True, facecolor="#F7F8FA", edgecolor="#CCCCCC", lw=1.0))
    ax.text(0.5, 0.60, title, ha="center", va="center", fontsize=11, fontweight="bold", color=PALETTE["black"])
    ax.text(0.5, 0.36, subtitle, ha="center", va="center", fontsize=8.8, color=PALETTE["gray"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _index_runs(runs: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {(r["tag"], r["task"], int(r["seed"])): r for r in runs}


def _heldout_eps(idx: dict[tuple[str, str, int], dict[str, Any]], tag: str, task: str) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    for s in TEST_SEEDS:
        if (tag, task, s) in idx:
            eps.extend(idx[(tag, task, s)]["episodes"])
    return eps


def _fmt_pct(val: float | None) -> str:
    return r"\pending{}" if val is None else f"{val * 100:.1f}\\%"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    return r"\pending{}" if val is None else f"{val:.{digits}f}"


def make_fig1_goodharting(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    steps = [0, 1, 5, 15, 30]
    tags_tr001 = ["s1_reactive", "s1_grad_s1_tr0.01", "s1_grad_s5_tr0.01", "s1_grad_s15_tr0.01", "s1_grad_s30_tr0.01"]
    tags_tr000 = ["s1_reactive", None, "s1_grad_s5_tr0.0", "s1_grad_s15_tr0.0", "s1_grad_s30_tr0.0"]

    tasks = sorted({tk for tg, tk, s in idx if tg == "s1_grad_s5_tr0.01" and s in TEST_SEEDS})
    if not tasks:
        _placeholder_fig(
            out_path,
            "Figure 1: Latent-Planning Over-Optimization (Goodharting Sweep)",
            "Awaiting Block 1 JSON results from Lor 4x L40S (grad_steps 0..30 x grad_tr across benchmarks).",
        )
        return {
            "numBenchmarks": r"\pending{}",
            "sOneReactiveMean": r"\pending{}",
            "sOneGradFiveMean": r"\pending{}",
            "sOneGradThirtyNoTrMean": r"\pending{}",
            "sOneGoodhartDelta": r"\pending{}",
        }

    def _agg(tag: str) -> tuple[float | None, float | None]:
        srs, costs = [], []
        for tk in tasks:
            eps = _heldout_eps(idx, tag, tk)
            if not eps:
                continue
            srs.append(float(np.mean([e["success"] for e in eps])))
            c_vals = [r["cost_opt"] for e in eps for r in e["replans"] if r.get("cost_opt") is not None]
            if c_vals:
                costs.append(float(np.mean(c_vals)))
        return (float(np.mean(srs)) if srs else None, float(np.mean(costs)) if costs else None)

    sr_001, cost_001 = zip(*[_agg(t) for t in tags_tr001])
    sr_000, cost_000 = zip(*[(_agg(t) if t else (None, None)) for t in tags_tr000])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    # Panel A: Imagined latent cost vs grad_steps
    x_c1 = [s for s, c in zip(steps, cost_001) if c is not None]
    y_c1 = [c for c in cost_001 if c is not None]
    x_c0 = [s for s, c in zip(steps, cost_000) if c is not None]
    y_c0 = [c for c in cost_000 if c is not None]
    if x_c1:
        ax1.plot(x_c1, y_c1, marker="o", color=PALETTE["blue"], lw=1.8, label=r"$\lambda_{\mathrm{tr}}=0.01$")
    if x_c0:
        ax1.plot(x_c0, y_c0, marker="s", ls="--", color=PALETTE["vermilion"], lw=1.8, label=r"$\lambda_{\mathrm{tr}}=0.0$")
    ax1.set_xlabel("Gradient planning steps")
    ax1.set_ylabel(r"Mean imagined goal cost $J_{\mathrm{opt}}$")
    ax1.set_title("(a) Imagined cost drops with budget")
    ax1.legend(frameon=False)

    # Panel B: True closed-loop success vs grad_steps
    x_s1 = [s for s, v in zip(steps, sr_001) if v is not None]
    y_s1 = [v * 100 for v in sr_001 if v is not None]
    x_s0 = [s for s, v in zip(steps, sr_000) if v is not None]
    y_s0 = [v * 100 for v in sr_000 if v is not None]
    if x_s1:
        ax2.plot(x_s1, y_s1, marker="o", color=PALETTE["blue"], lw=1.8, label=r"$\lambda_{\mathrm{tr}}=0.01$")
    if x_s0:
        ax2.plot(x_s0, y_s0, marker="s", ls="--", color=PALETTE["vermilion"], lw=1.8, label=r"$\lambda_{\mathrm{tr}}=0.0$")
    ax2.set_xlabel("Gradient planning steps")
    ax2.set_ylabel("Held-out success rate (%)")
    ax2.set_title(f"(b) Real closed-loop success ({len(tasks)} benchmarks)")
    ax2.legend(frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

    delta = (sr_000[-1] - sr_001[2]) * 100 if (sr_000[-1] is not None and sr_001[2] is not None) else None
    macros["numBenchmarks"] = str(len(tasks))
    macros["sOneReactiveMean"] = _fmt_pct(sr_001[0])
    macros["sOneGradFiveMean"] = _fmt_pct(sr_001[2])
    macros["sOneGradThirtyNoTrMean"] = _fmt_pct(sr_000[-1])
    macros["sOneGoodhartDelta"] = r"\pending{}" if delta is None else f"{delta:+.1f}~pp"
    return macros


def make_fig2_early_warning(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    default_grad = {(tk, sd): r for (tg, tk, sd), r in idx.items() if tg == "s1_grad_s5_tr0.01"}
    if not default_grad:
        _placeholder_fig(
            out_path,
            "Figure 2: Within-Task Out-of-Sample Failure Warning (S2)",
            "Awaiting Block 1 seed=42 (cal) and seeds=0,1 (test) JSONs for 5 zero-training world-model signals.",
        )
        return {"bestSignalAuroc": r"\pending{}", "surpriseAuroc": r"\pending{}", "timerSaved": r"\pending{}"}

    ew = within_task_early_warning_summary(default_grad, horizon_calls=4)
    macro = ew.get("macro_within_task_auroc", {})
    labels = [
        ("surprise_1step", "1-step surprise"),
        ("open_loop_drift", "Open-loop drift"),
        ("cost_opt", "Goal cost (opt)"),
        ("proposal_dispersion", "Proposal disp."),
        ("plan_policy_drift", "Plan-policy drift"),
        ("goal_dist_now", "Goal dist. now"),
    ]
    names = [lbl for k, lbl in labels if macro.get(k) is not None]
    vals = [macro[k] for k, _ in labels if macro.get(k) is not None]
    if not vals:
        _placeholder_fig(out_path, "Figure 2: Within-Task Early Warning (S2)", "No eligible tasks with both ok and fail episodes yet.")
        return {"bestSignalAuroc": r"\pending{}", "surpriseAuroc": r"\pending{}", "timerSaved": r"\pending{}"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    y_pos = np.arange(len(names))
    ax1.barh(y_pos, vals, color=PALETTE["blue"], height=0.6)
    ax1.axvline(0.5, color=PALETTE["gray"], ls="--", lw=1.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names)
    ax1.set_xlim(0.35, 0.95)
    ax1.set_xlabel("Within-task fixed-horizon AUROC (@4)")
    ax1.set_title("(a) Zero-training signals (held-out seeds)")

    # Panel B: Online alarm failing steps saved (mean across eligible tasks) vs Timer
    timer_saved = [
        tinfo["timer_alarm"]["fail_steps_saved_rate"]
        for tinfo in ew["per_task"].values()
        if tinfo["timer_alarm"].get("fail_steps_saved_rate") is not None
    ]
    sig_saved = []
    sig_names = []
    for key, lbl in labels[:5]:
        s_vals = [
            tinfo["signals"][key]["online_alarm"]["fail_steps_saved_rate"]
            for tinfo in ew["per_task"].values()
            if tinfo["signals"][key]["online_alarm"].get("fail_steps_saved_rate") is not None
        ]
        if s_vals:
            sig_names.append(lbl)
            sig_saved.append(float(np.mean(s_vals)) * 100)
    if timer_saved:
        sig_names.append("Timer baseline")
        sig_saved.append(float(np.mean(timer_saved)) * 100)
    colors = [PALETTE["green"]] * (len(sig_names) - (1 if timer_saved else 0)) + ([PALETTE["gray"]] if timer_saved else [])
    ax2.barh(np.arange(len(sig_names)), sig_saved, color=colors, height=0.6)
    ax2.set_yticks(np.arange(len(sig_names)))
    ax2.set_yticklabels(sig_names)
    ax2.set_xlabel("Failing replans saved (%) @95% cal OK kept")
    ax2.set_title("(b) Online alarm vs. timer baseline")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

    best_a = max(vals) if vals else None
    return {
        "bestSignalAuroc": _fmt_num(best_a, 3),
        "surpriseAuroc": _fmt_num(macro.get("surprise_1step"), 3),
        "timerSaved": _fmt_pct(float(np.mean(timer_saved)) if timer_saved else None),
    }


def make_fig3_adaptive_control(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    tasks = sorted({tk for tg, tk, s in idx if tg == "s3a_adaptive" and s in TEST_SEEDS})
    if not tasks:
        _placeholder_fig(
            out_path,
            "Figure 3: Zero-Training Test-Time Control (S3a Gating & S3b Surprise-TR)",
            "Awaiting Block 1 S3a (adaptive vs. random timing) and S3b (surprise-adaptive TR) JSONs.",
        )
        return {
            "sThreeAdaptiveSr": r"\pending{}",
            "sThreeRandomSr": r"\pending{}",
            "sThreeAdaptivePlanFrac": r"\pending{}",
            "sThreeSurpTrSr": r"\pending{}",
        }

    def _agg_arm(tag: str) -> tuple[float | None, float | None]:
        srs, pfs = [], []
        for tk in tasks:
            eps = _heldout_eps(idx, tag, tk)
            if not eps:
                continue
            srs.append(float(np.mean([e["success"] for e in eps])))
            calls = [r["plan_called"] for e in eps for r in e["replans"]]
            pfs.append(float(np.mean(calls)) if calls else 0.0)
        return (float(np.mean(srs)) if srs else None, float(np.mean(pfs)) if pfs else None)

    arms = [
        ("Reactive", "s1_reactive", PALETTE["gray"]),
        ("Random-Timing", "s3a_random", PALETTE["orange"]),
        ("Adaptive-WM", "s3a_adaptive", PALETTE["blue"]),
        ("Always-Plan", "s1_grad_s5_tr0.01", PALETTE["black"]),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for lbl, tg, col in arms:
        sr, pf = _agg_arm(tg)
        if sr is not None and pf is not None:
            ax1.scatter([pf * 100], [sr * 100], s=65, color=col, label=lbl, zorder=3)
            ax1.annotate(lbl, (pf * 100, sr * 100), textcoords="offset points", xytext=(4, 4), fontsize=7.8)
    ax1.set_xlabel("Planning call rate (%)")
    ax1.set_ylabel("Held-out success rate (%)")
    ax1.set_title("(a) S3a compute gating vs. random timing")

    # Panel B: S3b Surprise-Adaptive TR vs fixed TR on grad_steps=15
    comp = [
        ("Grad-15\n(tr=0)", "s1_grad_s15_tr0.0", PALETTE["vermilion"]),
        ("Grad-15\n(tr=0.01)", "s1_grad_s15_tr0.01", PALETTE["sky"]),
        ("Grad-15\n(Surp-TR)", "s3b_surptr_s15", PALETTE["green"]),
        ("Grad-5\n(Surp-TR)", "s3b_surptr_s5", PALETTE["blue"]),
    ]
    c_lbls, c_vals, c_cols = [], [], []
    for lbl, tg, col in comp:
        sr, _ = _agg_arm(tg)
        if sr is not None:
            c_lbls.append(lbl)
            c_vals.append(sr * 100)
            c_cols.append(col)
    if c_vals:
        ax2.bar(np.arange(len(c_vals)), c_vals, color=c_cols, width=0.58)
        ax2.set_xticks(np.arange(len(c_vals)))
        ax2.set_xticklabels(c_lbls)
        ax2.set_ylabel("Held-out success rate (%)")
        ax2.set_title("(b) S3b surprise-adaptive trust region")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

    sr_ad, pf_ad = _agg_arm("s3a_adaptive")
    sr_rd, _ = _agg_arm("s3a_random")
    sr_tr15, _ = _agg_arm("s3b_surptr_s15")
    return {
        "sThreeAdaptiveSr": _fmt_pct(sr_ad),
        "sThreeRandomSr": _fmt_pct(sr_rd),
        "sThreeAdaptivePlanFrac": _fmt_pct(pf_ad),
        "sThreeSurpTrSr": _fmt_pct(sr_tr15),
    }


def make_fig4_stream_dissection(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    tasks = sorted({tk for tg, tk, s in idx if tg.startswith("s4_dynamics_") and s in TEST_SEEDS})
    if not tasks:
        _placeholder_fig(
            out_path,
            "Figure 4: Causal MoT Stream Dissection (S4)",
            "Awaiting Block 1 S4 norm-matched perturbation JSONs (dynamics vs. policy stream).",
        )
        return {"sFourDynDropPlan": r"\pending{}", "sFourDynDropReact": r"\pending{}"}

    sigmas = [0.0, 0.02, 0.05, 0.10]

    def _curve(stream: str, mode: str) -> list[float | None]:
        out = []
        for sig in sigmas:
            tg = ("s1_reactive" if mode == "reactive" else "s1_grad_s5_tr0.01") if sig == 0.0 else f"s4_{stream}_sig{sig}_{mode}"
            vals = [float(np.mean([e["success"] for e in _heldout_eps(idx, tg, tk)])) for tk in tasks if _heldout_eps(idx, tg, tk)]
            out.append(float(np.mean(vals)) if vals else None)
        return out

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for ax, mode, title in ((ax1, "reactive", "(a) Reactive policy"), (ax2, "grad", "(b) Gradient planner")):
        for stream, col, lbl in (("dynamics", PALETTE["blue"], "State/dynamics stream"), ("policy", PALETTE["vermilion"], "Action/policy stream")):
            c = _curve(stream, mode)
            xs = [s for s, v in zip(sigmas, c) if v is not None]
            ys = [v * 100 for v in c if v is not None]
            if xs:
                ax.plot(xs, ys, marker="o", color=col, lw=1.8, label=lbl)
        ax.set_xlabel(r"Relative Frobenius perturbation $\sigma$")
        ax.set_ylabel("Held-out success rate (%)")
        ax.set_title(title)
        ax.legend(frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

    dyn_plan = _curve("dynamics", "grad")
    dyn_react = _curve("dynamics", "reactive")
    drop_plan = (dyn_plan[-1] - dyn_plan[0]) * 100 if (dyn_plan[0] is not None and dyn_plan[-1] is not None) else None
    drop_react = (dyn_react[-1] - dyn_react[0]) * 100 if (dyn_react[0] is not None and dyn_react[-1] is not None) else None
    return {
        "sFourDynDropPlan": r"\pending{}" if drop_plan is None else f"{drop_plan:+.1f}~pp",
        "sFourDynDropReact": r"\pending{}" if drop_react is None else f"{drop_react:+.1f}~pp",
    }


def make_fig5_training_remedies(idx: dict[tuple[str, str, int], dict[str, Any]], out_path: Path) -> dict[str, str]:
    tasks = sorted({tk for tg, tk, s in idx if tg.startswith("s5_default_") and s in TEST_SEEDS})
    if not tasks:
        _placeholder_fig(
            out_path,
            "Figure 5: Training-Time Remedies & SIGReg Ablation (S5)",
            "Awaiting Block 2 JSONs (Default vs. No-SIGReg vs. Multi-Step vs. 2-Member Pessimistic Ensemble).",
        )
        return {
            "sFiveDefaultThirty": r"\pending{}",
            "sFiveNoSigregThirty": r"\pending{}",
            "sFiveMultistepThirty": r"\pending{}",
            "sFiveEnsembleThirty": r"\pending{}",
        }

    steps = [0, 5, 15, 30]
    sfx = ["reactive", "grad_s5_tr0.01", "grad_s15_tr0.0", "grad_s30_tr0.0"]

    def _agg_variant(prefix: str, step_idx: int) -> float | None:
        vals = []
        for tk in tasks:
            for ts in (0, 1):
                tg = f"s5_{prefix}_ts{ts}_{sfx[step_idx]}"
                eps = _heldout_eps(idx, tg, tk)
                if eps:
                    vals.append(float(np.mean([e["success"] for e in eps])))
        return float(np.mean(vals)) if vals else None

    def _agg_ens(lam: float, step_val: int) -> float | None:
        vals = []
        for tk in tasks:
            tg = f"s5_pess_ens_lam{lam}_s{step_val}"
            eps = _heldout_eps(idx, tg, tk)
            if eps:
                vals.append(float(np.mean([e["success"] for e in eps])))
        return float(np.mean(vals)) if vals else None

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    series = [
        ("Default LeWAM (w_reg=0.04)", [_agg_variant("default", i) for i in range(4)], PALETTE["blue"], "o", "-"),
        ("No-SIGReg (w_reg=0)", [_agg_variant("nosigreg", i) for i in range(4)], PALETTE["vermilion"], "s", "--"),
        ("Multi-Step (num_states=2)", [_agg_variant("multistep", i) for i in range(4)], PALETTE["green"], "^", "-"),
        ("IDM-Aux (w_idm=0.1)", [_agg_variant("idm0.1", i) for i in range(4)], PALETTE["purple"], "d", "-."),
        ("2-Member Pessimistic Ens.", [None, _agg_ens(0.5, 5), _agg_ens(0.5, 15), _agg_ens(0.5, 30)], PALETTE["orange"], "*", "-"),
    ]
    for lbl, ys, col, mk, ls in series:
        xs_f = [s for s, y in zip(steps, ys) if y is not None]
        ys_f = [y * 100 for y in ys if y is not None]
        if xs_f:
            ax.plot(xs_f, ys_f, marker=mk, ls=ls, color=col, lw=1.8, label=lbl)
    ax.set_xlabel("Gradient planning steps (unregularized tr=0 at 15, 30)")
    ax.set_ylabel("Held-out success rate (%)")
    ax.set_title(f"Training-time & ensemble remedies ({', '.join(tasks)})")
    ax.legend(frameon=False, ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "sFiveDefaultThirty": _fmt_pct(_agg_variant("default", 3)),
        "sFiveNoSigregThirty": _fmt_pct(_agg_variant("nosigreg", 3)),
        "sFiveMultistepThirty": _fmt_pct(_agg_variant("multistep", 3)),
        "sFiveEnsembleThirty": _fmt_pct(_agg_ens(0.5, 30)),
    }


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
    p = argparse.ArgumentParser(description="Build all ICWM 2027 figures and generated/numbers.tex.")
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "experiments" / "world_model_audit" / "results")
    p.add_argument("--paper-dir", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args(argv)

    fig_dir = args.paper_dir / "figures"
    gen_dir = args.paper_dir / "generated"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)

    runs = load_all_results(args.results_dir) if args.results_dir.exists() else []
    idx = _index_runs(runs)

    macros: dict[str, str] = {"totalEvalFiles": str(len(runs))}
    macros.update(make_fig1_goodharting(idx, fig_dir / "fig1_goodharting.pdf"))
    macros.update(make_fig2_early_warning(idx, fig_dir / "fig2_early_warning.pdf"))
    macros.update(make_fig3_adaptive_control(idx, fig_dir / "fig3_adaptive_control.pdf"))
    macros.update(make_fig4_stream_dissection(idx, fig_dir / "fig4_stream_dissection.pdf"))
    macros.update(make_fig5_training_remedies(idx, fig_dir / "fig5_training_remedies.pdf"))

    write_numbers_tex(macros, gen_dir / "numbers.tex")
    if runs:
        analyse_directory(args.results_dir, gen_dir / "summary.json")
    print(f"[make_figures] built 5 figures + {len(macros)} macros (from {len(runs)} result JSONs) -> {args.paper_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
