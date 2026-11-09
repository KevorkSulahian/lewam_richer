"""Verify discovery evidence and export research figures plus an all-case video viewer."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
import math
from pathlib import Path

import numpy as np

from lewam.rich_supervision.provenance import atomic_json
from lewam.rich_supervision.square_failure import CATEGORIES, LABELS, classify
from .checkpoints import sha256_file


def wilson(successes, total):
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("valid counts required")
    z = 1.959963984540054
    p = successes/total; denominator = 1+z*z/total
    center = (p+z*z/(2*total))/denominator
    radius = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [max(0., center-radius), min(1., center+radius)]


def load_verified(run):
    run = Path(run)
    done = json.loads((run / "completion.json").read_text())
    if done["status"] != "complete" or done["partition"] != "discovery":
        raise ValueError("only completed discovery can be summarized")
    if sha256_file(run / "records.json") != done["records_sha256"]:
        raise ValueError("discovery records hash mismatch")
    if sha256_file(run / "initializations.json") != done["initializations_sha256"]:
        raise ValueError("initialization manifest hash mismatch")
    records = json.loads((run / "records.json").read_text())
    if len(records) != done["episodes"] or len({r["index"] for r in records}) != len(records):
        raise ValueError("episode count or identities disagree")
    for row in records:
        root = run / "episodes" / f"{row['index']:03d}"
        for file, key in (("trace.npz", "trace_sha256"), ("stages.npz", "stages_sha256")):
            if sha256_file(root / file) != row[key]:
                raise ValueError(f"trajectory evidence hash mismatch: {root / file}")
        with np.load(root / "trace.npz") as t, np.load(root / "stages.npz") as s:
            category = classify(s["flags"], s["height"], s["near"])
            if category != row["category"] or bool(s["flags"][:, 3].any()) != row["success"]:
                raise ValueError("native stage/outcome disagreement")
            if len(t["actions"]) != row["steps"] or len(t["rgb"]) != row["steps"]+1:
                raise ValueError("trajectory length mismatch")
    if sum(r["success"] for r in records) != done["successes"]:
        raise ValueError("success count mismatch")
    return done, records


def build(run, output):
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from PIL import Image, ImageDraw

    run, output = map(Path, (run, output))
    done, rows = load_verified(run)
    model_label = done.get("model_label", "Original LeWAM")
    output.mkdir(parents=True, exist_ok=False)
    (output / "videos").mkdir(); (output / "posters").mkdir()
    colors = ["#9aa5b1", "#2878b5", "#d58a28", "#21875b"]
    stage_names = ["ungrasped", "grasped", "raised", "placed"]
    stage_number = {name: i for i, name in enumerate(stage_names)}
    counts = Counter(r["category"] for r in rows)
    timeline = np.full((len(rows), 400), np.nan)
    sheet = Image.new("RGB", (4*224, len(rows)*258), "#f8fafc")
    draw = ImageDraw.Draw(sheet)
    video_receipts = {}
    for rank, row in enumerate(rows):
        index = row["index"]
        directory = run / "episodes" / f"{index:03d}"
        with np.load(directory / "stages.npz") as stages:
            timeline[rank, :len(stages["stage"])] = [stage_number[str(s)] for s in stages["stage"]]
        with np.load(directory / "trace.npz") as trace:
            rgb = trace["rgb"]
            video = output / "videos" / f"{index:03d}.mp4"
            with imageio.get_writer(video, fps=20, codec="libx264", macro_block_size=1) as writer:
                for frame in rgb:
                    writer.append_data(frame)
            Image.fromarray(rgb[-1]).save(output / "posters" / f"{index:03d}.jpg", quality=95)
            title = f"Case {index:02d} | {LABELS[row['category']]} | {row['steps']} actions"
            draw.text((8, rank*258+5), title, fill="#172b4d")
            frames = np.linspace(0, len(rgb)-1, 4, dtype=int)
            for col, step in enumerate(frames):
                sheet.paste(Image.fromarray(rgb[step]), (col*224, rank*258+28))
                draw.text((col*224+6, rank*258+235), f"action {step}", fill="white", stroke_width=1, stroke_fill="black")
        reader = imageio.get_reader(video)
        try:
            if reader.count_frames() != row["steps"]+1:
                raise ValueError("derived video lost frames")
        finally:
            reader.close()
        video_receipts[str(index)] = dict(path=f"videos/{index:03d}.mp4", sha256=sha256_file(video),
                                          frames=row["steps"]+1, fps=20)
    sheet.save(output / "all_cases.png")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.15, 1.5]})
    categories = [c for c in CATEGORIES if counts[c]]
    bars = axes[0].barh([LABELS[c] for c in categories], [counts[c] for c in categories],
                         color=["#21875b" if c == "success" else "#c56a41" for c in categories])
    axes[0].bar_label(bars, padding=5)
    axes[0].set_xlim(0, max(counts.values())+1.2)
    axes[0].set_xlabel("Episodes (fixed discovery sample)")
    axes[0].set_title(f"Observed outcomes · n={len(rows)}", loc="left", fontweight="bold")
    axes[0].invert_yaxis(); axes[0].xaxis.get_major_locator().set_params(integer=True)
    cmap = ListedColormap(colors); cmap.set_bad("#f1f4f8")
    axes[1].imshow(timeline, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-.5, vmax=3.5,
                   extent=[0, 400, len(rows)-.5, -.5])
    axes[1].set_yticks(range(len(rows)), [f"{r['index']:02d}  {'S' if r['success'] else 'F'}" for r in rows])
    axes[1].set_xlabel("Executed action index; blank after early completion")
    axes[1].set_ylabel("Case · S success / F failure")
    axes[1].set_title("Native stage trajectory", loc="left", fontweight="bold")
    axes[1].legend(handles=[Patch(color=c, label=s.capitalize()) for s, c in zip(stage_names, colors)],
                   loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{model_label} · Square discovery starts", x=.02, ha="left", fontsize=17, fontweight="bold")
    fig.text(.02, .015, "Descriptive discovery only. Native stage labels are not causal mechanisms; no weights were edited.", fontsize=10)
    fig.tight_layout(rect=[0, .06, 1, .94])
    fig.savefig(output / "overview.png", dpi=160)
    fig.savefig(output / "overview.svg")
    plt.close(fig)
    n = len(rows); wins = done["successes"]; interval = wilson(wins, n)
    summary = dict(partition="discovery", episodes=n, successes=wins, failures=n-wins,
        observed_success_fraction=wins/n, wilson_interval95=interval, categories=dict(counts),
        simulator_actions=done["simulator_actions"], collection_seconds=done["seconds"],
        causal_mechanism_established=False, repair_tested=False, videos=video_receipts,
        run_completion_sha256=sha256_file(run / "completion.json"))
    atomic_json(output / "summary.json", summary)
    table = "\n".join(f"| {r['index']:02d} | {'Success' if r['success'] else 'Failure'} | {LABELS[r['category']]} | {r['steps']} |"
                      for r in rows)
    markdown = f"""# {model_label} discovery — 2026-11-08

**{wins}/{n} successes; {n-wins} failures** on fixed new Square discovery starts.
Observed completion {100*wins/n:.1f}% (95% Wilson interval {100*interval[0]:.1f}–{100*interval[1]:.1f}%).
This is a small discovery sample, not independent confirmation or a repair comparison.

![Outcomes and native stage timelines](overview.png)

| Case | Outcome | Observed stage / endpoint | Actions |
|---|---|---|---:|
{table}

All cases are retained in the [video viewer](index.html) and [contact sheet](all_cases.png).
The viewer uses videos derived from exact captured RGB; its compression is for display.
Raw RGB, histories, flow noise, full action chunks and simulator states remain in
`{run.resolve()}`. Sampled predictions replayed exactly with saved noise, and native
success labels reproduced from saved states. The source model remained unchanged.

Collection executed {done['simulator_actions']:,} actions in {done['seconds']:.1f} seconds.
No updates, weight edits, LLM calls, paid work, outcome-dependent extension or retries.
Sixteen cases, seeds and caps were our choices locked for this run; no 40/40 gate
was applied. New starts are discovery-only and cannot be reused as confirmation.
The checkpoint was pretrained on Square demonstrations. Dataset metadata specifies
robosuite 1.5.0 while the pinned runtime is 1.5.1; reset equality passed. These stage
rules describe behavior and do not establish a root cause. The interval describes
sampling uncertainty for this fixed factory-start protocol, not cross-task robustness.

Next: use exact saved observations for controlled activation interventions and
norm-matched random controls; no mechanistic conclusion follows from these counts.
"""
    (output / "REPORT.md").write_text(markdown)
    entries = "".join(f'<button class="case" data-success="{str(r["success"]).lower()}" data-index="{r["index"]}" onclick="selectCase({r["index"]})">'
        f'<b>Case {r["index"]:02d} · {"Success" if r["success"] else "Failure"}</b><br>'
        f'{html.escape(LABELS[r["category"]])} · {r["steps"]} actions</button>' for r in rows)
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LeWAM · discovery recordings</title><style>
:root{color-scheme:light dark}body{font:16px/1.55 system-ui;background:#eef2f6;color:#172b4d;margin:0}main{max-width:1200px;margin:auto;padding:28px}h1{line-height:1.15}small{color:#42526e}.badge{background:#dce7f2;padding:8px 14px;border-radius:20px}img{max-width:100%;height:auto;background:white;border-radius:14px}.layout{display:grid;grid-template-columns:1.5fr 1fr;gap:20px;margin:24px 0}video{width:100%;max-height:570px;background:#101820;border-radius:14px}.cases{max-height:590px;overflow:auto}.case{display:block;width:100%;text-align:left;background:white;color:#172b4d;border:1px solid #c8d2df;border-radius:10px;padding:12px;margin:7px 0;cursor:pointer}.case[hidden]{display:none}.case.active{outline:3px solid #2878b5}button{font:inherit;cursor:pointer;padding:8px}a{color:#1261a0}.note{background:white;border-left:4px solid #d58a28;padding:16px;margin:20px 0}@media(max-width:700px){main{padding:16px}.layout{grid-template-columns:1fr}.cases{max-height:300px}}@media(prefers-color-scheme:dark){body{background:#121b27;color:#e0e9f4}.case,.note{background:#202e40;color:#e0e9f4}.badge{background:#24405b}small{color:#b7c5d6}a{color:#83c2ff}}
</style><main><span class="badge">Discovery only · frozen policy · no edits</span><h1>Square: exact failure evidence</h1>
<p>COUNTS</p><small>Fixed new starts; one flow draw per start. This is not a repair result or confirmation.</small>
<img src="overview.png" alt="Observed outcomes and per-case native stage timelines">
<div class="layout"><section><h2 id="selected">Case</h2><video id="player" controls playsinline preload="metadata"></video><p id="caption"></p></section>
<section><h2>All recordings</h2><div role="group" aria-label="Filter recordings"><button onclick="filterCases('all')">All</button> <button onclick="filterCases('true')">Successes</button> <button onclick="filterCases('false')">Failures</button></div><div class="cases">ENTRIES</div></section></div>
<div class="note">Native stage labels describe what happened; they do not identify its cause. Videos are display derivatives of lossless RGB. Source weights stayed fixed. No LLM calls, fitting or paid compute occurred.</div>
<p><a href="REPORT.md">Research notes</a> · <a href="summary.json">Counts and source hashes</a> · <a href="all_cases.png">Every case in four frames</a> · <a href="overview.svg">Export figure</a></p>
<script>const rows=ROWS;function selectCase(i){const row=rows.find(r=>r.index===i),id=String(i).padStart(3,'0'),p=document.getElementById('player');p.src='videos/'+id+'.mp4';p.poster='posters/'+id+'.jpg';document.getElementById('selected').textContent='Case '+id+' · '+(row.success?'Success':'Failure');document.getElementById('caption').textContent=row.category.replaceAll('_',' ')+' · '+row.steps+' executed actions';document.querySelectorAll('.case').forEach(b=>b.classList.toggle('active',Number(b.dataset.index)===i));}function filterCases(f){document.querySelectorAll('.case').forEach(b=>b.hidden=f!=='all'&&b.dataset.success!==f)}selectCase(rows[0].index);</script></main></html>"""
    page = page.replace("COUNTS", f"<b>{html.escape(model_label)}: {wins}/{n} successes</b> · {n-wins} failures · {done['simulator_actions']:,} actions")
    page = page.replace("ENTRIES", entries).replace("ROWS", json.dumps([dict(index=r["index"],success=r["success"],category=r["category"],steps=r["steps"]) for r in rows]))
    (output / "index.html").write_text(page)
    atomic_json(output / "completion.json", dict(status="complete", run_completion_sha256=summary["run_completion_sha256"],
        artifacts={str(p.relative_to(output)): sha256_file(p) for p in output.rglob("*") if p.is_file()},
        all_videos_frame_count_verified=True))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.run, a.output), indent=2))
