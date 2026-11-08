"""Read-only paired discovery figures and a single-player original/rich viewer."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from lewam.rich_supervision.provenance import atomic_json
from lewam.rich_supervision.paired_confirmation import summarize_pairs
from .checkpoints import sha256_file
from .discovery_viewer import load_verified
from .rich_comparison import paired_counts


def build(original, rich, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    original, rich, output = map(Path, (original, rich, output))
    od, a = load_verified(original); rd, b = load_verified(rich)
    counts = paired_counts(a, b)
    # One noise draw per initialization; no repeated-flow pseudo-replication.
    summary = summarize_pairs([r["success"] for r in a], [r["success"] for r in b], replicates=10000, seed=20261108)
    summary.pop("improvement_demonstrated")
    summary.update(partition="discovery", inference_scope="descriptive paired checkpoint comparison, not confirmation",
        counts=counts, original_checkpoint="9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae",
        rich_checkpoint=rd["checkpoint_sha256"], rich_label=rd["model_label"], original_rollouts_reused=16,
        rich_training_seed_replications=1, llm_calls=0, paid_usd=0)
    output.mkdir(parents=True, exist_ok=False); (output / "media").mkdir()
    cases = []
    for left, right in zip(a, b):
        if left["index"] != right["index"]:
            raise ValueError("paired record ordering differs")
        i = left["index"]
        group = "both_success" if left["success"] and right["success"] else "original_only_success" if left["success"] else "rich_only_success" if right["success"] else "both_failure"
        row = dict(index=i, group=group)
        for key, root, r in (("original", original, left), ("rich", rich, right)):
            source = root / "visualization/videos" / f"{i:03d}.mp4"
            dest = output / "media" / f"{i:03d}_{key}.mp4"
            os.link(source, dest)
            row[key] = dict(success=r["success"], steps=r["steps"], category=r["category"],
                            video=str(dest.relative_to(output)), video_sha256=sha256_file(dest))
        cases.append(row)
    atomic_json(output / "cases.json", cases); atomic_json(output / "summary.json", summary)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    bars = axes[0].bar(["Original LeWAM", "New FIT-rich"], [od["successes"], rd["successes"]], color=["#42657e", "#21875b"])
    axes[0].bar_label(bars, labels=[f"{od['successes']}/16", f"{rd['successes']}/16"], padding=5)
    axes[0].set_ylim(0, 17); axes[0].set_ylabel("Successful initializations"); axes[0].set_title("Completion on matched discovery starts")
    names = ["Both succeed", "Original only", "New rich only", "Both fail"]
    values = [counts[k] for k in ("both_success", "original_only_success", "rich_only_success", "both_failure")]
    bars = axes[1].barh(names, values, color=["#42657e", "#bd654d", "#21875b", "#9aa5b1"])
    axes[1].bar_label(bars, padding=4); axes[1].set_xlim(0, max(values)+1)
    axes[1].set_xlabel("Matched initializations (total 16)"); axes[1].set_title("Gains and regressions retained separately")
    axes[1].invert_yaxis()
    for ax in axes: ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Original versus newly trained rich LeWAM", fontweight="bold")
    fig.text(.02, .015, "Discovery only · one continuation seed · same starts/noise · original recordings reused · no repair tested", fontsize=9)
    fig.tight_layout(rect=[0, .05, 1, .94]); fig.savefig(output / "paired.png", dpi=160)
    fig.savefig(output / "paired.svg"); plt.close(fig)
    payload = json.dumps(cases)
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LeWAM paired discovery</title>
<style>:root{color-scheme:light dark}body{font:16px/1.55 system-ui;background:#eef2f6;color:#172b4d;margin:0}main{max-width:1120px;margin:auto;padding:26px}img{width:100%;height:auto;border-radius:12px}video{display:block;width:100%;max-width:650px;max-height:600px;background:#101820;border-radius:12px;margin:18px 0}.note{background:white;border-left:4px solid #d58a28;padding:14px}button,select{font:inherit;padding:9px;margin:4px}button[aria-pressed=true]{outline:3px solid #2878b5}a{color:#1261a0}.controls{margin:20px 0}@media(max-width:650px){main{padding:14px}}@media(prefers-color-scheme:dark){body{background:#121b27;color:#e0e9f4}.note{background:#202e40}a{color:#83c2ff}}</style>
<main><h1>Original and new FIT-rich LeWAM</h1><p>COUNTS</p><p>Discovery only. New rich checkpoint: seed 7, five FIT passes. This is not the deleted Paper 1 checkpoint.</p><img src="paired.png" alt="Paired completion and gains/regressions over sixteen discovery starts">
<div class="controls"><label for="case">Starting case</label> <select id="case" onchange="selectCase(Number(this.value))"></select><br><button id="original" onclick="setPolicy('original')">Original LeWAM</button><button id="rich" onclick="setPolicy('rich')">New FIT-rich LeWAM</button></div>
<h2 id="selected"></h2><video id="player" controls playsinline preload="metadata"></video><p id="caption"></p><div class="note">Both policies use the same starting state and flow seed. Their later visited states can differ. Native failure-stage labels describe behavior; they do not identify a causal mechanism. No weight repair or LLM call has occurred.</div>
<p><a href="summary.json">Paired numbers and uncertainty</a> · <a href="cases.json">Every case and recording hash</a> · <a href="paired.svg">Export figure</a></p>
<script>const rows=ROWS;let currentCase=0,currentPolicy='original';document.getElementById('case').innerHTML=rows.map(r=>'<option value="'+r.index+'">Case '+String(r.index).padStart(2,'0')+' · '+r.group.replaceAll('_',' ')+'</option>').join('');function render(){const r=rows.find(r=>r.index===currentCase),d=r[currentPolicy],label=currentPolicy==='original'?'Original LeWAM':'New FIT-rich LeWAM';document.getElementById('case').value=currentCase;document.getElementById('selected').textContent='Case '+currentCase+' · '+label+' · '+(d.success?'Success':'Failure');document.getElementById('player').src=d.video;document.getElementById('caption').textContent=d.category.replaceAll('_',' ')+' · '+d.steps+' executed actions';for(const k of ['original','rich'])document.getElementById(k).setAttribute('aria-pressed',String(k===currentPolicy));}function selectCase(i){currentCase=i;render()}function setPolicy(k){currentPolicy=k;render()}render();</script></main></html>"""
    page = page.replace("COUNTS", f"<b>Original {od['successes']}/16 · new FIT-rich {rd['successes']}/16</b>")
    (output / "index.html").write_text(page.replace("ROWS", payload))
    atomic_json(output / "completion.json", dict(status="complete", source_completions={str(p): sha256_file(p / "completion.json") for p in (original, rich)},
        files={str(p.relative_to(output)): sha256_file(p) for p in output.rglob("*") if p.is_file()}))
    return summary


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("original", "rich", "output"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.original,a.rich,a.output),indent=2))
