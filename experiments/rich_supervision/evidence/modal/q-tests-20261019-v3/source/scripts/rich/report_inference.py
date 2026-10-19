"""Build a paired inference viewer and research figures from real native results.

MP4s and the viewer stay outside Git, with a hashed copy on the Modal Volume.
The Markdown report and small research figures remain reviewable in GitHub.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now

VOLUME = "lewam-rich-supervision-storage"
OUR_DIR = "/eval/lewam_policy/p_tc_seed42-20261019-v1"
OUR_OUTCOME = ROOT / "experiments/rich_supervision/evidence/modal/seed42-20261019-eval-v2/baseline_eval/outcome.json"
EXPERIMENT = ROOT / "experiments/rich_supervision"


def probe(path):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames", "-show_entries", "format=duration", "-of", "json", str(path)]))


def outcome_group(author: bool, ours: bool) -> str:
    return {(True, True): "Both succeed", (True, False): "Authors only",
            (False, True): "Ours only", (False, False): "Both fail"}[author, ours]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    args.author_run = args.author_run.resolve()
    author_root = args.author_run / "author_eval"
    authors = json.loads((author_root / "outcome.json").read_text())
    ours = json.loads(OUR_OUTCOME.read_text())
    release = json.loads((author_root / "release_manifest.json").read_text())
    author_videos = json.loads((author_root / "video_manifest.json").read_text())["files"]
    selection = json.loads((author_root / "episode_selection.json").read_text())
    for outcome in (authors, ours):
        assert outcome["status"] == "passed" and outcome["seed"] == 42 and outcome["episodes"] == 50
        assert len(outcome["episode_successes"]) == 50
        assert all(type(v) is bool for v in outcome["episode_successes"])
        assert sum(outcome["episode_successes"]) == outcome["successes"]
        assert outcome["success_rate"] == outcome["successes"] / 50
    assert release["our_checkpoint_sha256"] == ours["checkpoint_sha256"]
    assert release["checkpoint_sha256"] == authors["checkpoint_sha256"]
    assert len(selection["episodes"]) == 50 and selection["starts"] == [0] * 50
    assert len(set(selection["episodes"])) == 50
    assert release["config_differences"] == {}, "Review config differences before claiming a matched configuration"
    # Cross-check the draw independently against the pre-training data inventory.
    import numpy as np
    inventory_path = EXPERIMENT / "evidence/modal/bootstrap-20261018-v2/prepare/dataset_inspection.json"
    inventory = json.loads(inventory_path.read_text())
    original_episodes = sorted(inventory["episodes"], key=lambda row: row["offset"])
    picked = np.sort(np.random.default_rng(42).choice(len(original_episodes), 50, replace=False))
    expected = [original_episodes[int(i)] for i in picked]
    assert selection["episodes"] == [row["ep_idx"] for row in expected]
    assert selection["goal_offsets"] == [row["length"] - 1 for row in expected]
    assert selection["budgets"] == [2 * (row["length"] - 1) for row in expected]
    atomic_json(args.author_run / "pairing_validation.json", {"status": "passed", "seed": 42,
        "episodes": 50, "source_inventory_sha256": file_sha256(inventory_path),
        "selection_sha256": file_sha256(author_root / "episode_selection.json"),
        "validation": "Independent reconstruction from the pre-training 200-episode inventory matches the pinned sampler draw and budgets"})
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    figures = EXPERIMENT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    import modal
    vremote = modal.Volume.from_name(VOLUME)
    video_receipts = {}

    def download(item):
        model, index = item
        remote = (authors["evaluation_dir"].removeprefix("/vol/lewam") if model == "authors" else OUR_DIR)
        local = out / "videos" / model / f"env_{index}.mp4"
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            temporary = local.with_suffix(".part")
            with temporary.open("wb") as handle:
                for chunk in vremote.read_file(f"{remote}/env_{index}.mp4"):
                    handle.write(chunk)
            temporary.replace(local)
        meta = probe(local)
        if model == "authors":
            assert file_sha256(local) == author_videos[local.name]["sha256"], "Downloaded video differs from remote evidence"
        stream = meta["streams"][0]
        assert (stream["width"], stream["height"]) == (736, 288), "Review crop for a changed native video layout"
        agent = out / "agent" / model / local.name
        agent.parent.mkdir(parents=True, exist_ok=True)
        if not agent.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(local), "-vf", "crop=224:224:16:16",
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-threads", "1", "-movflags", "+faststart", str(agent)], check=True)
        return f"{model}/{index}", {"remote": f"{remote}/{local.name}", "sha256": file_sha256(local),
            "bytes": local.stat().st_size, "metadata": meta, "agent_sha256": file_sha256(agent),
            "agent_crop_xywh": [16, 16, 224, 224]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, value in pool.map(download, [(model, i) for model in ("authors", "ours") for i in range(50)]):
            video_receipts[key] = value
            if len(video_receipts) % 10 == 0:
                print(f"Downloaded, inspected and cropped {len(video_receipts)}/100 inference videos", flush=True)
    rows = [{"index": i, "episode": episode, "authors": a, "ours": o, "group": outcome_group(a, o),
             "budget": selection["budgets"][i]}
            for i, (episode, a, o) in enumerate(zip(selection["episodes"], authors["episode_successes"], ours["episode_successes"]))]
    groups = ["Both succeed", "Authors only", "Ours only", "Both fail"]
    counts = {group: sum(r["group"] == group for r in rows) for group in groups}
    samples = [next(r for r in rows if r["group"] == group) for group in groups if counts[group]]
    atomic_json(out / "data.json", {"authors": authors, "ours": ours, "rows": rows, "groups": counts})
    payload = {"authors": authors["successes"], "ours": ours["successes"], "rows": rows}
    (out / "data.js").write_text("window.INFERENCE_DATA=" + json.dumps(payload) + ";\n")
    shutil.copyfile(Path(__file__).with_name("inference_viewer.html"), out / "index.html")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    axis = axes[0]
    values = [100 * authors["success_rate"], 100 * ours["success_rate"]]
    axis.barh([1, 0], values, height=.5, color=["#b45309", "#2563eb"])
    for y, value, result in zip([1, 0], values, [authors, ours]):
        axis.text(value + 1, y, f"{value:.0f}% ({result['successes']}/50)", va="center", fontsize=11,
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": .95, "pad": 1})
    axis.axvspan(76.5, 83.5, color="#64748b", alpha=.10)
    axis.axvline(80, color="#475569", linestyle="--", linewidth=1.2)
    axis.set(yticks=[1, 0], yticklabels=["Released authors' TC", "Our vanilla TC"], xlim=(0, 115),
             xticks=[0, 20, 40, 60, 80, 100], xlabel="Native task success (%)", title="Same 50 episode starts · seed 42")
    axis.set_ylim(-.4, 1.8)
    axis.text(.02, .98, "Dashed: paper mean 80%; shade: ±3.5 pp SD\nPaper uses three evaluation seeds; local bars use one.",
              transform=axis.transAxes, va="top", fontsize=9, color="#475569")
    axis.grid(axis="x", alpha=.15)
    axis.set_axisbelow(True)
    matrix = np.array([[counts["Both succeed"], counts["Authors only"]], [counts["Ours only"], counts["Both fail"]]])
    axes[1].imshow(matrix, cmap="Blues", vmin=0, vmax=50)
    for y in range(2):
        for x in range(2):
            axes[1].text(x, y, str(matrix[y, x]), ha="center", va="center", fontsize=22,
                         color="white" if matrix[y, x] > 25 else "#0f172a")
    axes[1].set(xticks=[0, 1], xticklabels=["Our success", "Our failure"],
                yticks=[0, 1], yticklabels=["Authors' success", "Authors' failure"], title="Paired outcomes · episode counts")
    fig.suptitle("Tool Hang task completion · released checkpoint vs reproduction", fontsize=15)
    fig.supxlabel("Measured on the released episode pool; no goal image. This is not held-out generalization or a richer-supervision comparison.", fontsize=9)
    for suffix in ("png", "svg"):
        fig.savefig(figures / f"checkpoint_comparison.{suffix}", dpi=150)
    plt.close(fig)

    # Contact sheets retain the native camera pixels. Samples are the first
    # evaluation index in each nonempty outcome group, never hand-picked.
    frame_dir = out / "frames"
    frame_dir.mkdir(exist_ok=True)
    for case, row in enumerate(samples):
        fig, axes = plt.subplots(2, 5, figsize=(12, 5.6), layout="constrained")
        for y, model in enumerate(("authors", "ours")):
            local = out / "agent" / model / f"env_{row['index']}.mp4"
            duration = float(video_receipts[f"{model}/{row['index']}"]["metadata"]["format"]["duration"])
            for x, fraction in enumerate((0, .25, .5, .75, .98)):
                frame = frame_dir / f"{case}_{model}_{x}.png"
                seconds = max(0, duration * fraction)
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(seconds), "-i", str(local),
                                "-frames:v", "1", str(frame)], check=True)
                axes[y, x].imshow(plt.imread(frame))
                axes[y, x].set_xticks([]); axes[y, x].set_yticks([])
                axes[y, x].set_title(f"{seconds:.1f}s video", fontsize=10)
                if x == 0:
                    result = row[model]
                    axes[y, x].set_ylabel(("Authors" if model == "authors" else "Ours") + "\n" + ("success" if result else "failure"))
        fig.suptitle(f"{row['group']} · evaluation index {row['index']} · dataset episode {row['episode']}", fontsize=14)
        fig.supxlabel("Agent camera only. Frames are sampled at equal fractions of each native video; times are video timestamps, not measured inference latency.", fontsize=9)
        fig.savefig(figures / f"inference_case_{case}.png", dpi=130)
        plt.close(fig)

    # Two small animated previews for GitHub; full videos remain on the Volume.
    animated = []
    for row in samples[:2]:
        dest = figures / f"inference_pair_{row['index']}.gif"
        left_label = "Authors | " + ("success" if row["authors"] else "failure")
        right_label = "Ours | " + ("success" if row["ours"] else "failure")
        filters = (f"[0:v]setpts=PTS/8,fps=4,scale=180:180,pad=180:204:0:24:color=white,drawtext=text='{left_label}':x=6:y=4:fontsize=13:fontcolor=black[a];"
                   f"[1:v]setpts=PTS/8,fps=4,scale=180:180,pad=180:204:0:24:color=white,drawtext=text='{right_label}':x=6:y=4:fontsize=13:fontcolor=black[b];"
                   "[a][b]hstack=shortest=1,split[x][y];[x]palettegen=max_colors=80[p];[y][p]paletteuse=dither=bayer")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / f"agent/authors/env_{row['index']}.mp4"),
            "-i", str(out / f"agent/ours/env_{row['index']}.mp4"), "-filter_complex", filters, str(dest)], check=True)
        animated.append(dest)
    report = f"""# Released LeWAM TC and our reproduction: inference comparison

The authors publish a task-completion checkpoint, **[LeWAM/lewam-toolhang-tc](https://huggingface.co/LeWAM/lewam-toolhang-tc)**.
Our earlier chat claim that only goal-reaching weights were available was incorrect: the separate `-tc` release was missed.

| Tool Hang TC | Success | Evidence scope |
|---|---:|---|
| Paper, Table 11 | 80.0 ± 3.5% | Reported mean ± SD over three evaluation seeds, 50 episodes each |
| Released authors' TC, evaluated here | {authors['success_rate']:.0%} ({authors['successes']}/50) | Measured, evaluation seed 42 |
| Our vanilla TC, trained from scratch | {ours['success_rate']:.0%} ({ours['successes']}/50) | Measured, training/evaluation seed 42 |
| Richer-supervision model | Pending | Not trained or evaluated |

![Matched checkpoint results](figures/checkpoint_comparison.png)

The local difference is **{(ours['success_rate']-authors['success_rate'])*100:+.0f} percentage points** (ours minus authors).
Both checkpoints used the same pinned evaluator, dataset bytes, 50 episode starts, scene camera,
native task success predicate, per-episode budgets, L40S GPU, and 96 GiB host RAM.
Their saved model configurations, including action normalization, are identical.
The weights are distinct. One evaluation seed does not establish superiority or equivalence.
These are evaluations on the released episode pool, not an episode-held-out generalization test.
The released checkpoint scored {(authors['success_rate']*100-80):+.0f} percentage points relative to the paper's
80% three-seed mean in this runtime. We have not established the cause of that difference.
Both local evaluations use robosuite 1.5.1; the dataset metadata names 1.4.1.
The matched local comparison is valid for this runtime, but it does not establish exact reproduction
of the authors' environment or paper result. The authors' evaluation command took
{authors['elapsed_seconds']/60:.2f} minutes, including simulation and video export.

## Watch actual policy inference

The [local inference viewer](http://127.0.0.1:4173/) contains all **100 rollouts**,
with paired playback, seeking, episode selection and outcome filters. Serve the artifact directory
over HTTP with `python -m http.server 4173 --bind 127.0.0.1 --directory /home/hero/lewam_richer/artifacts/inference_comparison`.
Persistent copy: Modal Volume `{VOLUME}`, `/artifacts/inference_comparison/{args.author_run.name}/`.
Videos and the HTML viewer are kept outside Git; selected contact sheets and small GIFs are included here.

Each inference cycle uses two scene observations → shared ResNet-18 encoder → flow policy
(eight integration steps) → ten-action chunk → execute five actions → observe again.
The TC policy receives **no goal image**. Native videos also show dataset and goal reference panels;
the viewer defaults to the cropped agent camera to avoid confusing those references with policy inputs.
This evaluation executes the policy directly; it does not use the goal-reaching planner.
Video timestamps and evaluation wall time are not model-only inference latency measurements.

"""
    for row, path in zip(samples[:2], animated):
        report += f"### {row['group']}: episode {row['episode']}\n\nAuthors on the left; ours on the right. **8× recorded video playback**; no interpolation. The preview stops at the shorter recording; full videos are in the viewer.\n\n![Paired inference]({path.relative_to(EXPERIMENT)})\n\n"
    report += "## Deterministically selected examples\n\nThe first evaluation index in each nonempty outcome group is shown below. These are illustrative examples; the success rates use all 50 episodes.\n\n"
    for case, row in enumerate(samples):
        report += f"![{row['group']}: episode {row['episode']}](figures/inference_case_{case}.png)\n\n"
    report += f"""## Evidence and reproducibility

- [Author evaluation outcome]({args.author_run.relative_to(EXPERIMENT)}/author_eval/outcome.json), [commands and timing]({args.author_run.relative_to(EXPERIMENT)}/author_eval/tc_evaluation_command.json).
- [Exact episode selection]({args.author_run.relative_to(EXPERIMENT)}/author_eval/episode_selection.json), [release/config comparison]({args.author_run.relative_to(EXPERIMENT)}/author_eval/release_manifest.json).
- [Our original baseline](BASELINE_REPORT.md); no training was repeated for this comparison.
- [Checkpoint discovery evidence](evidence/checkpoint_release/toolhang_tc.json), [paper Table 11](https://arxiv.org/html/2610.12818v1#Sx3.SS6).
- Authors' release revision: `{authors['revision']}`.
- Authors' weights SHA-256: `{authors['checkpoint_sha256']}`.
- Our weights SHA-256: `{ours['checkpoint_sha256']}`.

Complete evaluation seeds 0 and 1 for both checkpoints to match the paper's three-evaluation-seed summary.
Compare richer supervision against a matched vanilla arm on the same frozen held-out split once that study is implemented.
"""
    report_path = EXPERIMENT / "INFERENCE_COMPARISON.md"
    report_path.write_text(report)
    build = {"created_at": utc_now(), "synthetic": False, "paired_counts": counts,
        "selected_indices": [r["index"] for r in samples], "video_count": len(video_receipts),
        "videos": video_receipts, "viewer": str(out), "persistent_path": f"/artifacts/inference_comparison/{args.author_run.name}",
        "renderer_sha256": file_sha256(Path(__file__)), "viewer_template_sha256": file_sha256(Path(__file__).with_name("inference_viewer.html")),
        "report_sha256": file_sha256(report_path), "author_outcome_sha256": file_sha256(author_root / "outcome.json"),
        "our_outcome_sha256": file_sha256(OUR_OUTCOME),
        "figures": {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size}
                    for p in sorted(figures.glob("*")) if p.name.startswith(("inference_", "checkpoint_comparison"))}}
    atomic_json(args.author_run / "inference_report_build.json", build)
    atomic_json(out / "manifest.json", build)
    if args.upload:
        destination = f"/artifacts/inference_comparison/{args.author_run.name}"
        # Do not re-upload identical video bytes on a prose or styling revision.
        # Trust the previous hash only when the file also exists on the Volume.
        try:
            previous = json.loads(b"".join(vremote.read_file(destination + "/manifest.json")))
            present = {entry.path for entry in vremote.iterdir(destination)}
        except FileNotFoundError:
            previous, present = {}, set()
        skipped, uploaded = 0, 0
        with vremote.batch_upload(force=True) as batch:
            for path in out.rglob("*"):
                relative = path.relative_to(out)
                if not path.is_file() or not (path.suffix in {".html", ".js", ".json"} or "agent" in relative.parts):
                    continue
                remote = f"{destination}/{relative}"
                if relative.parts[0] == "agent":
                    key = f"{relative.parts[1]}/{path.stem.removeprefix('env_')}"
                    prior = previous.get("videos", {}).get(key, {}).get("agent_sha256")
                    if remote.lstrip("/") in present and prior == file_sha256(path):
                        skipped += 1
                        continue
                batch.put_file(path, remote)
                uploaded += 1
        print(f"Uploaded persistent viewer {destination}; {uploaded} files updated, {skipped} identical videos reused")
    print(json.dumps({"report": str(report_path), "viewer": str(out / "index.html"), "paired_counts": counts,
                      "authors_successes": authors["successes"], "our_successes": ours["successes"]}, indent=2))


if __name__ == "__main__":
    main()
