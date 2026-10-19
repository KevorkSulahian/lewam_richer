"""Source-backed Q pilot figures, paired real inference, and persistent viewer."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.baseline import episode_successes
from scripts.rich.report_inference import probe

VOLUME="lewam-rich-supervision-storage"
GROUPS={(True,True):"Both succeed",(True,False):"A only",(False,True):"B-oracle only",(False,False):"Both fail"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",default="q-pilot-seed7-20261019-v1")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--upload",action="store_true")
    args=parser.parse_args()
    exp=ROOT/"experiments/rich_supervision"
    evidence=exp/"evidence/modal"/args.run_id/"q_pilot"
    summary=json.loads((evidence/"summary.json").read_text())
    assert summary["status"]=="passed" and summary["matched_shared_init_and_traces"]
    assert summary["test_evaluated"] is False
    outcomes=summary["outcomes"]
    assert [o["arm"] for o in outcomes]==["A","B-oracle"]
    overfit=json.loads((evidence/"overfit/overfit.json").read_text())
    assert overfit["status"]=="passed" and overfit["discarded_fit"]
    histories=[];configs=[];allowlists=[];source_videos=[]
    for o in outcomes:
        arm=evidence/o["arm"]
        history=json.loads((arm/"history.json").read_text())
        config=json.loads((arm/"run_config.json").read_text())
        allowlist=json.loads((arm/"allowlist_receipt.json").read_text())
        assert o["validation_episodes"]==20 and o["policy_seed"]==70007 and not o["test_evaluated"]
        flags=episode_successes((arm/"native_validation_results.txt").read_text(),expected_count=20)
        assert flags==o["episode_successes"] and sum(flags)==o["validation_successes"]
        assert o["validation_success_rate"]==sum(flags)/20
        assert config["fit_partition"]=="train" and config["epochs"]==5 and config["steps_per_epoch"]==256
        assert o["training"]["optimizer_updates"]==1280 and o["training"]["strict_policy_reload"]=="passed"
        assert allowlist["partition"]=="validation" and allowlist["training_overlap"] is False
        histories.append(history);configs.append(config);allowlists.append(allowlist)
        source_videos.append(json.loads((arm/"video_manifest.json").read_text()))
    assert configs[0]["initial_shared_state_sha256"]==configs[1]["initial_shared_state_sha256"]
    assert configs[0]["split_sha256"]==configs[1]["split_sha256"]
    assert allowlists[0]["episode_ids"]==allowlists[1]["episode_ids"]
    for a,b in zip(*histories):
        assert a["data_crop_trace_sha256"]==b["data_crop_trace_sha256"]
        assert a["validation_trace_sha256"]==b["validation_trace_sha256"]
    calibration=json.loads((evidence/"B-oracle/gradient_calibration.json").read_text())
    q_id=Path(summary["q_artifacts"]).name
    frozen=json.loads((exp/"evidence/modal"/q_id/"q_prepare/pilot_validation.json").read_text())
    assert [r["episode_id"] for r in frozen["episodes"]]==allowlists[0]["episode_ids"]
    rows=[{"index":i,"episode":r["episode_id"],"budget":r["budget"],"flags":[a,b],"group":GROUPS[a,b]}
        for i,(r,a,b) in enumerate(zip(frozen["episodes"],outcomes[0]["episode_successes"],outcomes[1]["episode_successes"]))]
    counts={g:sum(r["group"]==g for r in rows) for g in GROUPS.values()}
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    import modal
    volume=modal.Volume.from_name(VOLUME)
    def download(item):
        model,index=item
        name=f"env_{index}.mp4";remote=outcomes[model]["video_dir"].removeprefix("/vol/lewam")+"/"+name
        local=out/"videos"/str(model)/name;local.parent.mkdir(parents=True,exist_ok=True)
        if not local.exists():
            temporary=local.with_suffix(".part")
            with temporary.open("wb") as f:
                for chunk in volume.read_file(remote):f.write(chunk)
            temporary.replace(local)
        assert file_sha256(local)==source_videos[model][name]["sha256"]
        metadata=probe(local);stream=metadata["streams"][0]
        assert (stream["width"],stream["height"])==(736,288)
        agent=out/"agent"/str(model)/name;agent.parent.mkdir(parents=True,exist_ok=True)
        if not agent.exists():
            subprocess.run(["ffmpeg","-v","error","-y","-i",str(local),"-vf","crop=224:224:16:16",
                "-an","-c:v","libx264","-preset","fast","-crf","23","-threads","1","-movflags","+faststart",str(agent)],check=True)
        return f"{model}/{index}",{"remote":remote,"sha256":file_sha256(local),"metadata":metadata,
            "agent_sha256":file_sha256(agent),"agent_crop_xywh":[16,16,224,224]}
    videos={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key,value in pool.map(download,[(m,i) for m in range(2) for i in range(20)]):
            videos[key]=value
            if len(videos)%10==0:print(f"Verified and cropped {len(videos)}/40 Q inference videos",flush=True)
    payload={"models":[{"arm":o["arm"],"successes":o["validation_successes"]} for o in outcomes],"rows":rows,"groups":counts}
    atomic_json(out/"data.json",payload)
    (out/"data.js").write_text("window.PILOT_DATA="+json.dumps(payload)+";\n")
    shutil.copyfile(Path(__file__).with_name("pilot_viewer.html"),out/"index.html")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    figures=exp/"figures";figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for history,label,color in zip(histories,["A · vanilla","B-oracle"],["#2563eb","#b45309"]):
        epochs=[r["epoch"] for r in history]
        axes[0,0].plot(epochs,[r["train"]["act"] for r in history],"o--",color=color,alpha=.55)
        axes[0,0].plot(epochs,[r["validation"]["act"] for r in history],"o-",color=color,label=label)
    axes[0,0].set(title="Native action objective",xlabel="Epoch · 256 training steps each",ylabel="Action loss")
    axes[0,0].legend(frameon=False);axes[0,0].text(.04,.04,"Solid: validation · dashed: train",transform=axes[0,0].transAxes,fontsize=9)
    h=histories[1]
    axes[0,1].plot([r["epoch"] for r in h],[r["train"]["iou"] for r in h],"o--",color="#b45309",label="Train")
    axes[0,1].plot([r["epoch"] for r in h],[r["validation"]["iou"] for r in h],"o-",color="#b45309",label="Validation")
    axes[0,1].set(title="B-oracle tool grounding",xlabel="Epoch",ylabel="Mean valid-target box IoU",ylim=(0,1));axes[0,1].legend(frameon=False)
    axes[1,0].plot([r["step"] for r in overfit["trace"]],[r["loss"] for r in overfit["trace"]],color="#475569")
    axes[1,0].set(title="Discarded eight-frame overfit check",xlabel="Optimizer update",ylabel="Auxiliary loss")
    rates=[100*o["validation_success_rate"] for o in outcomes]
    axes[1,1].bar([0,1],rates,color=["#2563eb","#b45309"],width=.5)
    for i,o in enumerate(outcomes):axes[1,1].text(i,rates[i]+2,f"{rates[i]:.0f}% ({o['validation_successes']}/20)",ha="center")
    axes[1,1].set(title="Actual policy execution · validation",xticks=[0,1],xticklabels=["A · vanilla","B-oracle"],ylim=(0,110),ylabel="Native task success (%)")
    fig.suptitle("Q seed-7 diagnostic pilot · equal initialization, data and update budget",fontsize=15)
    fig.supxlabel("Measured short fits, not a final efficacy study. Simulator-derived training boxes; 50 test episodes remain sealed.",fontsize=9)
    figure=figures/"q_pilot_results.png";fig.savefig(figure,dpi=150);plt.close(fig)
    samples=[next(r for r in rows if r["group"]==g) for g in GROUPS.values() if counts[g]]
    animated=[]
    for row in samples[:2]:
        dest=figures/f"q_pilot_pair_{row['index']}.gif"
        labels=["A | "+("success" if row["flags"][0] else "failure"),"B-oracle | "+("success" if row["flags"][1] else "failure")]
        filters=";".join(f"[{i}:v]setpts=PTS/8,fps=4,scale=180:180,pad=180:204:0:24:color=white,drawtext=text='{labels[i]}':x=6:y=4:fontsize=13:fontcolor=black[{chr(97+i)}]" for i in range(2))
        filters+=";[a][b]hstack=shortest=1,split[x][y];[x]palettegen=max_colors=80[p];[y][p]paletteuse=dither=bayer"
        subprocess.run(["ffmpeg","-v","error","-y","-i",str(out/f"agent/0/env_{row['index']}.mp4"),
            "-i",str(out/f"agent/1/env_{row['index']}.mp4"),"-filter_complex",filters,str(dest)],check=True)
        animated.append(dest)
    table=[]
    for o,h in zip(outcomes,histories):
        best=min(h,key=lambda r:r["validation"]["act"])
        table.append(f"| {o['arm']} | {o['validation_successes']}/20 ({o['validation_success_rate']:.0%}) | {best['epoch']} | {best['validation']['act']:.5f} | {o['training']['training_peak_allocated_gpu_bytes']/2**30:.2f} GiB |")
    rel=evidence.relative_to(exp)
    report=f'''# Q seed-7 pilot: vanilla and tool-box supervision

Both matched short fits completed **1,280 updates** (five epochs × 256 batches; 64 examples per batch).
A scored **{outcomes[0]['validation_successes']}/20** and B-oracle **{outcomes[1]['validation_successes']}/20**
on the same twenty validation initializations, policy seed 70007. **The 50 test episodes were not evaluated.**
These are engineering diagnostics after short training, not a final estimate of richer supervision's benefit.
The completed P model received 160,320 updates over 120 epochs; each Q pilot receives only
1,280 updates (about 0.8% of P's update count), with a different training/evaluation split.

![Learning curves, grounding check and actual native validation](figures/q_pilot_results.png)

| Arm | Native validation success | Selected epoch | Val action loss | Training CUDA peak allocated* |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

*PyTorch allocator peak, including strict checkpoint reload; not host memory or total GPU process usage.
B-oracle retained its calibration graph through the first training forward, so this peak is not
a controlled steady-state memory comparison. The executed source snapshot is authoritative.
The best epoch is selected by validation action loss. Training and validation action loss use
the original native LeWAM objective; comparisons with P's full-length fit are not controlled.
Both models start fresh from an identical shared state, rather than fine-tuning P or the authors' release.

## What was verified

- Frozen whole-episode split: 120 train / 30 validation / 50 test. Training-only action statistics, identical four-crop bank, and equal per-epoch sample/crop hashes across A/B.
- Original native model and base objective unchanged. A never loads annotations. B-oracle adds a training-only head on the final image latent; the head is absent from deployed inference.
- The discarded eight-frame fit reduced mean auxiliary loss from {overfit['initial_loss']:.4f} to {overfit['final_loss']:.4f}; its weights were discarded before either arm.
- Auxiliary coefficient {calibration['auxiliary_weight']:.6g}; calibrated encoder-gradient ratio {calibration['realized_ratio']:.4f} on one fixed training batch (target 0.1). This is an initialization diagnostic, not a claim of constant gradient balance during training.
- B-oracle saw {sum(r["valid_training_boxes"] for r in histories[1]):,} retained labeled targets across the training updates; {sum(r["empty_aux_batches"] for r in histories[1])} training batches had no retained box. Validation IoU is weighted by valid labeled targets and is not a policy success metric. It uses {histories[1][-1]["validation_boxes"]} retained labeled rows in the fixed 2,048-row validation subset, rather than all 300 cached validation labels. Training target counts include repeated presentations across epochs.
- Strict native reload succeeded for both selected checkpoints, followed by actual simulator rollouts and all forty native videos. No boxes, simulator state, teacher or goal image is a deployed policy input.

Box targets are privileged simulator geometry, validated against restored scene images.
They are **not human-reviewed gold annotations**; core annotated-B gates remain pending.
The Q pilot is a separate protocol from the P full-pool reference. One short training seed and
twenty validation episodes cannot establish a generalization gain or a negative result for longer training.
The runtime emitted cuBLAS and memory-efficient-attention nondeterminism warnings: matched initial states, crop traces and
scoped random seeds do not establish bitwise GPU replay. All outcomes, including failures, are retained. No valid failed rollouts were retried.

## Watch the inference

[Open the local paired viewer](http://127.0.0.1:4174/): all forty agent-camera recordings,
episode selection, outcome filters, playback speed and paired seeking. Native videos contain
dataset/goal reference panels; the viewer crops those away because they are not TC policy inputs.
Recorded playback seconds are not model-only inference latency.

Outcome groups: {', '.join(f'{g}: {n}' for g,n in counts.items())}.
Illustrative previews are the first index in each nonempty group, in the fixed order
both succeed / A only / B-oracle only / both fail, limited to two previews.
A is left and B-oracle right, **8× recorded playback**, stopping at the shorter recording.

'''
    for row,path in zip(samples[:2],animated):report+=f"**{row['group']} · {row['episode']} · index {row['index']}**\n\n![Actual paired inference]({path.relative_to(exp)})\n\n"
    report+=f'''## Evidence and persistent artifacts

- [Complete run receipt]({rel}/summary.json), [matched A training]({rel}/A/outcome.json), [B-oracle training]({rel}/B-oracle/outcome.json).
- [Overfit gate]({rel}/overfit/overfit.json), [gradient calibration]({rel}/B-oracle/gradient_calibration.json).
- [A exact validation allowlist]({rel}/A/allowlist_receipt.json), [B-oracle allowlist]({rel}/B-oracle/allowlist_receipt.json).
- [Frozen Q preparation](Q_PIPELINE_REPORT.md), [three-seed P reference](THREE_SEED_REFERENCE.md).
- Source/checkpoint/video SHA-256 manifests are preserved with each run. Shared initial state: `{configs[0]['initial_shared_state_sha256']}`.
- A selected checkpoint SHA-256: `{outcomes[0]['training']['checkpoint_sha256']}`.
- B-oracle selected checkpoint SHA-256: `{outcomes[1]['training']['checkpoint_sha256']}`.
- Modal Volume `{VOLUME}`: run evidence `/results/rich_supervision/modal/{args.run_id}/q_pilot/`; checkpoints `{outcomes[0]['checkpoint_dir']}` and `{outcomes[1]['checkpoint_dir']}`; videos at each outcome's `video_dir`.
- Persistent viewer `/artifacts/q_pilot_inference/{args.run_id}/`; local `{out}`. Serve with `python -m http.server 4174 --bind 127.0.0.1 --directory {out}`.

Full-length Q training, teacher supervision, human gold annotation, multiple training seeds,
and the final four-arm study remain pending. A later test unlock requires a dated frozen study lock.
'''
    report_path=exp/"Q_PILOT_REPORT.md";report_path.write_text(report)
    build={"created_at":utc_now(),"synthetic":False,"status":"passed","run_id":args.run_id,"groups":counts,
        "video_count":len(videos),"videos":videos,"checkpoints":[{"arm":o["arm"],"sha256":o["training"]["checkpoint_sha256"],"persistent_directory":o["checkpoint_dir"]} for o in outcomes],
        "split_sha256":configs[0]["split_sha256"],"statistics_sha256":configs[0]["statistics_sha256"],"viewer":str(out),"selected_indices":[r["index"] for r in samples[:2]],
        "outcomes_sha256":file_sha256(evidence/"summary.json"),"renderer_sha256":file_sha256(Path(__file__)),
        "viewer_template_sha256":file_sha256(Path(__file__).with_name("pilot_viewer.html")),
        "viewer_files":{name:file_sha256(out/name) for name in ("index.html","data.js","data.json")},
        "report_sha256":file_sha256(report_path),"figures":{p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in [figure,*animated]}}
    atomic_json(evidence.parent/"pilot_report_build.json",build);atomic_json(out/"manifest.json",build)
    if args.upload:
        destination=f"/artifacts/q_pilot_inference/{args.run_id}"
        try:
            previous=json.loads(b"".join(volume.read_file(destination+"/manifest.json")))
            present={e.path for e in volume.iterdir(destination,recursive=True)}
        except FileNotFoundError:previous,present={},set()
        with volume.batch_upload(force=True) as batch:
            for path in out.rglob("*"):
                relative=path.relative_to(out)
                if not path.is_file() or not (path.suffix in {".html",".js",".json"} or "agent" in relative.parts):continue
                remote=f"{destination}/{relative}"
                if relative.parts[0]=="agent":
                    key=f"{relative.parts[1]}/{path.stem.removeprefix('env_')}"
                    if remote.lstrip("/") in present and previous.get("videos",{}).get(key,{}).get("agent_sha256")==file_sha256(path):continue
                batch.put_file(path,remote)
        print(f"Persistent viewer: {VOLUME}:{destination}")
    print(json.dumps({"status":"passed","report":str(report_path),"groups":counts,"validation_successes":[o["validation_successes"] for o in outcomes]},indent=2))


if __name__=="__main__":main()
