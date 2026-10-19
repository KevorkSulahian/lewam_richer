"""Aggregate two fixed checkpoints over three native P evaluation seeds."""
from pathlib import Path
import json
import statistics
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.baseline import episode_successes
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    base=ROOT/"experiments/rich_supervision"
    batch=base/"evidence/modal/p-three-seeds-20261019-v1/seed_comparison"
    pairing_path=batch.parent/"pairing_audit.json"
    assert json.loads(pairing_path.read_text())["status"]=="passed"
    initial={"authors":base/"evidence/modal/authors-tc-seed42-20261019-v2/author_eval/outcome.json",
             "ours":base/"evidence/modal/seed42-20261019-eval-v2/baseline_eval/outcome.json"}
    source=[];results={model:{} for model in initial}
    for model,path in initial.items():
        results[model][42]=json.loads(path.read_text());source.append(path)
        for seed in [0,1]:
            path=batch/f"{model}_seed{seed}/outcome.json"
            results[model][seed]=json.loads(path.read_text());source.append(path)
            native=(path.parent/"native_results.txt").read_text()
            assert episode_successes(native)==results[model][seed]["episode_successes"]
        hashes={row["checkpoint_sha256"] for row in results[model].values()}
        assert len(hashes)==1
        for seed,row in results[model].items():
            assert row["status"]=="passed" and row["seed"]==seed and row["episodes"]==50
            assert sum(row["episode_successes"])==row["successes"]
            assert row["success_rate"]==row["successes"]/50
    summary={"status":"passed","synthetic":False,"protocol":"P","seeds":[42,0,1],
        "scope":"three evaluation seeds of each fixed checkpoint; not three training fits","models":{},"paired":[]}
    for model in results:
        values=[100*results[model][seed]["success_rate"] for seed in [42,0,1]]
        summary["models"][model]={"rates_percent":values,"mean_percent":statistics.mean(values),
            "sample_sd_percentage_points":statistics.stdev(values),"successes":sum(results[model][seed]["successes"] for seed in [42,0,1]),
            "evaluation_episodes":150,"checkpoint_sha256":results[model][42]["checkpoint_sha256"]}
    for seed in [42,0,1]:
        a=results["authors"][seed];b=results["ours"][seed]
        paired={"seed":seed,"authors_successes":a["successes"],"our_successes":b["successes"],
            "delta_percentage_points":100*(b["success_rate"]-a["success_rate"]),"both_succeed":0,"authors_only":0,"ours_only":0,"both_fail":0}
        for aa,bb in zip(a["episode_successes"],b["episode_successes"]):
            paired[{(True,True):"both_succeed",(True,False):"authors_only",(False,True):"ours_only",(False,False):"both_fail"}[aa,bb]]+=1
        summary["paired"].append(paired)
    atomic_json(batch.parent/"three_seed_results.json",summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    x=np.arange(3)
    for model,label,color,offset in [("authors","Released authors' TC","#b45309",-.18),("ours","Our vanilla TC","#2563eb",.18)]:
        rates=summary["models"][model]["rates_percent"]
        axes[0].bar(x+offset,rates,width=.34,color=color,label=label)
        for xx,yy in zip(x+offset,rates):axes[0].text(xx,yy+1,f"{yy:.0f}%",ha="center",fontsize=10)
    axes[0].set(xticks=x,xticklabels=["42","0","1"],ylim=(0,105),xlabel="Evaluation seed",ylabel="Task success (%)",title="Matched 50-episode draws")
    axes[0].legend(frameon=False,loc="upper left",fontsize=9)
    axes[1].bar(["42","0","1"],[r["delta_percentage_points"] for r in summary["paired"]],color="#2563eb")
    axes[1].axhline(0,color="#475569",linewidth=1)
    axes[1].set(xlabel="Evaluation seed",ylabel="Ours minus released checkpoint (pp)",title="Paired differences in this runtime")
    deltas=[r["delta_percentage_points"] for r in summary["paired"]]
    axes[1].set_ylim(min(-2,min(deltas)-4),max(4,max(deltas)+5))
    for i,row in enumerate(summary["paired"]):axes[1].text(i,row["delta_percentage_points"]+.5,f"{row['delta_percentage_points']:+.0f}",ha="center")
    fig.suptitle("P reference · two fixed vanilla checkpoints · three evaluation seeds",fontsize=15)
    fig.supxlabel("Shared released episode pool. Evaluation draws may overlap; this does not measure training-seed robustness or held-out Q performance.",fontsize=9)
    image=base/"figures/reference_three_seeds.png";fig.savefig(image,dpi=150);plt.close(fig)
    a=summary["models"]["authors"];b=summary["models"]["ours"]
    table="\n".join(f"| {r['seed']} | {r['authors_successes']}/50 ({2*r['authors_successes']}%) | {r['our_successes']}/50 ({2*r['our_successes']}%) | {r['delta_percentage_points']:+.0f} pp |" for r in summary["paired"])
    report=f'''# Three-seed reference comparison

Across three **evaluation seeds**, our fixed vanilla checkpoint achieved
**{b['mean_percent']:.1f} ± {b['sample_sd_percentage_points']:.1f}%**, versus
**{a['mean_percent']:.1f} ± {a['sample_sd_percentage_points']:.1f}%** for the pinned released TC checkpoint.
These are means ± sample SD, each over three 50-episode evaluation draws of one trained model.

![Per-seed success and paired differences](figures/reference_three_seeds.png)

| Evaluation seed | Released authors' TC | Our vanilla TC | Difference |
|---|---:|---:|---:|
{table}

The checkpoints use identical saved architectures and action-normalization configurations.
Both use the same dataset bytes, native evaluator, scene camera, task success predicate,
per-episode budgets and L40S/96 GiB runtime. All six evaluations completed;
the four additional runs did not retrain either model or repeat valid failed episodes.

This comparison supports a difference between these **two fixed checkpoints in our runtime**.
It does not establish an improved LeWAM training method, three-training-seed reproducibility,
or a richer-supervision gain. The P training/evaluation episode pool is shared, and evaluation
draws can overlap. Q is a separate experiment with a fresh initialization and whole-episode holdout.

The paper reports Tool Hang TC **80.0 ± 3.5%** over three evaluation seeds
([Table 11](https://arxiv.org/html/2610.12818v1#Sx3.SS6)). The released checkpoint did not reproduce
that mean in this runtime. The cause is unresolved. Dataset metadata names robosuite 1.4.1;
both of our evaluations use the pinned upstream stack with robosuite 1.5.1. The public release
contains weights and model configuration, but no full training receipt linking its fit to Table 11.
Do not attribute the gap to a specific cause without further evidence.

## Evidence and inference

- [Machine-readable results](evidence/modal/p-three-seeds-20261019-v1/three_seed_results.json).
- [Post-run sampler/configuration pairing audit](evidence/modal/p-three-seeds-20261019-v1/pairing_audit.json).
- [Four new native evaluations](evidence/modal/p-three-seeds-20261019-v1/seed_comparison/summary.json).
- [Seed-42 comparison and inference videos](INFERENCE_COMPARISON.md).
- [Pinned release](https://huggingface.co/LeWAM/lewam-toolhang-tc/tree/2bbc3ab88e3ce5cec0e2479735ec24fedf130853).
- [Original trained baseline](BASELINE_REPORT.md), [Q data pipeline](Q_PIPELINE_REPORT.md).

Original inference videos remain on `lewam-rich-supervision-storage` under each outcome's
`evaluation_dir`. Checkpoint/data/source hashes and native commands are preserved with every result.
'''
    target=base/"THREE_SEED_REFERENCE.md";target.write_text(report)
    atomic_json(batch.parent/"reference_report_build.json",{"renderer_sha256":file_sha256(Path(__file__)),
        "source_outcomes":{str(p.relative_to(base)):file_sha256(p) for p in source},"pairing_audit_sha256":file_sha256(pairing_path),
        "results_sha256":file_sha256(batch.parent/"three_seed_results.json"),"figure_sha256":file_sha256(image),"report_sha256":file_sha256(target)})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
