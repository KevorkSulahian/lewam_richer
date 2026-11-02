"""Verify the complete saved paired experiment and publish its fixed analysis."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.paired_confirmation import summarize_pairs

def main():
    import numpy as np
    contract=ROOT/"experiments/rich_supervision/research_v2/FRESH_CHECKPOINT_CONFIRMATION_CONTRACT.json"
    c=json.loads(contract.read_text());out=ROOT.parent/c["output"]
    done=json.loads((out/"completion.json").read_text())
    assert done["status"]=="complete" and done["contract_sha256"]==file_sha256(contract)
    for name,key in [("records.json","records_sha256"),("initializations.json","initializations_sha256")]:
        assert file_sha256(out/name)==done[key]
    rows=json.loads((out/"records.json").read_text())
    initial=json.loads((out/"initializations.json").read_text())["records"]
    assert len(rows)==len(initial)==c["initializations"]==200
    assert [r["index"] for r in rows]==list(range(200))
    for i,row in enumerate(rows):
        for arm in ("frozen","candidate"):
            r=row[arm];folder=out/"evaluations"/f"{i:03d}_{arm}"
            assert r["case"]==initial[i] and r["status"]=="completed" and 1<=r["steps"]<=400
            assert file_sha256(folder/"trace.npz")==r["trace_sha256"]
            assert file_sha256(folder/"video.mp4")==r["video_sha256"]
            assert json.loads((folder/"outcome.json").read_text())["success"]==r["success"]
            with np.load(folder/"trace.npz") as z:
                assert z["actions"].shape==(r["steps"],7)
                assert np.isfinite(z["actions"]).all() and np.max(np.abs(z["actions"]))<=1
    result=summarize_pairs([r["frozen"]["success"] for r in rows],[r["candidate"]["success"] for r in rows])
    result.update(contract_sha256=file_sha256(contract),completion=done,
        interpretation="One selected checkpoint; no replicated training-method claim. New native-factory draws, not the historical curated development panel.")
    target=ROOT/"experiments/rich_supervision/research_v2/fresh_checkpoint_confirmation_results"
    target.mkdir(exist_ok=False)
    (target/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    (target/"outcomes.json").write_text(json.dumps([dict(index=r["index"],frozen=r["frozen"]["success"],candidate=r["candidate"]["success"]) for r in rows],indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    values=[result["frozen_rate"]*100,result["candidate_rate"]*100]
    ax.bar(["Frozen LeWAM","Selected pooled ordinary"],values,color=["#6b7780","#39758e"])
    for i,v in enumerate(values): ax.text(i,v+1,f"{v:.1f}%",ha="center")
    ax.set(ylim=(0,108),ylabel="Task success (%)",title="Fresh paired checkpoint confirmation: 200 starts")
    lo,hi=result["paired_interval95"]
    fig.text(.5,.01,f"Candidate − frozen: {100*result['difference']:+.1f}pp; paired95% CI [{100*lo:+.1f}, {100*hi:+.1f}]pp",ha="center")
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(target/"overview.png",dpi=180);plt.close(fig)
    decision="Improvement demonstrated for this fixed checkpoint under this protocol." if result["improvement_demonstrated"] else "No statistically supported improvement under the predeclared criterion."
    text=f"""# Fresh paired checkpoint confirmation

**Complete. {decision}** This is a new matched comparison, not a comparison with the historical82% or93.75%.

![Measured task-success comparison](fresh_checkpoint_confirmation_results/overview.png)

| Fixed checkpoint | Successes /200 | Rate |
|---|---:|---:|
| Original frozen LeWAM | {result['frozen_successes']} | {values[0]:.1f}% |
| Pooled ordinary continuation | {result['candidate_successes']} | {values[1]:.1f}% |

Paired difference: **{100*result['difference']:+.1f} percentage points**;95% paired bootstrap interval [{100*lo:+.1f},{100*hi:+.1f}]pp. Gains {result['gains']}, losses {result['losses']}; two-sided exact McNemar p={result['exact_mcnemar_p']:.6g}.100,000 bootstrap replicates;seed20261103. The fixed criterion requires positive difference, positive interval lower bound and p<.05.

## Scope and integrity

The pooled checkpoint was fixed before all fresh outcomes; the two ordinary controls had tied45/48 on reused development.200 independent native-factory initializations were exported/restored and locked before inference. One fixed independent flow seed per initialization was shared between arms; execution order alternated.400 maximum native actions per rollout,5-frame history stride,2executed actions per inference chunk, original normalization/crop/clipping. Both models preserve the same source encoder. No training, paid jobs, scored retries, outcome-driven exclusions or sequential sample expansion. All400 traces/videos and initial states are saved outside Git at {c['output']}. Saved trace/video hashes and outcome accounting passed verification.

These are new native-factory draws, not the curated demonstration distribution used for45/48, and settings are the prospectively matched current protocol rather than an attempt to compare with historical82%. Only one candidate training seed is tested. The comparison does not establish a general training-method improvement, rich-supervision benefit, cross-task transfer or hardware performance.200pairs target roughly80%power for a10pp difference with25%discordance; small gains may remain unresolved.

[Contract](FRESH_CHECKPOINT_CONFIRMATION_CONTRACT.json) · [Summary](fresh_checkpoint_confirmation_results/summary.json) · [All paired outcomes](fresh_checkpoint_confirmation_results/outcomes.json).
"""
    (target.parent/"FRESH_CHECKPOINT_CONFIRMATION_REPORT.md").write_text(text)
    print(json.dumps(result),flush=True)

if __name__=="__main__": main()
