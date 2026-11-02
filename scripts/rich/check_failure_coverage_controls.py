"""Post-hoc successful-counterpart control using already extracted features only."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT.parent/"artifacts/research_v2/fresh_failure_coverage_v1"
DEST=ROOT/"experiments/rich_supervision/research_v2/fresh_failure_coverage_results"
with np.load(OUT/"correction_features.npz") as z:
    geometry=z["geometry"];stage=z["stage"]
scale=np.array([.03]*6+[15,15])
trees={s:cKDTree(geometry[stage==s]/scale) for s in np.unique(stage)}
rows=json.loads((OUT/"rollouts.json").read_text())
selected=[r for r in rows if r["group"] in ("gain","loss")]
results=[]
for r in selected:
    with np.load(OUT/"features"/f"{r['index']:03d}_{r['arm']}.npz") as z:
        assert len(z["stage"])>=100
        take=np.linspace(0,99,20,dtype=int)
        dist=[float(trees[str(z["stage"][i])].query(z["geometry"][i]/scale,p=np.inf)[0]) for i in take]
    results.append(dict(index=r["index"],arm=r["arm"],group=r["group"],success=r["success"],
        covered={str(t):float(np.mean(np.array(dist)<=t)) for t in (.5,1,2)}))
paired=[]
for index in sorted({r["index"] for r in results}):
    pair=[r for r in results if r["index"]==index]
    success=next(r for r in pair if r["success"]);failure=next(r for r in pair if not r["success"])
    paired.append(dict(index=index,group=success["group"],
        successful_coverage=success["covered"],failed_coverage=failure["covered"]))
summary=dict(scope="Post-hoc check added after low failure coverage was observed; fixed original tolerances; first100actions/20identical sample indices;48matched discordant pairs; no new restoration or evaluation",
    paired=paired,averages={g:{str(t):dict(successful=float(np.mean([r["successful_coverage"][str(t)] for r in paired if g=="all" or r["group"]==g])),
        failed=float(np.mean([r["failed_coverage"][str(t)] for r in paired if g=="all" or r["group"]==g]))) for t in (.5,1,2)} for g in ("all","gain","loss")})
(DEST/"successful_counterpart_control.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary["averages"],indent=2))
report=DEST.parent/"FRESH_FAILURE_COVERAGE_REPORT.md"
section="""
## Successful-counterpart control and final interpretation

Low failure coverage alone lacks a successful control. After observing it, we added a **post-hoc** comparison using already extracted states, without changing the original tolerances: the same 20 sample indices within the first 100 actions for both policies in all 48 discordant pairs. This avoids comparing a 400-action failure prefix with a shorter success trajectory.

At the fixed tolerance, mean coverage is **54.6% in successful counterparts versus 44.1% in failed counterparts**. Half tolerance gives 14.2% versus 10.3%; double tolerance gives 90.0% versus 85.0%. Coverage is therefore imperfect even for successes and strongly tolerance-dependent. The association does not establish whether unfamiliar states cause failure or unsuccessful behavior visits unfamiliar states.

The descriptive findings leave a distribution-mismatch hypothesis open. They do not identify a missing physical stage (all four appear in every source episode), a simple jitter fix (candidate command changes are lower in both gains and losses), or a distinct validated intervention. I recommend closing this paper's experiment campaign rather than launching another speculative fit. This is a research-priority judgment, not proof that improvement is impossible.

If pursued as a separate future project, the narrow next question would be whether a frozen teacher can reliably provide recovery corrections from **new native-factory TRAIN starts**, with retained failures and an independent qualification gate before any training. Existing failed collection remains failed. Neither these 200 analyzed starts nor their outcomes may become training data or untouched confirmation.

[Successful-counterpart control, all paired values](fresh_failure_coverage_results/successful_counterpart_control.json).
"""
if "## Successful-counterpart control and final interpretation" not in report.read_text():
    report.write_text(report.read_text()+section)
p=DEST/"summary.json";r=json.loads(p.read_text())
r["successful_counterpart_control"]=summary["averages"]
r["decision"]="No further fit recommended for this paper: matched failure-stage profiles, all stages represented, no excess candidate command jitter, and geometry support is imperfect even for successes. Native-factory correction-source qualification remains a future hypothesis, not an established fix."
p.write_text(json.dumps(r,indent=2)+"\n")
