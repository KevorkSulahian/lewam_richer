"""Describe verified saved failures and fit-correction support; no model selection."""
import json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.square_failure import CATEGORIES,LABELS
from scripts.rich.audit_square_failures import decode_frame
ART=ROOT.parent/"artifacts/research_v2"
OUT=ART/"fresh_failure_coverage_v1"
DEST=ROOT/"experiments/rich_supervision/research_v2/fresh_failure_coverage_results"

def main():
    done=json.loads((OUT/"completion.json").read_text());assert done["status"]=="complete"
    for name,sha in done["hashes"].items():assert file_sha256(OUT/name)==sha,name
    read=lambda name:json.loads((OUT/name).read_text())
    rows=read("rollouts.json");pairs=read("action_pairs.json");fit=read("correction_rows.json");matches=read("coverage_matches.json")
    assert len(pairs)==200 and len(rows)==158 and len(fit)==113
    failed=[r for r in rows if not r["success"]]
    counts={g:dict(Counter(r["category"] for r in failed if r["group"]==g)) for g in ("gain","loss","both_fail")}
    stage_counts=Counter();stage_episodes=defaultdict(set);stage_traces=Counter()
    for r in fit:
        stage_counts.update(r["stage_counts"])
        for stage,n in r["stage_counts"].items():
            if n:stage_episodes[stage].add(r["episode_id"]);stage_traces[stage]+=1
    coverage={}
    for group in ("gain","loss","both_fail","all"):
        selected=[r for r in matches if group=="all" or r["group"]==group]
        rollouts=defaultdict(list)
        for r in selected:rollouts[(r["index"],r["arm"])].append(r)
        coverage[group]=dict(rollouts=len(rollouts),sampled_states=len(selected),
            mean_rollout_covered_fraction={str(tol):float(np.mean([np.mean([r["distance"]<=tol for r in rs]) for rs in rollouts.values()])) for tol in (.5,1,2)},
            terminal_covered_fraction={str(tol):float(np.mean([r["distance"]<=tol for r in selected if r["terminal"]])) for tol in (.5,1,2)},
            median_nearest_distance=float(np.median([r["distance"] for r in selected])))
    action={}
    for group in ("gain","loss","both_fail","both_success","all"):
        subset=[p for p in pairs if group=="all" or p["group"]==group]
        action[group]=dict(pairs=len(subset),equal_prefix_min=min(p["steps"] for p in subset),
            **{metric:dict(frozen_mean=float(np.mean([p["frozen"][metric] for p in subset])),
                candidate_mean=float(np.mean([p["candidate"][metric] for p in subset])),
                mean_paired_difference=float(np.mean([p["candidate"][metric]-p["frozen"][metric] for p in subset])))
               for metric in ("translation_change_mean","rotation_change_mean","gripper_sign_changes")})
    changed={str(cm):sum(r["sensitivity"][str(cm)]!=r["category"] for r in failed) for cm in (2,6)}
    result=dict(failed_rollouts=110,discordant_pairs=48,phase_counts=counts,
        correction_stage_counts=dict(stage_counts),correction_stage_episodes={k:len(v) for k,v in stage_episodes.items()},
        correction_stage_traces=dict(stage_traces),coverage=coverage,action_changes=action,
        category_sensitivity_changes=changed,validation=done,
        decision="No new training experiment justified by this descriptive audit alone. Ordinary-only candidate contrast cannot identify a corrective-training mechanism; physical proximity does not validate useful correction actions.",
        fresh_set_use="Post-hoc diagnostic set from now on; retain original locked result, do not reuse as untouched confirmation for any new method.")
    DEST.mkdir(exist_ok=False)
    for name,data in [("summary.json",result),("rollouts.json",rows),("correction_rows.json",fit),("action_pairs.json",pairs),("coverage_matches.json",matches)]:
        (DEST/name).write_text(json.dumps(data,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cats=[c for c in CATEGORIES if any(counts[g].get(c,0) for g in counts)]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    y=np.arange(len(cats));w=.25
    for j,(g,label,color) in enumerate([("gain","Frozen fails; candidate succeeds","#4a7c91"),("loss","Candidate fails; frozen succeeds","#b68148"),("both_fail","Both fail (two rollouts per start)","#939a9d")]):
        axes[0].barh(y+(j-1)*w,[counts[g].get(c,0) for c in cats],height=w,label=label,color=color)
    axes[0].set_yticks(y,labels=[LABELS[c] for c in cats]);axes[0].set_xlabel("Failed rollouts");axes[0].legend(fontsize=8)
    stages=["ungrasped","grasped","raised","placed"]
    axes[1].bar(stages,[stage_counts[s] for s in stages],color="#4a7c91")
    axes[1].set_ylabel("Fit correction action-start states");axes[1].set_title("All 7,791 eligible correction starts")
    fig.suptitle("Saved failure stages and correction coverage — descriptive, not causal")
    fig.tight_layout();fig.savefig(DEST/"overview.png",dpi=160);plt.close(fig)
    # Every discordant pair receives an endpoint panel; no favorable-case selection.
    from PIL import Image,ImageDraw
    fresh=ART/"fresh_checkpoint_confirmation_v1"
    source_rows=json.loads((fresh/"records.json").read_text())
    sheets=[]
    discordant=[r for r in source_rows if r["frozen"]["success"]!=r["candidate"]["success"]]
    categories={(r["index"],r["arm"]):r["category"] for r in rows}
    for page in range(6):
        subset=discordant[page*8:(page+1)*8]
        canvas=Image.new("RGB",(960,8*260+45),"white");draw=ImageDraw.Draw(canvas)
        draw.text((8,8),"All discordant pairs: final recorded frames. Left frozen; right ordinary candidate. Stage tags are descriptive.",fill="black")
        for j,r in enumerate(subset):
            i=r["index"]
            for col,arm in enumerate(("frozen","candidate")):
                video=fresh/"evaluations"/f"{i:03d}_{arm}"/"video.mp4"
                assert file_sha256(video)==r[arm]["video_sha256"]
                frame=decode_frame(video,r[arm]["steps"])
                x=col*480;y=j*260+40
                canvas.paste(Image.fromarray(frame),(x,y))
                label=f"{i:03d} {arm}\n{'SUCCESS' if r[arm]['success'] else 'FAIL'}; {r[arm]['steps']} actions\n{categories[i,arm]}"
                draw.multiline_text((x+228,y+30),label,fill="black",spacing=8)
        name=f"endpoints_{page+1}.png";canvas.save(DEST/name);sheets.append(name)
    table="\n".join(f"| {LABELS[c]} | {counts['gain'].get(c,0)} | {counts['loss'].get(c,0)} | {counts['both_fail'].get(c,0)} |" for c in cats)
    stage_table="\n".join(f"| {s} | {stage_counts[s]} | {stage_traces[s]} | {len(stage_episodes[s])} |" for s in stages)
    coverage_table="\n".join(f"| {g} | {v['rollouts']} | {100*v['mean_rollout_covered_fraction']['0.5']:.1f}% | {100*v['mean_rollout_covered_fraction']['1']:.1f}% | {100*v['mean_rollout_covered_fraction']['2']:.1f}% |" for g,v in coverage.items())
    action_table="\n".join(f"| {g} | {v['pairs']} | {v['translation_change_mean']['frozen_mean']:.4f} | {v['translation_change_mean']['candidate_mean']:.4f} | {v['translation_change_mean']['mean_paired_difference']:+.4f} |" for g,v in action.items())
    report=f"""# Final saved-failure and correction-coverage audit

**Complete; descriptive evidence, not a causal diagnosis.** No new training experiment is justified by this audit alone. The fresh candidate was **ordinary-only**, so its21gains/27regressions cannot demonstrate a corrective-supervision tradeoff. The historical negative results and fresh148/200versus142/200comparison remain unchanged.

![Saved-data overview](fresh_failure_coverage_results/overview.png)

## 1. What failed

All110failed rollouts were restored from saved states, plus the48successful counterparts in discordant pairs. The31both-failure starts contribute62rollouts. All121both-success pairs remain in the action comparison but need no failure classification. The existing native-grasp/peg/retreat stage rules were reused; they are observed trajectory stages, not inferred root causes.

| Observed failure stage | Frozen failure in21gains | Candidate failure in27losses | Both-fail rollouts |
|---|---:|---:|---:|
{table}

Moving the raise threshold from4cm to2cm changes{changed['2']}/110tags;6cm changes{changed['6']}/110. Every failed rollout exhausted400actions. This is a timeout definition, not evidence that extending the horizon solves it. Native peg-region checks do not prove precise insertion/alignment causality.

## 2. Are actions less smooth?

Compare each paired rollout's identical-length prefix, up to100actions. Translation values are mean Euclidean changes in the three executed control-command coordinates, **not physical jerk or proven instability**. Outcome-conditioned groups are selected post hoc; no causal or significance claim is made.

| Group | Pairs | Frozen command change | Candidate command change | Paired difference |
|---|---:|---:|---:|---:|
{action_table}

Rotation changes and gripper sign transitions are retained in the summary. Different visited states and successful early stopping limit interpretation even with matched prefix lengths.

## 3. Does the correction corpus reach these physical stages?

Audit all113FIT correction traces from68source episodes, all7,791eligible action starts—not merely the earlier490-row sample. These are successful controller continuations selected for prior rich pilots. They were **not used to train the ordinary-only candidate**.

| Physical stage | Action starts | Traces containing stage | Source episodes containing stage |
|---|---:|---:|---:|
{stage_table}

Presence of a stage does not show that the corrections teach its difficult failure modes. To make a stronger descriptive check, compare up to20evenly spaced post-action states per failed rollout with same-stage FIT correction starts. Eight physical coordinates encode nut-to-peg XYZ, hand-to-nut XYZ, tilt and symmetry-aware yaw. A match requires every difference to be within3cm or15degrees; half/double tolerance is shown. These tolerances were fixed before extraction, not selected to favor coverage.

| Failed group | Rollouts | Half tolerance | Fixed tolerance | Double tolerance |
|---|---:|---:|---:|---:|
{coverage_table}

Percentages are means of each rollout's covered-state fraction, giving each rollout equal weight. This is physical-neighbor support, **not** an effective sample-size estimate, action-quality test or proof of visual similarity. Velocity, contact dynamics, teacher memory and the correct recovery action can differ. Broad support is insufficient evidence of useful supervision; low support is insufficient evidence that a new dataset would fix learning.

## 4. Decision on the conditional experiment

No new fit, coefficient sweep, policy selector or extra confirmation is launched. The audit does not identify a new causal correction mechanism that avoids the previously tested preservation/encoder-lock/weight/spatial approaches. A selector trained or chosen using these outcome labels would be post-hoc model selection, not the missing solution.

The fresh200starts are now also used diagnostically. Preserve the already locked confirmation result, but do not reuse this panel as untouched confirmation for a new method. A future project would need a concrete distinct intervention, a development-only gate, independent training seeds for a method claim, and another fresh confirmation set. For this paper, close the experiment campaign and submit the bounded negative result.

## Evidence and validation

All158restored rollout terminal success labels match their recorded outcomes.24preselected endpoint render comparisons passed: medianRGBMAE={done['median_render_mae']:.3f}/255, fraction below8={done['fraction_render_mae_below8']:.3f}. Euler-state restoration preserves saved generalized state. All source trace hashes matched; all113correction traces were verified against the FIT inventory. No policy inference, simulator action, paid job or new rollout occurred.

All48discordant pairs have endpoint contact sheets: """+" · ".join(f"[{i+1}](fresh_failure_coverage_results/{name})" for i,name in enumerate(sheets))+"""

Endpoint sheets show recorded final frames, not complete motion or independent human annotations. Native stage reconstruction uses the complete saved trajectory. Full original videos remain in workspace artifacts/research_v2/fresh_checkpoint_confirmation_v1/evaluations/.

[Summary](fresh_failure_coverage_results/summary.json) · [Every audited rollout](fresh_failure_coverage_results/rollouts.json) · [Every correction trace](fresh_failure_coverage_results/correction_rows.json) · [All physical-neighbor matches](fresh_failure_coverage_results/coverage_matches.json). Bulky restored features and audit design are in workspace artifacts/research_v2/fresh_failure_coverage_v1. Reproduce with scripts/rich/audit_fresh_failure_coverage.py and scripts/rich/report_fresh_failure_coverage.py; do not overwrite completed evidence.
"""
    (DEST.parent/"FRESH_FAILURE_COVERAGE_REPORT.md").write_text(report)
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
