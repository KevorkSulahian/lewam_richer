"""Add a completed paired checkpoint result without changing the original paper."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256

def main():
    base=ROOT/"experiments/rich_supervision/research_v2"
    r=json.loads((base/"fresh_checkpoint_confirmation_results/summary.json").read_text())
    assert r["completion"]["status"]=="complete" and r["initializations"]==200
    extended=ROOT/"docs/research_update_20261101"
    snippet=extended/"fresh_checkpoint_confirmation.tex"
    assert not snippet.exists(),"Do not append the same completed result twice"
    f,c=100*r["frozen_rate"],100*r["candidate_rate"]
    d=100*r["difference"];lo,hi=[100*x for x in r["paired_interval95"]]
    conclusion=("The fixed checkpoint meets the predeclared improvement criterion."
        if r["improvement_demonstrated"] else "The fixed checkpoint does not meet the predeclared improvement criterion.")
    text=rf"""
\section{{Fresh paired checkpoint confirmation}}
The two ordinary residual controls tied at45/48 on the reused development
panel. Before new outcomes, we fixed the pooled ordinary endpoint at update26600
and compared it with the original frozen source on200new native-factory draws.
All initializations were exported and verified before inference. Each start
uses one independent fixed flow-noise seed shared between policies; execution
order alternates. Both policies use400maximum native actions, the original
normalization and image crop, a5-frame history stride and2executed actions per
chunk. This is a new matched protocol, not a numerical comparison with the
historical82\% or93.75\%.

Frozen succeeds on{r['frozen_successes']}/200 ({f:.1f}\%); the selected ordinary
checkpoint succeeds on{r['candidate_successes']}/200 ({c:.1f}\%). The paired
difference is{d:+.1f}percentage points, with95\% paired-bootstrap interval
[{lo:+.1f},{hi:+.1f}]points. There are{r['gains']}gains and{r['losses']}losses;
two-sided exact McNemar $p={r['exact_mcnemar_p']:.4g}$. We use100,000 paired
bootstrap replicates with seed20261103. {conclusion}
The prospective criterion required positive difference, positive95\% lower
bound and exact $p<0.05$.

No model was fitted, no paid job was launched, and no case was added or removed
based on its outcome. All400rollouts are retained with trace/video hashes.
These200initializations support a fixed-checkpoint comparison; only one
candidate training seed is tested. This does not establish a replicated
training-method effect or any benefit of rich supervision. Native-factory
draws differ from the curated demonstration panel underlying45/48.
Small gains may remain unresolved: the fixed sample targets approximately80\%
power for a10point effect at25\%discordance, not a4point effect.
"""
    snippet.write_text(text)
    p=extended/"followup.tex";s=p.read_text()
    anchor=r"\input{teacher_gap}"
    assert s.count(anchor)==1
    p.write_text(s.replace(anchor,anchor+"\n"+r"\input{fresh_checkpoint_confirmation}"))
    p=extended/"RESEARCH_LEDGER.md"
    p.write_text(p.read_text()+"\n- [Fresh paired checkpoint confirmation](../../experiments/rich_supervision/research_v2/FRESH_CHECKPOINT_CONFIRMATION_REPORT.md), [contract](../../experiments/rich_supervision/research_v2/FRESH_CHECKPOINT_CONFIRMATION_CONTRACT.json), [results](../../experiments/rich_supervision/research_v2/fresh_checkpoint_confirmation_results/summary.json), [every paired outcome](../../experiments/rich_supervision/research_v2/fresh_checkpoint_confirmation_results/outcomes.json).\n")
    p=extended/"FINDINGS.md"
    p.write_text(p.read_text()+f"\n## Fresh paired checkpoint confirmation\n\nFrozen {r['frozen_successes']}/200 ({f:.1f}%), selected pooled ordinary {r['candidate_successes']}/200 ({c:.1f}%). Paired difference {d:+.1f}pp,95%CI [{lo:+.1f},{hi:+.1f}], exact McNemar p={r['exact_mcnemar_p']:.6g}. {conclusion} One candidate training seed, fresh native-factory draws, no rich-supervision or method-level claim. [Full result](../../experiments/rich_supervision/research_v2/FRESH_CHECKPOINT_CONFIRMATION_REPORT.md).\n")
    submission=ROOT/"docs/submission_20261102"
    p=submission/"paper.tex";s=p.read_text()
    anchor="no task-success benefit follows."
    assert s.count(anchor)==1
    sentence=rf" A subsequent fixed-checkpoint comparison on200new simulator initializations gave frozen/ordinary {f:.1f}\%/{c:.1f}\%, a paired difference of{d:+.1f}points (95\% interval [{lo:+.1f},{hi:+.1f}]; exact McNemar $p={r['exact_mcnemar_p']:.3g}$). This tests one selected ordinary checkpoint, not rich supervision or a replicated training method."
    s=s.replace("The completed result supports retaining the frozen reference and reporting the source-to-policy transfer gap.", "The original corrective-learning confirmation supports retaining the frozen reference for that comparison and reporting the source-to-policy transfer gap.")
    p.write_text(s.replace(anchor,anchor+sentence))
    py=ROOT.parent/"artifacts/research_v2/paper_review_runtime/bin/python"
    subprocess.run([str(py),"scripts/rich/build_research_closeout_paper.py"],cwd=ROOT,check=True)
    subprocess.run([str(py),"scripts/rich/build_submission_candidate.py"],cwd=ROOT,check=True)
    receipt=json.loads((submission/"build_receipt.json").read_text())
    p=submission/"SUBMISSION_FIELDS.md";s=p.read_text()
    import re
    s,n=re.subn(r"(?<=\x60)[0-9a-f]{64}(?=\x60)",receipt["pdf_sha256"],s)
    assert n==1
    p.write_text(s)
    p=extended/"README.md";s=p.read_text()
    pages=json.loads((extended/"build_receipt.json").read_text())["pages"]
    p.write_text(re.sub(r"Extended working paper \(\d+pages\)",f"Extended working paper ({pages}pages)",s))
    print("Both papers rebuilt; visual review remains required.")

if __name__=="__main__": main()
