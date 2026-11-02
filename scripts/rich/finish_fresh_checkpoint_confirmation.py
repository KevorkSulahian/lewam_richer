"""Wait for the owned run, verify/report, update papers, and push only this milestone."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256
SUP=ROOT.parent/"artifacts/research_v2/fresh_checkpoint_confirmation_supervisor_v1"
UNIT="lewam-fresh-confirmation-v1.service"

def command(args):
    return subprocess.check_output(args,cwd=ROOT,text=True).strip()

def status(stage,**kwargs):
    atomic_json(SUP/"finish_status.json",dict(stage=stage,updated_unix=time.time(),**kwargs))

def main():
    # A separate worker never submits or retries experiment work.
    with (SUP/"finish_started.json").open("x") as f:
        baseline=command(["git","rev-parse","HEAD"])
        json.dump(dict(baseline_commit=baseline,unit=UNIT),f,indent=2)
    tick=time.monotonic()
    try:
        while True:
            state=command(["systemctl","--user","show",UNIT,"--property=ActiveState","--value"])
            status("waiting_for_owned_run",service_state=state)
            if state not in ("active","activating","deactivating"): break
            if time.monotonic()-tick>22200: raise TimeoutError("Completion waiter exhausted")
            time.sleep(10)
        assert command(["systemctl","--user","show",UNIT,"--property=ExecMainStatus","--value"])=="0"
        result_dir=ROOT/"experiments/rich_supervision/research_v2/fresh_checkpoint_confirmation_results"
        result=json.loads((result_dir/"summary.json").read_text())
        assert result["completion"]["status"]=="complete" and result["initializations"]==200
        assert command(["git","rev-parse","HEAD"])==baseline,"Concurrent repository commit; stop for review"
        changed=command(["git","status","--porcelain"]).splitlines()
        expected=("experiments/rich_supervision/research_v2/fresh_checkpoint_confirmation_results/",
                  "experiments/rich_supervision/research_v2/FRESH_CHECKPOINT_CONFIRMATION_REPORT.md")
        assert all(line[3:] in expected for line in changed),changed
        status("updating_papers")
        py=ROOT.parent/"artifacts/research_v2/native_runtime/bin/python"
        subprocess.run([str(py),"scripts/rich/update_fresh_confirmation_papers.py"],cwd=ROOT,check=True)
        # Builders enforce layout and original-paper immutability; human visual review remains pending.
        for folder in ("docs/submission_20261102","docs/research_update_20261101"):
            receipt=json.loads((ROOT/folder/"build_receipt.json").read_text())
            assert file_sha256(ROOT/folder/"paper.pdf")==receipt["pdf_sha256"]
            for path,sha in receipt["sources"].items(): assert file_sha256(ROOT/path)==sha,path
        d=100*result["difference"];lo,hi=[100*x for x in result["paired_interval95"]]
        finding=f"Frozen {result['frozen_successes']}/200; pooled ordinary {result['candidate_successes']}/200. Paired difference {d:+.1f}pp,95%CI [{lo:+.1f},{hi:+.1f}], exact McNemar p={result['exact_mcnemar_p']:.6g}."
        decision="Fixed checkpoint passed its improvement criterion." if result["improvement_demonstrated"] else "No improvement established by the predeclared criterion."
        p=ROOT/"AGENTS.md";s=p.read_text()
        p.write_text(s.replace("# Project collaboration preferences","# Project collaboration preferences\n\n- Fresh paired checkpoint confirmation COMPLETE. "+finding+"\n  "+decision+" Read research_v2/FRESH_CHECKPOINT_CONFIRMATION_REPORT.md.\n  No training/paid work;400rollouts saved. Papers rebuilt with automated\n  checks; updated pages await visual review. No automatic expansion.\n  Earlier running/authorized entries below are historical.\n",1))
        p=ROOT/"experiments/rich_supervision/research_v2/ROADMAP.md";s=p.read_text()
        p.write_text("# Current status: fresh paired checkpoint confirmation complete\n\n"+finding+" "+decision+"\n\n[Full report and figure](FRESH_CHECKPOINT_CONFIRMATION_REPORT.md). Both papers rebuilt; automated checks passed, new pages await visual review. Single candidate training seed only; no rich-supervision or replicated-method claim. Next: review the updated pages and submission; no further run queued.\n\n---\n\n"+s)
        p=ROOT/"docs/submission_20261102/SUBMISSION_REVIEW.md"
        p.write_text(p.read_text()+"\nFresh paired checkpoint comparison completed: "+finding+" "+decision+" Both papers were rebuilt and their automated checks passed; the newly changed pages require visual review before upload. One checkpoint, not a training-method claim.\n")
        subprocess.run(["git","diff","--check"],cwd=ROOT,check=True)
        assert command(["git","rev-parse","HEAD"])==baseline,"Concurrent repository commit; stop for review"
        paths=["AGENTS.md","experiments/rich_supervision/research_v2/ROADMAP.md",
            "experiments/rich_supervision/research_v2/FRESH_CHECKPOINT_CONFIRMATION_REPORT.md",
            "experiments/rich_supervision/research_v2/fresh_checkpoint_confirmation_results",
            "docs/submission_20261102","docs/research_update_20261101"]
        subprocess.run(["git","add",*paths],cwd=ROOT,check=True)
        subprocess.run(["git","commit","-m","Report fresh paired checkpoint confirmation and update papers"],cwd=ROOT,check=True)
        subprocess.run(["git","push","origin","HEAD:main"],cwd=ROOT,check=True)
        commit=command(["git","rev-parse","HEAD"])
        remote=command(["git","ls-remote","origin","refs/heads/main"]).split()[0]
        assert commit==remote
        status("complete",commit=commit,visual_review="pending",summary=result)
    except BaseException as exc:
        status("stopped",error=f"{type(exc).__name__}: {exc}")
        raise

if __name__=="__main__": main()
