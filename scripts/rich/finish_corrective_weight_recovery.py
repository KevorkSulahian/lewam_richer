"""Read-only completion waiter, evidence reporting and scoped milestone publication.

Never launches or retries fitting/evaluation. Runs independently of chat lifetime.
"""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
RUN=ROOT.parent/'artifacts/research_v2/corrective_weight_recovery_execution_v1'
SUPERVISOR=ROOT.parent/'artifacts/research_v2/corrective_weight_recovery_supervisor_v1'
BASE=ROOT/'experiments/rich_supervision/research_v2'


def main():
    intent=SUPERVISOR/'finish_started.json'
    write_new(intent,dict(started=time.time(),scope='Wait for owned service exit, verify/report, commit/push only result files; no experiment launches'))
    try:
        deadline=time.monotonic()+13200
        while not (SUPERVISOR/'exit.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('Completion wait exhausted; no retry')
            time.sleep(5)
        exit_receipt=json.loads((SUPERVISOR/'exit.json').read_text())
        if exit_receipt['service_result']!='success' or exit_receipt['exit_status']!='0':
            raise RuntimeError('Experiment stopped incomplete; preserve evidence, no automatic retry')
        subprocess.run([sys.executable,str(ROOT/'scripts/rich/report_corrective_weight_recovery.py')],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(ROOT/'scripts/rich/update_corrective_weight_recovery_paper.py')],cwd=ROOT,check=True)
        subprocess.run([str(ROOT.parent/'artifacts/research_v2/paper_review_runtime/bin/python'),str(ROOT/'scripts/rich/build_research_closeout_paper.py')],cwd=ROOT,check=True)
        assert file_sha256(ROOT/'docs/rss2027/paper.pdf')=='e8ff53f3e8bf620990bb12c1895bc05c6d0cb03ec5f06ea9b74b9717644b5504'
        paths=['experiments/rich_supervision/research_v2/CORRECTIVE_WEIGHT_REPORT.md']
        paths += ['experiments/rich_supervision/research_v2/corrective_weight_results/'+name for name in ('summary.json','outcomes.json','completion.json','supervisor_exit.json')]
        paths += ['docs/research_update_20261101/'+name for name in ('paper.pdf','build_receipt.json','followup.tex','corrective_weight.tex','README.md','FINDINGS.md','RESEARCH_LEDGER.md')]
        paths += ['AGENTS.md','experiments/rich_supervision/research_v2/ROADMAP.md']
        subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
        subprocess.run(['git','diff','--cached','--check','--',*paths],cwd=ROOT,check=True)
        subprocess.run(['git','commit','--only','-m','Report encoder-locked correction-weight screen','--',*paths],cwd=ROOT,check=True)
        subprocess.run(['git','push','origin','HEAD:main'],cwd=ROOT,check=True,timeout=120)
        local=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True,timeout=60).split()[0]
        assert local==remote
        write_new(SUPERVISOR/'finish_complete.json',dict(status='reported_committed_pushed',commit=local,
                  result=json.loads((BASE/'corrective_weight_results/summary.json').read_text())))
    except BaseException as exc:
        write_new(SUPERVISOR/'finish_failure.json',dict(error=f'{type(exc).__name__}: {exc}',no_experiment_retry=True))
        raise

if __name__=='__main__':main()
