"""Readback-only detached finisher: no inference, retries, or dependent launch."""
import json,time,sys,subprocess,hashlib
from pathlib import Path
from analyze_helper import analyze
from weight_space_repair.wsp_io import atomic_json

h=Path(__file__).resolve().parent;repo=h.parents[2];c=json.loads((h/'H_CONTRACT.json').read_text());root=Path(c['output']);prep=root.with_name(root.name+'_preparation')
receipt=prep/'readback_terminal.json';started=time.monotonic()
try:
 while not (prep/'worker_terminal.json').exists():
  if time.monotonic()-started>c['maximum_seconds']+600:raise TimeoutError('terminal receipt not received; reconcile process, no retry')
  time.sleep(30)
 terminal=json.loads((prep/'worker_terminal.json').read_text())
 if terminal['exit_code']!=0:raise RuntimeError('native worker failed; preserve incomplete run, no retry')
 result=analyze()
 # Only this worker's two fresh result paths are staged. User files are excluded.
 paths=[str((h/n).relative_to(repo)) for n in ['H_results.json','H_REPORT.md']]
 if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=repo,text=True).strip():raise RuntimeError('preexisting staged changes; results retained, commit deferred')
 subprocess.run(['git','add','--',*paths],cwd=repo,check=True)
 subprocess.run(['git','commit','-m','Record independent helper assessment numerical readback'],cwd=repo,check=True)
 commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
 subprocess.run(['git','push','origin','rich-supervision-native'],cwd=repo,check=True)
 remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/rich-supervision-native'],cwd=repo,text=True).split()[0]
 if commit!=remote:raise RuntimeError('remote head differs; inspect concurrent update')
 atomic_json(receipt,dict(status='readback_complete',commit=commit,gates={s:v['gate'] for s,v in result['summary'].items()},downstream_launched=False))
except BaseException as exc:
 atomic_json(receipt,dict(status='readback_stopped_no_retry',error=f'{type(exc).__name__}: {exc}',downstream_launched=False));raise
