"""Exclusive detached launch with PID and terminal receipts; never auto-retry."""
import json,os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;repo=here.parents[2]
cpath=here/'CONTINUATION_CONTRACT.json';c=json.loads(cpath.read_text());prep=Path(c['output']+'_preparation')
if c['status']!='authorized_local_frozen' or c['execution_enabled'] is not True:raise ValueError('not authorized')
if Path(c['output']).exists():raise FileExistsError('native output exists; reconcile instead of launching')
command=[sys.executable,str(here/'run_remaining.py'),str(cpath),str(prep/'worker_terminal.json')]
with (prep/'launch_intent.json').open('x') as f:json.dump(dict(command=command,output=c['output'],retry=False),f,indent=2)
env=dict(os.environ);env['MUJOCO_GL']='egl';env['PYTHONPATH']=str(repo)+':'+str(here.parent)
with (prep/'run.log').open('xb') as log:
 child=subprocess.Popen(command,cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(pid=child.pid,command=command,output=c['output'],terminal=str(prep/'worker_terminal.json'))
with (prep/'launch_receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt))
