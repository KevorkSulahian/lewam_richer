"""Wait for the declared blend pipeline to stop, then run the authorized fits."""
from pathlib import Path
import json
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.improvements import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,utc_now


def main():
    evidence=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    deadline=time.monotonic()+3600
    print('Waiting for the five reference/blend evaluations; no additional GPU work submitted.',flush=True)
    while not (evidence/'blends_completed.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Blend pipeline did not finish within the local guard window')
        time.sleep(5)
    assert json.loads((evidence/'blends_completed.json').read_text())['status']=='passed'
    app_id=json.loads((evidence/'call_prepare.json').read_text())['app_id'];deadline=time.monotonic()+120
    while True:
        apps=json.loads(subprocess.check_output([sys.executable,'-m','modal','app','list','--json'],text=True))
        containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
        selected=[a for a in apps if a['app_id']==app_id];active=[c for c in containers if c['app_id']==app_id]
        if len(selected)==1 and selected[0]['state']=='stopped' and not active:break
        if time.monotonic()>deadline:raise TimeoutError('Blend app did not shut down; training not launched')
        time.sleep(5)
    command=[sys.executable,'-m','modal','run','--detach','modal_improvements.py::train']
    atomic_json(evidence/'automatic_training_launch.json',{'created_at':utc_now(),'preceding_app_id':app_id,
        'preceding_app_stopped':True,'running_preceding_containers':active,'command':command})
    print('Blend app stopped. Starting label gates and the three authorized fits.',flush=True)
    subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
