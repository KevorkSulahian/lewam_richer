"""Read-only synchronization of small immutable/atomic receipts; no ML submissions."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import modal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID


def main():
    v=modal.Volume.from_name('lewam-rich-supervision-storage');remote=f'/results/rich_supervision/modal/{RUN_ID}';local=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    entries=[e for e in v.iterdir(remote,recursive=True) if Path(e.path).suffix in {'.json','.xml','.txt'} and Path(e.path).name not in {'gradients.json','row_identities.json'} and not e.path.endswith('_noise.json')]
    def get(e):
        relative=Path(e.path.lstrip('/')).relative_to(remote.lstrip('/'));target=local/relative;target.parent.mkdir(parents=True,exist_ok=True)
        data=b''.join(v.read_file(e.path))
        if not target.exists() or target.read_bytes()!=data:target.write_bytes(data)
    with ThreadPoolExecutor(4) as pool:list(pool.map(get,entries))
    controller=local/'controller_summary.json';calls=local/'controller_calls.json'
    print(json.dumps(dict(status=json.loads(controller.read_text())['status'] if controller.exists() else 'active',last_stage=json.loads(calls.read_text())[-1]['stage'] if calls.exists() else 'audit')))


if __name__=='__main__':main()
