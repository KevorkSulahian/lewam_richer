"""Read-only synchronization of small atomic study receipts; never submits compute."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import modal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.recovery_location import RUN_ID
from lewam.rich_supervision.provenance import atomic_json


def main():
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    remote=f'/results/rich_supervision/modal/{RUN_ID}/recovery_location'
    local=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'recovery_location'
    entries=[e for e in volume.iterdir(remote,recursive=True) if Path(e.path).suffix in {'.json','.xml','.txt'} and Path(e.path).name not in {'row_identities.json','gradients.json'}]
    def download(entry):
        path=Path(entry.path)
        relative=path.relative_to(remote.lstrip('/')) if not path.is_absolute() else path.relative_to(remote)
        target=local/relative
        data=b''.join(volume.read_file(entry.path))
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or target.read_bytes()!=data:target.write_bytes(data)
    with ThreadPoolExecutor(4) as pool:list(pool.map(download,entries))
    calls=json.loads((local/'controller_calls.json').read_text()) if (local/'controller_calls.json').exists() else []
    summaries={p.stem.removeprefix('summary_'):json.loads(p.read_text()) for p in local.glob('summary_*.json')}
    print(json.dumps({'active_or_last_submitted':calls[-1]['stage'] if calls else None,
        'completed_stages':list(summaries),'scores':{k:v.get('successes') for k,v in summaries.items() if 'successes' in v},
        'failures':{k:v for k,v in summaries.items() if v['status']=='failed'}}))


if __name__=='__main__':main()
