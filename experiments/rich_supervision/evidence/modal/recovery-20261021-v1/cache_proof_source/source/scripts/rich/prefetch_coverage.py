"""Fetch and hash-check completed native recordings without submitting compute."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import modal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.coverage import RUN_ID,FLOW_SEEDS
from lewam.rich_supervision.provenance import file_sha256


def main():
    evidence=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'coverage_duration/evaluations'
    viewer=ROOT.parent/'artifacts/coverage_duration_viewer'
    volume=modal.Volume.from_name('lewam-rich-supervision-storage');tasks=[]
    for model,(arm,seed) in enumerate((arm,seed) for arm in ('frozen','e5','e10','e20') for seed in FLOW_SEEDS):
        path=evidence/f'{arm}_{seed}_r0/outcome.json'
        if not path.exists():continue
        outcome=json.loads(path.read_text());assert outcome['status']=='passed'
        for index in range(30):tasks.append((model,index,outcome))
    def retrieve(task):
        model,index,outcome=task;name=f'env_{index}.mp4'
        target=viewer/f'native/{model}/{name}';target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            target.write_bytes(b''.join(volume.read_file(str(Path(outcome['video_dir'])/name).removeprefix('/vol/lewam'))))
        assert file_sha256(target)==outcome['videos'][name]['sha256']
    with ThreadPoolExecutor(4) as pool:list(pool.map(retrieve,tasks))
    print(json.dumps({'native_recordings_prefetched_and_hash_verified':len(tasks)}))


if __name__=='__main__':main()
