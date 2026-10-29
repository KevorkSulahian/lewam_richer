"""Materialize all fit RGB once from saved states; no simulator steps or learning."""
import os,sys,json,time,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
OUT=ROOT.parent/'artifacts/research_v2/history_pilot_fit_cache_v1'


def main():
    import numpy as np
    import torch
    from lewam.rich_supervision.history_pilot_data import PilotData
    torch.set_num_threads(4);torch.set_num_interop_threads(4)
    cfg=json.loads((ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1/lewam_config.json').read_text())
    tick=time.monotonic(); data=PilotData(ROOT.parent,cfg,device='cpu');shards={}
    try:
        for row in data.inventory:
            case=row.get('case_id',row['episode_id']);data._case(case)
            directory=OUT/case;directory.mkdir()
            np.save(directory/'actions.npy',data.actions)
            images=np.lib.format.open_memmap(directory/'images.npy',mode='w+',dtype=np.uint8,
                shape=(len(data.actions),3,202,202))
            for i in range(len(images)):
                images[i]=data.frame(i).numpy()
                # Do not retain every rendered tensor while also writing memmaps.
                data.frames.clear()
            images.flush();del images
            shards[case]=dict(frames=len(data.actions),files={p.name:file_sha256(p) for p in directory.iterdir()},
                bytes=sum(p.stat().st_size for p in directory.iterdir()))
            write_new(directory/'receipt.json',shards[case])
            print(f'Cached {len(shards)}/{len(data.inventory)} {case}',flush=True)
        write_new(OUT/'manifest.json',dict(status='complete_fit_cache',config=cfg,inventory=data.inventory,
            source_dataset_sha256=data.contract['dataset_sha256'],shards=shards,
            seconds=time.monotonic()-tick,simulator_actions=0,policy_updates=0,cloud_jobs=0))
    finally:data.close()


if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    write_new(OUT/'contract.json',dict(maximum_seconds=1800,simulator_actions=0,policy_updates=0,cloud_jobs=0,
        source_sha256=file_sha256(__file__),scope='All 72 ordinary and 113 corrective fit sources, saved-state RGB only'))
    def timeout(*_):raise TimeoutError('Local cache 1800-second limit exhausted')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(1800)
    try:main()
    except Exception as exc:
        write_new(OUT/'failure.json',dict(error=f'{type(exc).__name__}: {exc}'));raise
    finally:signal.alarm(0)
