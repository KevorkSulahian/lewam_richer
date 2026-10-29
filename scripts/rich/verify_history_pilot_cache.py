"""Verify the completed fit cache and profile fixed cached input batches only."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new
OUT=ROOT.parent/'artifacts/research_v2/history_pilot_cache_validation_v1'


def main():
    import torch
    from lewam.rich_supervision.history_pilot_cache import CachedPilotData
    from lewam.rich_supervision.history_pilot_data import PilotData
    from lewam.rich_supervision.history_pilot import epoch_schedule
    torch.set_num_threads(4);torch.set_num_interop_threads(4)
    directory=ROOT.parent/'artifacts/research_v2/history_pilot_fit_cache_v1'
    manifest=json.loads((directory/'manifest.json').read_text())
    inventory=json.loads((ROOT/'experiments/rich_supervision/research_v2/action_history_native_evidence/inventory.json').read_text())
    assert manifest['inventory']==inventory
    for case,shard in manifest['shards'].items():
        for name,sha in shard['files'].items():assert file_sha256(directory/case/name)==sha
    cached=CachedPilotData(directory,manifest['config'])
    schedule=epoch_schedule(len(cached.rows['ordinary']),len(cached.rows['corrective']),4,7,0)
    batches=[(source,indices) for a,b in schedule[:8] for source,indices in [('ordinary',a),('corrective',b)] if indices]
    timings=[]
    for repeat in range(2):
        for source,indices in batches:
            torch.cuda.synchronize();tick=time.monotonic();batch=cached(source,indices)
            torch.cuda.synchronize()
            timings.append(dict(repeat=repeat,source=source,indices=indices,seconds=time.monotonic()-tick))
    cold=PilotData(ROOT.parent,manifest['config'])
    try:
        parity=[]
        for source,indices in batches[:2]:
            left,right=cached(source,indices),cold(source,indices)
            for key in left:
                if key=='executed_history':
                    for a,b in zip(left[key],right[key]):torch.testing.assert_close(a,b,rtol=0,atol=0)
                else:torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)
            parity.append(dict(source=source,indices=indices))
        write_new(OUT/'results.json',dict(status='passed_fit_cache_validation',manifest_sha256=file_sha256(directory/'manifest.json'),
            all_shard_hashes_verified=True,shards=len(manifest['shards']),
            total_bytes=sum(s['bytes'] for s in manifest['shards'].values()),
            exact_native_provider_parity=parity,timings=timings,
            simulator_actions=0,policy_updates=0,cloud_jobs=0,
            limitations=['Two passes of eight fixed schedule updates; hot OS cache, not end-to-end training throughput',
                'Pixel/native tensor parity sampled on one four-window batch of each source']))
    finally:cold.close();cached.close()


if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    try:main()
    except Exception as exc:
        write_new(OUT/'failure.json',dict(error=f'{type(exc).__name__}: {exc}'));raise
