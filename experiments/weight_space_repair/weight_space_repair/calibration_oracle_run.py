"""Bounded evaluator-private native inverse qualification, no editor calls."""
import json
import time
from pathlib import Path
import torch
import numpy as np
from .calibration_preparation import bias_oracle
from .checkpoints import load_state_dict, sha256_file
from .wsp_feedback import FeedbackBackend
from .wsp_runtime_readback import verify_prefix
from .wsp_io import atomic_json


def run(contract_path):
    c=json.loads(Path(contract_path).read_text())
    if c['status']!='authorized_frozen' or c['paid_cap_usd']!=0 or c['llm_calls']!=0:
        raise PermissionError('bounded local oracle scope required')
    for path, expected in c['source_hashes'].items():
        if sha256_file(path)!=expected: raise ValueError('implementation changed')
    output=Path(c['output']);output.mkdir(parents=True,exist_ok=False,mode=0o700)
    atomic_json(output/'intent.json',c)
    start=time.monotonic();episodes=[]
    try:
        for profile, p in c['profiles'].items():
            if sha256_file(p['checkpoint'])!=p['checkpoint_sha256']:raise ValueError('source changed')
            state=load_state_dict(p['checkpoint'])
            damaged,restored,receipt=bias_oracle(state,**c['fault'])
            destination=output/f'{profile}_restored.pt';torch.save(restored,destination)
            atomic_json(output/f'{profile}_inverse.json',receipt)
            for case in c['cases']:
                if time.monotonic()-start > c['maximum_seconds']-c['episode_seconds']:
                    raise TimeoutError('oracle budget admission failed')
                root=output/f'{profile}_{case}'
                backend=FeedbackBackend(checkpoint=str(destination),checkpoint_sha256=sha256_file(destination),
                    config=c['config'],config_sha256=c['config_sha256'],catalog=c['catalog'],output=root,
                    editable=p['editable'],limits=c['patch_limits'],dataset=c['dataset'],dataset_sha256=c['dataset_sha256'],
                    maximum_episode_seconds=c['episode_seconds'])
                row=backend(dict(kind='rollout',model='original',case_ids=[case],capture_attention=False))[case]['original']
                trace=root/row['trace_result_array'];reference=c['references'][profile][case]
                if sha256_file(reference['path'])!=reference['sha256']:raise ValueError('reference changed')
                comparison=verify_prefix(Path(reference['path']),trace)
                with np.load(reference['path'],allow_pickle=False) as saved:
                    expected_steps=len(saved['actions'])
                if comparison['steps']!=expected_steps or not comparison['all_arrays_exact']:
                    raise ValueError('restored native trace mismatch')
                episodes.append(dict(profile=profile,case=case,**comparison))
                atomic_json(output/'episodes.json',episodes);print(json.dumps(episodes[-1]),flush=True)
            if sha256_file(p['checkpoint'])!=p['checkpoint_sha256']:raise ValueError('source mutated')
        atomic_json(output/'completion.json',dict(status='complete',episodes=episodes,seconds=time.monotonic()-start,
            llm_calls=0,paid_usd=0,training_updates=0,interpretation='known inverse qualification only; not editor recovery'))
    except BaseException as exc:
        atomic_json(output/'failure.json',dict(error=str(exc),episodes=episodes));raise


if __name__=='__main__':
    import sys
    run(sys.argv[1])
