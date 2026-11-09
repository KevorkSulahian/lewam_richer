"""Qualify full activation feedback and saved-state summaries before live editing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .checkpoints import sha256_file
from .wsp_feedback import FeedbackBackend,summarize_saved_episode
from .wsp_io import atomic_json


def run(contract,output):
    c=json.loads(Path(contract).read_text())
    if c['status']!='authorized_frozen' or c['paid_cap_usd'] or c['llm_call_cap']:
        raise ValueError('local feedback qualification only')
    base=Path(c['qualification_root'])
    if sha256_file(base/'completion.json')!=c['qualification_sha256']:
        raise ValueError('qualification completion changed')
    for path,digest in c['source_hashes'].items():
        if sha256_file(path)!=digest:
            raise ValueError('feedback qualification source changed')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'intent.json',c)
    setup=Path(c['setup_root'])
    profiles=json.loads((setup/'profiles_private.json').read_text())
    catalog=json.loads((setup/'practice_catalog_private.json').read_text())
    config=json.loads((setup/'SETUP_CONTRACT.json').read_text())
    evidence=json.loads(Path(c['evidence']).read_text())
    import h5py
    with h5py.File(c['dataset']) as h:metadata=json.loads(h['data'].attrs['env_args'])
    rows=[]
    try:
        for label,p in profiles.items():
            backend=FeedbackBackend(checkpoint=p['checkpoint'],checkpoint_sha256=p['checkpoint_sha256'],
                config=config['config'],config_sha256=config['config_sha256'],catalog=catalog,
                output=output/label,editable=p['editable'],limits=c['patch_limits'],dataset=c['dataset'],
                dataset_sha256=c['dataset_sha256'])
            result=backend(dict(kind='snapshot',model='original',case_ids=c['snapshots'],capture_attention=True))
            for case_id,models in result.items():
                entry=models['original'];index=int(case_id.rsplit('_',1)[1])
                expected=evidence['models'][p['identity']]['observations'][index]['action_chunk']
                with np.load(output/label/entry['result_array']) as arrays:
                    if not np.array_equal(arrays['action_chunk'],np.asarray(expected,dtype=np.float32)):
                        raise ValueError('full activation capture changed native predictions')
                with np.load(output/label/entry['activation_result_array']) as arrays:
                    if len(arrays.files)!=160 or any(not np.isfinite(arrays[n]).all() for n in arrays.files):
                        raise ValueError('incomplete/nonfinite full activation feedback')
                rows.append(dict(profile=label,case=case_id,prediction_exact=True,activation_arrays=160))
            del backend;torch.cuda.empty_cache()
        for label in c['saved_episode_controls']:
            directory=base/'faults'/label/'request_0000/episode_000_original'
            outcome=json.loads((directory/'outcome.json').read_text())
            summary=summarize_saved_episode(directory/'trace.npz',outcome,catalog['episode_000'],metadata)
            atomic_json(output/f'{label}_saved_feedback.json',summary)
        result=dict(status='complete',exact_prediction_checks=rows,model_predictions=len(rows),
            simulator_actions=0,llm_calls=0,stage_summaries_verified=len(c['saved_episode_controls']))
        atomic_json(output/'completion.json',result)
        print(json.dumps(result),flush=True)
    except Exception as exc:
        atomic_json(output/'failure.json',dict(status='stopped_no_retry',error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.contract,args.output)
