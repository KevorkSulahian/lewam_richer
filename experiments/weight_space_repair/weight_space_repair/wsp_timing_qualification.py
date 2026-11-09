"""Complete two exposed baseline episodes before admitting a new WSP run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .checkpoints import sha256_file
from .wsp_feedback import FeedbackBackend
from .wsp_io import atomic_json
from .wsp_runtime_readback import verify_prefix
from .wsp_suite import check


def require_timing(root, expected_sha256, episode_cap):
    path=Path(root)/'completion.json'
    receipt=json.loads(path.read_text())
    if (sha256_file(path)!=expected_sha256 or receipt.get('status')!='complete'
            or receipt.get('episode_cap_seconds')!=episode_cap
            or {r['profile'] for r in receipt.get('episodes',[])}!={'X','Y'}
            or len(receipt.get('episodes',[]))!=2
            or not all(r['steps']==400 and r['all_arrays_exact'] for r in receipt['episodes'])):
        raise ValueError('full-horizon native timing qualification incomplete or changed')
    return receipt


def run(contract_path, output):
    c=json.loads(Path(contract_path).read_text())
    if c.get('status')!='authorized_frozen' or c.get('paid_cap_usd')!=0:
        raise PermissionError('frozen local-only timing scope required')
    if sha256_file(__file__)!=c['source_sha256']:
        raise ValueError('timing implementation changed')
    setup=Path(c['setup_root']);check(setup)
    if sha256_file(setup/'preparation_receipt.json')!=c['setup_receipt_sha256']:
        raise ValueError('setup changed')
    profiles=json.loads((setup/'profiles_private.json').read_text())
    config=json.loads((setup/'SETUP_CONTRACT.json').read_text())
    catalog=json.loads((setup/'practice_catalog_private.json').read_text())
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'intent.json',dict(contract=c,contract_sha256=sha256_file(contract_path),llm_calls=0,training_updates=0))
    started=time.monotonic();episodes=[]
    try:
        for planned in c['episodes']:
            remaining=c['maximum_seconds']-(time.monotonic()-started)
            if remaining<c['episode_cap_seconds']:
                raise TimeoutError('insufficient time to qualify another full episode')
            profile=profiles[planned['profile']];root=output/planned['profile']
            backend=FeedbackBackend(checkpoint=profile['checkpoint'],checkpoint_sha256=profile['checkpoint_sha256'],
                config=config['config'],config_sha256=config['config_sha256'],catalog=catalog,output=root,
                editable=profile['editable'],limits=c['patch_limits'],dataset=c['dataset'],
                dataset_sha256=c['dataset_sha256'],maximum_episode_seconds=c['episode_cap_seconds'])
            result=backend(dict(kind='rollout',model='original',case_ids=[planned['case_id']],capture_attention=False))
            row=result[planned['case_id']]['original']
            trace=root/row['trace_result_array']
            comparison=verify_prefix(Path(planned['reference_trace']),trace)
            if comparison['steps']!=400 or not comparison['all_arrays_exact']:
                raise ValueError('full baseline replay differs from saved reference')
            native=json.loads((trace.parent/'outcome.json').read_text())
            episodes.append(dict(profile=planned['profile'],case=planned['case_id'],
                checkpoint_sha256=profile['checkpoint_sha256'],native_seconds=native['seconds'],
                native_success=native['success'],**comparison))
            atomic_json(output/'episodes.json',episodes)
            print(json.dumps(episodes[-1]),flush=True)
        atomic_json(output/'completion.json',dict(status='complete',episodes=episodes,
            episode_cap_seconds=c['episode_cap_seconds'],seconds=time.monotonic()-started,
            llm_calls=0,training_updates=0,paid_usd=0,
            interpretation='timing and exact replay only; not repair or fresh evaluation'))
    except BaseException as exc:
        atomic_json(output/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',episodes=episodes))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.contract,args.output)
