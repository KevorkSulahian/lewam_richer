"""Freeze the local causal screen; no API calls or simulator actions."""
import json
from pathlib import Path
import numpy as np
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.causal_branch import loss_event
from weight_space_repair.wsp_io import atomic_json

repo=Path(__file__).resolve().parents[3]; workspace=repo.parent
art=workspace/'artifacts/research_v2'; here=Path(__file__).resolve().parent
original=art/'weight_space_repair_discovery_20261108_v1'
rich=art/'weight_space_repair_new_rich_discovery_20261108_v1'
rows=[]
# First shared success and first shared hold-lost failure in the exposed discovery order.
for source, root in [('original',original),('rich',rich)]:
    for index in [1,2]:
        episode=root/'episodes'/f'{index:03d}'; start=original/'starts'/f'{index:03d}'
        verified=json.loads((episode/'verified.json').read_text())
        for name,key in [('trace.npz','trace_sha256'),('stages.npz','stages_sha256')]:
            if sha256_file(episode/name)!=verified[key]:raise ValueError('saved evidence changed')
        with np.load(episode/'stages.npz') as z:event=loss_event(z['flags'],z['height'])
        rows.append(dict(source=source,index=index,trace=str(episode/'trace.npz'),
            stages=str(episode/'stages.npz'),case=str(start/'case.json'),
            state=str(start/'state.npy'),xml=str(start/'model.xml'),event=event))
checkpoints=dict(original=str(art/'preflight_inputs/lewam_best.pt'),
                 rich=str(art/'weight_space_repair_retrain_20261108_v2/lewam_pass5.pt'))
config=art/'preflight_inputs/lewam_config.json'; dataset=workspace/'artifacts/square/source/demo_v15.hdf5'
paths={Path(p) for r in rows for k,p in r.items() if k in ('trace','stages','case','state','xml')}
paths.update([config,dataset,*map(Path,checkpoints.values())])
paths.update((repo/'experiments/weight_space_repair/weight_space_repair').glob('*.py'))
paths.update((repo/'lewam/models').glob('*.py'))
paths.update([repo/'lewam/eval/policy.py',repo/'lewam/train/utils.py',
              repo/'lewam/rich_supervision/square_runtime.py', repo/'lewam/rich_supervision/replay.py'])
contract=dict(status='authorized_local_frozen',authorization='User: do all 3; new local mechanism screen; no paid work',
    stage='discovery',paid_cap_usd=0,llm_calls=0,retries=0,maximum_seconds=3600,
    maximum_case_seconds=180,maximum_episodes=16,maximum_actions=6400,
    checkpoints=checkpoints,config=str(config),dataset=str(dataset),cases=rows,
    arms=dict(noop=dict(coordinate=6,delta=0.),close=dict(coordinate=6,delta=1.),
              converse=dict(coordinate=6,delta=-1.),coordinate_control=dict(coordinate=4,delta=1.)),
    window_actions=20,selection='First shared success (1), first shared hold-lost failure (2); fixed before new outcomes',
    hypothesis='Transient positive gripper flow-head offset before recorded loss can rescue failure without harming success',
    limitations=['Retrospective event trigger, not deployable detector','One failure and one preservation case per checkpoint',
                 'Coordinate control is fixed, not a random-direction distribution','No held-out or training-method claim'],
    output=str(art/'three_stage_causal_20261110_v1'),
    hashes={str(p):sha256_file(p) for p in sorted(paths)})
p=here/'LOCAL_CONTRACT.json'
if p.exists():raise FileExistsError(p)
atomic_json(p,contract)
atomic_json(here/'preparation_receipt.json',dict(contract_sha256=sha256_file(p),cases=rows,
    simulator_actions=0,llm_calls=0,paid_usd=0))
print(json.dumps(dict(contract=str(p),events=[(r['source'],r['index'],r['event']) for r in rows]),indent=2))
