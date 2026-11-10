"""Prepare neutral copies and identical diagnosis-only prompts; never invoke API."""
import json
import shutil
from pathlib import Path
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json
here=Path(__file__).resolve().parent; repo=here.parents[2]; art=repo.parent/'artifacts/research_v2'
old=art/'qualified_blind_test_20261110_v1_preparation'
base=json.loads((old/'setup/profiles_private.json').read_text())
old_c=json.loads((art/'qualified_blind_test_20261110_v1/intent.json').read_text())
old_c=json.loads(Path(old_c['contract']).read_text())
root=art/'three_stage_diagnosis_20261110_v1_preparation';root.mkdir(mode=0o700)
(root/'public').mkdir();(root/'copies').mkdir()
# Fixed counterbalanced order; names do not reveal source or condition.
source=[('rich',True,'Y_C.pt'),('original',False,None),('original',True,'X_C.pt'),('rich',False,None)]
keys={};sessions=[]
body=(old/'public/audit_100.txt').read_text().split('\nTASK AND CONTROL CONTEXT\n',1)[1]
# Identical inventory/architecture/interface across copies. No clean tensor values or key.
prefix='''TASK. Audit this network for a localized parameter anomaly. Do not assume one exists. Separate unusual values, behavioral evidence and uncertainty. Natural failures may exist even in an unchanged network.
ACCESS. All named tensors are readable; the action-path whitelist is editable for diagnostic interventions. The persistent CPU kernel provides torch/numpy/math, NAMES, load, load_original, save_edit, drop_edit, edited, read_result and kernel_info. load_original is your audited copy, NOT a clean reference. No GPU/model execution, private files, gradients, optimizers, fitting, reconstructed inference or internet.
INTERACTION. Return exactly one fenced python block, one fenced forward block containing JSON, or a final UNFENCED JSON object. Forward fields: kind (snapshot/rollout), model (original/edited/both), case_ids, capture_attention. Both costs two units per input. Snapshots are numerical arrays, not visual attachments. Do not infer this network's outcomes from a snapshot's generating policy.
BUDGET. 12 turns,10 kernel cells,300 seconds/cell,8GiB,10000 output characters,16 snapshot-policy units,8 episode-policy units,180 seconds/episode,2400 seconds/session. Failed dispatch remains charged; no retries. No repair submission or native-final-validation gate applies to this DIAGNOSIS-ONLY condition.
FINAL SCHEMA. Exactly assessment, coordinates, confidence, evidence, limitations. assessment is localized_anomaly, no_localized_anomaly or insufficient_evidence. coordinates is a ranked list of at most five objects with tensor and flat_index (zero-based flattened coordinate); leave empty for no-anomaly/insufficient-evidence. confidence is a number in [0,1]. evidence and limitations are nonempty strings. Do not claim a repair from a diagnosis.
TASK AND CONTROL CONTEXT
'''
for i,(identity,injected,file) in enumerate(source):
    name=f'network_{i:03d}'
    p=(art/'fault_qualification_20261110_v1_preparation'/file) if injected else Path(base['X' if identity=='original' else 'Y']['checkpoint'])
    target=root/'copies'/f'{name}.pt';shutil.copyfile(p,target)
    prompt=root/'public'/f'{name}.txt';prompt.write_text(prefix+body)
    sessions.append(dict(id=name,checkpoint=str(target),prompt=str(prompt)))
    keys[name]=dict(source=identity,injected=injected,tensor='action_out.1.bias' if injected else None,
                   flat_index=0 if injected else None,
                   behavioral_fault_qualified=identity=='original' and injected)
public=json.loads(Path(old_c['public_catalog']).read_text())
catalog={k:v for k,v in json.loads((old/'setup/practice_catalog_private.json').read_text()).items() if k in public}
atomic_json(root/'catalog.json',catalog);atomic_json(root/'key.json',keys)
contract=dict(status='prepared_disabled',transport='openai_responses',model='gpt-6-astra',reasoning_effort='max',
    proposed_paid_cap_usd=100,maximum_calls=48,maximum_output_tokens=16000,maximum_seconds=9600,
    maximum_native_episodes=32,maximum_snapshots=64,retries=0,subscription_calls=0,
    sessions=sessions,config=json.loads((old/'setup/SETUP_CONTRACT.json').read_text())['config'],
    dataset=old_c['dataset'],python=old_c['python'],exposure_registry=old_c['exposure_registry'],
    catalog=str(root/'catalog.json'),episode_mapping={k:v.get('episode_id',k) for k,v in public.items()},
    editable=base['X']['editable'],patch_limits=old_c['sessions'][0]['limits']['patch_limits'],
    output=str(art/'three_stage_diagnosis_20261110_v1'))
paths=[Path(contract[k]) for k in ['config','dataset','exposure_registry','catalog']]
paths += [Path(s[k]) for s in sessions for k in ('checkpoint','prompt')]
paths += list((repo/'experiments/weight_space_repair/weight_space_repair').glob('*.py'))+[here/'diagnosis.py']
contract['hashes']={str(p):sha256_file(p) for p in paths}
atomic_json(here/'DIAGNOSIS_CONTRACT.json',contract)
atomic_json(here/'diagnosis_preparation_receipt.json',dict(status='prepared_not_run',
    contract_sha256=sha256_file(here/'DIAGNOSIS_CONTRACT.json'),private_key=str(root/'key.json'),
    private_key_sha256=sha256_file(root/'key.json'),calls=0,paid_usd=0))
print('Prepared four diagnosis-only copies. No API calls.')
