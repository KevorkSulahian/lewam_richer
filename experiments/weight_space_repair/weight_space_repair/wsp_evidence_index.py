"""Version an improved practice index without changing an active or scored run."""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
import shutil

from .checkpoints import sha256_file
from .wsp_io import atomic_json
from .wsp_suite import check


KERNEL_GUIDE = '''
KERNEL API CLARIFICATION (no additional permissions).
Use the documented NAMES, load, load_original, save_edit, drop_edit, edited,
read_result and kernel_info APIs. kernel_info() reports sandbox isolation facts.
Environment introspection is unavailable: no globals(), vars(), private
attributes (including __name__), or torch.nn. Use torch/numpy/math tensor analysis
on saved weights/results; do not reconstruct or run the network in the kernel.
The public catalog now maps each snapshot to its neutral trajectory_slot,
episode_id and actual replan_step. Slots identify two saved trajectory sets,
not the identity of your audited checkpoint. A source-trajectory outcome is not
an outcome of your checkpoint on those images. Public metadata carries neither
the blind-control key nor source checkpoint identity. This remains a disabled
prepared prompt until a separate frozen execution contract activates it.
'''


def public_index(catalog, observations):
    lookup = {}
    for observation in observations:
        key = (observation['input_trace_sha256'], observation['step'])
        row = dict(trajectory_slot=observation['trajectory_slot'],
            episode_id=f"episode_{observation['case_index']:03d}", replan_step=observation['step'])
        if key in lookup and lookup[key] != row:
            raise ValueError('ambiguous snapshot provenance')
        lookup[key] = row
    public = {}
    for name, row in catalog.items():
        if row['partition'] != 'practice':
            raise ValueError('non-practice input cannot enter the public index')
        metadata = dict(kind=row['kind'], partition='practice')
        if row['kind'] == 'snapshot':
            metadata.update(lookup[(row['trace_sha256'],row['step'])])
            if metadata['episode_id'] not in catalog:
                raise ValueError('snapshot episode missing from catalog')
        elif row['kind'] == 'rollout':
            metadata['episode_id'] = name
        else:
            raise ValueError('unknown practice input kind')
        public[name] = metadata
    return public


def prepare(setup, evidence, reference, output):
    setup, evidence, reference, output = map(Path,(setup,evidence,reference,output))
    check(setup)
    contract = json.loads((setup/'SETUP_CONTRACT.json').read_text())
    if sha256_file(reference) != contract['reference_prompt_sha256']:
        raise ValueError('reference prompt changed')
    bundle = json.loads(evidence.read_text())
    catalog = json.loads((setup/'practice_catalog_private.json').read_text())
    public = public_index(catalog,bundle['models']['original']['observations'])
    shutil.copytree(setup,output)
    if (output/'validation.json').exists():
        (output/'validation.json').rename(output/'BASE_VALIDATION.json')
    atomic_json(output/'practice_catalog_public.json',public)
    for prompt in sorted(output.glob('*_prompt.txt')):
        prompt.write_text(prompt.read_text()+KERNEL_GUIDE)
    profiles = json.loads((output/'profiles_private.json').read_text())
    for label, profile in profiles.items():
        prompt = output/f'{label}_repair_prompt.txt'
        profile['prompt_sha256'] = sha256_file(prompt)
        (output/f'{label}_prompt.diff').write_text(''.join(difflib.unified_diff(
            reference.read_text().splitlines(keepends=True),prompt.read_text().splitlines(keepends=True),
            fromfile='reference_exp8',tofile=f'prepared_{label}_indexed')))
    atomic_json(output/'profiles_private.json',profiles)
    contract['index_amendment'] = dict(base_setup=str(setup.resolve()),
        base_receipt_sha256=sha256_file(setup/'preparation_receipt.json'),
        evidence=str(evidence.resolve()),evidence_sha256=sha256_file(evidence),
        reason='attach neutral snapshot-to-episode/replan metadata and advertise existing API restrictions',
        scored_sessions_replayed=0, native_predictions=0, llm_calls=0, training_updates=0,
        restriction='only a separately frozen continuation may use these prompts; original attempts unchanged')
    repo = Path(__file__).resolve().parents[3]
    contract['source_hashes'][str(Path(__file__).resolve().relative_to(repo))] = sha256_file(__file__)
    atomic_json(output/'SETUP_CONTRACT.json',contract)
    receipt = json.loads((setup/'preparation_receipt.json').read_text())
    receipt['base_receipt_sha256'] = sha256_file(setup/'preparation_receipt.json')
    receipt['files'] = {p.name:sha256_file(p) for p in output.iterdir()
                        if p.is_file() and p.name not in {'preparation_receipt.json','validation.json'}}
    atomic_json(output/'preparation_receipt.json',receipt)
    validation = check(output)
    atomic_json(output/'validation.json',validation)
    return dict(status='prepared_disabled',output=str(output.resolve()),
        preparation_receipt_sha256=sha256_file(output/'preparation_receipt.json'),
        setup_contract_sha256=sha256_file(output/'SETUP_CONTRACT.json'),inputs=len(public),
        native_predictions=0,llm_calls=0,training_updates=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--setup',type=Path,required=True)
    parser.add_argument('--evidence',type=Path,required=True);parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(prepare(args.setup,args.evidence,args.reference,args.output),indent=2))
