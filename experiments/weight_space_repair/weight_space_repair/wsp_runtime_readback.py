"""Audit saved timeout prefixes against prior full traces without inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .checkpoints import sha256_file
from .wsp_io import atomic_json


def verify_prefix(source, partial):
    matches = {}
    def bitwise(a,b):
        return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
    with np.load(source) as old, np.load(partial) as new:
        steps = len(new['actions'])
        if steps > len(old['actions']):
            raise ValueError('partial trace exceeds reference')
        for key in ('actions','states','rgb','z','pad','noise','chunk','replan_step'):
            matches[key] = bitwise(new[key],old[key][:len(new[key])])
        final = old['states'][steps] if steps<len(old['states']) else old['final_state']
        matches['final_state'] = bitwise(new['final_state'],final)
    return dict(steps=steps,arrays_exact=matches,all_arrays_exact=all(matches.values()),
                equality='shape, dtype and C-order bytes',
                partial_sha256=sha256_file(partial),reference_sha256=sha256_file(source))


def build(run, output):
    run, output = Path(run), Path(output)
    if output.exists(): raise FileExistsError(output)
    c=json.loads((run/'intent.json').read_text())
    profiles=json.loads((Path(c['setup_root'])/'profiles_private.json').read_text())
    rows=[]
    for planned in c['sessions']:
        root=run/planned['session_id']
        for partial in sorted((root/'kernel/work/forward').glob('request_*/episode*/partial_trace.npz')):
            case_id,model=partial.parent.name.rsplit('_',1)
            if model!='original':
                raise ValueError('edited timeout needs an explicit candidate replay reference')
            control=planned.get('control_label')
            if control and planned.get('role')!='unchanged reference':
                candidates=list((Path(c['qualification_root'])/'faults'/control).glob(f'request_*/{case_id}_original/trace.npz'))
                if len(candidates)!=1: raise ValueError('unique qualified control reference required')
                reference=candidates[0]
            else:
                identity=profiles[planned['profile']]['identity']
                discovery='weight_space_repair_discovery_20261108_v1' if identity=='original' else 'weight_space_repair_new_rich_discovery_20261108_v1'
                reference=run.parent/discovery/'episodes'/case_id.removeprefix('episode_')/'trace.npz'
            comparison=verify_prefix(reference,partial)
            rows.append(dict(session=planned['session_id'],case=case_id,model=model,
                partial=str(partial.resolve()),reference=str(reference.resolve()),**comparison))
    result=dict(status='saved_prefix_audit',rows=rows,all_prefixes_exact=bool(rows) and all(r['all_arrays_exact'] for r in rows),
        source_sha256=sha256_file(__file__),run=str(run.resolve()),new_native_predictions=0,new_llm_calls=0,
        interpretation='saved prefixes only; no completed task outcome and no validation of a larger timeout')
    atomic_json(output,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(build(args.run,args.output),indent=2))
