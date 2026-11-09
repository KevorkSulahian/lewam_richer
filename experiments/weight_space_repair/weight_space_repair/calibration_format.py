"""Opt-in protocol: accept a schema-valid JSON fence as a forward block.

Enabled only by a new driver contract; the frozen first attempt stays strict.
This parser performs no dispatch or execution.
"""
import json
import re
from .wsp_session import parse_action


def parse_calibration_action(text, *, allow_json_forward=False):
    if not allow_json_forward:
        return parse_action(text)
    match=re.fullmatch(r'\s*```json\s*\n([\s\S]*?)```\s*',text)
    if not match:
        return parse_action(text)
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError('duplicate request key')
            result[key]=value
        return result
    request=json.loads(match[1],object_pairs_hook=unique)
    if not isinstance(request,dict):raise ValueError('forward object required')
    if set(request)-{'kind','model','case_ids','capture_attention'} or not {'kind','model','case_ids'}<=set(request):
        raise ValueError('unsupported forward fields')
    if request['kind'] not in ('snapshot','rollout') or request['model'] not in ('original','edited','both'):
        raise ValueError('unsupported forward kind/model')
    ids=request['case_ids']
    if not isinstance(ids,list) or not ids or any(not isinstance(x,str) for x in ids) or len(ids)!=len(set(ids)):
        raise ValueError('nonempty distinct string IDs required')
    if 'capture_attention' in request and type(request['capture_attention']) is not bool:
        raise ValueError('boolean capture_attention required')
    if request.get('capture_attention') and request['kind']!='snapshot':
        raise ValueError('attention requires snapshot')
    # The existing service still validates case membership, partition and budget.
    return 'forward',json.dumps(request,sort_keys=True,allow_nan=False)
