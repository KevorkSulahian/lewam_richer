"""Prospective outcome-preserving rollout feedback; never alter archived prompts.

A future driver must opt into this formatter and freeze a new prompt/contract.
NPZ access is not a replacement for native task-success labels.
"""
import json


def render_rollout_feedback(request, result, *, candidate_sha256, maximum_characters=10000):
    if request.get('kind') != 'rollout' or type(maximum_characters) is not int or maximum_characters < 1:
        raise ValueError('rollout request and positive character cap required')
    ids=request['case_ids']
    if not ids or len(set(ids))!=len(ids) or set(result)!=set(ids):
        raise ValueError('result must cover every requested case exactly once')
    model=request['model']
    if model not in ('original','edited','both'):raise ValueError('unknown model selection')
    models=['original','edited'] if model=='both' else [model]
    outcomes=[]
    for case in ids:
        row=dict(case_id=case,models={})
        if set(result[case])!=set(models):raise ValueError('missing requested policy outcome')
        for label in models:
            value=result[case][label]
            if type(value.get('native_success')) is not bool or type(value.get('steps')) is not int or value['steps']<1:
                raise ValueError('complete native outcome and step count required')
            row['models'][label]=dict(native_success=value['native_success'],steps=value['steps'],
                trace_sha256=value['trace_sha256'],trace_result_array=value.get('trace_result_array'))
        outcomes.append(row)
    payload=dict(status='complete_rollout_outcomes',candidate_sha256=candidate_sha256,
        requested_case_count=len(ids),request=request,outcomes=outcomes,
        detail_policy='All native outcomes retained; optional geometry/activation details may be omitted')
    compact=json.dumps(payload,sort_keys=True,allow_nan=False)
    if len(compact)>maximum_characters:
        raise ValueError('mandatory outcome summary exceeds cap; never silently truncate')
    detailed=json.dumps({**payload,'details':result},sort_keys=True,allow_nan=False)
    return detailed if len(detailed)<=maximum_characters else compact
