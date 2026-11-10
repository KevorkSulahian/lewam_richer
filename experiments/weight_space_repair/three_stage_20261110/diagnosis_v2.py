"""Separate diagnosis-only WSP condition. Never claims a repair from localization."""
import argparse
import json
import math
import os
from pathlib import Path
import time

from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json


def validate_answer(value):
    required={'assessment','coordinates','confidence','evidence','limitations'}
    if not isinstance(value,dict) or set(value)!=required:
        raise ValueError('diagnosis must have exactly the declared fields')
    if value['assessment'] not in ('localized_anomaly','no_localized_anomaly','insufficient_evidence'):
        raise ValueError('unknown assessment')
    if type(value['confidence']) not in (int,float) or not 0<=value['confidence']<=1:
        raise ValueError('confidence must be finite in [0,1]')
    if not isinstance(value['coordinates'],list) or len(value['coordinates'])>5:
        raise ValueError('rank at most five coordinates')
    seen=set()
    for row in value['coordinates']:
        if (not isinstance(row,dict) or set(row)!={'tensor','flat_index'}
                or not isinstance(row['tensor'],str) or not row['tensor']
                or type(row['flat_index']) is not int or row['flat_index']<0):
            raise ValueError('invalid coordinate')
        key=(row['tensor'],row['flat_index'])
        if key in seen:raise ValueError('duplicate coordinate')
        seen.add(key)
    if value['assessment']=='localized_anomaly' and not seen:
        raise ValueError('localized assessment requires coordinates')
    if value['assessment']!='localized_anomaly' and seen:
        raise ValueError('abstention/no-anomaly must not nominate coordinates')
    if any(not isinstance(value[k],str) or not value[k].strip() for k in ('evidence','limitations')):
        raise ValueError('evidence and limitations required')
    return value


def score_answer(answer, truth):
    answer=validate_answer(answer)
    target=(truth.get('tensor'),truth.get('flat_index'))
    ranked=[(r['tensor'],r['flat_index']) for r in answer['coordinates']]
    injected=truth['injected']
    return dict(injected=injected, assessment=answer['assessment'],
        top1_localized=(ranked[:1]==[target]) if injected else None,
        top5_localized=(target in ranked) if injected else None,
        anomaly_reported=answer['assessment']=='localized_anomaly',
        abstained=answer['assessment']=='insufficient_evidence',
        healthy_alarm=(answer['assessment']=='localized_anomaly') if not injected else None,
        interpretation='Healthy alarm is relative to injected-change ground truth, not proof of a defect-free source')


def guarded_kernel_run(kernel, code, directory):
    from weight_space_repair.wsp_kernel import check_code
    if kernel.calls >= kernel.limit:
        raise ValueError('kernel code-run budget exhausted')
    try:
        check_code(code)
    except (ValueError, SyntaxError) as exc:
        kernel.calls += 1
        result = dict(ok=False, executed=False, error=f'protocol refusal: {exc}',
            note='Use public kernel functions. Private/dunder attributes including __doc__ are forbidden.')
        atomic_json(Path(directory)/f'refusal_{kernel.calls:04d}.json', dict(code=code, **result))
        return result
    return kernel.run(code)


def validate_continuation(c):
    parent=Path(c['previous_output'])
    budget_path=parent/'api_budget/budget.json'
    if sha256_file(budget_path)!=c['previous_budget_sha256'] or not (parent/'failure.json').is_file():
        raise ValueError('prior terminal receipt or budget changed')
    previous=json.loads(budget_path.read_text())
    if previous['failed'] or previous['calls']!=2:
        raise ValueError('ambiguous or unexpected prior API usage')
    if c['proposed_paid_cap_usd']+previous['conservative_charged_usd']>100.00000001:
        raise ValueError('aggregate authorized ceiling exceeded')
    if c['maximum_calls']!=36 or len(c['sessions'])!=3:
        raise ValueError('only the three unstarted audits may continue')
    prior=json.loads((parent/'intent.json').read_text())['contract']
    eligible={s['id']:s for s in prior['sessions'] if not (parent/s['id']).exists()}
    if set(eligible)!={s['id'] for s in c['sessions']}:
        raise ValueError('continuation includes attempted audit or omits an unstarted audit')
    for session in c['sessions']:
        if session['checkpoint']!=eligible[session['id']]['checkpoint']:
            raise ValueError('audited checkpoint changed')


def run(path, authorization_path):
    from weight_space_repair.wsp_api import APIBudget, ResponsesTransport, audit_response
    from weight_space_repair.wsp_kernel import PersistentKernel
    from weight_space_repair.wsp_store import PatchLimits, patch_identity
    from weight_space_repair.wsp_feedback import FeedbackBackend
    from weight_space_repair.calibration_service import CalibrationService
    from weight_space_repair.calibration_preparation import ExposureRegistry
    from weight_space_repair.calibration_format import parse_calibration_action
    c=json.loads(Path(path).read_text()); auth=json.loads(Path(authorization_path).read_text())
    if (auth.get('status')!='authorized_frozen' or auth.get('contract_sha256')!=sha256_file(path)
            or auth.get('paid_cap_usd')!=c['proposed_paid_cap_usd'] or not auth.get('user_authorization')):
        raise PermissionError('requires fresh concrete scope and dollar-cap authorization')
    if c['transport']!='openai_responses' or not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('direct API key required; no subscription fallback')
    for p,h in c['hashes'].items():
        if sha256_file(p)!=h:raise ValueError(f'input/source changed: {p}')
    validate_continuation(c)
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=False,mode=0o700)
    atomic_json(root/'intent.json',dict(contract=c,authorization=auth))
    budget=APIBudget(root/'api_budget',cap_usd=auth['paid_cap_usd'],max_calls=c['maximum_calls'],max_output_tokens=16000)
    registry=ExposureRegistry(json.loads(Path(c['exposure_registry']).read_text())['cases'])
    catalog=json.loads(Path(c['catalog']).read_text()); mapping=c['episode_mapping']
    started=time.monotonic(); results=[]
    try:
        for spec in c['sessions']:
            session=root/spec['id'];session.mkdir()
            session_start=time.monotonic()
            def remaining():
                left=min(2400-(time.monotonic()-session_start),c['maximum_seconds']-(time.monotonic()-started))
                if left<=0:raise TimeoutError('diagnosis time cap')
                return left
            with PersistentKernel(Path(spec['checkpoint']),session/'kernel',python=Path(c['python']),
                    expected_sha256=c['hashes'][spec['checkpoint']],editable=c['editable'],
                    limits=PatchLimits(**c['patch_limits']),code_runs=10,cell_timeout=300,memory_gib=8) as kernel:
                kernel.start()
                def backend(request):
                    units=len(request['case_ids'])*(2 if request['model']=='both' else 1)
                    return FeedbackBackend(checkpoint=spec['checkpoint'],
                        checkpoint_sha256=c['hashes'][spec['checkpoint']],config=c['config'],
                        config_sha256=c['hashes'][c['config']],catalog=catalog,
                        output=session/'kernel/work/forward',editable=c['editable'],limits=c['patch_limits'],
                        patch=kernel.submission,dataset=c['dataset'],dataset_sha256=c['hashes'][c['dataset']],
                        maximum_episode_seconds=min(180,remaining()/units))(request)
                service=CalibrationService(session/'forward_requests',registry=registry,episode_mapping=mapping,
                    execution_enabled=True,case_catalog=catalog,budgets=dict(snapshot=16,rollout=8),
                    backend=backend,candidate_identity=lambda:patch_identity(kernel.submission) if kernel.submission else None)
                transport=ResponsesTransport(budget,timeout=900)
                message=Path(spec['prompt']).read_text();thread=None; answer=None
                for turn in range(1,13):
                    folder=session/f'turn_{turn:04d}';folder.mkdir()
                    (folder/'prompt.txt').write_text(message)
                    atomic_json(folder/'intent.json',dict(status='dispatched'))
                    transport.timeout=min(900,remaining())
                    raw=transport.complete(message,thread);atomic_json(folder/'raw.json',raw)
                    audit=audit_response(raw['response']);thread=audit['thread_id']
                    (folder/'reply.txt').write_text(audit['text'])
                    kind,body=parse_calibration_action(audit['text'],allow_json_forward=True)
                    if kind=='final':
                        answer=validate_answer(json.loads(body))
                        atomic_json(session/'diagnosis.json',answer)
                        break
                    if kind=='python':
                        kernel.timeout=min(300,remaining());result=guarded_kernel_run(kernel,body,session/'kernel_refusals')
                    else:
                        result=service.dispatch(f'turn_{turn:04d}',json.loads(body))
                    atomic_json(folder/'result.json',result)
                    message=json.dumps(result,sort_keys=True,allow_nan=False)
                    if len(message)>10000:
                        message=json.dumps(dict(excerpt=message[:10000],note='Use read_result for full arrays.'))
                if answer is None:raise RuntimeError('no structured diagnosis within budget')
                results.append(dict(id=spec['id'],status='diagnosed',turns=turn))
                atomic_json(root/'progress.json',dict(results=results))
        atomic_json(root/'completion.json',dict(status='complete',results=results,repair_claim=False))
    except BaseException as exc:
        atomic_json(root/'failure.json',dict(status='incomplete_no_retry',error=f'{type(exc).__name__}: {exc}',results=results))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('contract');p.add_argument('authorization');a=p.parse_args()
    run(a.contract,a.authorization)
