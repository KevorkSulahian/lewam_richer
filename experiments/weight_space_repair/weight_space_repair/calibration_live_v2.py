"""Versioned calibration launcher with mandatory complete native-outcome feedback."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

from .checkpoints import sha256_file
from .wsp_io import atomic_json
from .wsp_suite import check
from .wsp_store import PatchLimits,patch_identity


def episode_deadline(limits, remaining, units):
    """Explicit future protocol cap; legacy frozen attempts retain 90 seconds."""
    cap=limits.get('maximum_episode_seconds',90)
    if (type(cap) not in (int,float) or not math.isfinite(cap) or cap<=0
            or type(units) is not int or units<1
            or not math.isfinite(remaining) or remaining<=0):
        raise ValueError('positive finite episode cap, remaining time and policy units required')
    return min(cap,remaining/units)
from .wsp_kernel import PersistentKernel,check_code
from .wsp_feedback import FeedbackBackend
from .calibration_service import CalibrationService
from .calibration_preparation import ExposureRegistry
from .wsp_session_v2 import CodexTransport,run_session


def render_prompt(draft,limits,public_catalog):
    old='Kernel resource limits and cumulative patch limits come from the frozen execution contract; all current setup documents are disabled drafts.'
    new=(f"You may execute at most {limits['kernel_code_runs']} code cells, each at most {limits['cell_timeout_seconds']} seconds "
         f"and 8 GiB, with 10,000 output characters. Cumulative source-FP32 patch limits: {json.dumps(limits['patch_limits'],sort_keys=True)}.")
    if old not in draft or 'No execution is authorized by this draft prompt.' not in draft:
        raise ValueError('unexpected prepared prompt; review changes instead of silent rendering')
    prompt=draft.replace(old,new)
    prompt=prompt.replace('Budgets are fixed before a run.',
        f"Frozen budget: {limits['snapshot_policy_predictions']} policy-snapshot predictions and "
        f"{limits['practice_policy_episodes']} policy episodes in total. Both costs two units per input. "
        f"Each native episode has at most {limits.get('maximum_episode_seconds',90)} seconds, within the session deadline. "
        f"At most {limits['max_llm_turns']} LLM turns. Before final submission, evaluate this exact patch "
        f"on at least {limits['minimum_native_validation_episodes']} edited-policy episodes. Budgets are maxima, not required consumption.")
    prompt=prompt.replace('No execution is authorized by this draft prompt.',
        'This bounded practice-only session is now active. You have the listed kernel and forward interface; native agent tools remain disabled.')
    return prompt+'\nAVAILABLE PRACTICE IDS\n'+json.dumps(public_catalog,sort_keys=True)


def activate_calibration_prompt(draft, *, allow_json_forward=False):
    old='STATUS. Frozen preparation only; execution requires a separately authorized native-qualified launcher.'
    if draft.count(old)!=1:
        raise ValueError('unexpected calibration prompt status')
    prompt=draft.replace(old, 'STATUS. This bounded calibration session is active. Final validation requires model=both on at least two distinct cases with the current patch. Kernel:8GiB,300s/cell,10000 output characters. Whole-tensor-only rescaling is rejected. There is no sealed endpoint in this scope.')

    if allow_json_forward:
        prompt += '\nFORWARD FORMAT EXAMPLE (one block, no surrounding prose):\n```forward\n{"kind":"rollout","model":"both","case_ids":["episode_000","episode_001"],"capture_attention":false}\n```\nA json fence is also accepted ONLY for this same validated forward-request schema. It never executes Python. Case eligibility, budgets and final validation remain enforced.\n'
    return prompt



def run(contract_path,output):
    c=json.loads(Path(contract_path).read_text())
    if c.get('feedback_protocol') != 'complete_outcomes_v1':
        raise PermissionError('explicit new feedback protocol required')
    api = c.get('transport') == 'openai_responses'
    if not api:
        raise ValueError('new evidence runs require direct API; no subscription fallback')
    if c.get('status')!='authorized_frozen' or (not api and c.get('paid_cap_usd')!=0):
        raise ValueError('frozen local/subscription-only pilot contract required')
    if not api and any(os.environ.get(k) for k in ('OPENAI_API_KEY','OPENAI_BASE_URL')):
        raise ValueError('API key/base URL environment is not allowed for this subscription pilot')
    for planned in c.get('sessions',[]):
        episode_deadline(planned['limits'],planned['limits']['maximum_seconds'],1)
    if c.get('timing_qualification_root'):
        from .wsp_timing_qualification import require_timing
        require_timing(c['timing_qualification_root'],c['timing_qualification_sha256'],
                       max(s['limits'].get('maximum_episode_seconds',90) for s in c['sessions']))
    qualification=Path(c['qualification_root'])
    q=json.loads((qualification/'completion.json').read_text())
    if q['status']!='complete' or sha256_file(qualification/'completion.json')!=c['qualification_sha256']:
        raise ValueError('native qualification incomplete or changed')
    feedback=Path(c['feedback_qualification_root'])
    f=json.loads((feedback/'completion.json').read_text())
    if f['status']!='complete' or sha256_file(feedback/'completion.json')!=c['feedback_qualification_sha256']:
        raise ValueError('feedback qualification incomplete or changed')
    setup=Path(c['setup_root']);check(setup)
    if sha256_file(setup/'preparation_receipt.json')!=c['setup_receipt_sha256']:
        raise ValueError('setup changed')
    for path,digest in c['source_hashes'].items():
        if sha256_file(path)!=digest:
            raise ValueError('live pilot source changed')
    oracle_path=Path(c['oracle_completion'])
    oracle=json.loads(oracle_path.read_text())
    if (sha256_file(oracle_path)!=c['oracle_sha256'] or oracle.get('status')!='complete'
            or len(oracle.get('episodes',[]))!=4 or not all(r['all_arrays_exact'] for r in oracle['episodes'])):
        raise ValueError('native inverse qualification missing or changed')
    for path,digest in c['input_hashes'].items():
        if sha256_file(path)!=digest: raise ValueError('calibration input changed')
    output=Path(output);output.mkdir(parents=True,exist_ok=False,mode=0o700)
    atomic_json(output/'intent.json',c)
    profiles=json.loads((setup/'profiles_private.json').read_text())
    public=json.loads(Path(c['public_catalog']).read_text())
    catalog={k:v for k,v in json.loads((setup/'practice_catalog_private.json').read_text()).items() if k in public}
    registry=ExposureRegistry(json.loads(Path(c['exposure_registry']).read_text())['cases'])
    mapping={k:v.get('episode_id',k) for k,v in public.items()}
    setup_c=json.loads((setup/'SETUP_CONTRACT.json').read_text())
    receipts=json.loads(Path(c['control_receipts']).read_text())
    key=json.loads(Path(c['control_key']).read_text())
    api_budget=None
    if api:
        from .wsp_api import APIBudget
        if not os.environ.get('OPENAI_API_KEY') or os.environ.get('OPENAI_BASE_URL'):
            raise ValueError('API key required; custom endpoints forbidden')
        api_budget=APIBudget(output/'api_budget',cap_usd=c['paid_cap_usd'],
            max_calls=sum(s['limits']['max_llm_turns'] for s in c['sessions']),
            max_output_tokens=c['api_max_output_tokens'])
    start=time.monotonic();results=[]
    for planned in c['sessions']:
        if time.monotonic()-start>=c['maximum_seconds']:
            atomic_json(output/'budget_stop.json',dict(status='total_time_budget_exhausted',results=results))
            return results
        name=planned['session_id'];root=output/name;root.mkdir(mode=0o700)
        profile=profiles[planned['profile']].copy()
        control=planned.get('control_label')
        if control:
            row=receipts[control]
            if (key[control]['variant']!='unchanged' and not row['behavioral_fault_qualified']
                    and not planned.get('audit_nondegrading_change',False)):
                result=dict(session=name,status='skipped_unqualified_change',control=control)
                atomic_json(root/'skipped.json',result);results.append(result);continue
            if key[control]['identity']!=profile['identity']:
                raise ValueError('control profile mismatch')
            profile.update({k:row[k] for k in ('checkpoint','checkpoint_sha256')})
            prompt_path=Path(c['prompt_directory'])/f'{control}.txt'
        else:
            prompt_path=setup/f"{planned['profile']}_repair_prompt.txt"
        limits=planned['limits'];patch_limits=PatchLimits(**limits['patch_limits'])
        prompt=activate_calibration_prompt(prompt_path.read_text(),allow_json_forward=c.get('allow_json_forward') is True)
        prompt += '\nFEEDBACK PROTOCOL. Every completed rollout request returns all native outcomes, candidate identity, steps and trace references before optional details; paired requests include repair/regression totals. These practice summaries are not independent confirmation.\n'
        (root/'prompt.txt').write_text(prompt)
        driver_contract=dict(feedback_protocol='complete_outcomes_v1',status='authorized_frozen',execution_enabled=True,paid_cap_usd=c['paid_cap_usd'],
            transport='openai_responses' if api else 'codex_subscription',
            max_llm_turns=limits['max_llm_turns'],minimum_native_validation_episodes=limits['minimum_native_validation_episodes'],
            require_paired_native_validation=True,allow_json_forward=c.get('allow_json_forward') is True,
            prompt_sha256=sha256_file(root/'prompt.txt'),feedback_character_limit=10000)
        atomic_json(root/'contract.json',dict(planned=planned,prompt_sha256=driver_contract['prompt_sha256'],
            prepared_prompt_sha256=sha256_file(prompt_path),checkpoint_sha256=profile['checkpoint_sha256'],
            counting='all completed and failed attempts retained; no reruns, model fallback or scored retry'))
        session_start=time.monotonic()
        def remaining():
            value=min(c['maximum_seconds']-(time.monotonic()-start),
                      limits['maximum_seconds']-(time.monotonic()-session_start))
            if value<=0:
                raise TimeoutError('live pilot admission deadline exhausted; no retry')
            return value
        print(json.dumps(dict(session=name,status='starting',model='gpt-6-astra',effort='max')),flush=True)
        turn_count=[0]
        try:
            with PersistentKernel(Path(profile['checkpoint']),root/'kernel',python=Path(c['python']),
                    expected_sha256=profile['checkpoint_sha256'],editable=profile['editable'],limits=patch_limits,
                    code_runs=limits['kernel_code_runs'],cell_timeout=limits['cell_timeout_seconds'],memory_gib=8) as kernel:
                kernel.start()
                base_run=kernel.run
                def kernel_run(code):
                    kernel.timeout=min(limits['cell_timeout_seconds'],remaining())
                    try:
                        check_code(code)
                    except ValueError as exc:
                        if kernel.calls>=kernel.limit:
                            raise ValueError('kernel code-run budget exhausted')
                        kernel.calls+=1
                        refusal=dict(ok=False,error=f'protocol refusal: {exc}',code=code,
                            executed=False,note='Use torch, numpy and math; no arbitrary file access, model execution or gradients.')
                        atomic_json(root/'kernel_refusals'/f'{kernel.calls:04d}.json',refusal)
                        return refusal
                    result=base_run(code)
                    print(json.dumps(dict(session=name,event='kernel_result',ok=result.get('ok'))),flush=True)
                    return result
                kernel.run=kernel_run
                class Adapter:
                    def __call__(self,request):
                        print(json.dumps(dict(session=name,event='forward',kind=request['kind'],
                                              models=request['model'],cases=request['case_ids'])),flush=True)
                        units=len(request['case_ids'])*(2 if request['model']=='both' else 1)
                        backend=FeedbackBackend(checkpoint=profile['checkpoint'],checkpoint_sha256=profile['checkpoint_sha256'],
                            config=setup_c['config'],config_sha256=setup_c['config_sha256'],catalog=catalog,
                            output=root/'kernel/work/forward',editable=profile['editable'],limits=vars(patch_limits),
                            patch=kernel.submission,dataset=c['dataset'],dataset_sha256=c['dataset_sha256'],
                            maximum_episode_seconds=episode_deadline(limits,remaining(),units))
                        return backend(request)
                class PilotService(CalibrationService):
                    def dispatch(self,request_id,request):
                        try:
                            return super().dispatch(request_id,request)
                        except (ValueError,PermissionError) as exc:
                            if (self.directory/f'{request_id}.json').exists():
                                raise  # dispatched/ambiguous inference must never repeat
                            refusal=dict(ok=False,error=f'forward admission refused: {exc}',
                                         inference_dispatched=False)
                            atomic_json(root/'forward_refusals'/f'{request_id}.json',refusal)
                            return refusal
                service=PilotService(root/'forward_requests',registry=registry,episode_mapping=mapping,execution_enabled=True,case_catalog=catalog,
                    budgets=dict(snapshot=limits['snapshot_policy_predictions'],rollout=limits['practice_policy_episodes']),
                    backend=Adapter(),candidate_identity=lambda:patch_identity(kernel.submission) if kernel.submission else None)
                if api:
                    from .wsp_api import ResponsesTransport
                    transport=ResponsesTransport(api_budget,timeout=900)
                else:
                    transport=CodexTransport(Path(c['codex_home']),timeout=900)
                complete=transport.complete
                def guarded_complete(message,thread_id=None):
                    transport.timeout=min(900,remaining())
                    turn_count[0]+=1
                    atomic_json(output/'status.json',dict(session=name,stage='llm_turn',turn=turn_count[0],
                        seconds=time.monotonic()-start))
                    result=complete(message,thread_id)
                    print(json.dumps(dict(session=name,event='llm_returned',turn=turn_count[0],
                                          returncode=result['returncode'])),flush=True)
                    return result
                transport.complete=guarded_complete
                final=run_session(driver_contract,root/'session',prompt=prompt,kernel=kernel,service=service,transport=transport)
                (root/'final.txt').write_text(final)
                result=dict(session=name,status='submitted',control=control,profile=planned['profile'],
                    seconds=time.monotonic()-session_start,patch=str(kernel.submission),
                    patch_identity=patch_identity(kernel.submission))
        except Exception as exc:
            result=dict(session=name,status='stopped_no_retry',error=f'{type(exc).__name__}: {exc}',
                        seconds=time.monotonic()-session_start,control=control,profile=planned['profile'])
        atomic_json(root/'result.json',result);results.append(result)
        atomic_json(output/'results.json',results)
        print(json.dumps(result),flush=True)
        if result['status']=='stopped_no_retry' and any(marker in result.get('error','') for marker in
                ('API','CLI failed','kernel startup','incomplete, malformed, tool-using','model reroute','conversation identity')):
            atomic_json(output/'infrastructure_stop.json',dict(status='shared_infrastructure_stop',result=result,
                remaining_sessions_not_started=True))
            return results
    atomic_json(output/'completion.json',dict(status='bounded_pilot_finished',sessions=results,
        seconds=time.monotonic()-start,repair_or_confirmation_claim=False))
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.contract,args.output)
