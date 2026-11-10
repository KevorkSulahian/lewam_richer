"""Read terminal diagnosis receipts; never issue API or native requests."""
import importlib.util
import json
from pathlib import Path
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('diagnosis_scoring',here/'diagnosis.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
c1=json.loads((here/'DIAGNOSIS_CONTRACT.json').read_text())
c2=json.loads((here/'DIAGNOSIS_CONTINUATION_CONTRACT.json').read_text())
roots=[Path(c['output']) for c in (c1,c2)]
keys=json.loads(Path(json.loads((here/'diagnosis_preparation_receipt.json').read_text())['private_key']).read_text())
for root in roots:
    if not ((root/'completion.json').exists() or (root/'failure.json').exists()):
        raise ValueError('audit segment is still running; no terminal report')
rows=[];budgets=[];forward=[];pins={};native=[];requests=[];partials=[];truncated=[];patches={};pairs={}
for version,c,root in zip(['v1','v2'],[c1,c2],roots):
    pins[version]=all(sha256_file(p)==h for p,h in c['hashes'].items())
    if not pins[version]:raise ValueError('frozen input/source changed')
    budgets.append(json.loads((root/'api_budget/budget.json').read_text()))
    for p in (root/'api_budget').glob('call_*/request.json'):
        request=json.loads(p.read_text())
        if request['model']!='gpt-6-astra' or request['reasoning']['effort']!='max':
            raise ValueError('editor model/effort changed')
        requests.append(str(p))
    for p in root.glob('network_*/kernel/work/forward/**/outcome.json'):
        outcome=json.loads(p.read_text());trace=p.parent/'trace.npz'
        if sha256_file(trace)!=outcome['trace_sha256']:raise ValueError('native trace changed')
        native.append(outcome)
    partials.extend(str(p) for p in root.glob('network_*/kernel/work/forward/**/partial_trace.npz'))
    for session in c['sessions']:
        folder=root/session['id']
        if not folder.exists():continue
        row=dict(id=session['id'],version=version,source=keys[session['id']]['source'],
            injected=keys[session['id']]['injected'],turns=len(list(folder.glob('turn_*/intent.json'))),
            completed_responses=len(list(folder.glob('turn_*/raw.json'))),status='incomplete',
            diagnosis=None,score=None)
        if (folder/'diagnosis.json').exists():
            answer=json.loads((folder/'diagnosis.json').read_text())
            row.update(status='diagnosed',diagnosis=answer,score=module.score_answer(answer,keys[session['id']]),
                       diagnosis_sha256=sha256_file(folder/'diagnosis.json'))
        rows.append(row)
        kernel_results=[]
        for p in sorted(folder.glob('turn_*/result.json')):
            data=json.loads(p.read_text())
            if 'stats' in data:kernel_results.append(data)
        if kernel_results:
            last=kernel_results[-1]
            patches[session['id']]=last['stats']
            from weight_space_repair.wsp_store import WeightStore,PatchLimits
            store=WeightStore(Path(session['checkpoint']),expected_sha256=c['hashes'][session['checkpoint']],
                editable=c['editable'],limits=PatchLimits(**c['patch_limits']))
            actual=store.import_patch(folder/'kernel/work'/last['submission'])
            if actual['changed_parameters']!=last['stats']['changed_parameters']:
                raise ValueError('final diagnostic patch differs from receipt')
        for p in folder.glob('turn_*/prompt.txt'):
            try:data=json.loads(p.read_text())
            except ValueError:continue
            if isinstance(data,dict) and 'excerpt' in data:
                truncated.append(dict(session=session['id'],turn=p.parent.name,characters=len(data['excerpt'])))
        for p in (folder/'forward_requests').glob('*.json'):
            record=json.loads(p.read_text());forward.append(dict(session=session['id'],**record))
            if record['kind']=='rollout' and record['request']['model']=='both' and record['status']=='complete':
                pair_rows=[]
                for case,models in record['result'].items():
                    pair_rows.append(dict(case=case,original=bool(models['original']['native_success']),
                        edited=bool(models['edited']['native_success'])))
                pairs[session['id']]=pair_rows
expected={s['id'] for s in c1['sessions']}
for identity in sorted(expected-{r['id'] for r in rows}):
    rows.append(dict(id=identity,status='never_started',source=keys[identity]['source'],
                     injected=keys[identity]['injected'],diagnosis=None,score=None,turns=0,completed_responses=0))
if len({r['id'] for r in rows})!=len(rows):raise ValueError('audit was repeated')
rows.sort(key=lambda r:r['id'])
summary=dict(status='terminal',rows=rows,api_calls=sum(b['calls'] for b in budgets),
    conservative_charged_usd=sum(b['conservative_charged_usd'] for b in budgets),
    aggregate_cap_usd=100,budget_ambiguity=any(b['failed'] for b in budgets),
    native_episode_units=sum(r['units'] for r in forward if r['kind']=='rollout'),
    snapshot_units=sum(r['units'] for r in forward if r['kind']=='snapshot'),
    forward_requests=len(forward),failed_forward_requests=sum(r['status']!='complete' for r in forward),
    subscription_calls=0,repair_claim=False,source_input_pins_verified=pins,
    completed_native_episodes=len(native),completed_native_actions=sum(o['steps'] for o in native),
    partial_native_traces=partials,strict_model_effort_requests=len(requests),
    truncated_feedback=truncated,last_diagnostic_patch_statistics=patches,paired_practice_outcomes=pairs)
if summary['conservative_charged_usd']>100.00000001:raise ValueError('aggregate cap exceeded')
atomic_json(here/'diagnosis_results.json',summary)
text=['# Diagnosis-only audits — terminal results','',
      'This condition measures anomaly localization and abstention, not successful weight repair.', '',
      '| Audit | Source | Injected change | Condition | Result | Top-1 localization |',
      '|---|---|---|---|---|---|']
for r in rows:
    text.append('| '+ ' | '.join([r['id'],r['source'],'+1 x-bias' if r['injected'] else 'unchanged',
        r.get('version','—'),r['diagnosis']['assessment'] if r['diagnosis'] else r['status'],
        str(r['score']['top1_localized']) if r['score'] and r['injected'] else '—'])+' |')
text += ['',f"{summary['api_calls']} direct-API calls; {summary['native_episode_units']} charged native episode-policy units; "
          f"{summary['snapshot_units']} snapshot-policy units. Conservative accounting: ${summary['conservative_charged_usd']:.4f} "
          'against the approved $100 aggregate ceiling; not an invoice. No subscription calls.', '',
          '## Complete practice outcomes and feedback limitation','',
          'The original injected audit zeroed the suspected bias and evaluated four paired practice cases. '
          'Raw outcomes show **1/4 original versus 2/4 edited: two repairs, one regression, one persistent failure**. '
          'Cases000 and003 were repaired;001 regressed;002 remained failed. The editor later removed all edits. '
          'These are exposed practice cases, with no independent evaluation or retained repair.', '',
          'The full rollout result exceeded the10,000-character feedback cap. The next prompt contained a '
          'truncated JSON excerpt, ending during episode002; episode003 was omitted. The final LLM answer '
          'therefore mentioned only the first repair/regression pair and explicitly noted incomplete summaries. '
          'The saved full result supports the complete count above. read_result exposes NPZ arrays, not the '
          'omitted JSON outcome summary, so it was not an adequate substitute for complete compact feedback.', '',
          'This is an observability/interface limitation, not evidence that the omitted case would have changed '
          'the editor’s final decision. Future protocols should always include every requested case’s native '
          'outcome, pairing and candidate identity before optional detailed samples. Preserve this run’s actual '
          'feedback and do not retroactively score it as full-feedback evaluation. A prospective formatter '
          'was tested offline on this exact batch: all four cases fit in2,210characters. '
          '[Offline replay](feedback_replay.json) preserves candidate identity and outcomes; '
          'integration into a future frozen driver remains pending. No extra API/native call was made.', '',
          '## Execution conditions and failures','',
          'The first rich injected audit stopped after two completed responses: it attempted forbidden `__doc__` '
          'inspection. No final diagnosis or native episode occurred in that audit. Its initial weight scan noticed '
          'the injected coordinate, but that observation is not scored as a valid final answer. It was not retried.', '',
          'Only the three untouched audits continued. V2 added explicit public-function documentation and counted '
          'pre-execution kernel refusal feedback; sandbox restrictions were unchanged. Each stopped or completed '
          'audit remains attached to its actual condition. Versions are not identical-prompt replications.', '',
          '## Interpretation limits','',
          'Report valid diagnoses, incomplete attempts and never-started sessions separately. A healthy alarm is '
          'relative to the injected-change task; unchanged checkpoints may still have natural limitations. '
          'The rich +1 perturbation did not pass the earlier multiplicity-adjusted behavioral qualification, '
          'and this diagnosis condition does not change that finding. One session per source/condition cannot '
          'establish reliable accuracy, supervision effects or robust fault recovery.', '',
          'Correctly identifying an unusually large scalar is compatible with a simple statistical anomaly '
          'heuristic. It is not by itself evidence of a discovered causal circuit. Any diagnostic edits and '
          'practice outcomes remain exploratory; no final repair is retained or independently evaluated here.', '',
          '## Final responses','']
for r in rows:
    text += [f"### {r['id']} — {r['source']}",'']
    if r['diagnosis']:
        text += ['```json',json.dumps(r['diagnosis'],indent=2),'```','']
    else:text += ['No valid structured final diagnosis. Preserve the stopped attempt.','']
text += ['## Evidence','', '[Machine-readable results](diagnosis_results.json). '
         '[Original authorization](diagnosis_authorization.json); '
         '[remaining-scope authorization](diagnosis_continuation_authorization.json).', '',
         'Raw records: workspace `artifacts/research_v2/three_stage_diagnosis_20261110_v1/` '
         'and `three_stage_diagnosis_20261110_v2/`. Each segment preserves its API usage, full responses, '
         'code/forward receipts and source archive. No retries or new runs follow automatically.','']
(here/'DIAGNOSIS_RESULTS.md').write_text('\n'.join(text))
print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
