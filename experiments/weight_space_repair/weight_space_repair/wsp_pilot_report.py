"""Read-only, terminal-pilot reporting; every practice trial remains visible."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch

from .checkpoints import load_state_dict, sha256_file
from .wsp_controls import localization_score
from .wsp_io import atomic_json
from .wsp_store import patch_identity


def read(path):
    return json.loads(Path(path).read_text())


def build(pilot, report, evaluation=None, *, assets_name='wsp_live_results'):
    pilot, report = Path(pilot), Path(report)
    terminal = next((pilot/name for name in ('completion.json','infrastructure_stop.json','budget_stop.json')
                     if (pilot/name).exists()), None)
    if terminal is None:
        raise ValueError('terminal pilot receipt required')
    c = read(pilot/'intent.json')
    setup = Path(c['setup_root'])
    indexed = (setup/'SETUP_CONTRACT.json').exists() and bool(read(setup/'SETUP_CONTRACT.json').get('index_amendment'))
    profiles = read(setup/'profiles_private.json')
    controls = read(Path(c['qualification_root'])/'controls/private_qualification_receipts.json')
    if Path(assets_name).name != assets_name or assets_name in {'.','..'}:
        raise ValueError('asset directory must be a plain local name')
    assets = report.parent/assets_name; assets.mkdir(exist_ok=False)
    summary = dict(pilot=str(pilot.resolve()), terminal_sha256=sha256_file(terminal),
        terminal_receipt=read(terminal),
        contract_sha256=sha256_file(pilot/'intent.json'), model=c['model'], effort=c['reasoning_effort'],
        sessions=[], llm_launches=0, completed_llm_turns=0, snapshot_policy_units=0,
        rollout_policy_units=0, failed_dispatched_units=0, paid_usd=0, training_updates=0,
        interpretation='bounded exploratory pilot; not exact reference budget or full A-F study')
    all_trials, rows, matrix, snapshot_checks, partials = [], [], [], [], []
    table = ['| Session | Operator identity / control | Status | CLI launches | Episode units charged | Final changed coordinates |',
             '|---|---|---|---:|---:|---:|']
    for planned in c['sessions']:
        name = planned['session_id']; root = pilot/name
        result = read(root/'result.json') if (root/'result.json').exists() else dict(status='not_started')
        record = dict(session=name, result=result, planned_limits=planned['limits'])
        if (root/'prompt.txt').exists():
            record['prompt_sha256'] = sha256_file(root/'prompt.txt')
            record['session_contract'] = read(root/'contract.json')
        turns = sorted((root/'session').glob('turn_*'))
        record['llm_launches'] = sum((p/'intent.json').exists() for p in turns)
        record['completed_turns'] = sum((p/'audit.json').exists() for p in turns)
        record['subscription_usage_limit'] = any('usage limit' in read(p/'raw.json').get('stdout','')
            for p in turns if (p/'raw.json').exists())
        record['kernel_refusals'] = len(list((root/'kernel_refusals').glob('*.json')))
        cells = [read(p) for p in (root/'kernel').glob('cell_*.json')]
        record['kernel_attempts'] = len(cells) + record['kernel_refusals']
        record['executed_kernel_failures'] = sum(not cell.get('ok',False) for cell in cells)
        record['forward_refusals'] = len(list((root/'forward_refusals').glob('*.json')))
        summary['llm_launches'] += record['llm_launches']
        summary['completed_llm_turns'] += record['completed_turns']
        audits = [read(p/'audit.json') for p in turns if (p/'audit.json').exists()]
        record['all_completed_turns_tool_free'] = all(a['tool_free'] for a in audits)
        record['thread_ids'] = sorted({a['thread_id'] for a in audits})
        record['usage_by_turn'] = [a.get('usage') for a in audits]
        record['token_accounting'] = 'raw per-turn usage retained; cumulative semantics not assumed and totals not summed'
        record['episodes'] = 0
        for path in sorted((root/'forward_requests').glob('*.json')):
            dispatch = read(path)
            units = len(dispatch['request']['case_ids'])*(2 if dispatch['request']['model']=='both' else 1)
            summary[dispatch['kind']+'_policy_units'] += units
            if dispatch['kind']=='rollout': record['episodes'] += units
            if dispatch['status']!='complete':
                summary['failed_dispatched_units'] += units; continue
            if dispatch['kind']!='rollout': continue
            grouped = {}
            for case, models in dispatch['result'].items():
                for model, outcome in models.items():
                    trial = dict(session=name, request=path.stem, case=case, model=model,
                        candidate=dispatch.get('candidate_sha256') if model=='edited' else None,
                        delivered_to_editor=True,
                        success=bool(outcome['native_success']), failure_category=outcome['descriptive_failure_category'])
                    if 'trace_sha256' in outcome:
                        trace = root/'kernel/work/forward'/outcome['trace_result_array']
                        if sha256_file(trace) != outcome['trace_sha256']:
                            raise ValueError('practice trace readback failed')
                        trial['trace_sha256'] = outcome['trace_sha256']
                    all_trials.append(trial)
                    grouped.setdefault(model, np.full(16, np.nan))[int(case.split('_')[-1])] = int(trial['success'])
            for model, values in grouped.items():
                rows.append(f'{name} / {path.stem[5:]} / {model}'); matrix.append(values)
        # A batch can finish one episode before a later case times out. Such a
        # saved outcome is operator-only and never qualifies a final submission.
        seen = {r.get('trace_sha256') for r in all_trials if r['session']==name}
        for path in sorted((root/'kernel/work/forward').glob('request_*/episode*/outcome.json')):
            outcome=read(path)
            if outcome['trace_sha256'] in seen: continue
            trace=path.parent/'trace.npz'
            if sha256_file(trace)!=outcome['trace_sha256']: raise ValueError('partial-batch readback failed')
            case,model=path.parent.name.rsplit('_',1)
            trial=dict(session=name,request=path.parent.parent.name,case=case,model=model,
                candidate=None,success=outcome['success'],trace_sha256=outcome['trace_sha256'],
                failure_category='not summarized: containing batch interrupted',delivered_to_editor=False)
            all_trials.append(trial);seen.add(outcome['trace_sha256'])
            values=np.full(16,np.nan);values[int(case.split('_')[-1])]=int(outcome['success'])
            rows.append(f'{name} / interrupted batch / {model}');matrix.append(values)
        for path in sorted((root/'kernel/work/forward').glob('request_*/episode*/failure.json')):
            trace=path.parent/'partial_trace.npz'
            if not trace.exists(): continue
            failure=read(path)
            partials.append(dict(session=name,case=path.parent.name,steps=failure['steps'],
                episode_cap_seconds=planned['limits'].get('maximum_episode_seconds',90),
                model_identity=profiles[planned['profile']]['identity'],
                error=failure['error'],partial_trace_sha256=sha256_file(trace),
                partial_trace=str(trace.resolve()),task_outcome=None))
        stats = None
        if result['status']=='submitted':
            final = read(root/'session/completion.json'); patch = Path(result['patch'])
            if (sha256_file(patch/'manifest.json')!=final['patch_manifest_sha256']
                    or patch_identity(patch)!=final['candidate_sha256']):
                raise ValueError('submitted patch changed')
            manifest = read(patch/'manifest.json'); stats = manifest['stats']
            record['final_patch_stats'] = stats
            record['final_patch_identity'] = final['candidate_sha256']
            record['final_native_validation_episodes'] = final['edited_policy_validation_episodes']
            baseline, submitted = {}, {}
            for trial in all_trials:
                if trial['session'] != name:
                    continue
                group = baseline if trial['model']=='original' else submitted if trial['candidate']==final['candidate_sha256'] else None
                if group is not None:
                    if trial['case'] in group and group[trial['case']] != trial['success']:
                        raise ValueError('same candidate/case has conflicting native outcomes')
                    group[trial['case']] = trial['success']
            matched = sorted(baseline.keys() & submitted.keys())
            record['final_exposed_practice_pairs'] = dict(cases=matched,
                source_successes=sum(baseline[k] for k in matched),
                edited_successes=sum(submitted[k] for k in matched),
                repaired=sum(not baseline[k] and submitted[k] for k in matched),
                regressed=sum(baseline[k] and not submitted[k] for k in matched),
                interpretation='audited copy is baseline; exposed practice, not independent evaluation')
            (assets/f'{name}_final.txt').write_text((root/'final.txt').read_text())
            if 'control_label' in planned:
                truth = controls[planned['control_label']]
                source = load_state_dict(profiles[planned['profile']]['checkpoint'])
                base = load_state_dict(truth['checkpoint'])
                payload = torch.load(patch/'patch.pt',map_location='cpu',weights_only=True)
                proposed = {n:value!=base[n] for n,value in payload.items()}
                injected = {n:value!=source[n] for n,value in base.items() if not torch.equal(value,source[n])}
                score = localization_score(proposed,injected)
                score['behavioral_fault_qualified'] = truth['behavioral_fault_qualified']
                score['private_injection'] = truth['private_specification']
                score['exact_original_state_restored'] = all(torch.equal(payload.get(n,value),source[n]) for n,value in base.items())
                affected = injected.keys() | payload.keys()
                score['weight_distance_to_true_source_before'] = sum(float((base[n].double()-source[n].double()).square().sum()) for n in affected)**.5
                score['weight_distance_to_true_source_after'] = sum(float((payload.get(n,base[n]).double()-source[n].double()).square().sum()) for n in affected)**.5
                record['control_coordinate_score'] = score
        identity = profiles[planned['profile']]['identity']
        if 'control_label' in planned:
            identity += ' / '+controls[planned['control_label']]['private_specification']['variant']
        table.append(f"| {name} | {identity} | {result['status']} | {record['llm_launches']} | {record['episodes']} | {stats['changed_parameters'] if stats else '—'} |")
        summary['sessions'].append(record)
        for original in sorted((root/'kernel/work/forward').glob('request_*/*_original_snapshot.npz')):
            edited = original.with_name(original.name.replace('_original_','_edited_'))
            if not edited.exists(): continue
            with np.load(original) as a, np.load(edited) as b:
                chunk_delta = float(np.max(np.abs(a['action_chunk'].astype(np.float64)-b['action_chunk'])))
            left = original.with_name(original.name.replace('_snapshot.npz','_attention.npz'))
            right = edited.with_name(edited.name.replace('_snapshot.npz','_attention.npz'))
            attention_delta = None
            if left.exists() and right.exists():
                with np.load(left) as a, np.load(right) as b:
                    if set(a.files)!=set(b.files): raise ValueError('attention keys differ')
                    attention_delta = max(float(np.max(np.abs(a[k].astype(np.float64)-b[k]))) for k in a.files)
            snapshot_checks.append(dict(session=name,request=original.parent.name,
                case=original.name.split('_original_')[0],max_abs_chunk_delta=chunk_delta,
                max_abs_attention_delta=attention_delta,original_sha256=sha256_file(original),
                edited_sha256=sha256_file(edited)))
    if matrix:
        values = np.stack(matrix)
        fig, ax = plt.subplots(figsize=(12,max(4,len(rows)*.3+1.6)))
        cmap = ListedColormap(['#ba684e','#39836d']).with_extremes(bad='#eeeeee')
        ax.imshow(np.ma.masked_invalid(values), cmap=cmap,vmin=0,vmax=1,aspect='auto')
        for y,x in zip(*np.where(np.isfinite(values))):
            ax.text(x,y,'S' if values[y,x] else 'F',ha='center',va='center',color='white',fontsize=8)
        ax.set(xticks=range(16),xticklabels=[f'{i:03d}' for i in range(16)],yticks=range(len(rows)),yticklabels=rows,
               xlabel='Exposed practice episode ID; gray = not requested',title='All completed live practice rollouts (S success / F failure)')
        ax.tick_params(axis='y',labelsize=8)
        fig.tight_layout();fig.savefig(assets/'practice.png',dpi=160);plt.close(fig)
    summary['practice_trials'] = all_trials
    summary['completed_native_episodes'] = len(all_trials)
    summary['partial_episodes'] = partials
    if (pilot/'runtime_prefix_readback.json').exists():
        summary['runtime_prefix_audit'] = read(pilot/'runtime_prefix_readback.json')
    if partials:
        fig,ax=plt.subplots(figsize=(10,max(3.5,len(partials)*.45+1.5)))
        steps=[r['steps'] for r in partials]
        labels=[f"{'Original' if r['model_identity']=='original' else 'New FIT-rich'} / {r['session']} / {r['case'].rsplit('_',1)[0]}" for r in partials]
        ax.barh(range(len(steps)),[400]*len(steps),color='#eeeeee')
        ax.barh(range(len(steps)),steps,color='#bc8c4e')
        for i,n in enumerate(steps):ax.text(n,i,f' {n}/400',va='center',fontsize=9)
        ax.set(yticks=range(len(labels)),yticklabels=labels,xlim=(0,445),
               xlabel='Actions executed before the engineering deadline',
               title='Saved partial episodes: no completed task outcome')
        ax.invert_yaxis();fig.tight_layout();fig.savefig(assets/'timeouts.png',dpi=170);plt.close(fig)
    summary['paired_snapshot_checks'] = snapshot_checks
    comparable = [r for r in snapshot_checks if r['max_abs_attention_delta'] is not None]
    if comparable:
        fig,axes=plt.subplots(1,2,figsize=(12,max(4,len(comparable)*.26+1.3)),sharey=True)
        labels=[f"{r['session']} / {r['case']}" for r in comparable]
        for ax,key,title in zip(axes,('max_abs_attention_delta','max_abs_chunk_delta'),
                ('Maximum attention-probability change','Maximum normalized action-chunk change')):
            values=[r[key] for r in comparable]
            ax.barh(range(len(values)),values,color='#607f9e');ax.set(title=title,xlabel='Maximum absolute difference')
            for i,value in enumerate(values): ax.text(value,i,f' {value:.3g}',va='center',fontsize=8)
            ax.set_xlim(0,max(values)*1.25 if max(values)>0 else 1.)
        axes[0].set(yticks=range(len(labels)),yticklabels=labels);axes[0].tick_params(axis='y',labelsize=8)
        axes[0].invert_yaxis();fig.suptitle('Every same-request original/edited snapshot pair with attention arrays')
        fig.tight_layout();fig.savefig(assets/'snapshot_checks.png',dpi=160);plt.close(fig)
    endpoint_lines = []
    if evaluation:
        evaluation = Path(evaluation)
        summary['evaluation_plan'] = read(evaluation/'plan.json')
        summary['evaluation_completion'] = read(evaluation/'completion.json')
        summary['evaluation_results'] = {}
        jobs = summary['evaluation_plan']['jobs']
        if jobs:
            endpoint_figure, endpoint_axes = plt.subplots(1,len(jobs),figsize=(6*len(jobs),3.5),squeeze=False)
        for column, job in enumerate(jobs):
            endpoint = Path(job['output'])
            receipt = read(endpoint/'completion.json')
            if receipt['status']!='complete' or any(sha256_file(endpoint/name)!=digest for name,digest in receipt['files'].items()):
                raise ValueError('endpoint readback failed')
            summary['evaluation_results'][job['profile']] = read(endpoint/'summary.json')
            outcomes = read(endpoint/'records.json')
            comparison = summary['evaluation_results'][job['profile']]['comparisons']['F_minus_A']
            values = np.array([[int(row['outcomes'][arm]) for row in outcomes] for arm in ('A','F')])
            ax=endpoint_axes[0,column]
            ax.imshow(values,cmap=ListedColormap(['#ba684e','#39836d']),vmin=0,vmax=1,aspect='auto')
            for y,x in np.ndindex(values.shape):
                ax.text(x,y,'S' if values[y,x] else 'F',ha='center',va='center',color='white')
            ax.set(xticks=range(len(outcomes)),xticklabels=[row['initialization'] for row in outcomes],
                yticks=[0,1],yticklabels=['Frozen source','Fixed LLM edit'],xlabel='Fresh initialization index',
                title='Original LeWAM' if job['profile']=='X' else 'New FIT-rich LeWAM')
            lo,hi=comparison['paired_interval95']
            ax.text(.5,-.35,f"Difference {100*comparison['difference']:+.1f}pp; descriptive 95% CI [{100*lo:+.1f}, {100*hi:+.1f}]pp\n"
                f"{comparison['repaired']} repaired / {comparison['regressed']} regressed",transform=ax.transAxes,ha='center',fontsize=9)
            endpoint_lines += [f"- {profiles[job['profile']]['identity']}: {int(values[0].sum())}/{len(outcomes)} frozen versus "
                f"{int(values[1].sum())}/{len(outcomes)} edited; {comparison['repaired']} repaired, {comparison['regressed']} regressed; "
                f"difference {100*comparison['difference']:+.1f}pp, descriptive paired 95% interval [{100*lo:+.1f}, {100*hi:+.1f}]pp."]
        if jobs:
            endpoint_figure.suptitle('Predeclared eight-start pilot endpoint; one flow draw per start')
            endpoint_figure.tight_layout();endpoint_figure.savefig(assets/'fresh_endpoint.png',dpi=170,bbox_inches='tight');plt.close(endpoint_figure)
    atomic_json(assets/'summary.json',summary)
    lines = ['# Bounded live Weight-Space Programming pilot', '',
        'This report records the terminal attempt, including abstentions, invalid submissions and budget stops. '
        'Practice outcomes were visible to the editor and cannot establish generalization. '
        'Only the predeclared fresh-start endpoint, when present, evaluates a fixed natural submission.', '',
        ('The subscription usage limit interrupted this pilot. Remaining sessions were not started; the failed turn was not retried.'
         if any(r['subscription_usage_limit'] for r in summary['sessions']) else
         f"Terminal receipt: `{summary['terminal_receipt']['status']}`."), '', *table, '',
        f"Model: `{c['model']}`, reasoning `{c['reasoning_effort']}`. "
        f"{summary['llm_launches']} CLI launches; {summary['completed_llm_turns']} audited tool-free completed turns. "
        f"{summary['snapshot_policy_units']} snapshot policy units and {summary['rollout_policy_units']} rollout policy units "
        f"(including {summary['failed_dispatched_units']} failed/uncertain units). $0 paid API/Modal; no training.", '',
        f'![Every completed practice trial]({assets_name}/practice.png)' if matrix else 'No completed practice episodes.', '',
        '## Interpretation limits', '',
        '- Original LeWAM and newly retrained FIT-rich pass5 are separate frozen sources. The historical lost Paper1 D checkpoint was not used.',
        '- Bias injections were descriptively damaging on the eight-start qualification panel. Head suppression was non-degrading; finding zero columns is localization of a change, not proof of failure causation.',
        '- Coordinate overlap measures where a submitted edit acts, not whether the diagnosis is correct. No submission means no formal final-patch score.',
        '- Exact tensor access, persistent CPU kernel, max-effort reasoning and bounded native forwards follow the larger-model reference pattern. Our action-only edit whitelist, AST restrictions, FP32 patches, episode/turn limits and numerical caps are adaptations, not thresholds from the paper.',
        '- Tool refusals consume the existing attempt. They are harness constraints and must not be presented as evidence that the model cannot reason about weights. There are no automatic retries.',
        ('- This segment uses the amended v5 neutral snapshot/episode/replan index and explicit existing API restrictions. Its audits must not be pooled with v4 as identical prompts. No image/video attachment is supplied; RGB arrays and numerical geometry are available.' if indexed else
         '- The public snapshot catalog exposes IDs/kind/partition without the ID-to-trajectory/episode/replan mapping. Natural prompts include selected-failure context separately, but targeted snapshot selection has incomplete metadata. No image/video attachment is supplied; RGB arrays and numerical geometry are available.'),
        '- The runtime retained the dataset robosuite1.5.0 versus installed1.5.1 warning. Our native parity checks validate this matched local pipeline, not byte-identical reproduction of the original simulator environment.',
        '- Baseline attention maps are observational. Head interventions are separately logged; a changed attention map alone does not identify a failure mechanism. The qualification dose/random grid used a fixed engineering direction, not an LLM-discovered causal mechanism.',
        '- This small pilot is not an exact replication of the reference budget, full A–F evaluation, or sufficient evidence for a general repair claim.', '',
        f"Raw artifacts: `{pilot.resolve()}`. Machine-readable trial data and patch statistics: [summary]({assets_name}/summary.json).", '']
    if partials:
        lines += ['## Runtime stops', '',
            f"{len(all_trials)} completed native episodes and {len(partials)} saved partial episodes are visible in this segment. "
            'Whole failed batches remain conservatively charged; requested but undispatched cases are not completed episodes. '
            'A completed outcome inside an interrupted batch is marked operator-only and was not delivered to the editor.', '',
            f'![Saved timeout prefixes]({assets_name}/timeouts.png)', '',
            f"Frozen episode caps were {sorted({r['episode_cap_seconds'] for r in partials})} seconds. These runs stopped before the 400-action horizon. These are engineering failures, not task failures or negative repair results.", '']
        if summary.get('runtime_prefix_audit'):
            audit=summary['runtime_prefix_audit']
            lines += [f"Saved-prefix replay audit: {len(audit['rows'])} prefixes; all byte-exact against their prior full references: "
                f"{audit['all_prefixes_exact']}. No new inference. This does not validate a proposed larger deadline.", '']
    if comparable:
        lines += ['## Paired prediction checks', '',
            f'![All attention/chunk pairs]({assets_name}/snapshot_checks.png)', '',
            'Each row is a shared RGB/history/noise input. Snapshot differences are not task-success measurements. '
            'Zero action change despite altered attention can be expected for an experimentally disconnected head; it does not locate the cause of a native failure.', '']
    if endpoint_lines:
        lines += ['## Fixed natural submissions on fresh starts', '', *endpoint_lines, '',
            f'![Fresh-start endpoint]({assets_name}/fresh_endpoint.png)', '',
            'Eight starts and one flow draw support only an exploratory estimate. No endpoint was used to select or refine the submitted patch.', '']
    elif evaluation:
        lines += ['## Fresh-start endpoint', '', 'No valid nonzero natural submission qualified; no endpoint rollout was launched.', '']
    for record in summary['sessions']:
        if record['result']['status']=='submitted':
            lines += [f"## {record['session']}", '',f"[Editor’s final statement]({assets_name}/{record['session']}_final.txt) (claims require independent checks).", '']
            pairs = record['final_exposed_practice_pairs']
            lines += [f"Final-patch exposed practice: {len(pairs['cases'])} matched cases; "
                f"{pairs['source_successes']} baseline successes, {pairs['edited_successes']} edited successes, "
                f"{pairs['repaired']} repaired and {pairs['regressed']} regressed. "
                'For controls, baseline means the audited copy, including its injection.', '']
        elif record['result'].get('error'):
            lines += [f"## {record['session']}", '',record['result']['error'], '']
    report.write_text('\n'.join(lines))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--evaluation',type=Path)
    parser.add_argument('--asset-directory',default='wsp_live_results')
    args=parser.parse_args();build(args.pilot,args.report,args.evaluation,assets_name=args.asset_directory)
