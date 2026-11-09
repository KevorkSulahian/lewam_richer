"""Terminal calibration readback, using saved records only."""
import json
from pathlib import Path
from .checkpoints import sha256_file


def build(run, output):
    run,output=Path(run),Path(output)
    if not any((run/n).exists() for n in ('completion.json','infrastructure_stop.json','budget_stop.json')):
        raise ValueError('terminal receipt required')
    contract=json.loads((run/'intent.json').read_text());rows=[]
    identities=json.loads(Path(contract['control_key']).read_text())
    for planned in contract['sessions']:
        root=run/planned['session_id'];result_path=root/'result.json'
        if not result_path.exists():
            rows.append(dict(session=planned['session_id'],status='not_started',launches=0,audited_turns=0));continue
        result=json.loads(result_path.read_text())
        turns=list((root/'session').glob('turn_*'))
        requests=[json.loads(p.read_text()) for p in (root/'forward_requests').glob('*.json')]
        row=dict(session=planned['session_id'],profile=planned['profile'],condition=identities[planned['control_label']]['variant'],
            status=result['status'],error=result.get('error'),launches=sum((p/'intent.json').exists() for p in turns),
            audited_turns=sum((p/'audit.json').exists() for p in turns),
            snapshot_units=sum(r.get('units',0) for r in requests if r.get('kind')=='snapshot'),
            episode_units=sum(r.get('units',0) for r in requests if r.get('kind')=='rollout'),
            delivered_native_episodes=0,delivered_simulator_actions=0,final_pairs=[])
        for r in requests:
            if r.get('kind')=='rollout' and r.get('status')=='complete':
                for case,models in r['result'].items():
                    row['delivered_native_episodes']+=len(models)
                    row['delivered_simulator_actions']+=sum(m['steps'] for m in models.values())
                    if r.get('candidate_sha256')==result.get('patch_identity') and {'original','edited'} <= models.keys():
                        a,b=models['original'],models['edited']
                        row['final_pairs'].append(dict(case=case,source_success=a['native_success'],edited_success=b['native_success'],repaired=not a['native_success'] and b['native_success'],regressed=a['native_success'] and not b['native_success']))
        if result.get('patch'):
            manifest=json.loads((Path(result['patch'])/'manifest.json').read_text());row['final_patch_stats']=manifest['stats']
        rows.append(row)
    summary=dict(sessions=rows,launches=sum(r['launches'] for r in rows),audited_turns=sum(r['audited_turns'] for r in rows),
        snapshot_units=sum(r.get('snapshot_units',0) for r in rows),episode_units=sum(r.get('episode_units',0) for r in rows),
        delivered_native_episodes=sum(r.get('delivered_native_episodes',0) for r in rows),
        interpretation='exposed calibration; delivery counts exclude any partial/failed batch artifacts; no natural-repair or generalization claim',
        source_hashes_verified=all(sha256_file(p)==v for p,v in contract['source_hashes'].items()),
        input_hashes_verified=all(sha256_file(p)==v for p,v in contract['input_hashes'].items()),llm_calls_for_reporting=0)
    output.mkdir(parents=True,exist_ok=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Blinded calibration results','',summary['interpretation'],'',
        '| Session | Source | Condition | Status | Turns launched/audited | Final changed entries |',
        '|---|---|---|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['session']} | {r.get('profile','—')} | {r.get('condition','—')} | {r['status']} | {r['launches']}/{r['audited_turns']} | {r.get('final_patch_stats',{}).get('changed_parameters','—')} |")
    lines+=['',f"Total: {summary['launches']} launches, {summary['audited_turns']} audited turns, {summary['snapshot_units']} snapshot units, {summary['episode_units']} charged episode units.",'','Detailed final-patch pairs, failures and counts: [summary](summary.json).']
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return summary


if __name__=='__main__':
    import sys
    print(json.dumps(build(sys.argv[1],sys.argv[2]),indent=2))
