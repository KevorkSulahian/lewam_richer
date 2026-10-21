"""Independent numeric/video readback, paired comparisons and replica reconciliation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID,LOCATION_RUN,RECOVERY_RUN,FLOW_SEEDS,ARMS,fit_labels,canonical_fit_label,pipeline_stages
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.coverage import episode_seed
from lewam.rich_supervision.replay import validate_execution_masks
from lewam.rich_supervision.baseline import episode_successes
from scripts.rich.analyze_coverage import paired
from scripts.rich.report_improvements import frame_count


def main():
    import modal
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;bulk=ROOT.parent/'artifacts/preservation'/RUN_ID
    volume=modal.Volume.from_name('lewam-rich-supervision-storage');remote=f'/results/rich_supervision/modal/{RUN_ID}'
    controller=json.loads((ev/'controller_summary.json').read_text());assert controller['status'] in ('passed','coverage_gate_failed'),f'Unexpected incomplete pipeline: {controller}'
    audit=json.loads((ev/'audit/summary.json').read_text());assert audit['status']=='passed'
    import xml.etree.ElementTree as ET
    suites=ET.parse(ev/'study_tests.xml').getroot().findall('testsuite');counts={k:sum(int(s.attrib[k]) for s in suites) for k in ('tests','failures','errors','skipped')}
    assert counts['tests']>=13 and counts['failures']==counts['errors']==counts['skipped']==0
    for snapshot in ev.glob('*_source'):
        manifest=json.loads((snapshot/'source_manifest.json').read_text())
        for name,digest in manifest['files'].items():assert file_sha256(snapshot/'source'/name)==digest
    runtime=json.loads((ev/'study_source/source_manifest.json').read_text())['files']
    registry=json.loads((ev/'checkpoints.json').read_text());entries=registry['candidates']
    expected=fit_labels() if controller['status']=='passed' else fit_labels()[:2];assert set(entries)==set(expected)
    def retrieve(path,target,digest):
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.write_bytes(b''.join(volume.read_file(path)))
        assert file_sha256(target)==digest
        return target
    for label,entry in entries.items():
        regime,arm,seed_part=label.split('_');seed=int(seed_part[1:]);check=json.loads((ev/f'verification_{regime}_s{seed}.json').read_text())
        assert check['status']=='passed' and check['every_action_and_window_exact']
        assert check['outcomes'][arm]['checkpoint_sha256']==entry['sha256']
        assert entry['anchor_weight']==5. and entry['fit_seed']==seed and entry['passes']==10
        assert entry['coverage']['minimum_exposure']==entry['coverage']['maximum_exposure']==10
        assert entry['source_sha256']==runtime['scripts/rich/train_recovery_location.py']
        history=json.loads((ev/'fits'/label/'history.json').read_text());assert [r['pass_number'] for r in history]==list(range(11))
        retrieve(f"/checkpoints/{entry['policy']}/lewam_best.pt",bulk/'checkpoints'/f'{label}.pt',entry['sha256'])
        if regime=='preserve':
            old=ROOT/'experiments/rich_supervision/evidence/modal'/LOCATION_RUN/'recovery_location'/arm
            previous=json.loads((old/'summary.json').read_text())
            for field in ('order_hashes','config_sha256','initial_head_state_sha256','trainable_names','coverage','updates'):assert entry[field]==previous[field]
            initial=json.loads((old/'history.json').read_text())[0]
            for partition in ('train','validation'):
                for field,value in initial[partition].items():assert abs(history[0][partition][field]-value)<1e-6

    specs=[]
    for seed in FLOW_SEEDS:
        specs.append((f'frozen_n{seed}',RECOVERY_RUN,'self_recovery_fit',f'frozen_{seed}','frozen',seed))
        for arm in ARMS:specs.append((f'previous_{arm}_s7_n{seed}',LOCATION_RUN,'recovery_location',f'{arm}_{seed}','previous',seed))
    for label in expected:
        for seed in FLOW_SEEDS:specs.append((f'{label}_n{seed}',RUN_ID,'',f'{label}_n{seed}',label,seed))
    outcomes={};traces={};draws={};videos={};methods=[]
    for key,source_run,stage,label,fit,seed in specs:
        local=ROOT/'experiments/rich_supervision/evidence/modal'/source_run
        if stage:local/=stage
        folder=local/'evaluations'/label;outcome=json.loads((folder/'outcome.json').read_text())
        assert outcome['status']=='passed' and outcome['episodes']==30 and not outcome['test_evaluated']
        if source_run==RUN_ID:
            assert outcome['checkpoint_sha256']==entries[fit]['sha256'] and outcome['source_sha256']['sidecar']==runtime['scripts/rich/evaluate_preservation.py']
        result=list((folder/'native_output').rglob('*_results.txt'));assert len(result)==1
        assert episode_successes(result[0].read_text(),expected_count=30)==outcome['episode_successes']
        remote_stage=f'/results/rich_supervision/modal/{source_run}'+('/'+stage if stage else '')
        path=retrieve(f'{remote_stage}/evaluations/{label}/traces.npz',bulk/key/'traces.npz',outcome['trace_sha256'])
        allow=json.loads((folder/'allowlist.json').read_text())
        with np.load(path) as trace:
            mask=trace['execution_masks'];validate_execution_masks(mask,trace['terminated'],trace['truncated'],[r['budget'] for r in allow])
            assert np.isfinite(trace['actions'][mask]).all() and np.array_equal(trace['terminated'].any(0),outcome['episode_successes'])
            traces[key]=dict(executed_steps=mask.sum(0).tolist(),trace_sha256=outcome['trace_sha256'])
        noise=retrieve(f'{remote_stage}/evaluations/{label}/noise_trace.json',bulk/key/'noise_trace.json',outcome['noise_trace_sha256'])
        counters=[0]*30;events={}
        for row in json.loads(noise.read_text()):
            for index,noise_seed,digest in zip(row['environments'],row['seeds'],row['noise_sha256']):
                count=counters[index];assert noise_seed==episode_seed(outcome['episode_ids'][index],seed,count)
                events[(index,count)]=(noise_seed,digest);counters[index]+=1
        draws[key]=events;outcomes[key]=outcome;assert len(outcome['videos'])==30
        methods.append(dict(key=key,fit_label=fit,flow_seed=seed,reused=source_run!=RUN_ID,successes=outcome['successes']))
        for name,row in outcome['videos'].items():videos[f'{key}/{name}']=dict(remote=f"{outcome['video_dir'].removeprefix('/vol/lewam')}/{name}",local=str(bulk/key/name),sha256=row['sha256'])
    def video(pair):
        key,row=pair;assert frame_count(retrieve(row['remote'],Path(row['local']),row['sha256']))>1;return key,row
    with ThreadPoolExecutor(4) as pool:videos=dict(pool.map(video,videos.items()))
    pairs={};matched={}
    for method in methods:
        if method['fit_label']=='frozen':continue
        key=method['key'];seed=method['flow_seed'];base_key=f'frozen_n{seed}';base=outcomes[base_key];candidate=outcomes[key]
        for field in ('initial','allowlist_sha256','episode_ids','constructor_seeds','process_seed','split_sha256'):assert candidate[field]==base[field]
        for field in ('policy','native_evaluator','task_definition'):assert candidate['source_sha256'][field]==base['source_sha256'][field]
        common=set(draws[key])&set(draws[base_key]);assert len(common)>=30 and all(draws[key][event]==draws[base_key][event] for event in common)
        pairs[key]=paired(base['episode_successes'],candidate['episode_successes']);matched[key]=dict(common_draws=len(common),noise_bytes_exact=True)
    within={};anchor_effect={};data_effect={}
    for label in expected:
        regime,arm,seed_part=label.split('_');fit_seed=int(seed_part[1:])
        for noise in FLOW_SEEDS:
            key=f'{label}_n{noise}'
            if arm=='combined':within[f'{regime}_s{fit_seed}_n{noise}']=paired(outcomes[f'{regime}_recovery_s{fit_seed}_n{noise}']['episode_successes'],outcomes[key]['episode_successes'])
            if regime=='preserve':anchor_effect[f'{arm}_n{noise}']=paired(outcomes[f'previous_{arm}_s7_n{noise}']['episode_successes'],outcomes[key]['episode_successes'])
            elif fit_seed==7:data_effect[f'{arm}_n{noise}']=paired(outcomes[f'preserve_{arm}_s7_n{noise}']['episode_successes'],outcomes[key]['episode_successes'])
    if 'expanded_combined_s7' in entries:
        for seed in (0,1,7):
            a,b=(entries[f'expanded_{arm}_s{seed}'] for arm in ARMS);assert a['order_hashes']==b['order_hashes']
        assert len({tuple(entries[f'expanded_recovery_s{s}']['order_hashes']) for s in (0,1,7)})==3
    # Verify all source videos and hashes independently of the CPU source checker.
    source_videos={};source=ev/'source_verification.json'
    if source.exists():
        verification=json.loads(source.read_text());assert verification['status'] in ('passed','coverage_gate_failed')
        for row in verification['records']:
            if row['episode_id'] not in {r['episode_id'] for r in json.loads((ev/'audit/collection_plan.json').read_text())}:continue
            shard=row['index']//20;name=row['label']+'.mp4';remote_path=f'{remote}/sources/shard{shard}/{name}'
            local=retrieve(remote_path,bulk/'sources'/name,row['video_sha256']);assert frame_count(local)>1
            source_videos[row['label']]=dict(local=str(local),remote=remote_path,sha256=row['video_sha256'],record=row)
        assert len(source_videos)==160
    costs=[json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in ev.glob('compute_*.json')]
    atomic_json(ev/'comparison.json',dict(status='passed',controller_status=controller['status'],outcomes=outcomes,methods=methods,pairs_vs_frozen=pairs,
        combined_vs_recovery=within,anchor_effect=anchor_effect,data_effect_seed7=data_effect,matched_noise=matched,traces=traces,videos=videos,source_videos=source_videos,
        fit_entries=entries,new_native_rollouts=len(expected)*60,reused_native_rollouts=180,unique_validation_starts=30,test_evaluated=False,
        resource_proxy_usd_not_invoice=sum(costs),analyzer_sha256=file_sha256(Path(__file__))))
    print(json.dumps(dict(status='passed',controller_status=controller['status'],scores={k:r['successes'] for k,r in outcomes.items()})),flush=True)


if __name__=='__main__':main()
