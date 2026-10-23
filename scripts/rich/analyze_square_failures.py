"""Reconcile native phase labels and equal-prefix command comparisons; saved data only."""
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.square_failure import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID
ART=ROOT.parent/'artifacts/square_failure_audit';VIEWER=ROOT.parent/'artifacts/square_failure_viewer'
def read(path):return json.loads(Path(path).read_text())
def local_trace(method,episode):return ROOT.parent/'artifacts'/method['local_artifact']/'numeric'/method['local_key']/(episode+'.npz')
def local_video(method,episode):return ROOT.parent/'artifacts'/method['local_artifact']/'videos'/method['local_key']/(episode+'.mp4')

def action_analysis(manifest):
    cache={};method_stats={};paired=[]
    for m in manifest['methods']:
        values=[]
        for record in m['records']:
            path=local_trace(m,record['episode_id']);assert file_sha256(path)==record['trace_sha256']
            with np.load(path,allow_pickle=False) as t:actions=t['actions'].copy()
            assert len(actions)==record['steps'] and bool(np.isfinite(actions).all())
            cache[m['key'],record['episode_id']]=actions;values.append(action_changes(actions,m['execute']))
        method_stats[m['key']]={k:float(np.mean([r[k] for r in values if r[k] is not None])) if any(r[k] is not None for r in values) else None for k in values[0]}
    for m in manifest['methods']:
        if m['pass_number']!=120 or m['execute']==5:continue
        ref=f"{m['arm']}_p120_e5_s{m['flow_seed']}"
        for r in m['records']:
            a,b=cache[ref,r['episode_id']],cache[m['key'],r['episode_id']];n=min(100,len(a),len(b))
            x,y=action_changes(a,5,n),action_changes(b,m['execute'],n)
            paired.append(dict(candidate=m['key'],reference=ref,episode_id=r['episode_id'],steps=n,
                reference_metrics=x,candidate_metrics=y,translation_change_difference=y['translation_change_mean']-x['translation_change_mean']))
    cadence=[]
    for arm in ('vanilla','location'):
        for execute in (2,1):
            subset=[r for r in paired if r['candidate'].startswith(f'{arm}_p120_e{execute}_')]
            assert len(subset)==60
            means={part:{metric:float(np.mean([r[part][metric] for r in subset])) for metric in ('translation_change_mean','rotation_change_mean')}
                   for part in ('reference_metrics','candidate_metrics')}
            cadence.append(dict(arm=arm,execute=execute,paired_recordings=60,unique_starts=30,
                minimum_compared_steps=min(r['steps'] for r in subset),means=means,
                translation_change_increase_pct=100*(means['candidate_metrics']['translation_change_mean']/means['reference_metrics']['translation_change_mean']-1),
                rotation_change_increase_pct=100*(means['candidate_metrics']['rotation_change_mean']/means['reference_metrics']['rotation_change_mean']-1),
                recordings_with_increased_translation_change=sum(r['translation_change_difference']>0 for r in subset)))
    result=dict(status='passed',created_at=utc_now(),methods=method_stats,paired=paired,cadence=cadence,recordings=600,
        source_manifest_sha256=file_sha256(EV/'population.json'),units='Dimensionless executed control-command changes; not physical jerk',
        scope='Same per-pair prefix up to100 actions; per-recording means; two noise seeds reuse30 starts',causal_attribution=False)
    atomic_json(EV/'action_analysis.json',result);return result

def analyze():
    manifest=read(EV/'population.json');summary=read(EV/'summary.json');records=read(EV/'records.json')
    assert summary['status']=='passed' and summary['recordings']==len(records)==600 and summary['success_flags_exact']
    assert summary['records_sha256']==file_sha256(EV/'records.json') and summary['manifest_sha256']==file_sha256(EV/'population.json')
    assert read(EV/'render_gate.json')['status']=='passed'
    index={(r['method'],r['episode_id']):r for r in records};methods={m['key']:m for m in manifest['methods']}
    assert len(index)==600
    for method in methods.values():
        for source in method['records']:
            r=index[method['key'],source['episode_id']]
            assert r['success']==source['success'] and r['source_trace_sha256']==source['trace_sha256']
            assert r['source_checkpoint_sha256']==method['checkpoint_sha256'] and r['manifest_sha256']==file_sha256(EV/'population.json')
    counts={m:{cat:sum(r['method']==m and r['category']==cat for r in records) for cat in CATEGORIES} for m in methods}
    assert all(sum(v.values())==30 and v['success']==methods[k]['successes'] for k,v in counts.items())
    primary=[];first_seed=SEEDS[0]
    for seed in SEEDS:
        key=f'vanilla_p120_e5_s{seed}'
        for source in methods[key]['records']:
            if source['success']:continue
            ep=source['episode_id'];row=index[key,ep]
            preference=[f'vanilla_p120_e2_s{seed}',f'vanilla_p120_e1_s{seed}',f'location_p120_e5_s{seed}',
                f'vanilla_p90_e5_s{seed}',f'vanilla_p60_e5_s{seed}',f'location_p90_e5_s{seed}',
                f'location_p60_e5_s{seed}',f'location_p120_e2_s{seed}',f'location_p120_e1_s{seed}']
            winners=[m for m in preference if index[m,ep]['success']]
            other=f'vanilla_p120_e5_s{SEEDS[1] if seed==first_seed else first_seed}'
            peer=winners[0] if winners else other
            kind='same_start_seed_other_setting_success' if winners else 'same_start_other_seed_success' if index[other,ep]['success'] else 'same_start_other_seed_also_failed'
            primary.append(dict(method=key,episode_id=ep,flow_seed=seed,category=row['category'],peer=peer,peer_kind=kind,
                same_seed_successful_alternatives=len(winners),selection='All12 original-policy failures; peer preference fixed in analysis code; outcome-selected illustration'))
    assert len(primary)==12 and len({r['episode_id'] for r in primary})==10
    phase_counts={cat:sum(r['category']==cat for r in primary) for cat in CATEGORIES if cat!='success'}
    sensitive={str(cm):dict(Counter(index[r['method'],r['episode_id']]['category_sensitivity'][str(cm)] for r in primary)) for cm in (2,4,6)}
    persistent=[ep for ep in manifest['episode_ids'] if not any(index[m,ep]['success'] for m in methods)]
    changes=[]
    for key,m in methods.items():
        ref=f"{m['arm']}_p120_e5_s{m['flow_seed']}"
        if key==ref:continue
        lost=[index[key,ep] for ep in manifest['episode_ids'] if index[ref,ep]['success'] and not index[key,ep]['success']]
        gained=[index[ref,ep] for ep in manifest['episode_ids'] if index[key,ep]['success'] and not index[ref,ep]['success']]
        changes.append(dict(candidate=key,reference=ref,lost=len(lost),gained=len(gained),net=len(gained)-len(lost),
            lost_failure_categories=dict(Counter(r['category'] for r in lost)),gained_reference_failure_categories=dict(Counter(r['category'] for r in gained))))
    actions=action_analysis(manifest)
    placement=[]
    for c in primary:
        if c['category']!='raised_near_peg_unfinished':continue
        r=index[c['method'],c['episode_id']]
        path=ART/'features'/c['method']/(c['episode_id']+'.npz')
        assert file_sha256(path)==r['feature_sha256']
        with np.load(path,allow_pickle=False) as f:
            near=f['near_xy'];z=f['nut_xyz'][:,2]
            placement.append(dict(method=c['method'],episode_id=c['episode_id'],near_steps=int(near.sum()),
                minimum_nut_z_while_near_m=float(z[near].min()),native_height_threshold_m=.87,
                minimum_height_excess_while_near_cm=float((z[near].min()-.87)*100),final_nut_z_m=float(z[-1]),
                ever_on_peg=bool(f['flags'][:,1].any()),minimum_tilt_while_near_deg=float(f['tilt_deg'][near].min()),
                maximum_tilt_while_near_deg=float(f['tilt_deg'][near].max()),feature_sha256=r['feature_sha256'],source_feature_path=r['feature_path']))
    atomic_json(EV/'placement_detail.json',dict(status='passed',rows=placement,definition='Saved nut-root height during native3cm-per-axis XY proximity; height limit0.82+0.05m, not verified physical insertion',no_new_rollouts=True,test_access=False))
    result=dict(status='passed',created_at=utc_now(),recordings=600,unique_starts=30,primary_failed_recordings=12,
        primary_failed_unique_starts=10,primary_phase_counts=phase_counts,primary_cases=primary,method_counts=counts,
        primary_lift_threshold_sensitivity=sensitive,persistent_failed_starts=persistent,paired_changes=changes,
        same_seed_alternative_recovers=sum(r['same_seed_successful_alternatives']>0 for r in primary),
        native_states_checked=summary['native_states_checked'],cadence_command_diagnostics=actions['cadence'],placement_detail=placement,
        source_hashes={n:file_sha256(EV/n) for n in ('population.json','summary.json','records.json','render_gate.json','runtime.json','action_analysis.json','placement_detail.json')},
        interpretation='Observed stages and command differences; not proof of a training mechanism or causal root cause',
        no_new_rollouts=True,no_training=True,test_access=False)
    atomic_json(EV/'analysis.json',result);return result

if __name__=='__main__':
    x=analyze();print(json.dumps(dict(status=x['status'],baseline=x['primary_phase_counts'],persistent=x['persistent_failed_starts'])))
