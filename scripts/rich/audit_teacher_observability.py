"""Saved FIT artifacts only: teacher memory, coverage and descriptive visual neighbors."""
import hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256 as sha
from lewam.rich_supervision.paired_corrections import array_digest
BASE=ROOT/'experiments/rich_supervision/research_v2'
ART=ROOT.parent/'artifacts/research_v2'

def main():
    out=ART/'teacher_observability_audit_v1';out.mkdir(exist_ok=False)
    receipt=BASE/'paired_collection_full_results/summary.json';saved=json.loads(receipt.read_text())
    split=json.loads((ART/'information_cache_output_v1/split.json').read_text());fit=set(split['partitions']['fit'])
    assert fit.isdisjoint(split['partitions']['development']) and fit.isdisjoint(split['partitions']['audit'])
    cfg=json.loads((ART/'information_cache_inputs_v1/lewam_config.json').read_text());assert cfg['history_len']==2 and cfg['history_stride']==1
    std=np.array(cfg['action_std']);records=[];samples=[];features=[];hashes={};episodes=[];phase=Counter();physical=Counter();fields=Counter();keys=defaultdict(list)
    for item in saved['details']:
        ep=item['episode'];assert ep in fit
        run=ART/('paired_collection_full_v1' if ep in ('demo_118','demo_120') else 'paired_collection_full_v2');case=run/ep
        rows=json.loads((case/'paired_rows.json').read_text());history=json.loads((case/'state_history.json').read_text())
        for name in ('paired_rows.json','state_history.json','trace.npz'):
            p=case/name;h=sha(p);assert h==saved['files'][str(p)],p;hashes[str(p.relative_to(ROOT.parent))]=h
        if not rows:
            episodes.append(dict(episode=ep,paired_steps=0));continue
        chosen=set(np.linspace(0,len(rows)-1,min(16,len(rows)),dtype=int).tolist())
        with np.load(case/'trace.npz',allow_pickle=False) as z:
            pixels=z['pixels'];actions=z['actions'];states=z['states'];post=z['post_states']
            assert len(history)==len(actions)
            for i,row in enumerate(rows):
                t=row['trajectory_step'];assert t>=1 and row['episode_id']==ep and row['observation_id']==f'{ep}:{t}'
                assert row['teacher_executed'] and not row['student_executed'] and not row['observed_student_failure']
                np.testing.assert_array_equal(np.array(row['teacher_action'],np.float32),actions[t])
                assert row['image_sha256']==array_digest(pixels[t]) and row['state_sha256']==array_digest(states[t]) and row['post_state_sha256']==array_digest(post[t])
                before=row['teacher_memory_before'];after=row['teacher_memory_after'];fields.update(before.keys());ph=before['phase'];phase[ph]+=1
                h=history[t];state_bin='ungrasped' if not h['grasp'] else ('grasped_raised' if h['height_above_settled']>=.04 else 'grasped_low');physical[state_bin]+=1
                frames=pixels[t-1:t+1,11:213,11:213]
                digest=hashlib.sha256(frames.tobytes()).hexdigest()
                r=dict(episode=ep,step=t,phase_before=ph,phase_after=after['phase'],physical_bin=state_bin,history_sha256=digest,success_before=bool(h['success']),success_after=bool(row['native_success_after']),teacher_student_mse=float(np.mean(((np.array(row['teacher_action'])-row['student_action'])/std)**2)),action=(actions[t]/std).tolist())
                keys[digest].append(len(records));records.append(r)
                if i in chosen:
                    # Fixed coarse pixel proxy; this is not the native encoder or perceptual equivalence.
                    feature=pixels[t-1:t+1,12:212,12:212].reshape(2,10,20,10,20,3).mean((2,4)).reshape(-1)/255.
                    features.append(feature);samples.append(r)
        episodes.append(dict(episode=ep,paired_steps=len(rows),phases=sorted({r['teacher_memory_before']['phase'] for r in rows})))
    assert len(records)==5208 and len(episodes)==64
    f=np.array(features);dist=np.maximum(0,np.mean(f*f,axis=1)[:,None]+np.mean(f*f,axis=1)[None,:]-2*f@f.T/f.shape[1])
    eps=np.array([r['episode'] for r in samples]);bins=np.array([r['physical_bin'] for r in samples]);phases=np.array([r['phase_before'] for r in samples]);actions=np.array([r['action'] for r in samples])
    pairs=[]
    for i,row in enumerate(samples):
        eligible=(eps!=eps[i])&(bins==bins[i])
        if not eligible.any():continue
        choices=np.where(eligible)[0];j=int(choices[np.argmin(dist[i,choices])])
        pairs.append(dict(episode=row['episode'],step=row['step'],neighbor_episode=samples[j]['episode'],neighbor_step=samples[j]['step'],physical_bin=row['physical_bin'],phase_before=row['phase_before'],neighbor_phase_before=samples[j]['phase_before'],different_phase=bool(phases[i]!=phases[j]),pixel_mse=float(dist[i,j]),action_mse=float(np.mean((actions[i]-actions[j])**2))))
    duplicate_groups=[ids for ids in keys.values() if len(ids)>1]
    conflicting=[]
    for ids in duplicate_groups:
        aa=np.array([records[i]['action'] for i in ids])
        if np.max(np.abs(aa-aa[0]))>1e-6:conflicting.append(ids)
    def stats(values):
        v=np.array(values);return dict(n=len(v),median=float(np.median(v)) if len(v) else None,q25=float(np.quantile(v,.25)) if len(v) else None,q75=float(np.quantile(v,.75)) if len(v) else None)
    result=dict(paired_records=len(records),episodes=64,paired_episodes=sum(e['paired_steps']>0 for e in episodes),phase_counts=dict(phase),physical_counts=dict(physical),teacher_memory_fields=dict(fields),phase_changes_within_action=sum(r['phase_before']!=r['phase_after'] for r in records),success_before_actions=sum(r['success_before'] for r in records),terminal_success_actions=sum(r['success_after'] and not r['success_before'] for r in records),exact_two_frame_duplicate_groups=len(duplicate_groups),exact_two_frame_duplicate_excess=sum(len(g)-1 for g in duplicate_groups),exact_duplicate_action_disagreement_groups=len(conflicting),sample_rows=len(samples),neighbor_rows=len(pairs),neighbor_different_phase=sum(r['different_phase'] for r in pairs),neighbor_groups={label:dict(pixel=stats([r['pixel_mse'] for r in pairs if r['different_phase']==different]),action=stats([r['action_mse'] for r in pairs if r['different_phase']==different])) for label,different in [('same_phase',False),('different_phase',True)]},teacher_student_disagreement=stats([r['teacher_student_mse'] for r in records]),source_hashes=hashes,collection_gate_passed=False,policy_training=False,paid_jobs=0,limitations=['FIT only; failed paired collection, not the113trace correction-training corpus','Nearest neighbors use fixed coarse pixels and matched grasp/lift bins; not identical observations or causal contrasts','Teacher/student differences are counterfactual disagreements, not observed student failures','Phase and memory before action are privileged; after-action phase not used to select neighbors'])
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(out/'neighbor_pairs.json').write_text(json.dumps(pairs,indent=2)+'\n');(out/'records.json').write_text(json.dumps(records,indent=2)+'\n');(out/'episodes.json').write_text(json.dumps(episodes,indent=2)+'\n')
    dest=BASE/'teacher_observability_results';dest.mkdir(exist_ok=False)
    for name in ('summary.json','neighbor_pairs.json','episodes.json'):(dest/name).write_bytes((out/name).read_bytes())
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_hashes','teacher_memory_fields')},indent=2))
if __name__=='__main__':main()
