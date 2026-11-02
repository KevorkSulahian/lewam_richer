"""Independently verify archived predictions/normalization and publish completed diagnostic."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
BASE=ROOT/'experiments/rich_supervision/research_v2';RUN=ROOT.parent/'artifacts/research_v2/teacher_gap_execution_v1'
from lewam.rich_supervision.provenance import file_sha256 as sha

def main():
    result=json.loads((RUN/'results.json').read_text());selection=json.loads((RUN/'selection.json').read_text());metadata=json.loads((RUN/'metadata.json').read_text())
    assert result['status']=='complete' and result['contract_sha256']==sha(BASE/'TEACHER_GAP_CONTRACT.json')
    assert selection['evaluation_scored'] is False
    assert (RUN/'selection.json').stat().st_mtime_ns < (RUN/'evaluation_predictions.npz').stat().st_mtime_ns
    split=json.loads((BASE/'teacher_observability_results/next_diagnostic_split.json').read_text())
    for row in metadata:assert row['episode'] in split[row['partition']]
    eps=np.array([r['episode'] for r in metadata]);parts=np.array([r['partition'] for r in metadata]);ev=parts=='evaluation';fit=parts=='fit';dev=parts=='development'
    with np.load(RUN/'features.npz',allow_pickle=False) as z:features={k:z[k] for k in z.files}
    with np.load(RUN/'evaluation_predictions.npz',allow_pickle=False) as z:pred={k:z[k] for k in z.files}
    with np.load(RUN/'readout_parameters.npz',allow_pickle=False) as z:params={k:z[k] for k in z.files}
    np.testing.assert_array_equal(pred['target'],features['target'][ev]);np.testing.assert_array_equal(pred['episodes'],eps[ev])
    verified={}
    for arm in ('short','long','observable','physical','memory','both','persistence'):
        e=((pred[arm]-pred['target'])**2).mean(1)
        per={ep:float(e[pred['episodes']==ep].mean()) for ep in sorted(set(pred['episodes']))}
        mean=float(np.mean(list(per.values())));assert abs(mean-result['scores'][arm])<1e-12
        verified[arm]=per
        if arm=='persistence':continue
        obs=arm if arm in ('short','long') else selection['observable_winner']
        x=np.concatenate([features[obs],features['physical'] if arm in ('physical','both') else np.zeros_like(features['physical']),features['memory'] if arm in ('memory','both') else np.zeros_like(features['memory'])],axis=1)
        fitmean=np.mean([x[fit&(eps==ep)].mean(0) for ep in sorted(set(eps[fit]))],axis=0)
        np.testing.assert_allclose(params[arm+'_mean'],fitmean,rtol=1e-10,atol=1e-10)
        expected=((x[ev]-params[arm+'_mean'])/params[arm+'_scale'])@params[arm+'_coef']+params[arm+'_target_mean']
        np.testing.assert_allclose(expected,pred[arm],rtol=1e-12,atol=1e-12)
        dp=((x[dev]-params[arm+'_mean'])/params[arm+'_scale'])@params[arm+'_coef']+params[arm+'_target_mean']
        errs=((dp-features['target'][dev])**2).mean(1)
        dm=np.mean([errs[eps[dev]==ep].mean() for ep in sorted(set(eps[dev]))])
        assert abs(dm-selection['selected'][arm]['development_episode_mse'])<1e-10
        best=min(selection['candidates'][arm],key=lambda r:(r['development_episode_mse'],r['alpha']))
        assert best==selection['selected'][arm]
    np.testing.assert_array_equal(pred['persistence'],features['persistence'][ev])
    hashes={name:sha(RUN/name) for name in ('features.npz','metadata.json','selection.json','evaluation_predictions.npz','readout_parameters.npz','results.json','extraction.json')}
    audit=dict(passed=True,all7scores_recomputed=True,all6readouts_reconstructed=True,selected_development_scores_recomputed=True,fit_only_normalization_verified=True,selection_saved_before_evaluation=True,input_target_rows=len(metadata),evaluation_rows=int(ev.sum()),episodes={k:len(set(eps[parts==k])) for k in ('fit','development','evaluation')},files=hashes)
    dest=BASE/'teacher_gap_results';dest.mkdir(exist_ok=False)
    for name,value in [('summary',result),('selection',selection),('validation',audit)]:(dest/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    rows=['# Offline teacher-information diagnostic — complete','','**No privileged-information arm passed the fixed improvement screen.** Longer observable history beats the short-history ridge, but previous-action persistence has the lowest error. This is action readout accuracy, not robot task success.','','| Input / baseline | Evaluation episode-mean standardized action MSE |','|---|---:|']
    labels={'short':'Two-frame keypoint coordinates','long':'Current +8past frames,8past executed commands','physical':'Long observable +privileged physical state','memory':'Long observable +pre-action teacher memory','both':'Long observable +both privileged blocks','persistence':'Previous executed action (persistence)'}
    for arm,label in labels.items():rows.append(f"| {label} | {result['scores'][arm]:.4f} |")
    rows+=['','Lower is better. One error per episode is computed first, then averaged equally across9evaluation episodes. Both0.5313and0.4710are worse than persistence0.2896; do not report the memory arm as the best available predictor.','','| Comparison (positive =lower error) | Absolute reduction | Relative reduction | Paired95% episode interval | Pass |','|---|---:|---:|---:|---|']
    for name,v in result['comparisons'].items():rows.append(f"| {name.replace('_',' ')} | {v['absolute_reduction']:+.4f} | {100*v['relative_reduction']:+.1f}% | [{v['interval'][0]:+.4f},{v['interval'][1]:+.4f}] | {'Yes' if v['screen_passed'] else 'No'} |")
    rows+=['','## What this resolves','',
        'The memory arm improves the learned observable baseline by11.3%on the point estimate, but its absolute-reduction interval crosses zero. Memory beyond physical state likewise fails:10.3%point reduction, interval crossing zero. Physical state worsens this selected linear readout both with and without memory. That does not establish that physical information is intrinsically harmful: finite data, linear expressiveness, feature scaling and regularization can make a larger input set generalize worse.',
        '',
        'Long observable history reduces error75.5%relative to the short ridge. It adds both past images and executed commands, so this does not isolate a visual-history effect. Persistence still wins on the point estimate; this diagnostic does not establish a need for a larger/recurrent policy or overturn the earlier negative action-history policy pilot.',
        '',
        'The declared privileged-block screen compares against the development-selected learned observable baseline. Persistence is an additional causal observable control and is stronger here; no privileged-information improvement should be claimed against that control.',
        '',
        '## Method and coverage','',
        'All5208pairs from45original-FIT episodes were used in the frozen27/9/9episode diagnostic split:3781fit,584development and843evaluation rows. This failed collection was never used for policy training. The records were already explored before split creation, so this is not fresh confirmation and does not touch the original sealed audit.',
        '',
        'Native64keypoint expected coordinates per image were extracted from the frozen source in eval mode, not unpooled keypoint maps. Short input uses t−1,t; long input t−8…t plus commands t−8…t−1. Both use649observable slots with masks. State adds44current simulator values excluding clock; before-action memory adds63phase/timer/target/missing-mask values. All ridge arms have756slots; unused blocks are zero. No current/future executed command, post-state, success-after-action or teacher-memory-after-action is a feature.',
        '',
        'Normalizers and ridge fits use equal mass per fit episode. The objective is weighted mean squared error plus alpha times squared coefficient norm, with an unpenalized intercept. Penalties{0.01,1,100}were selected solely on development episode error:100for short,0.01for every other learned arm. Long was selected before evaluation. All candidate development results and final predictions are saved. Coefficient selection is not repeated after evaluation.',
        '',
        'Every evaluation phase and grasp/lift bin occurs in fit, but coverage shifts strongly: fit carry195rows versus evaluation294; secure-lift124versus6. Some evaluation episodes have only3or6teacher records. This increases sensitivity despite episode weighting. Release/retreat have no recorded before-action examples. Per-dimension errors, phase/bin scores, every episode and coverage counts are retained in the machine-readable report.',
        '',
        'Intervals use10000paired episode bootstrap replicates, seed20261102, and only9evaluation episodes. They are exploratory, conditional and unadjusted for multiple contrasts; no independence assumption is made for action rows. More expressive readouts, better visual features or unseen controller regimes remain untested.',
        '',
        '## Integrity and decision','',
        f"Extraction completed in{result['extraction_seconds']:.2f}s; readouts/selection/scoring in{result['readout_seconds']:.2f}s. Encoder weights/buffers were unchanged. No policy optimizer updates, simulator actions, new collection or paid jobs. Saved predictions, fitted normalizers, chosen development scores and all7evaluation scores were independently reconstructed. Raw inputs match the prior artifact manifest.",
        '',
        '**Close this linear oracle diagnostic without another penalty/feature sweep.** It does not identify a reliable incremental memory/state explanation for the negative policy results. Proceed with the submission package; do not launch larger models or train on the failed collection based on this result. A future research proposal would need a separate justification and contract, not a favorable re-analysis of these9episodes.',
        '',
        '[Contract](TEACHER_GAP_CONTRACT.json) · [Scores, per-episode and strata](teacher_gap_results/summary.json) · [All development candidates](teacher_gap_results/selection.json) · [Independent verification](teacher_gap_results/validation.json). Full arrays/parameters/predictions: workspace artifacts/research_v2/teacher_gap_execution_v1.']
    (BASE/'TEACHER_GAP_REPORT.md').write_text('\n'.join(rows)+'\n')
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
