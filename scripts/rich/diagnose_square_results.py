"""Offline diagnosis of completed Square fits. Never loads a model or submits ML.

Use the repository Python for --stage analyze (h5py), and the installed Modal SDK
Python for --stage render (Matplotlib). All inputs are existing retained artifacts.
"""
from pathlib import Path
import argparse
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.square import RUN_ID,DATASET_SHA256
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now

EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID
OUT=EV/'diagnosis';ART=ROOT.parent/'artifacts/square'
ARMS=('vanilla','location');SEEDS=(70007,170007)


def read(path):return json.loads(path.read_text())


def analyze():
    import h5py
    comparison=read(EV/'comparison.json');assert comparison['status']=='passed'
    sources={str((EV/'comparison.json').relative_to(ROOT)):file_sha256(EV/'comparison.json')}
    learning={};histories={}
    for arm in ARMS:
        path=EV/'fits'/arm/'history.json';history=read(path);histories[arm]=history
        sources[str(path.relative_to(ROOT))]=file_sha256(path)
        assert len(history)==120 and [r['pass_number'] for r in history]==list(range(1,121))
        assert all(r['training_rows']==17180 and r['validation_rows']==4390 and r['updates']==269*r['pass_number'] for r in history)
        assert all(np.isfinite(list(r[p].values())).all() for r in history for p in ('training','validation'))
        best=min(history,key=lambda r:r['validation']['act']);final=history[-1]
        learning[arm]=dict(first=history[0],final=final,offline_action_minimum=dict(pass_number=best['pass_number'],loss=best['validation']['act']),
            final_validation_action_above_minimum_pct=100*(final['validation']['act']/best['validation']['act']-1),
            training_action_reduction_since_pass1_pct=100*(1-final['training']['act']/history[0]['training']['act']),
            windows={f'{lo}_{hi}':{p:float(np.mean([r[p]['act'] for r in history[lo-1:hi]])) for p in ('training','validation')}
                     for lo,hi in ((16,30),(51,65),(106,120))})
    source=ART/'source/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    traces={};motion={};paired={};summary={}
    with h5py.File(source,'r') as h:
        for seed in SEEDS:
            for arm in ARMS:
                key=f'{arm}_test_{seed}';outcome=comparison['outcomes'][key]
                assert outcome['episodes']==len(outcome['records'])==50
                counts=dict(success=0,failed_never_raised_4cm=0,failed_raised_never_near_peg_xy=0,failed_raised_and_near_peg_xy=0)
                motion[key]={}
                for record in outcome['records']:
                    episode=record['episode_id'];group=h['data'][episode];xml=group.attrs['model_file']
                    tree=ET.fromstring(xml);nq=nv=0;offset=None
                    for joint in tree.findall('.//worldbody//joint'):
                        kind=joint.attrib.get('type','hinge')
                        if joint.attrib.get('name')=='SquareNut_joint0':
                            assert kind=='free';offset=1+nq
                        nq+={'free':7,'ball':4}.get(kind,1);nv+={'free':6,'ball':3}.get(kind,1)
                    assert offset==10 and nq==23 and nv==21
                    peg=next(b for b in tree.findall('./worldbody/body') if b.attrib.get('name')=='peg1')
                    peg_pos=np.fromstring(peg.attrib['pos'],sep=' ');assert peg_pos.shape==(3,)
                    path=ART/'numeric'/key/(episode+'.npz');digest=file_sha256(path)
                    assert digest==record['trace_sha256'];traces[str(path)]=digest
                    with np.load(path) as trace:
                        assert trace['states'].shape==(record['steps'],1+nq+nv)
                        assert bool(trace['success'].any())==record['success']
                        assert np.allclose(trace['states'][0,offset:offset+3],group['states'][0,offset:offset+3],rtol=0,atol=1e-10)
                        positions=np.vstack([trace['states'][0,offset:offset+3],trace['post_states'][:,offset:offset+3]])
                    assert np.isfinite(positions).all()
                    lift=float(positions[:,2].max()-positions[0,2]);distance=float(np.linalg.norm(positions[:,:2]-peg_pos[:2],axis=1).min())
                    category=('success' if record['success'] else 'failed_never_raised_4cm' if lift<.04
                              else 'failed_raised_never_near_peg_xy' if distance>.03 else 'failed_raised_and_near_peg_xy')
                    counts[category]+=1
                    motion[key][episode]=dict(success=record['success'],steps=record['steps'],max_height_above_saved_initial_cm=lift*100,
                        min_horizontal_distance_to_peg_cm=distance*100,category=category,
                        raised_threshold_cm={str(cm):lift>=cm/100 for cm in (2,4,6)})
                assert sum(counts.values())==50 and counts['success']==outcome['successes']
                summary[key]=counts
            a,b=(comparison['outcomes'][f'{arm}_test_{seed}']['records'] for arm in ARMS)
            assert [r['episode_id'] for r in a]==[r['episode_id'] for r in b]
            lost=[r['episode_id'] for r,s in zip(a,b) if r['success'] and not s['success']]
            gained=[r['episode_id'] for r,s in zip(a,b) if s['success'] and not r['success']]
            fixed=comparison['pairs'][f'test_{seed}'];assert len(lost)==fixed['lost'] and len(gained)==fixed['gained']
            paired[str(seed)]=dict(lost=lost,gained=gained,net=len(gained)-len(lost),
                lost_never_within_3cm_peg_xy=[ep for ep in lost if motion[f'location_test_{seed}'][ep]['min_horizontal_distance_to_peg_cm']>3],
                lost_no_raise_at_threshold_cm={str(cm):[ep for ep in lost if not motion[f'location_test_{seed}'][ep]['raised_threshold_cm'][str(cm)]] for cm in (2,4,6)})
    for name in ('scripts/train_lewam.py','lewam/rich_supervision/square_training.py','lewam/rich_supervision/datasets.py','lewam/models/module.py','configs/train/base.yaml'):
        sources[name]=file_sha256(ROOT/name)
    geometry_improvement=100*(1-learning['location']['final']['validation']['translation_mae_cm']/learning['vanilla']['final']['validation']['translation_mae_cm'])
    result=dict(status='passed',created_at=utc_now(),run_id=RUN_ID,analysis='Offline post-study diagnosis; no new training, policy inference or checkpoint promotion.',
        learning=learning,translation_mae_reduction_pct=geometry_improvement,test_motion=motion,motion_counts=summary,paired_test=paired,
        measured_test_recordings=200,unique_test_demonstrations=50,training_seeds=[42],input_hashes=sources,
        source_dataset=dict(path=str(source),sha256=DATASET_SHA256),numeric_trace_hashes=traces,
        motion_definition='Free-joint nut world position from original per-episode XML/state layout. Raise is measured above the saved initial height; peg proximity is horizontal only. Post-hoc2/4/6cm raise and3cm peg thresholds are descriptive proxies, never native grasp/insertion success labels.',
        limits=['Only one matched training initialization; flow seeds reuse the same demonstrations.',
                'No earlier checkpoint has a scored rollout; an offline loss minimum is not a demonstrated better policy.',
                'Geometry errors are measured on expert-source frames, not on the model-generated rollout states.',
                'No auxiliary/native gradient dot products were recorded; harmful gradient alignment is unmeasured.',
                'Validation SIGReg is batch-distribution dependent; ordered validation and shuffled training batches are not directly comparable.'])
    OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'metrics.json',result)
    print(json.dumps(dict(status='passed',translation_mae_reduction_pct=geometry_improvement,
                         lost_never_near={k:len(v['lost_never_within_3cm_peg_xy']) for k,v in paired.items()})))


def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=read(OUT/'metrics.json');assert result['status']=='passed'
    assert all(file_sha256(ROOT/name)==digest for name,digest in result['input_hashes'].items())
    comparison=read(EV/'comparison.json')
    histories={arm:read(EV/'fits'/arm/'history.json') for arm in ARMS}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15,5.4));fig.subplots_adjust(left=.06,right=.98,top=.78,bottom=.23,wspace=.3)
    for ax,arm in zip(axes[:2],ARMS):
        history=histories[arm];x=np.arange(1,121)
        for part,color,style in [('training','#42657e','--'),('validation','#c47a20','-')]:
            values=[r[part]['act'] for r in history]
            ax.plot(x,values,color=color,ls=style,lw=2,label=part.title())
            ax.annotate(f'{values[-1]:.3f}',(120,values[-1]),xytext=(-5,8),textcoords='offset points',ha='right',color=color)
        best=result['learning'][arm]['offline_action_minimum']
        ax.scatter(best['pass_number'],best['loss'],color='#c47a20',s=35,zorder=4)
        ax.set(title='Vanilla' if arm=='vanilla' else '+ location supervision',xlabel='Complete TRAIN passes',ylabel='Action-flow loss (lower is better)',ylim=(0,2.15))
        ax.legend(frameon=False,fontsize=9);ax.grid(alpha=.15)
    for arm,color,style in [('vanilla','#42657e','--'),('location','#c47a20','-')]:
        values=[r['validation']['translation_mae_cm'] for r in histories[arm]]
        axes[2].plot(np.arange(1,121),values,color=color,ls=style,label='Vanilla' if arm=='vanilla' else '+ location',lw=2)
        axes[2].annotate(f'{values[-1]:.3f} cm',(120,values[-1]),xytext=(-5,10 if arm=='vanilla' else -14),textcoords='offset points',ha='right',color=color)
    axes[2].set(title='Position prediction improved',xlabel='Complete TRAIN passes',ylabel='Validation translation MAE (cm)',ylim=(0,3.6))
    axes[2].grid(alpha=.15);axes[2].legend(frameon=False,fontsize=9)
    fig.suptitle('Both models fit training data; validation action loss reverses',fontsize=17)
    fig.text(.06,.055,'Measured on 17,180 training / 4,390 validation decision points per pass. Points mark retrospective validation minima.\nGeometry is mean absolute coordinate error across two relative translations, not peg-insertion accuracy. Only pass120 received scored inference.',fontsize=10)
    figure=EXP/'figures/square_diagnosis_learning.png';fig.savefig(figure,dpi=160);plt.close(fig)
    lines=[]
    for n in (1,10,20,30,60,90,120):
        values=[histories[arm][n-1][part]['act'] for arm in ARMS for part in ('training','validation')]
        lines.append(f'| {n} | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    minima='; '.join(f"{arm}: pass{result['learning'][arm]['offline_action_minimum']['pass_number']} at {result['learning'][arm]['offline_action_minimum']['loss']:.3f}, then {result['learning'][arm]['final_validation_action_above_minimum_pct']:.1f}% higher at pass120" for arm in ARMS)
    motion_lines=[]
    for seed in SEEDS:
        p=result['paired_test'][str(seed)]
        motion_lines.append(f"| {seed} | {len(p['gained'])} | {len(p['lost'])} | {len(p['lost_never_within_3cm_peg_xy'])}/{len(p['lost'])} |")
    eval_lines=[]
    for partition,n in (('validation',30),('test',50)):
        values=[' · '.join(f"{comparison['outcomes'][f'{arm}_{partition}_{seed}']['successes']}/{n}" for seed in SEEDS) for arm in ARMS]
        eval_lines.append(f'| {partition.title()} | '+ ' | '.join(values)+' |')
    report=EXP/'SQUARE_DIAGNOSIS.md'
    report.write_text('# What the Square losses and evaluations say\n\n'
        '**Measured:** both models learned the training demonstrations, while held-out action loss worsened late in training. Location supervision improved position prediction but reduced final task completion. The exact causal mechanism is unresolved.\n\n'
        '![Training and validation losses](figures/square_diagnosis_learning.png)\n\n'
        '| Complete passes | Vanilla TRAIN action loss | Vanilla validation | Location TRAIN action loss | Location validation |\n|---:|---:|---:|---:|---:|\n'+'\n'.join(lines)+'\n\n'
        'Both TRAIN action losses fall about83% from pass1 to pass120, ending at0.341/0.340. Each model saw every training start120 times (32,280 updates). This is evidence of effective optimization, not a stalled or untrained model. Validation action loss improves early, then rises while training loss keeps falling: an offline overfitting pattern. '+minima+'. Fifteen-pass averages give the same pattern, rather than relying on a noisy single minimum. This does **not** prove that an earlier checkpoint completes more tasks; earlier checkpoints have no scored rollouts, and the fixed pass120 result stays primary.\n\n'
        'The action metric is native flow-matching prediction loss on expert demonstration frames, not percentage of wrong actions, physical distance or a task-completion score. Training uses varying randomness/crops; validation randomness/crops stay fixed across passes. Small differences between the two final action losses do not explain all closed-loop behavior.\n\n'
        '| Fixed pass120 validation metric | Vanilla | + location |\n|---|---:|---:|\n'
        f"| Action-flow loss | {histories['vanilla'][-1]['validation']['act']:.3f} | {histories['location'][-1]['validation']['act']:.3f} |\n"
        f"| Relative-translation coordinate MAE | {histories['vanilla'][-1]['validation']['translation_mae_cm']:.3f} cm | {histories['location'][-1]['validation']['translation_mae_cm']:.3f} cm |\n\n"
        f"The location arm's translation error is {result['translation_mae_reduction_pct']:.1f}% lower, but its final action loss is almost unchanged. The geometry head learned its supervision, and32,280 capped auxiliary updates were independently verified. This is not evidence that location information was ignored. It is evidence that this geometry objective did not improve final control in this pair. Geometry is measured on expert-source frames, not on the states encountered when the learned policy makes mistakes. The head is absent from policy inference.\n\n"
        '| Partition | Vanilla, noise70007 /170007 | + location, noise70007 /170007 |\n|---|---:|---:|\n'+'\n'.join(eval_lines)+'\n\n'
        'Vanilla averages82% versus72% for location across the two TEST noise settings. These reuse the SAME50 starts and one training initialization; they are not100 independent starts or two independent training replicas. Location loses more previously solved cases than it gains at each seed.\n\n'
        '| TEST noise | Cases gained by location | Cases lost by location | Lost cases where nut never came within3cm of peg horizontally |\n|---|---:|---:|---:|\n'+'\n'.join(motion_lines)+'\n\n'
        'This offline motion audit reads all200 retained TEST numeric recordings and each episode’s original XML. In the lost cases, much of the deficit occurs before the nut reaches the peg horizontally. It is not limited to final insertion precision. Horizontal proximity is a post-hoc descriptive proxy, not a native grasp or insertion label; exact grasp/contact/rotation failure stages have not been independently annotated. The numeric evidence also retains2/4/6cm height-threshold sensitivity without changing official success labels.\n\n'
        '[Inspect first fixed TEST case, demo100](http://127.0.0.1:4188/test/?episode=0&left=0&right=1): vanilla succeeds and location fails at noise70007. The example was the first pre-existing TEST row, not a selected best/worst clip.\n\n'
        '![First fixed TEST recording](figures/square_first_test_demo.gif)\n\n'
        'Interpretation: late offline overfitting is supported by the curves. Limited demonstration variety is a possible contributing factor, not a measured cause. Auxiliary interference with action-relevant features is a plausible explanation for the location deficit, not a proven mechanism: we did not log native/auxiliary gradient dot products, and we have only one training pair. Better position readout need not yield better grasping, action sequencing or recovery. Data/gradient audits passed, targets were independently reconstructed, logged losses/gradients and saved model weights were finite, native initialization/data order matched, and inference initial states/noise were reconciled. These checks reduce specific implementation concerns; they do not prove every aspect of the design is correct.\n\n'
        'The native base objective is action + latent dynamics +0.04×SIGReg. Keep its components separate from the geometry head loss: the auxiliary encoder gradient has an adaptive cap, so there is no single fixed-weight scalar total representing all parameter updates. Raw validation SIGReg is much higher than training SIGReg, but this regularizer depends on batch distributions: validation batches are ordered within demonstrations while training batches are shuffled. That gap alone is not evidence of encoder collapse. Latent-dynamics error is in learned latent units, not physical-position units.\n\n'
        'The next decision should target generalization and failed approach/grasp behavior, rather than assume more passes will help. An earlier endpoint is only a hypothesis from validation losses; any comparison needs a separate declared validation-only protocol, and existing TEST outcomes must not become a checkpoint-selection target. Independent training replicas are needed before treating the auxiliary deficit as reproducible. No new training, inference, TEST rerun or checkpoint promotion was launched for this diagnosis.\n\n'
        f'[Original complete result](SQUARE_REPORT.md) · [Recomputed metrics, source hashes and motion audit](evidence/modal/{RUN_ID}/diagnosis/metrics.json).\n')
    atomic_json(OUT/'render.json',dict(status='passed',created_at=utc_now(),metrics_sha256=file_sha256(OUT/'metrics.json'),
        report_sha256=file_sha256(report),figure_sha256=file_sha256(figure),script_sha256=file_sha256(Path(__file__))))
    print(json.dumps(dict(status='passed',report=str(report),figure=str(figure))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('analyze','render'),required=True);a=p.parse_args()
    analyze() if a.stage=='analyze' else render()
