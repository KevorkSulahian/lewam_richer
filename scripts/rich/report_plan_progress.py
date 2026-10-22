"""Source-backed implementation audit and late-learning summary; no ML execution."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now

EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/progress-20261023'
SQUARE=EXP/'evidence/modal/square-from-scratch-20261022-v1'
EARLY=EXP/'evidence/modal/square-early-stop-20261023-v1'

def read(path):return json.loads(path.read_text())

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plan=EXP/'IMPLEMENTATION_PLAN.md';workspace_plan=ROOT.parent/'LEWAM_RICH_SUPERVISION_IMPLEMENTATION_PLAN.md'
    assert file_sha256(plan)==file_sha256(workspace_plan)
    histories={arm:read(SQUARE/'fits'/arm/'history.json') for arm in ('vanilla','location')}
    early=read(EARLY/'comparison.json');assert early['status']=='passed' and len(early['verified_new_recordings'])==120
    curves={};sources={str(plan.relative_to(ROOT)):file_sha256(plan)}
    for arm,h in histories.items():
        assert len(h)==120 and [r['pass_number'] for r in h]==list(range(1,121))
        assert all(r['updates']==269*r['pass_number'] and r['training_rows']==17180 and r['validation_rows']==4390 for r in h)
        assert np.isfinite([r[p]['act'] for r in h for p in ('training','validation')]).all()
        windows={f'{lo}_{hi}':{p:float(np.mean([r[p]['act'] for r in h[lo-1:hi]])) for p in ('training','validation')}
                 for lo,hi in ((101,110),(111,120))}
        curves[arm]=dict(pass30=h[29],pass110=h[109],pass120=h[119],windows=windows,
            change_pass110_to120_pct={p:100*(h[119][p]['act']/h[109][p]['act']-1) for p in ('training','validation')},
            peak_learning_rate=max(r['learning_rate'] for r in h),last_learning_rate=h[-1]['learning_rate'],
            last_rate_fraction_of_peak=h[-1]['learning_rate']/max(r['learning_rate'] for r in h))
        path=SQUARE/'fits'/arm/'history.json';sources[str(path.relative_to(ROOT))]=file_sha256(path)
    for path in (EARLY/'comparison.json',EXP/'evidence/phase0/teacher_cache_metadata.json',ROOT/'configs/train/base.yaml',
                 ROOT/'scripts/train_lewam.py',ROOT/'lewam/rich_supervision/heads.py',ROOT/'lewam/rich_supervision/transforms.py',
                 EXP/'Q_PIPELINE_REPORT.md',EXP/'PRESERVATION_EXPANSION_REPORT.md',EXP/'THREE_SEED_REFERENCE.md'):
        sources[str(path.relative_to(ROOT))]=file_sha256(path)
    components=[
        dict(item='Pinned simulator/data/source infrastructure',status='Completed',phase='G0',evidence='BOOTSTRAP_REPORT.md',limit='Project-specific Modal runtime, immutable inputs and native-source checks.'),
        dict(item='Original P baseline and author-checkpoint reference',status='Completed',phase='G1',evidence='THREE_SEED_REFERENCE.md',limit='Three evaluation seeds are not three independent P training runs.'),
        dict(item='Q grouped split, train-only stats, crop bank and allowlists',status='Implemented and validated',phase='G2 engineering',evidence='Q_PIPELINE_REPORT.md',limit='Core human-gold quality gate is separate.'),
        dict(item='Grounding/oracle heads, masks, matched RNG and pilot checks',status='Implemented for pilots',phase='G3 partial',evidence='GROUNDING_DIAGNOSTIC_REPORT.md',limit='B-oracle is not the human-reviewed B arm; no blanket claim that every final-study acceptance test is closed.'),
        dict(item='Human-reviewed Tool Hang labels and gold quality gate',status='Pending',phase='G2 incomplete',evidence='Q_PIPELINE_REPORT.md',limit='Simulator targets and old Physical AI review receipts do not constitute new Tool Hang human gold.'),
        dict(item='EmbeddingGemma image teacher, exact-crop cache and C/D pilots',status='Not implemented / not run',phase='G4 pending',evidence='evidence/phase0/teacher_cache_metadata.json',limit='A cached revision/config was inventoried; complete weights, image inference, cache validation and distillation were not demonstrated.'),
        dict(item='Final A/B/C/D × three training seeds',status='Not run',phase='G5 pending',evidence='IMPLEMENTATION_PLAN.md',limit='No completed twelve-fit core study. P-initialized recovery replicas and the two Square specialists are different experiments.'),
        dict(item='Matched final-latent / future-state physical probes',status='Partial diagnostics; core suite pending',phase='G5 pending',evidence='GROUNDING_DIAGNOSTIC_REPORT.md',limit='Current-image geometry/box readouts exist; matched future-latent5/10/20-action physical probes with persistence/readout floors are unfinished.'),
        dict(item='Per-study evidence, visual reports, archives and shutdown',status='Completed for executed milestones',phase='G6 partial',evidence='SQUARE_EARLY_REPORT.md',limit='Per-study reports do not substitute for the unexecuted full-study FINAL_REPORT.md.'),
        dict(item='Recovery/preservation and separate Square extensions',status='Completed bounded studies',phase='Additional scope',evidence='PRESERVATION_EXPANSION_REPORT.md',limit='Useful extra research; it does not close the original teacher or four-arm milestones.')]
    teacher=read(EXP/'evidence/phase0/teacher_cache_metadata.json')
    data=dict(status='passed',reviewed_at=utc_now(),local_review_date='2026-10-23 Asia/Yerevan',plan_sha256=file_sha256(plan),
        workspace_plan_copy_identical=True,curves=curves,implementation_components=components,input_hashes=sources,
        teacher_inventory_scope=teacher['scope'],new_ml_submitted=False,
        original_plan_complete=False,checkpoint_selection_revision='Proposed for future runs only: use declared validation policy success rather than offline action loss alone. Original protocols/results stay unchanged.',
        external_primary_sources=[dict(url='https://proceedings.mlr.press/v15/ross11a.html',use='Motivation for verified expert corrections at policy-visited training states; not evidence that an available expert exists.'),
            dict(url='https://huggingface.co/google/embeddinggemma-2',use='Official image-embedding capability; no local inference or distillation completion claim.')])
    EV.mkdir(parents=True,exist_ok=True);atomic_json(EV/'audit.json',data)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15,5.2));fig.subplots_adjust(top=.78,bottom=.25,left=.06,right=.98,wspace=.32)
    for arm,color,style in [('vanilla','#42657e','-'),('location','#c47a20','--')]:
        h=histories[arm];x=np.arange(81,121)
        for ax,part in zip(axes[:2],('training','validation')):
            ax.plot(x,[r[part]['act'] for r in h[80:]],color=color,ls=style,lw=2,label=arm)
        axes[2].plot(np.arange(1,121),[r['learning_rate'] for r in h],color=color,ls=style,label=arm)
    for ax,title,limit in zip(axes[:2],('Training action loss · late passes','Validation action loss · late passes'),(.6,1.25)):
        ax.set(title=title,xlabel='Complete TRAIN passes',ylabel='Action-flow loss',ylim=(0,limit));ax.legend(frameon=False);ax.grid(alpha=.15)
        ax.axvspan(110,120,color='#dfe8e9',alpha=.5,zorder=0)
    axes[2].set(title='Learning rate approaches zero',xlabel='Complete TRAIN passes',ylabel='Native learning rate',yscale='log')
    axes[2].grid(alpha=.15);axes[2].legend(frameon=False)
    fig.suptitle('Near-flat late losses coincide with a nearly zero learning rate',fontsize=16)
    fig.text(.06,.065,'Pass110→120: training action loss changes less than1%; validation action loss changes less than0.6% in both arms.\nThis does not establish a task-success ceiling: pass120 completed more tasks than pass30 despite worse offline validation loss.',fontsize=10)
    figure=EXP/'figures/progress_late_losses.png';fig.savefig(figure,dpi=160);plt.close(fig)
    table='\n'.join(f"| {arm} | {v['pass110']['training']['act']:.3f} → {v['pass120']['training']['act']:.3f} | {v['pass110']['validation']['act']:.3f} → {v['pass120']['validation']['act']:.3f} |" for arm,v in curves.items())
    audit_table='\n'.join(f"| {r['item']} | {r['status']} | {r['limit']} |" for r in components)
    report=EXP/'PROGRESS_AND_NEXT_STEPS.md'
    report.write_text('# Learning plateau, next experiments and original-plan audit\n\n'
        '**Measured:** both training and validation action losses are nearly flat at the end of the Square120-pass schedule. **Audit:** the original Tool Hang rich-supervision implementation/research plan is not complete. No new ML work was launched for this review.\n\n'
        '![Late losses and learning rate](figures/progress_late_losses.png)\n\n'
        '| Model | Training loss: pass110 →120 | Validation loss: pass110 →120 |\n|---|---:|---:|\n'+table+'\n\n'
        'Training loss decreases only0.83%/0.77%; validation loss increases only0.58%/0.32%. Ten-pass means likewise change little (training about1.2%, validation about1.1–1.3%). The learning rate falls from a peak1e-4 to2.04e-8, approximately4,900 times smaller. The schedule is actively reducing update size; these near-flat curves do not prove the representation or policy has reached its best possible performance. Appending training at the final tiny learning rate is not a meaningful test of a revised training recipe.\n\n'
        'Offline validation loss is not a reliable standalone checkpoint selector in this experiment: pass30 had action loss0.753/0.743 versus1.032/1.037 at pass120, yet vanilla completion rose from14/17 to24/24 out30 and location from12/12 to21/23. The earlier offline-overfitting interpretation must not be promoted into a claim that late task performance deteriorated. We only have scored pass30/pass120 endpoints, not a continuous task-success curve.\n\n'
        '## Priorities for improving the score — proposed, not launched\n\n'
        '1. **Select and compare controllers using actual validation behavior.** Audit and evaluate the already-retained pass60/pass90 snapshots against the existing pass120 references, using the same starts/noise and retaining all outcomes. This tests intermediate policies without another fit. No checkpoint is promised to be better. Predeclare the candidate set, tie rule and comparisons; do not use the already-opened Square TEST for selection.\n'
        '2. **Try a small inference-only feedback comparison.** Keep weights and action budget fixed; compare the existing five-action execution chunk with a shorter execution chunk. More frequent observations could help approach/grasp errors, but this is an untested hypothesis, not a reported gain. The current rich policy wrapper hardcodes five executed actions, so this needs a separately versioned implementation and protocol. More flow-integration steps are a separate factor, not a simultaneous uncontrolled change.\n'
        '3. **Improve the action evidence where the policy fails.** Collect additional varied, successful TRAIN demonstrations or verified expert corrections at policy-visited TRAIN states, then use matched update/data controls. Do not feed validation/TEST failures into training and do not call successful self-imitation an independent expert. The previous Tool Hang scripted expert failed its gate; it cannot be assumed to be a ready correction source for Square. The general motivation is policy-induced state distribution shift, as studied by [DAgger](https://proceedings.mlr.press/v15/ross11a.html); that paper does not guarantee our proposed data will improve performance.\n'
        '4. **Finish the untested semantic branch as a gated research path.** The planned teacher should first pass image inference, crop identity/cache, pose-sensitivity and tiny joint-pilot checks. Only then consider larger C/D fits. The [official EmbeddingGemma2 model card](https://huggingface.co/google/embeddinggemma-2) supports image embeddings; cached configuration availability in this workspace is not a completed implementation. Teacher supervision may help or harm control; the location results make that distinction important.\n\n'
        'My first priority is the existing-checkpoint plus bounded feedback check, followed by verified action data if the same failure types remain. Stronger regularization, additional training or more tasks are hypotheses to test with native validation success, not automatic remedies inferred from offline loss alone. If training is extended, freeze a new learning-rate schedule and matched endpoint-selection rule before running it. Independent training seeds are needed before a reproducible improvement claim.\n\n'
        '## Original implementation document: incomplete\n\n'
        'Audited [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), which is byte-identical to the workspace’s LEWAM_RICH_SUPERVISION_IMPLEMENTATION_PLAN.md. It defines **Tool Hang A/B/C/D**: A=baseline, B=reviewed object grounding, C=frozen semantic-teacher supervision, D=both. Its final study calls for three training seeds per arm (twelve fits), held-out test rollouts and common-space probes. Square is a separate later branch; it is not a substitute for that design.\n\n'
        '| Plan component | Current status | Boundary / missing work |\n|---|---|---|\n'+audit_table+'\n\n'
        'The cached teacher receipt explicitly limits itself to configuration/revision availability: weights integrity, dependency compatibility and image inference were not checked. References to a frozen LeWAM “teacher” in preservation losses are not the planned EmbeddingGemma semantic teacher. Some recovery experiments used three training seeds, but those are not the twelve required matched core fits. Likewise, current-image geometry-head errors and the dense frozen box diagnostic do not complete the common future-state probe suite.\n\n'
        'The original plan’s default best-validation-action checkpoint rule (§9) now needs an explicitly recorded revision before any future final-study lock. The new early-checkpoint evidence shows that this proxy can select a substantially worse controller. Original locks, outcomes and checkpoint identities remain unchanged. Core human-gold review, semantic C/D implementation, final controlled runs and the complete cross-arm physical/probe report remain open; no overall completion percentage is assigned.\n\n'
        'The original Tool Hang Q TEST remains sealed; Square’s original final TEST outcomes have already been viewed and cannot serve as a fresh checkpoint-selection set. A genuinely independent final confirmation requires a separately frozen evaluation strategy. No additional task, seed, fit, teacher extraction, scored rollout or paid run was launched by this audit.\n\n'
        '[Curve evidence and component audit](evidence/progress-20261023/audit.json) · [Square early-stop evidence](SQUARE_EARLY_REPORT.md) · [Square full result](SQUARE_REPORT.md) · [Tool Hang preservation study](PRESERVATION_EXPANSION_REPORT.md).\n')
    atomic_json(EV/'render.json',dict(status='passed',created_at=utc_now(),report_sha256=file_sha256(report),figure_sha256=file_sha256(figure),script_sha256=file_sha256(Path(__file__))))
    print(json.dumps(dict(status='passed',original_plan_complete=False,report=str(report),late_learning_rate=curves['vanilla']['last_learning_rate'])))

if __name__=='__main__':main()
