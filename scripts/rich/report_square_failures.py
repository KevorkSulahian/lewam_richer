"""Scientific phase figures, all12 failure frame reviews and a saved-recording report."""
from pathlib import Path
import json,os,shutil,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rich.analyze_square_failures import *
from scripts.rich.audit_square_failures import decode_frame
from lewam.rich_supervision.provenance import atomic_json,file_sha256

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image,ImageDraw,ImageFont
    analysis=read(EV/'analysis.json');manifest=read(EV/'population.json');records=read(EV/'records.json')
    assert analysis['status']=='passed'
    for name,digest in analysis['source_hashes'].items():assert file_sha256(EV/name)==digest
    methods=manifest['methods'];by_method={m['key']:m for m in methods};index={(r['method'],r['episode_id']):r for r in records}
    figures=EXP/'figures';figures.mkdir(parents=True,exist_ok=True);names=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):fig.savefig(figures/name,dpi=150);plt.close(fig);names.append(name)
    cats=[c for c in CATEGORIES[1:] if analysis['primary_phase_counts'][c]]
    fig,ax=plt.subplots(figsize=(12,5));fig.subplots_adjust(left=.36,right=.95,top=.82,bottom=.2)
    values=[analysis['primary_phase_counts'][c] for c in cats];bars=ax.barh(np.arange(len(cats)),values,color=[COLORS[CATEGORIES.index(c)] for c in cats]);ax.bar_label(bars,padding=4)
    ax.set(yticks=np.arange(len(cats)),yticklabels=[LABELS[c] for c in cats],xlabel='Failed recordings /12',xlim=(0,13));ax.invert_yaxis();ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Where the original Square policy’s12 failed attempts ended',fontsize=15)
    fig.text(.04,.035,'Six failures per noise seed,10 distinct starts. Categories describe saved states;4cm raise and sustained-contact\nthresholds are diagnostic proxies. The native peg-region test is broader than verified physical insertion.',fontsize=9)
    save(fig,'square_failure_baseline.png')
    specs=[(arm,p,e) for arm in ('vanilla','location') for p,e in [(120,5),(60,5),(90,5),(120,2),(120,1)]]
    fig,ax=plt.subplots(figsize=(15,7.5));fig.subplots_adjust(left=.16,right=.65,top=.86,bottom=.17);left=np.zeros(10)
    for cat,color in zip(CATEGORIES,COLORS):
        values=[sum(analysis['method_counts'][f'{a}_p{p}_e{e}_s{s}'][cat] for s in SEEDS) for a,p,e in specs]
        ax.barh(np.arange(10),values,left=left,label=LABELS[cat],color=color);left+=values
    assert np.all(left==60)
    ax.set(yticks=np.arange(10),yticklabels=[f"{'Ordinary' if a=='vanilla' else 'Location'} · pass{p} · execute{e}" for a,p,e in specs],xlabel='Saved attempts /60 (30 starts reused at two noise seeds)',xlim=(0,60));ax.invert_yaxis();ax.legend(loc='upper left',bbox_to_anchor=(1.02,1),frameon=False,fontsize=9)
    fig.suptitle('All600 saved outcomes reconcile with the observed stage categories',fontsize=15)
    fig.text(.05,.045,'Success uses the unchanged native checker. Failure labels describe the furthest observed stage / endpoint, not an established\ncausal mechanism. One training initialization per arm; the20 settings are not independent training replicas.',fontsize=10)
    save(fig,'square_failure_all_settings.png')
    fig,ax=plt.subplots(figsize=(10,5));fig.subplots_adjust(top=.82,bottom=.24)
    for j,arm in enumerate(('vanilla','location')):
        rows=[next(r for r in analysis['cadence_command_diagnostics'] if r['arm']==arm and r['execute']==e) for e in (2,1)]
        vals=[r['translation_change_increase_pct'] for r in rows];bars=ax.bar(np.arange(2)+(j-.5)*.3,vals,.3,label='Ordinary' if arm=='vanilla' else 'Location',color=('#42657e','#c47a20')[j]);ax.bar_label(bars,labels=[f'{v:+.1f}%' for v in vals],padding=4)
    ax.set(xticks=[0,1],xticklabels=['Look again after2 actions','Look again after1 action'],ylabel='Mean translation-command change vs execute5 / %');ax.axhline(0,color='#526177',lw=1);ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Shorter execution chunks produced larger command changes',fontsize=15)
    fig.text(.05,.04,'Paired equal-duration prefixes, up to100 actions, averaged per recording. Commands are dimensionless;\nthis is not physical jerk or proof that command changes caused the lower task-completion score.',fontsize=9)
    save(fig,'square_failure_commands.png')
    # Fixed event selection for every primary failure; none are omitted.
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    for seed in SEEDS:
        cases=[r for r in analysis['primary_cases'] if r['flow_seed']==seed];assert len(cases)==6
        sheet=Image.new('RGB',(1120,6*300),'white');draw=ImageDraw.Draw(sheet)
        for row,case in enumerate(cases):
            item=index[case['method'],case['episode_id']];video=local_video(by_method[case['method']],case['episode_id']);assert file_sha256(video)==item['source_video_sha256']
            events=[('Initial',0),('First contact' if item['first_grasp'] is not None else 'Middle',item['first_grasp']+1 if item['first_grasp'] is not None else item['steps']//2),
                ('Highest nut',item['peak_height_step']+1),('Closest to peg',item['nearest_peg_step']+1),('Final',item['steps'])]
            draw.text((5,row*300+3),f"{case['episode_id']} · noise{seed} · {LABELS[item['category']]}",font=font,fill='#172033')
            draw.text((5,row*300+23),f"Peak raise {item['max_raise_cm']:.1f}cm · closest XY {item['minimum_peg_xy_distance_cm']:.1f}cm · final hand/nut {item['final_eef_nut_distance_cm']:.1f}cm",font=font,fill='#526177')
            for col,(label,frame) in enumerate(events):
                draw.text((col*224+5,row*300+47),f'{label} {frame/20:.2f}s',font=font,fill='#172033')
                sheet.paste(Image.fromarray(decode_frame(video,frame)),(col*224,row*300+72))
        name=f'square_failure_frames_{seed}.png';sheet.save(figures/name);names.append(name)
        paired=Image.new('RGB',(896,6*300),'white');draw=ImageDraw.Draw(paired)
        for row,case in enumerate(cases):
            left=index[case['method'],case['episode_id']];right=index[case['peer'],case['episode_id']]
            peer=by_method[case['peer']];same=peer['flow_seed']==seed
            draw.text((4,row*300+3),f"{case['episode_id']} · original FAIL vs {peer['arm']} pass{peer['pass_number']}/execute{peer['execute']} {'SUCCESS' if right['success'] else 'FAIL'}",font=font,fill='#172033')
            draw.text((4,row*300+25),'Same start and noise seed' if same else f"Same start; different noise seed ({seed} vs {peer['flow_seed']})",font=font,fill='#526177')
            for col,(item,key,frame,label) in enumerate([(left,case['method'],left['peak_height_step']+1,'Original highest'),(left,case['method'],left['steps'],'Original final'),
                (right,case['peer'],right['peak_height_step']+1,'Peer highest'),(right,case['peer'],right['steps'],'Peer final')]):
                draw.text((col*224+4,row*300+49),f'{label} {frame/20:.2f}s',font=font,fill='#172033')
                paired.paste(Image.fromarray(decode_frame(local_video(by_method[key],case['episode_id']),frame)),(col*224,row*300+72))
        name=f'square_failure_pairs_{seed}.png';paired.save(figures/name);names.append(name)
    VIEWER.mkdir(parents=True,exist_ok=True);(VIEWER/'figures').mkdir(exist_ok=True)
    video_manifest={};rows=[]
    for episode in manifest['episode_ids']:
        attempts=[]
        for m in methods:
            r=index[m['key'],episode];source=local_video(m,episode);assert file_sha256(source)==r['source_video_sha256']
            relative=f"agent/{m['key']}/{episode}.mp4";target=VIEWER/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():os.link(source,target)
            assert file_sha256(target)==r['source_video_sha256'];video_manifest[relative]=dict(sha256=r['source_video_sha256'])
            attempts.append(dict(r,category_label=LABELS[r['category']],video=relative))
        rows.append(dict(episode=episode,attempts=attempts))
    baseline=analysis['primary_phase_counts'];dominant=max(baseline,key=baseline.get)
    early=baseline['no_sustained_grasp_or_raise']+baseline['contact_without_raise']
    finding=f"{early}/12 original-policy failures never raised the nut4cm: {baseline['no_sustained_grasp_or_raise']} lacked sustained grasp contact and {baseline['contact_without_raise']} had contact without a lift. {baseline['raised_near_peg_unfinished']} lifted and approached the peg but did not finish."
    review=[dict(r,category_label=LABELS[r['category']]) for r in analysis['primary_cases']]
    mdata=[dict(key=m['key'],name=f"{'Ordinary' if m['arm']=='vanilla' else 'Location'} · pass{m['pass_number']} · execute{m['execute']} · noise{m['flow_seed']}",successes=m['successes'],flow_seed=m['flow_seed']) for m in methods]
    data=dict(finding=finding,scope='600 saved validation recordings;30 distinct starts, two action-noise seeds, one training pair. No new policy rollout, fit or TEST inspection.',
        evidence='Every saved native-success flag was reproduced under the matching XML. Rendered snapshots were checked against compressed recorded RGB. Threshold-based phase categories and selected-frame visual review are descriptive; causal training limitations remain unresolved.',
        methods=mdata,rows=rows,reviewCases=review)
    atomic_json(VIEWER/'data.json',data);(VIEWER/'data.js').write_text('window.SQUARE_FAILURE_DATA = '+json.dumps(data)+';\n')
    (VIEWER/'index.html').write_text((ROOT/'scripts/rich/square_failure_viewer.html').read_text())
    for name in names:shutil.copyfile(figures/name,VIEWER/'figures'/name)
    atomic_json(VIEWER/'manifest.json',dict(status='passed',videos=video_manifest,source_analysis_sha256=file_sha256(EV/'analysis.json')))
    table='\n'.join(f"| {r['episode_id']} | {r['flow_seed']} | {LABELS[r['category']]} | {r['same_seed_successful_alternatives']} | [Watch](http://127.0.0.1:4191/?case={i}) |" for i,r in enumerate(analysis['primary_cases']))
    cadence='\n'.join(f"| {r['arm']} | {r['execute']} | {r['translation_change_increase_pct']:+.1f}% | {r['rotation_change_increase_pct']:+.1f}% | {r['recordings_with_increased_translation_change']}/60 |" for r in analysis['cadence_command_diagnostics'])
    sensitivity='\n'.join(f"| {cm}cm | "+'; '.join(f"{LABELS[k].replace('4 cm',cm+' cm')}: {v}" for k,v in values.items())+' |' for cm,values in analysis['primary_lift_threshold_sensitivity'].items())
    report_path=EXP/'SQUARE_FAILURE_REPORT.md'
    placement='\n'.join(f"| {r['episode_id']} | {r['method'].split('_s')[-1]} | {r['minimum_height_excess_while_near_cm']:.1f}cm |" for r in analysis['placement_detail'])
    report_path.write_text('# Nine of the12 Square failures never reached the lift stage\n\n'+finding+' These are measured behavior differences, not a proven training diagnosis.\n\n'
        '![Original-policy failure stages](figures/square_failure_baseline.png)\n\n'
        'The original ordinary pass120/execute5 policy still completes24/30 at both noise seeds. Its12 failed recordings cover10 distinct initial states; this is not12 independent tasks. '
        f"{analysis['same_seed_alternative_recovers']}/12 original failures have a successful alternative under the same start and noise seed. No saved setting succeeded on: {', '.join(analysis['persistent_failed_starts']) or 'none'}. That does not establish physical impossibility.\n\n"
        '| Starting state | Noise seed | Observed category | Successful same-seed alternatives | Video |\n|---|---:|---|---:|---|\n'+table+'\n\n'
        '![All saved settings](figures/square_failure_all_settings.png)\n\n'
        'A variant can recover an original failure while losing other starts. The categories of those paired losses and gains remain inspectable in `analysis.json`; neither a recovered example nor the aggregate stage counts prove a causal mechanism. The peer player favors successful same-seed alternatives in a fixed order, then the other seed; that outcome-based illustration choice is explicit. All600 recordings remain available.\n\n'
        '## The three later failures approached the peg without completing placement\n\n'
        'None of the12 original failures ever satisfied the native peg-region predicate. The three raised/near-peg cases stayed above the native height limit whenever the nut was within the XY window. A release/retreat-only explanation is therefore unsupported for this set. Exact orientation or collision causes remain unresolved.\n\n'
        '| Starting state | Noise seed | Minimum height above native limit while XY-near |\n|---|---:|---:|\n'+placement+'\n\n'
        '![Command changes](figures/square_failure_commands.png)\n\n'
        '| Model | Actions before next look | Translation-command change | Rotation-command change | Translation change increased |\n|---|---:|---:|---:|---:|\n'+cadence+'\n\n'
        'These are changes between consecutive dimensionless executed commands over identical first-up-to100-action prefixes within each pair. They are not physical jerk. Larger command changes support the plan-switching hypothesis, but do not establish that this caused the success reduction; fresh observations, resampling and changed decision times all change behavior together.\n\n'
        '![Every failed recording, first seed](figures/square_failure_frames_70007.png)\n\n![Every failed recording, second seed](figures/square_failure_frames_170007.png)\n\n'
        '![Saved peer comparisons, first seed](figures/square_failure_pairs_70007.png)\n\n![Saved peer comparisons, second seed](figures/square_failure_pairs_170007.png)\n\n'
        'All12 failures are shown at fixed events: initial, first finger contact (or middle if absent), highest post-action nut position, closest XY approach and final frame. Negative height changes mean the nut settled below its saved initial position. These sampled frames are not a full-video human annotation. The simulator-derived categories do not require interpreting an occluded contact from a picture.\n\n'
        'The native peg-region predicate checks each XY offset against3cm and nut height against table+5cm. Native success additionally requires the hand to be roughly4.24cm from the nut. These broad predicates do not certify precise insertion or finger opening. [Native task definitions](https://github.com/ARISE-Initiative/robosuite/blob/v1.5.1/robosuite/environments/manipulation/nut_assembly.py#L335). “Raised” is4cm above the recorded initial nut-root height; sustained contact is3 consecutive20Hz observations; lost-hold/low requires10 final observations low and without grasp. Threshold sensitivity:\n\n'
        '| Raise threshold | Original failure categories |\n|---:|---|\n'+sensitivity+'\n\n'
        f"All{analysis['native_states_checked']:,} saved post-action native-success flags matched exactly. Matching XML/state/trace/video/checkpoint hashes and software-render snapshot checks precede phase conclusions. No recorded actions were replayed, no policy was loaded, and no fresh scored rollout or fit ran. Details: [audit protocol](SQUARE_FAILURE_AUDIT_RUN.md), `evidence/modal/{RUN_ID}/`.\n\n"
        '## What this changes about the next experiment\n\n'
        'The first bounded correction-source pilot should target varied TRAIN grasp-and-lift attempts, the stage containing9/12 observed failures. Keep successful ordinary behavior as an anchor and measure both recovered and newly lost cases. The three later failures motivate a separate placement/height-and-orientation diagnostic. Larger command changes make plan consistency worth testing, but the current evidence does not justify treating it as the established cause.\n\n'
        'Validation failures are diagnostic only. Any subsequent corrective examples must come from verified TRAIN-only learner states and a reliable independent correction source; these validation traces must not become training examples. Square demonstration replay is not yet a demonstrated adaptive expert. A phase-specific data or control experiment still needs a frozen comparison, quality gate and matched training before claiming an improvement. No collection or fit is launched by this report.\n\n'
        '[Open the recorded failure-review report](http://127.0.0.1:4191/). Bulky feature streams and recordings remain outside Git on dedicated LeWAM storage; no RLM resources changed.\n')
    atomic_json(EV/'report_build.json',dict(status='passed',report_sha256=file_sha256(report_path),figures={n:file_sha256(figures/n) for n in names},
        viewer=str(VIEWER),recordings=600,primary_frame_reviews=12))
    return names

if __name__=='__main__':print(report())
