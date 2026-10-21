"""Scientific stage counts and fixed paired inference contact sheets, no model runs."""
from pathlib import Path
import io
import json
import subprocess
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID
    summary=json.loads((ev/'audit/summary.json').read_text());assert summary['status']=='passed'
    records=json.loads((ev/'audit/records.json').read_text());assert file_sha256(ev/'audit/records.json')==summary['records_sha256']
    old_view=ROOT.parent/'artifacts/recovery_location_viewer';manifest=json.loads((old_view/'manifest.json').read_text())['videos']
    fig,ax=plt.subplots(figsize=(9,4.7));fig.subplots_adjust(left=.29,bottom=.22,top=.82)
    keys=['frame_not_inserted','hanging_incomplete','assembly_lost'];names=['Frame not inserted','Tool not hung','Assembly lost'];counts=[summary['lost_stage_counts'][k] for k in keys]
    bars=ax.barh(names[::-1],counts[::-1],color='#8e4f36');ax.bar_label(bars,padding=5);ax.set_xlim(0,7);ax.set_xlabel('Lost successful attempts out of11');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Where the combined policy lost frozen P successes',fontsize=15);fig.text(.04,.04,'Measured offline native stages; the same30 familiar starts at two noise seeds.\nThese classify outcomes, not causes. No new rollout or training.',fontsize=10)
    figure=exp/'figures/preservation_audit_stages.png';fig.savefig(figure,dpi=160);plt.close(fig)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14);derived={}
    for direction in ('lost','gained'):
        row=next(r for r in records if r['direction']==direction);common=row['common_steps'];divergence=row['first_eef_separation_over_1cm']
        center=divergence if divergence is not None else common//2;indices=[0,min(center,common-1),common-1]
        sheet=Image.new('RGB',(672,508),'#f8fafc');draw=ImageDraw.Draw(sheet)
        for j,arm in enumerate(('frozen','combined')):
            name=f"agent/{arm}_{row['seed']}/env_{row['index']}.mp4";source=old_view/name;assert file_sha256(source)==manifest[name]['sha256']
            for col,index in enumerate(indices):
                data=subprocess.check_output(['ffmpeg','-v','error','-i',str(source),'-vf',f'select=eq(n\\,{index})','-frames:v','1','-f','image2pipe','-vcodec','png','-threads','1','-'])
                frame=Image.open(io.BytesIO(data)).convert('RGB');assert frame.size==(224,224);sheet.paste(frame,(col*224,j*254+26))
                draw.text((col*224+5,j*254+5),f'{arm} | recorded frame {index}',fill='#172033',font=font)
        target=exp/f'figures/preservation_audit_{direction}.png';sheet.save(target)
        derived[direction]=dict(file=target.name,sha256=file_sha256(target),case=row,frame_indices=indices)
    table='\n'.join(f"| {r['seed']} | {r['episode_id']} | {r['direction']} | {r['pair']['frozen']['category']} | {r['pair']['combined']['category']} |" for r in records)
    report=exp/'PRESERVATION_AUDIT_REPORT.md';report.write_text(f'''# Six of the eleven lost successes failed at frame insertion

**Measured:** the completed location-supervised model gains8 and loses11 attempts
against frozen P across the two declared action-noise seeds. Lost cases classify
as frame insertion6, unfinished hanging4 and lost assembly1. Every initial image
and terminal native flag passed reconstruction checks. Frame insertion therefore
selects the start stage for the fixed40-new-TRAIN-demo source plan.

![Lost-case stages](figures/preservation_audit_stages.png)

These are19 changed paired cases on the same30 familiar starts tested twice.
Task stages describe the failure; they do not prove which parameter or training
change caused it. Validation recordings are diagnostic only: no correction actions
from them enter training. Original P saw the pool during pretraining.

## Inspect the first fixed lost and gained case

These cases are the first lost and first gained in the declared seed/start order,
not selected for visual impact. Frames come from verified actual-agent recordings,
with frame0, first1cm EEF divergence (or midpoint if none), and the last common frame.

![First lost case](figures/preservation_audit_lost.png)

![First gained case](figures/preservation_audit_gained.png)

All recordings remain in the [previous paired player](http://127.0.0.1:4186/).
The [per-case evidence](evidence/modal/{RUN_ID}/audit/records.json) also records first
sustained action difference, stage timings and source/video hashes.

| Noise seed | Familiar start | Change | Frozen stage | Combined stage |
|---|---|---|---|---|
{table}

## Authorized work now following this audit

The [precommitted contract](PRESERVATION_EXPANSION_RUN.md) specifies the old-data
anchor-weight5 matched pair,160 fixed source attempts across40 new eligible TRAIN
demos, a minimum20-distinct-demo verified-recovery gate, then both expanded-data
arms at three independent training seeds0,1,7. Every fit has ten complete passes,
fixed pass10 endpoint and paired two-noise-seed inference. Those results are
**pending**; this audit reports no new model-success score.

The first audit's repeated NPZ decompression was interrupted after four complete
cases. Their records/source/interruption hashes are preserved; the continuation
loaded each post-state array once and verified the other15 cases with identical
native reconstruction and thresholds. No fit or scored rollout was rerun. The
pre-submission CLI phase-value error is retained separately. Test and full numeric
receipts remain under `evidence/modal/{RUN_ID}/` and the dedicated LeWAM Volume.
''')
    atomic_json(ev/'audit_report_build.json',dict(status='passed',report_sha256=file_sha256(report),figure_sha256=file_sha256(figure),contact_sheets=derived,source_summary_sha256=file_sha256(ev/'audit/summary.json'),renderer_sha256=file_sha256(Path(__file__))))
    print(json.dumps(dict(status='passed',report=str(report))),flush=True)


if __name__=='__main__':main()
