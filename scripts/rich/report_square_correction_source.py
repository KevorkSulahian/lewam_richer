"""Measured TRAIN collection funnel and decoded, hash-bound correction example."""
from pathlib import Path
import argparse,json,subprocess,hashlib
import numpy as np

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--example',type=Path,required=True);p.add_argument('--figures',type=Path,required=True);a=p.parse_args()
    collection=json.loads((a.evidence/'collection/summary.json').read_text());m=json.loads((a.evidence/'prepared/manifest.json').read_text());a.figures.mkdir(parents=True,exist_ok=True)
    f,axes=plt.subplots(1,2,figsize=(12,4),facecolor='#f8fafc',gridspec_kw={'width_ratios':[1.4,1]})
    values=[collection['attempts'],collection['eligible'],collection['corrected'],m['selected_traces']]
    labels=['Fixed TRAIN prefixes','Below high-lift trigger at 6 s','Verified task completion','Successful clean-control match']
    axes[0].barh(range(4),values,color=['#64748b','#2563eb','#0d9488','#059669']);axes[0].set_yticks(range(4),labels);axes[0].invert_yaxis();axes[0].set_xlim(0,106);axes[0].set_xlabel('Number of trajectories')
    for i,n in enumerate(values):axes[0].text(n+1,i,str(n),va='center')
    actual=[m['selected_traces'],m['distinct_demos'],m['eligible_starts']];needed=[12,8,512]
    axes[1].barh(range(3),np.array(actual)/needed,color='#0d9488');axes[1].set_yticks(range(3),['Correction traces','Distinct TRAIN starts','Usable fitting windows']);axes[1].invert_yaxis();axes[1].axvline(1,color='#475569',ls='--');axes[1].set_xlim(0,3.9);axes[1].set_xlabel('Actual / predeclared minimum')
    for i,(x,n) in enumerate(zip(actual,needed)):axes[1].text(x/n+.04,i,f'{x:,} / {n:,}',va='center')
    f.suptitle('Independent TRAIN correction source · data audit passed',fontweight='bold');f.tight_layout();f.savefig(a.figures/'square_corrections_data_source.png',dpi=170);plt.close(f)
    record=json.loads((a.example/'record.json').read_text());assert hashlib.sha256((a.example/'example.mp4').read_bytes()).hexdigest()==record['video_sha256'];telemetry=json.loads((a.example/'example.json').read_text());take=record['takeover_step']
    grasp=next(i+1 for i,t in enumerate(telemetry) if i>=take and t['native_grasp'])
    lifted=next(i+1 for i,t in enumerate(telemetry) if i>=take and t['height']>=.04)
    moments=[0,take,grasp,lifted,record['steps']];names=['Initial state','Takeover at 6 s','Expert grasp','Raised nut','Released + completed']
    f,axes=plt.subplots(1,5,figsize=(14,3.7),facecolor='#f8fafc')
    for ax,index,label in zip(axes,moments,names):
        raw=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-ss',str(index/20),'-i',str(a.example/'example.mp4'),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'])
        assert len(raw)==224*224*3;ax.imshow(np.frombuffer(raw,np.uint8).reshape(224,224,3));ax.set_title(label+'\n'+str(index/20)+'s',fontsize=10);ax.axis('off')
    f.suptitle(f"TRAIN data generation · {record['episode_id']} / noise {record['flow_seed']} · expert controls after 6 s",fontsize=13,fontweight='bold')
    f.text(.5,.02,'This shows TRAIN data generation. The independent controller takes over at 6 s.',ha='center',fontsize=10,color='#475569')
    f.tight_layout(rect=[0,.05,1,.9]);f.savefig(a.figures/'square_corrections_source_example.png',dpi=160);plt.close(f)
if __name__=='__main__':main()
