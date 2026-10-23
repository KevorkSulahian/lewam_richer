"""Measured qualification progress; gray cells explicitly denote pending attempts."""
from pathlib import Path
import argparse,json
import numpy as np

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    inv=json.loads((a.input/'invocation.json').read_text());records=json.loads((a.input/'records.json').read_text());ids=inv['episodes']
    values=np.zeros((2,len(ids)),int)
    for r in records:values[0 if r['kind']=='control' else 1,ids.index(r['episode_id'])]=2 if r['qualified_success'] else 1
    f=plt.figure(figsize=(13,6),facecolor='#f8fafc');grid=f.add_gridspec(2,1,height_ratios=[1.3,1],hspace=.5)
    ax=f.add_subplot(grid[0]);ax.set_axis_off()
    labels=['Keep frozen source\nexecute 5 actions','Qualify + collect\nTRAIN corrections','Two matched fits\n20 complete passes','Native comparison\n240 new rollouts']
    for i,label in enumerate(labels):
        x=.02+i*.25;color='#0d9488' if i==0 else '#2563eb' if i==1 else '#64748b'
        ax.text(x+.1,.55,label,ha='center',va='center',color='white',fontsize=12,bbox=dict(boxstyle='round,pad=.8',facecolor=color,edgecolor='none'),transform=ax.transAxes)
        if i<3:ax.annotate('',xy=(x+.24,.55),xytext=(x+.20,.55),arrowprops=dict(arrowstyle='->',lw=2,color='#94a3b8'),xycoords='axes fraction')
    ax.text(.02,.03,'Quality gates stop dependent work. Source checkpoint and normalization stay fixed; two copies will be fine-tuned.',transform=ax.transAxes,color='#475569',fontsize=11)
    ax=f.add_subplot(grid[1]);ax.imshow(values,vmin=0,vmax=2,cmap=ListedColormap(['#e2e8f0','#ef4444','#10b981']),aspect='auto')
    ax.set_yticks([0,1],['Clean control','Physical miss']);ax.set_xticks(range(len(ids)),ids,rotation=45,ha='right');gate=json.loads((a.input/'gate.json').read_text()) if (a.input/'gate.json').exists() else {}
    title=(f"Qualified TRAIN controller: {gate['control_successes']}/16 clean · {gate['miss_successes']}/16 misses · {gate['paired_distinct_demos']} matched pairs" if gate.get('passed') else f'{len(records)}/32 attempts recorded · qualification pending')
    ax.set_title(title,loc='left')
    ax.legend(handles=[Patch(color='#10b981',label='Verified completion'),Patch(color='#ef4444',label='Failed'),Patch(color='#e2e8f0',label='Pending')],loc='upper left',bbox_to_anchor=(0,-.65),ncol=3,frameon=False)
    f.suptitle('Square correction study · implementation and live qualification',x=.07,ha='left',fontsize=17,fontweight='bold')
    f.subplots_adjust(left=.12,right=.98,top=.86,bottom=.25);a.output.parent.mkdir(parents=True,exist_ok=True);f.savefig(a.output,dpi=160);plt.close(f)
if __name__=='__main__':main()
