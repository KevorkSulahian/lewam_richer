"""Summarize fixed-TRAIN gradients, averaging noise repeats within each batch."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scripts.rich.research_program import write_new
BASE=ROOT.parent/'artifacts/research_v2';SOURCE=BASE/'component_gradients_v1'
OUT=ROOT/'experiments/rich_supervision/research_v2/component_gradient_evidence'


def summarize(measurements):
    result={}
    for comparison in measurements[0]['comparisons']:
      result[comparison]={}
      for group in measurements[0]['comparisons'][comparison]:
        batches=[]
        for batch in range(6):
          values=[r['comparisons'][comparison][group] for r in measurements if r['batch']==batch]
          entry={key:float(np.mean([v[key] for v in values if v[key] is not None])) if any(v[key] is not None for v in values) else None for key in ['cosine','left_norm','right_norm','right_to_left_norm']}
          batches.append(dict(batch=batch,**entry))
        cosines=[r['cosine'] for r in batches if r['cosine'] is not None]
        result[comparison][group]=dict(batch_values=batches,median_cosine=float(np.median(cosines)) if cosines else None,
          negative_batches=int(np.sum(np.asarray(cosines)<0)),nonzero_batches=len(cosines),
          median_left_norm=float(np.median([r['left_norm'] for r in batches])),
          median_right_norm=float(np.median([r['right_norm'] for r in batches])),
          median_norm_ratio=float(np.median([r['right_to_left_norm'] for r in batches if r['right_to_left_norm'] is not None])) if any(r['right_to_left_norm'] is not None for r in batches) else None)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    raw=json.loads((SOURCE/'results.json').read_text());summary=summarize(raw['measurements'])
    payload=dict(comparisons=summary,aggregation='Average two flow seeds within each of six batches, then median across batches; not population inference')
    if (OUT/'summary.json').exists():
        assert json.loads((OUT/'summary.json').read_text())==payload
    else:write_new(OUT/'summary.json',payload)
    groups=['visual_backbone','projector']+[f'transformer_{i}' for i in range(4)]+['other_native']
    pairs=list(summary);labels=[p.replace('__',' vs ').replace('_',' ') for p in pairs]
    values=np.array([[np.nan if summary[p][g]['median_cosine'] is None else summary[p][g]['median_cosine'] for g in groups] for p in pairs])
    fig,ax=plt.subplots(figsize=(12,8));cmap=LinearSegmentedColormap.from_list('direction',['#b47423','#f8f7f3','#2765a5']);cmap.set_bad('#e3e3e3')
    im=ax.imshow(values,vmin=-1,vmax=1,cmap=cmap,aspect='auto')
    for i in range(len(pairs)):
      for j in range(len(groups)):
        x=values[i,j];ax.text(j,i,'—' if np.isnan(x) else f'{x:+.2f}',ha='center',va='center',color='white' if abs(x)>.65 else '#222222')
    ax.set_xticks(range(len(groups)),['Backbone','Projector','Block 0','Block 1','Block 2','Block 3','Other native']);ax.set_yticks(range(len(pairs)),labels)
    ax.set_title('Component-gradient alignment on fixed TRAIN batches',loc='left',fontweight='bold',pad=16)
    fig.colorbar(im,ax=ax,label='Median batch cosine: opposing −1 · orthogonal 0 · aligned +1',shrink=.8)
    fig.text(.02,.02,'Six paired batches from 12 fit episodes; two noise draws averaged per batch. — = zero/no gradient path. No policy updates.',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(OUT/'component_gradient_alignment.png',dpi=180);plt.close(fig)
    ratios=[summary['ordinary_action__corrective_action'][g]['median_norm_ratio'] for g in groups]
    fig,ax=plt.subplots(figsize=(9,5))
    bars=ax.barh(range(len(groups)),ratios,color='#2765a5',height=.65)
    ax.set_yticks(range(len(groups)),['Backbone','Projector','Block 0','Block 1','Block 2','Block 3','Other native']);ax.invert_yaxis()
    ax.axvline(1,color='#555555',linestyle='--',linewidth=1)
    for bar,value in zip(bars,ratios):ax.text(value+.12,bar.get_y()+bar.get_height()/2,f'{value:.2f}×',va='center')
    ax.set_xlim(0,max(ratios)*1.15);ax.set_xlabel('Corrective / ordinary action-gradient norm')
    ax.set_title('Corrective-action gradients are larger at the frozen source',loc='left',fontweight='bold')
    fig.text(.02,.015,'Median of six paired batches after averaging two flow draws. Raw gradients; not Adam updates or task-success effects.',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,1));fig.savefig(OUT/'component_gradient_norms.png',dpi=180);plt.close(fig)
    print(json.dumps({p:{g:{k:v for k,v in s.items() if k!='batch_values'} for g,s in row.items()} for p,row in summary.items()},indent=2))

if __name__=='__main__':main()
