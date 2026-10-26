"""Build the anonymous RSS manuscript from verified source and confirmation receipts."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirmed',action='store_true',help='Bind the completed locked confirmation and recording audit')
    p.add_argument('--reuse-assets',action='store_true',help='Recompile edited prose using hash-verified existing measured assets; no plotting dependency')
    p.add_argument('--offline',action='store_true',help='Use only locally cached TeX resources')
    p.add_argument('--tools',type=Path,default=ROOT.parent/'artifacts/rss_progress/paper_tools')
    a=p.parse_args();paper=ROOT/'docs/rss2027';ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    if a.reuse_assets:
        previous=json.loads((paper/'build_receipt.json').read_text())
        if not a.confirmed or not previous['policy_confirmation_complete']:
            raise ValueError('Asset reuse requires a previously confirmed manuscript and --confirmed')
        sources=[ROOT/name for name in previous['sources']]
        for name,digest in previous['sources'].items():
            if name!='docs/rss2027/paper.tex' and file_sha256(ROOT/name)!=digest:
                raise ValueError(f'Measured asset or evidence changed: {name}')
        compile_paper(paper,a.tools,sources,confirmed=True,offline=a.offline)
        return
    rows=json.loads((ev/'collection-v1/records.json').read_text());audit=json.loads((ev/'preparation-v1/manifest.json').read_text())
    assert audit['status']=='passed'
    parity=ev/'engineering-v2/parity.json';fresh=ev/'fresh-evaluation-v2/manifest.json';cross=ev/'fresh-evaluation-v2/cross_runtime.json'
    native=json.loads(parity.read_text());assert native['status']=='passed' and native['optimizer_updates']==0
    assert f"{native['gradient_comparison']['objective']['max_absolute']:.2e}"=='5.22e-08'
    assert json.loads(fresh.read_text())['total_initializations']==80
    assert json.loads(cross.read_text())['status']=='passed'
    pairs=[r for r in rows if r['pair']];counts={arm:sum(next(t for t in r['pair'] if t['arm']==arm)['qualified_success'] for r in pairs) for arm in ('reset','progress')}
    both=sum(all(t['qualified_success'] for t in r['pair']) for r in pairs)
    reset_only=counts['reset']-both;progress_only=counts['progress']-both;neither=len(pairs)-both-reset_only-progress_only
    assert len(rows)==240 and len(pairs)==224 and both==131 and counts==dict(reset=131,progress=190)
    macros={'SourceCases':len(rows),'PairedCases':len(pairs),'MatchedPairs':both,'SourceStarts':audit['source_gate']['distinct_train_starts'],
        'ResetSuccesses':counts['reset'],'ProgressSuccesses':counts['progress'],'VerifiedTraces':audit['verified_traces'],
        'NativeFlags':f"{audit['native_flags_reproduced']:,}",'RGBChecks':audit['rendered_rgb_checks'],
        'MedianMAE':f"{audit['rgb_mae_median']:.3f}",'MaximumMAE':f"{audit['rgb_mae_maximum']:.3f}"}
    (paper/'measured.tex').write_text('% Generated from source receipts; never policy confirmation.\n'+''.join('\\newcommand{\\'+k+'}{'+str(v)+'\\xspace}\n' for k,v in macros.items()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.use14corefonts':True,'axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(7,2.4),layout='constrained')
    ax=axes[0];ax.bar(['Reset','Preserve progress'],[counts['reset'],counts['progress']],color=['#c46a32','#176f9b'])
    ax.set(ylabel='Strict source completions',ylim=(0,245),title='224 paired unfinished TRAIN cases')
    for i,v in enumerate(counts.values()):ax.text(i,v+4,f'{v}/224',ha='center')
    ax=axes[1];labels=['Both','Progress\nonly','Reset\nonly','Neither'];values=[both,progress_only,reset_only,neither]
    ax.bar(labels,values,color=['#176f9b','#58a4b0','#c46a32','#999999']);ax.set(ylabel='Paired source cases',ylim=(0,155),title='Matched selection keeps 131 pairs')
    for i,v in enumerate(values):ax.text(i,v+3,str(v),ha='center')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.savefig(paper/'source.pdf',metadata={'Creator':'Measured source report','Author':'Anonymous'});fig.savefig(paper/'source.png',dpi=180);plt.close(fig)
    confirmation_files=[]
    if a.confirmed:confirmation_files=confirmed_assets(paper,ev)
    sources=[ev/'collection-v1/records.json',ev/'preparation-v1/manifest.json',parity,fresh,cross,paper/'paper.tex',paper/'references.bib',paper/'measured.tex',paper/'source.pdf',*confirmation_files]
    compile_paper(paper,a.tools,sources,confirmed=a.confirmed,offline=a.offline)


def compile_paper(paper,tools,sources,*,confirmed,offline):
    build=ROOT.parent/'artifacts/rss_progress/paper_build';build.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['TEXINPUTS']=str(tools)+os.pathsep+env.get('TEXINPUTS','')
    command=[str(tools/'tectonic'),'--keep-logs','--outdir',str(build),str(paper/'paper.tex')]
    if offline:command.insert(1,'--only-cached')
    result=subprocess.run(command,cwd=paper,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (build/'build.log').write_text(result.stdout);print(result.stdout,flush=True);result.check_returncode()
    import shutil
    shutil.copyfile(build/'paper.pdf',paper/'paper.pdf')
    atomic_json(paper/'build_receipt.json',dict(status='compiled_verified_confirmation' if confirmed else 'compiled_preliminary_source_results',created_at=utc_now(),
        sources={str(p.relative_to(ROOT)):file_sha256(p) for p in sources},
        compiler_sha256=file_sha256(tools/'tectonic'),official_template_sha256=file_sha256(tools/'IEEEtran.cls'),
        pdf_sha256=file_sha256(paper/'paper.pdf'),policy_confirmation_complete=confirmed,submitted=False))


def confirmed_assets(paper,ev):
    import numpy as np
    import matplotlib.pyplot as plt
    publication=ROOT/'experiments/rich_supervision/rss_publication'
    path=publication/'results.json';result=json.loads(path.read_text());lock_path=ev/'final_lock.json';lock=json.loads(lock_path.read_text())
    assert result['status']=='passed' and result['verified_recordings']==result['native_final_checks']==1900
    assert result['lock_sha256']==file_sha256(lock_path) and result['independent_initializations']==50
    human_path=ev/'human_review_completion.json';human=json.loads(human_path.read_text());assert human['status']=='complete' and human['review_count']==40
    d=result['arms']['D'];ci=d['paired_95percent_case_interval']
    commands=dict(FrozenScore=f"{result['frozen_success']*100:.1f}",ProposedScore=f"{d['success']*100:.1f}",
        OrdinaryScore=f"{result['arms']['ordinary']['success']*100:.1f}",PrimaryDifference=f"{d['difference']*100:.1f}",
        PrimaryLower=f"{ci[0]*100:.1f}",PrimaryUpper=f"{ci[1]*100:.1f}",SelectedPasses=lock['selection']['passes'],
        SelectedWeight=lock['selection']['preservation_weight'],HumanProgress=human['counts']['progress']['preserved'],
        HumanReset=human['counts']['reset']['preserved'])
    table=['% Generated from locked, fully verified confirmation.']
    table+=['\\newcommand{\\'+k+'}{'+str(v)+'\\xspace}' for k,v in commands.items()]
    table+=['\\newcommand{\\ConfirmationRows}{',f"Frozen & {result['frozen_success']*100:.1f} & --- & --- \\\\"]
    labels={'A':'Reset (A)','B':'Progress (B)','C':'Reset + keep (C)','D':'Progress + keep (D)','ordinary':'Ordinary','balanced':'Balanced'}
    for arm,m in result['arms'].items():
        lower,upper=m['paired_95percent_case_interval']
        table.append(f"{labels[arm]} & {m['success']*100:.1f} & {m['difference']*100:+.1f} & [{lower*100:+.1f}, {upper*100:+.1f}] \\\\")
    table.append('}')
    (paper/'confirmed.tex').write_text('\n'.join(table)+'\n')
    arms=list(labels);fig,axes=plt.subplots(1,2,figsize=(7,2.65),layout='constrained',gridspec_kw={'width_ratios':[1,1.2]})
    values=[result['frozen_success']]+[result['arms'][k]['success'] for k in arms]
    axes[0].bar(range(7),np.asarray(values)*100,color=['#666666']+['#176f9b']*6,alpha=.8)
    for i,k in enumerate(arms,1):
        ys=result['arms'][k]['fit_seed_success'];axes[0].scatter(i+np.asarray([-.15,0,.15]),np.asarray(ys)*100,c=['#eab464','#b35034','#162d3d'],s=12,zorder=3)
    axes[0].set(xticks=range(7),xticklabels=['Frozen','A','B','C','D','Ord.','Bal.'],ylabel='Task completion (%)',ylim=(0,100),title='Fresh locked confirmation')
    for i,v in enumerate(values):axes[0].text(i,v*100+2,f'{v*100:.1f}',ha='center',fontsize=8)
    for i,k in enumerate(arms):
        m=result['arms'][k];lo,hi=m['paired_95percent_case_interval'];v=m['difference']
        axes[1].errorbar(v*100,i,xerr=[[100*(v-lo)],[100*(hi-v)]],fmt='o',color='#176f9b',markersize=4,capsize=2)
    axes[1].axvline(0,color='#666666',linestyle='--',linewidth=1)
    axes[1].set(yticks=range(6),yticklabels=['A','B','C','D','Ordinary','Balanced'],xlabel='Difference from frozen (percentage points)',title='Paired 95% case intervals',xlim=(-29,8));axes[1].invert_yaxis()
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8)
    fig.savefig(paper/'confirmation.pdf',metadata={'Author':'Anonymous'});fig.savefig(paper/'confirmation.png',dpi=180);plt.close(fig)
    return [path,lock_path,human_path,paper/'confirmed.tex',paper/'confirmation.pdf']


if __name__=='__main__':main()
