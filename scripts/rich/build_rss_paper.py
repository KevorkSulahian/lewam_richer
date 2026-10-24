"""Build the anonymous preliminary RSS manuscript from measured source receipts."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tools',type=Path,default=ROOT.parent/'artifacts/rss_progress/paper_tools')
    a=p.parse_args();paper=ROOT/'docs/rss2027';ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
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
    plt.rcParams.update({'font.size':9,'pdf.use14corefonts':True})
    fig,axes=plt.subplots(1,2,figsize=(7,2.4),layout='constrained')
    ax=axes[0];ax.bar(['Reset','Preserve progress'],[counts['reset'],counts['progress']],color=['#c46a32','#176f9b'])
    ax.set(ylabel='Strict source completions',ylim=(0,245),title='224 paired unfinished TRAIN cases')
    for i,v in enumerate(counts.values()):ax.text(i,v+4,f'{v}/224',ha='center')
    ax=axes[1];labels=['Both','Progress\nonly','Reset\nonly','Neither'];values=[both,progress_only,reset_only,neither]
    ax.bar(labels,values,color=['#176f9b','#58a4b0','#c46a32','#999999']);ax.set(ylabel='Paired source cases',ylim=(0,155),title='Matched selection keeps 131 pairs')
    for i,v in enumerate(values):ax.text(i,v+3,str(v),ha='center')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.savefig(paper/'source.pdf',metadata={'Creator':'Measured source report','Author':'Anonymous'});fig.savefig(paper/'source.png',dpi=180);plt.close(fig)
    build=ROOT.parent/'artifacts/rss_progress/paper_build';build.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['TEXINPUTS']=str(a.tools)+os.pathsep+env.get('TEXINPUTS','')
    result=subprocess.run([str(a.tools/'tectonic'),'--keep-logs','--outdir',str(build),str(paper/'paper.tex')],cwd=paper,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (build/'build.log').write_text(result.stdout);print(result.stdout,flush=True);result.check_returncode()
    import shutil
    shutil.copyfile(build/'paper.pdf',paper/'paper.pdf')
    atomic_json(paper/'build_receipt.json',dict(status='compiled_preliminary_source_results',created_at=utc_now(),
        sources={str(p.relative_to(ROOT)):file_sha256(p) for p in [ev/'collection-v1/records.json',ev/'preparation-v1/manifest.json',parity,fresh,cross,paper/'paper.tex',paper/'references.bib',paper/'measured.tex',paper/'source.pdf']},
        compiler_sha256=file_sha256(a.tools/'tectonic'),official_template_sha256=file_sha256(a.tools/'IEEEtran.cls'),
        pdf_sha256=file_sha256(paper/'paper.pdf'),policy_confirmation_complete=False,submitted=False))


if __name__=='__main__':main()
