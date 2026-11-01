"""Build and audit the separate extended manuscript without editing the frozen paper."""
import hashlib,json,os,re,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'docs/research_update_20261101'
BUILD=ROOT.parent/'artifacts/research_v2/paper_update_build_v4'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import pymupdf
    original=json.loads((ROOT/'docs/rss2027/build_receipt.json').read_text())
    assert sha(ROOT/'docs/rss2027/paper.pdf')==original['pdf_sha256']=='e8ff53f3e8bf620990bb12c1895bc05c6d0cb03ec5f06ea9b74b9717644b5504'
    for path,h in original['sources'].items():assert sha(ROOT/path)==h,path
    # Preserve exact confirmed measurements/figures and bibliography in the copy.
    for name in ['measured.tex','confirmed.tex','references.bib','source.pdf','confirmation.pdf']:
        assert sha(PAPER/name)==sha(ROOT/'docs/rss2027'/name)
    partial=json.loads((ROOT/'experiments/rich_supervision/research_v2/spatial_residual_partial_results/summary.json').read_text())
    assert partial['scores']==dict(pooled_ordinary=45,spatial_ordinary=45)
    assert partial['fits']['spatial_rich']['cursor']==5000 and partial['screen_passed'] is None
    evidence=[]
    for link in re.findall(r'\]\(([^)]+)\)',(PAPER/'RESEARCH_LEDGER.md').read_text()):
        path=(PAPER/link).resolve();assert path.exists();evidence.append(path)
    q=json.loads((ROOT/'experiments/rich_supervision/research_v2/paired_collection_v2_results/summary.json').read_text())
    assert q['collection_gate_passed'] and q['independently_verified_pairs']==331
    assert sum(r['steps'] for r in q['outcomes'])==1035
    qtext=(PAPER/'qualification_v2.tex').read_text()
    for r in q['outcomes']:
        line=f"{r['episode'].replace('_',chr(92)+'_')} & {r['steps']} & {r['teacher_steps']} & {r['student_steps_after_handback']} & {int(r['success'])}"
        assert line in qtext,line
    full_path=ROOT/'experiments/rich_supervision/research_v2/paired_collection_full_results/summary.json'
    full=json.loads(full_path.read_text())
    assert (full['episodes'],full['total_actions'],full['paired_rows'],full['handbacks'],full['successes'])==(64,15050,5208,34,49)
    assert full['collection_gate_passed'] is False and full['no_training'] is True
    terminal={r['episode'] for r in full['details'] if r['episode'] in full['no_handback_episodes'] and r['success']}
    assert terminal=={'demo_175','demo_185','demo_19','demo_43'}
    assert len(set(full['no_handback_episodes'])-terminal)==7
    evidence.append(full_path)
    tools=ROOT.parent/'artifacts/rss_progress/paper_tools';BUILD.mkdir(exist_ok=True)
    cmd=[str(tools/'tectonic'),'--only-cached','--keep-logs','--outdir',str(BUILD),str(PAPER/'paper.tex')]
    result=subprocess.run(cmd,cwd=PAPER,env=dict(os.environ,TEXINPUTS=str(tools)+os.pathsep),capture_output=True,text=True)
    (BUILD/'build.log').write_text(result.stdout+result.stderr);result.check_returncode()
    log=(BUILD/'paper.log').read_text()
    for bad in ['Overfull','undefined citations','undefined references']:
        assert bad not in log,bad
    document=pymupdf.open(BUILD/'paper.pdf')
    text='\n'.join(p.get_text() for p in document)
    assert all(len(p.get_text().strip())>200 for p in document),'Mostly empty/orphan page'
    assert document.metadata['author']=='Anonymous'
    assert all(word in text for word in ['43/48','41/48','0.1698','0.0038','0.0829','487','331','73','236','45/48','5,000'])
    assert not any(word in text for word in ['/home/hero','127.0.0.1','Kevork','Sulahian'])
    font_types=sorted({f[2] for p in document for f in p.get_fonts()});assert font_types==['Type1']
    for p in document:
        assert not [link for link in p.get_links() if link.get('uri')]
        for block in p.get_text('blocks'):
            assert block[0]>=0 and block[1]>=0 and block[2]<=p.rect.width+1 and block[3]<=p.rect.height+1
    for i,p in enumerate(document):p.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(BUILD/f'page_{i+1}.png')
    contact=pymupdf.open();page=contact.new_page(width=918,height=((len(document)+2)//3)*396)
    for i,p in enumerate(document):
        pix=p.get_pixmap(matrix=pymupdf.Matrix(.5,.5));page.insert_image(pymupdf.Rect((i%3)*306,(i//3)*396,(i%3+1)*306,(i//3+1)*396),stream=pix.tobytes('png'))
    page.get_pixmap().save(BUILD/'contact_sheet.png')
    shutil.copyfile(BUILD/'paper.pdf',PAPER/'paper.pdf')
    sources=[*PAPER.glob('*.tex'),PAPER/'references.bib',PAPER/'source.pdf',PAPER/'confirmation.pdf',PAPER/'RESEARCH_LEDGER.md',*evidence]
    receipt=dict(status='compiled_extended_working_paper',pages=len(document),font_types=font_types,
                 frozen_original_unchanged=True,original_pdf_sha256=original['pdf_sha256'],pdf_sha256=sha(PAPER/'paper.pdf'),
                 sources={str(p.relative_to(ROOT)):sha(p) for p in sources},compiler_sha256=sha(tools/'tectonic'),
                 source_figure_and_confirmed_macros_unchanged=True,qualification_table_independently_bound=True,
                 clipping_or_overfull_boxes=False,underfull_warnings_present='Underfull' in log,
                 submitted=False,venue_page_limit_checked=False,visual_review='pending',
                 limitation='Extended appendix; not certified as a short-paper submission. Development and engineering results are not confirmation.')
    (PAPER/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='sources'},indent=2))
if __name__=='__main__':main()
