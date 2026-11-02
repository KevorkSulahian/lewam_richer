"""Build a separate RSS Stage1 candidate; never modifies the frozen original."""
import hashlib,json,os,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'docs/submission_20261102';BUILD=ROOT.parent/'artifacts/research_v2/submission_build_20261102'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    import pymupdf
    frozen=ROOT/'docs/rss2027';receipt=json.loads((frozen/'build_receipt.json').read_text())
    assert sha(frozen/'paper.pdf')==receipt['pdf_sha256']=='e8ff53f3e8bf620990bb12c1895bc05c6d0cb03ec5f06ea9b74b9717644b5504'
    for p,h in receipt['sources'].items():assert sha(ROOT/p)==h
    for name in ('measured.tex','confirmed.tex','references.bib','source.pdf','confirmation.pdf'):assert sha(PAPER/name)==sha(frozen/name)
    base=ROOT/'experiments/rich_supervision/research_v2'
    expected={'source_encoder_lock_results/summary.json':{'locked_ordinary':43,'locked_rich':41},'spatial_recovery_results/summary.json':{'pooled_ordinary':45,'pooled_rich':43,'spatial_ordinary':45,'spatial_rich':44},'corrective_weight_results/summary.json':{'ordinary':43,'weight1':41,'weight01':42}}
    for name,scores in expected.items():
        r=json.loads((base/name).read_text());assert not r['development_screen_passed']
        for key,v in scores.items():assert (r['scores'][key]['successes'] if isinstance(r['scores'][key],dict) else r['scores'][key])==v
    gap=json.loads((base/'teacher_gap_results/summary.json').read_text())
    assert not gap['comparisons']['memory_vs_observable']['screen_passed']
    assert abs(gap['scores']['memory']-.47102792147970457)<1e-12
    assert gap['scores']['persistence']<gap['scores']['memory']
    tools=ROOT.parent/'artifacts/rss_progress/paper_tools';BUILD.mkdir(exist_ok=True)
    run=subprocess.run([str(tools/'tectonic'),'--only-cached','--keep-logs','--outdir',str(BUILD),str(PAPER/'paper.tex')],cwd=PAPER,env=dict(os.environ,TEXINPUTS=str(tools)+os.pathsep),capture_output=True,text=True)
    (BUILD/'build.log').write_text(run.stdout+run.stderr);run.check_returncode();log=(BUILD/'paper.log').read_text()
    assert not any(x in log for x in ('Overfull','undefined references','undefined citations'))
    pdf=pymupdf.open(BUILD/'paper.pdf');assert len(pdf)==6,f'{len(pdf)} pages exceeds Stage1 candidate design'
    assert 'references' in pdf[5].get_text().lower() and 'references' not in pdf[4].get_text().lower()
    text='\n'.join(p.get_text() for p in pdf)
    assert all(x in text for x in ('43/48','41/48','42/48','45/48','44/48'))
    assert not any(x in text for x in ('Kevork','Sulahian','github.com','/home/hero','127.0.0.1'))
    assert pdf.metadata['author']=='Anonymous'
    fonts=sorted({f[2] for p in pdf for f in p.get_fonts()});assert fonts==['Type1']
    for i,p in enumerate(pdf):
        assert not any(x.get('uri') for x in p.get_links())
        for b in p.get_text('blocks'):assert 0<=b[0] and 0<=b[1] and b[2]<=p.rect.width+1 and b[3]<=p.rect.height+1
        p.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(BUILD/f'page_{i+1}.png')
    contact=pymupdf.open();page=contact.new_page(width=918,height=792)
    for i,p in enumerate(pdf):page.insert_image(pymupdf.Rect((i%3)*306,(i//3)*396,(i%3+1)*306,(i//3+1)*396),stream=p.get_pixmap(matrix=pymupdf.Matrix(.5,.5)).tobytes('png'))
    page.get_pixmap().save(BUILD/'contact_sheet.png');shutil.copyfile(BUILD/'paper.pdf',PAPER/'paper.pdf')
    result=dict(pages=6,content_pages=5,reference_pages=1,fonts=fonts,anonymous=True,external_links=False,overfull_or_clipped=False,frozen_original_unchanged=True,pdf_sha256=sha(PAPER/'paper.pdf'),sources={str(p.relative_to(ROOT)):sha(p) for p in list(PAPER.glob('*.tex'))+[PAPER/'references.bib',PAPER/'source.pdf',PAPER/'confirmation.pdf']},followup_scores_bound=True,visual_review='pending',submitted=False,venue_rules_url='https://roboticsconference.org/information/cfp/',venue_rules_checked='2026-11-02')
    (PAPER/'build_receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2))
if __name__=='__main__':main()
