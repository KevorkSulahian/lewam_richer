"""Inspect compiled manuscript pages, fonts, anonymity and measured confirmation claims.

Run in an isolated environment with PyMuPDF; render pages outside Git for review.
"""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import pymupdf
    root=ROOT/'docs/rss2027';pdf=root/'paper.pdf';document=pymupdf.open(pdf)
    assert 1<=len(document)<=6 and document.metadata['author']=='Anonymous'
    text=' '.join(' '.join(p.get_text().split()) for p in document)
    assert '82.0' in text and '75.0' in text and '15.7' in text and '1.3' in text
    assert 'does not support' in text.lower() and 'pending' not in text.lower()
    for word in ('kevork','sulahian','/home/hero','github.com','127.0.0.1','Paper-ID ['):
        assert word.lower() not in text.lower(),word
    types=sorted({f[2] for p in document for f in p.get_fonts()});assert types==['Type1'],types
    references=[i+1 for i,p in enumerate(document) if 'REFERENCES' in p.get_text()]
    assert references == [len(document)], 'References must occupy the final single page'
    assert document[-1].get_text().lstrip().startswith('REFERENCES'), 'Reference page contains main content'
    assert len(document)-1 <= 5, 'Stage 1 permits at most five content pages'
    for page in document:
        assert tuple(page.rect)==(0,0,612,792)
        assert not [l for l in page.get_links() if l.get('uri')],'External link in blinded PDF'
    build=ROOT.parent/'artifacts/rss_progress/paper_build'
    for i,page in enumerate(document):page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(build/f'page_{i+1}.png')
    log=(build/'paper.log').read_text()
    assert 'Overfull' not in log and 'undefined citations' not in log and 'undefined references' not in log
    receipt=dict(status='passed_technical_checks_confirmed_manuscript',pdf_sha256=file_sha256(pdf),checked_at=utc_now(),
        pages=len(document),content_pages=len(document)-1,reference_pages=1,
        references_begin_page=references[0],font_types=types,anonymous_author=True,external_pdf_links=0,
        overfull_boxes=0,confirmed_results_explicit=True,policy_confirmation_complete=True,submitted=False,
        visual_review_images=str(build/'page_*.png'),limitation='Technical checks do not establish scientific novelty or submission readiness.')
    atomic_json(root/'validation.json',receipt);print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
