"""Validate the real user's completed blinded audit and preserve it privately."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_review import review_complete,validate_annotation
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
ART=ROOT.parent/'artifacts/rss_progress';EV=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID


def main():
    import modal
    manifest=json.loads((ART/'review/review.json').read_text())
    key=json.loads((ART/'private_review_key.json').read_text())
    annotations=ART/'human_annotations.json'  # QA uses a different, deliberately excluded file.
    rows=json.loads(annotations.read_text())
    assert review_complete(rows,manifest),'All40 user judgments must be saved for this exact manifest'
    assert key['manifest_sha256']==manifest['manifest_sha256']
    records=json.loads((EV/'collection-v1/records.json').read_text())
    by_source={r['takeover_id']:r for r in records};assignments={r['case_id']:r for r in key['assignments']}
    comparisons=[];counts={arm:dict(preserved=0,discarded=0,ambiguous=0) for arm in ('reset','progress')}
    for row in rows:
        validate_annotation(row,manifest);assignment=assignments[row['case_id']]
        pair=by_source[assignment['takeover_id']]
        for side,arm in assignment['mapping'].items():
            source=next(r for r in pair['pair'] if r['arm']==arm)
            auto=('discarded' if source['grasp_lost_before_success_within_20'] else 'preserved') if source['stable_grasp_at_takeover'] else 'ambiguous'
            human=row[side];counts[arm][human]+=1
            comparisons.append(dict(case_id=row['case_id'],arm=arm,human=human,
                automatic_grasp_label=auto,comparable=auto!='ambiguous' and human!='ambiguous',agree=auto==human))
    comparable=[r for r in comparisons if r['comparable']]
    receipt=dict(status='complete',completion_gate=True,review_count=len(rows),reviewers=1,
        annotations_sha256=file_sha256(annotations),manifest_sha256=manifest['manifest_sha256'],
        counts=counts,comparable_grasp_judgments=len(comparable),matching_grasp_judgments=sum(r['agree'] for r in comparable),
        automatic_label_limitation='First20-step grasp loss is narrower than human judgment of useful progress. Ambiguous judgments excluded from agreement denominator.',
        source_selection_changed=False,inter_rater_reliability_established=False,policy_fitting_submitted=False,created_at=utc_now())
    # Keep free-text notes, reviewer rows and unblinding details outside Git/public root.
    private=ART/'human_review_receipt.json';atomic_json(private,receipt)
    comparisons_path=ART/'human_review_comparisons.json';atomic_json(comparisons_path,comparisons)
    remote='/results/rich_supervision/modal/'+RUN_ID+'/human_review-v1/'
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    with volume.batch_upload() as upload:
        for path in (annotations,private,comparisons_path):upload.put_file(path,remote+path.name)
    import hashlib
    verified=[]
    for path in (annotations,private,comparisons_path):
        data=b''.join(volume.read_file(remote+path.name));assert hashlib.sha256(data).hexdigest()==file_sha256(path)
        verified.append(dict(path=remote+path.name,sha256=file_sha256(path),bytes=len(data)))
    receipt.update(archive_readback=verified)
    atomic_json(EV/'human_review_completion.json',receipt)
    with volume.batch_upload() as upload:
        upload.put_file(EV/'human_review_completion.json',remote+'completion.json')
    completion_bytes=b''.join(volume.read_file(remote+'completion.json'))
    assert hashlib.sha256(completion_bytes).hexdigest()==file_sha256(EV/'human_review_completion.json')
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':main()
