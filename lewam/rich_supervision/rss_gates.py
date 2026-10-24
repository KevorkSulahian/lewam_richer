"""Filesystem gates shared by the RSS fit and confirmation entrypoints."""
from pathlib import Path
import json
from .rss_study import output_root
from .rss_fitting import human_gate
from .rss_review import review_complete
from .provenance import file_sha256


def require_human_review(storage):
    root=output_root(storage);directory=root/'human_review-v1'
    receipt=json.loads((directory/'completion.json').read_text())
    manifest=json.loads((root/'preparation-v1/review/review.json').read_text())
    human_gate(receipt,manifest['manifest_sha256'])
    annotations=json.loads((directory/'human_annotations.json').read_text())
    assert review_complete(annotations,manifest)
    assert file_sha256(directory/'human_annotations.json')==receipt['annotations_sha256']
    for row in receipt['archive_readback']:
        path=Path(storage)/row['path'].lstrip('/')
        assert path.resolve().is_relative_to(directory.resolve())
        assert file_sha256(path)==row['sha256']
    return receipt


def require_fitting(storage):
    root=output_root(storage)
    require_human_review(storage)
    assert json.loads((root/'preparation-v1/manifest.json').read_text())['status']=='passed'
    assert json.loads((root/'engineering-v1/parity.json').read_text())['status']=='passed'
    manifest=root/'fresh-evaluation-v1/manifest.json'
    assert json.loads(manifest.read_text())['status']=='passed'
    return file_sha256(manifest)
