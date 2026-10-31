import json

from scripts.rich.collect_paired_full_v2 import write_progress


def test_progress_is_atomically_replaceable(tmp_path):
    path=tmp_path/'progress.json'
    write_progress(path,dict(completed=1))
    write_progress(path,dict(completed=2))
    assert json.loads(path.read_text())==dict(completed=2)
    assert not path.with_suffix('.tmp').exists()
