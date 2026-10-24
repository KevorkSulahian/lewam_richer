import hashlib
import pytest
from lewam.rich_supervision.rss_artifacts import publication_inventory,verify_download


def inventory():
    return {name:dict(bytes=3,sha256=hashlib.sha256(b'abc').hexdigest()) for name in
        ('results.json','artifact_checks.json','viewer/index.html','viewer/viewer.json','success.pdf','success.png','RSS_RESULTS_REPORT.md')}


def test_bounded_complete_package_and_corruption():
    rows=inventory();assert publication_inventory(rows)==21
    assert verify_download(b'abc',rows['results.json'])
    with pytest.raises(ValueError):verify_download(b'abd',rows['results.json'])
    rows.pop('results.json')
    with pytest.raises(ValueError):publication_inventory(rows)


@pytest.mark.parametrize('name',['../escape','/absolute','viewer/../escape','viewer\\escape','viewer//escape'])
def test_untrusted_remote_paths_cannot_escape(name):
    rows=inventory();rows[name]=rows['results.json']
    with pytest.raises(ValueError):publication_inventory(rows)


def test_egress_reservation_cannot_silently_expand():
    rows=inventory();rows['results.json']['bytes']=2*1024**3
    with pytest.raises(ValueError):publication_inventory(rows)


def test_content_addressed_receipt_retry_preserves_prior_snapshot(tmp_path):
    from lewam.rich_supervision.rss_artifacts import archive_receipt
    class Volume:
        def __init__(self):self.files={};self.uploads=0
        def read_file(self,path):
            if path not in self.files:raise FileNotFoundError(path)
            yield self.files[path]
        def batch_upload(self):return self
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def put_file(self,path,remote):
            assert remote not in self.files
            self.files[remote]=path.read_bytes();self.uploads+=1
    volume=Volume();path=tmp_path/'receipt.json';path.write_bytes(b'{"status":"passed"}')
    first=archive_receipt(volume,path,'/results/run');assert archive_receipt(volume,path,'/results/run')==first
    assert volume.uploads==1
    path.write_bytes(b'{"status":"passed","shutdown":true}')
    second=archive_receipt(volume,path,'/results/run');assert second['path']!=first['path']
    assert volume.uploads==2 and volume.files[first['path']]==b'{"status":"passed"}'
