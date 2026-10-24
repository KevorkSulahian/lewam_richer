"""Bounded publication readback contract; never executes policy inference."""
from pathlib import PurePosixPath
import hashlib

MAX_PUBLICATION_BYTES=2*1024**3


def publication_inventory(manifest):
    if not isinstance(manifest,dict) or not manifest:raise ValueError('Empty publication manifest')
    total=0
    for name,entry in manifest.items():
        path=PurePosixPath(name)
        if not name or path.is_absolute() or '..' in path.parts or str(path)!=name or '\\' in name:
            raise ValueError('Unsafe publication path')
        if not isinstance(entry.get('bytes'),int) or isinstance(entry['bytes'],bool) or entry['bytes']<0:
            raise ValueError('Invalid artifact size')
        digest=entry.get('sha256','')
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Invalid artifact hash')
        total+=entry['bytes']
    if total>MAX_PUBLICATION_BYTES:raise ValueError('Readback exceeds reserved 2GiB egress scope')
    if not {'results.json','artifact_checks.json','viewer/index.html','viewer/viewer.json','success.pdf','success.png','RSS_RESULTS_REPORT.md'}<=manifest.keys():
        raise ValueError('Incomplete publication package')
    return total


def verify_download(data,entry):
    if len(data)!=entry['bytes'] or hashlib.sha256(data).hexdigest()!=entry['sha256']:
        raise ValueError('Publication content hash/size mismatch')
    return True


def archive_receipt(volume,local,remote_root):
    """Content-address receipt snapshots; retries never overwrite older evidence."""
    data=local.read_bytes();digest=hashlib.sha256(data).hexdigest()
    remote=remote_root.rstrip('/')+'/readbacks/'+local.stem+'_'+digest+'.json'
    try:existing=b''.join(volume.read_file(remote))
    except FileNotFoundError:
        with volume.batch_upload() as upload:upload.put_file(local,remote)
        existing=b''.join(volume.read_file(remote))
    if existing!=data:raise ValueError('Receipt archive readback mismatch')
    return dict(path=remote,sha256=digest,bytes=len(data))
