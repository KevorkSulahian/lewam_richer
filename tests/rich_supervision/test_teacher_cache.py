"""Meaningful failures: leakage, source/crop invalidation and corrupt shards."""
import json
import numpy as np
import pytest
from lewam.rich_supervision.teacher_cache import write_shard, read_shard

def fixture():
    split = dict(sha256='split', dataset_sha256='dataset', partitions={'train':['a'], 'validation':['b'], 'test':['c']})
    row = dict(dataset_sha256='dataset', split_sha256='split', partition='train', episode_id='a',
        frame_index_episode=0, camera_view='pixels', source_rgb_sha256='rgb', crop_bank_sha256='bank',
        crop_index=0, crop_top_left=[11,11], crop_size=202, crop_rgb_sha256='crop',
        preprocessing_sha256='preprocess', teacher_revision='revision', teacher_weights_sha256='weights',
        runtime_sha256='runtime', precision='bfloat16', dimension=768)
    vectors=np.zeros((1,768),np.float32);vectors[0,0]=1.
    return split,row,vectors

def test_roundtrip_and_stale_crop(tmp_path):
    split,row,vectors=fixture();path=tmp_path/'cache'
    write_shard(path,[row],vectors,split,'train')
    assert np.array_equal(read_shard(path,[row],split,'train'),vectors)
    with pytest.raises(ValueError,match='Stale'):
        read_shard(path,[dict(row,crop_top_left=[0,0])],split,'train')
    with pytest.raises(FileExistsError):write_shard(path,[row],vectors,split,'train')

def test_reject_leakage_duplicates_and_invalid_vectors(tmp_path):
    split,row,vectors=fixture()
    for rows,values in [([dict(row,episode_id='c')],vectors),([dict(row,partition='test')],vectors),
                        ([row,row],np.repeat(vectors,2,axis=0)),([row],vectors*np.nan),([row],vectors*0)]:
        with pytest.raises(ValueError):write_shard(tmp_path/'bad',rows,values,split,'train')
        assert not (tmp_path/'bad').exists()

def test_reader_rejects_corruption_and_missing_rows(tmp_path):
    split,row,vectors=fixture();path=tmp_path/'cache';write_shard(path,[row],vectors,split,'train')
    (path/'vectors.npy').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):read_shard(path,[row],split,'train')
    (path/'rows.json').unlink()
    with pytest.raises(FileNotFoundError):read_shard(path,[row],split,'train')

def test_test_partition_cannot_be_requested(tmp_path):
    split,row,vectors=fixture()
    with pytest.raises(ValueError,match='forbidden'):read_shard(tmp_path,[row],split,'test')
