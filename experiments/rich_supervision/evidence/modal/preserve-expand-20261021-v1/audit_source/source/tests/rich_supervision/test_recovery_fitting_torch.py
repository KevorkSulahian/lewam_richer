import numpy as np
import pytest
torch=pytest.importorskip('torch')
from lewam.rich_supervision.recovery_fitting import sample_batch
from lewam.train.datasets import TrajectoryDataset


def test_cached_sampler_matches_native_temporal_targets_at_real_episode_boundaries():
    frames=torch.arange(24,dtype=torch.float32).reshape(8,3)
    actions=torch.arange(49,dtype=torch.float32).reshape(7,7)/10
    native=TrajectoryDataset(frames,actions,torch.arange(7),torch.zeros(7,dtype=torch.int64),
        7-torch.arange(7),torch.arange(7),2,1,10,1,5,'none',10)
    batch,ids=sample_batch([dict(identity='train_only',features=frames,actions=actions)],np.random.default_rng(7),32)
    assert {row for _,row in ids}==set(range(7))
    for i,(identity,row) in enumerate(ids):
        assert identity=='train_only'
        for actual,expected in zip(batch,native[row][:6]):torch.testing.assert_close(actual[i],expected)
