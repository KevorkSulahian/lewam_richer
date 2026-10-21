import numpy as np
import pytest
from lewam.rich_supervision.matched import checkpoint_spec, verify_checkpoint, paired_counts


def test_fixed_checkpoint_allowlist_rejects_other_weights(tmp_path):
    with pytest.raises(ValueError): checkpoint_spec('../other')
    policy, _ = checkpoint_spec('ordinary')
    folder = tmp_path / 'checkpoints' / policy
    folder.mkdir(parents=True)
    (folder / 'lewam_best.pt').write_bytes(b'wrong checkpoint')
    with pytest.raises(ValueError, match='predeclared'): verify_checkpoint(tmp_path, 'ordinary')


def test_paired_counts_preserve_gains_losses_and_order():
    frozen = np.array([True] * 16 + [False] * 4)
    candidate = frozen.copy(); candidate[[2, 5, 17]] = ~candidate[[2, 5, 17]]
    assert paired_counts(frozen, candidate) == {
        'both_success': 14, 'both_failure': 3, 'gained': 1, 'lost': 2,
        'net': -1, 'gained_indices': [17], 'lost_indices': [2, 5]}
    with pytest.raises(ValueError): paired_counts(frozen[:19], candidate[:19])
    with pytest.raises(ValueError): paired_counts(frozen.astype(int), candidate)
