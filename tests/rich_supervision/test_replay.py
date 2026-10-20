import numpy as np
import pytest
from lewam.rich_supervision.replay import array_sha256, compare_numeric, compare_hash_rows


def test_trace_finds_first_divergence_and_handles_inactive_nan_actions():
    left = np.zeros((4, 2, 7), dtype=np.float32)
    left[3, 1] = np.nan
    right = left.copy()
    assert compare_numeric(left, right)["equal"]
    right[2, 1, 3] = .25
    result = compare_numeric(left, right)
    assert result["first_unequal_index"] == [2, 1, 3]
    assert result["max_absolute_finite_difference"] == .25
    assert result["unequal_elements"] == 1
    right[0, 0, 0] = np.inf
    assert not compare_numeric(left, right)["nonfinite_pattern_equal"]
    with pytest.raises(ValueError): compare_numeric(left, right.astype(np.float64))


def test_hashes_cover_dtype_shape_and_every_environment():
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert array_sha256(x) == array_sha256(x.copy())
    assert array_sha256(x) != array_sha256(x.reshape(3, 2))
    assert array_sha256(x) != array_sha256(x.astype(np.float64))
    assert compare_hash_rows([["a", "b"], ["c", "d"]], [["a", "b"], ["c", "e"]]) == {
        "equal": False, "unequal_rows": 1, "first_unequal_step_env": [1, 1]}
    with pytest.raises(ValueError): compare_hash_rows([["a"]], [["a", "b"]])


def test_seed_enters_base_constructor_without_leaking_into_task_signature():
    from lewam.rich_supervision.replay import seeded_base_initializer
    class Base:
        def __init__(self, *, seed=None): self.seed = seed
    class Task(Base):
        # Mirrors ToolHang's restricted signature; Task(seed=...) is invalid.
        def __init__(self, task="toolhang"): super().__init__()
    counter = [0]
    Base.__init__ = seeded_base_initializer(Base.__init__, lambda: counter[0], 71000)
    assert Task().seed == 71000
    counter[0] = 1
    assert Task().seed == 71001
    with pytest.raises(TypeError): Task(seed=71001)


def test_full_trace_keeps_length_and_execution_mask_differences_explicit():
    from lewam.rich_supervision.replay import compare_trajectory
    left = np.zeros((3, 2, 2), dtype=np.float64)
    right = np.zeros((4, 2, 2), dtype=np.float64)
    active_l = np.ones((3, 2), bool); active_r = np.ones((4, 2), bool)
    active_l[0, 1] = active_r[0, 1] = False
    right[0, 1] = 99.  # unused output is not an executed action difference
    right[2, 0, 1] = .125
    result = compare_trajectory(left, right, active_l, active_r)
    assert result['shared_steps'] == 3 and not result['lengths_equal']
    assert result['all_emitted']['first_unequal_index'] == [0, 1, 0]
    assert result['executed']['first_unequal_step_env_feature'] == [2, 0, 1]
    assert result['executed']['max_absolute_finite_difference'] == .125
    active_r[1, 1] = False
    assert compare_trajectory(left, right, active_l, active_r)['first_execution_mask_difference'] == [1, 1]
    with pytest.raises(ValueError): compare_trajectory(left, right, active_l[:2], active_r)


def test_wait_mode_execution_masks_never_reactivate_skipped_environments():
    from lewam.rich_supervision.replay import validate_execution_masks
    masks = np.array([[1,1], [0,1], [0,1]], bool)
    term = np.array([[1,0], [0,0], [0,0]], bool)
    trunc = np.array([[0,0], [0,0], [0,1]], bool)
    validate_execution_masks(masks, term, trunc, [1,3])
    # A previous-step flag alone incorrectly reactivates env 0 at index 2.
    wrong = masks.copy(); wrong[2,0] = True
    with pytest.raises(ValueError): validate_execution_masks(wrong, term, trunc, [3,3])
    with pytest.raises(ValueError): validate_execution_masks(masks, term, trunc, [1,2])
