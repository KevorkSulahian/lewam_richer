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
