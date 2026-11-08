import copy

import numpy as np
import pytest
import torch

from weight_space_repair.discovery import validate_contract, verify_trace
from weight_space_repair.discovery_viewer import wilson, load_verified


def test_discovery_scope_and_hash_gates(tmp_path):
    from weight_space_repair.checkpoints import sha256_file
    source = tmp_path / "source"; source.write_text("source")
    path = str(source)
    c = dict(partition="discovery", paid_cap_usd=0, retries=0, horizon=400,
        cases=[dict(environment_seed=1, flow_seed=2)], maximum_seconds=1200,
        maximum_case_seconds=90, hashes={path: sha256_file(source)},
        checkpoint=path, config=path, dataset=path, excluded_initializations=[path])
    validate_contract(c)
    for key, value in (("partition", "confirmation"), ("paid_cap_usd", 1), ("retries", 1),
                       ("maximum_seconds", 1201), ("cases", c["cases"]*2)):
        bad = {**c, key: value}
        with pytest.raises(ValueError):
            validate_contract(bad)
    source.write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_contract(c)


def test_saved_native_noise_replays_and_bad_lengths_stop():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight = torch.nn.Parameter(torch.ones(1))
        def predict_actions(self, z, pad, *, action_noise):
            return action_noise + self.weight
    model = Model()
    trace = dict(rgb=np.zeros((3, 4, 4, 3), np.uint8), states=np.zeros((2, 3)),
        final_state=np.zeros(3), actions=np.zeros((2, 7)), z=np.zeros((1, 2, 3), np.float32),
        noise=np.zeros((1, 10, 7), np.float32), chunk=np.ones((1, 10, 7), np.float32),
        pad=np.zeros((1, 2), bool))
    verify_trace(model, trace, dict(steps=2))
    bad = copy.deepcopy(trace); bad["chunk"][0, 0, 0] += .01
    with pytest.raises(ValueError, match="replay differs"):
        verify_trace(model, bad, dict(steps=2))
    with pytest.raises(ValueError, match="unaligned"):
        verify_trace(model, trace, dict(steps=3))


def test_discovery_interval_and_incomplete_reporting(tmp_path):
    import json
    lo, hi = wilson(8, 16)
    assert lo == pytest.approx(.2799956, abs=1e-6)
    assert hi == pytest.approx(.7200044, abs=1e-6)
    with pytest.raises(ValueError):
        wilson(0, 0)
    (tmp_path / "completion.json").write_text(json.dumps(dict(status="incomplete", partition="discovery")))
    with pytest.raises(ValueError, match="completed discovery"):
        load_verified(tmp_path)
