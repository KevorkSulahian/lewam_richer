import json
import numpy as np
import pytest

from lewam.rich_supervision.rss_mechanism import PHASES, episode_partition
from scripts.rich.diagnose_rss_mechanism import (
    development_evaluation_root, fit_phase, fit_readouts, native_loader_pair,
    phase_vector, predict_phase,
)


def test_development_rollouts_use_results_not_evaluation_setup(tmp_path):
    assert development_evaluation_root(tmp_path) == (
        tmp_path / "results/rich_supervision/modal/rss-progress-20261024-v1/evaluations"
    )


def test_native_loader_pair_excludes_collated_metadata():
    base = tuple(object() for _ in range(8))
    extra = tuple(object() for _ in range(8))
    loaded = ((base, {"row": [1]}), (extra, {"case_id": ["train_case"]}))
    assert native_loader_pair(loaded) == (base, extra)
    with pytest.raises(AssertionError):
        native_loader_pair(((base, None), (extra, {})))


def test_phase_readout_and_privileged_inputs_are_explicit():
    labels = np.asarray(["carry", "source_prefix", "frozen_policy", "release"])
    encoded = phase_vector(labels)
    assert encoded.shape == (4, len(PHASES) + 2)
    assert np.all(encoded.sum(axis=1) == 1)
    x = np.arange(64, dtype=float).reshape(8, 8)
    y = np.asarray([PHASES[i % len(PHASES)] for i in range(8)])
    model = fit_phase(x, y, 1.)
    assert set(predict_phase(model, x)) <= set(PHASES)


def test_readout_pipeline_keeps_audit_out_of_selection(tmp_path):
    cache = {key: [] for key in ("episode", "visual", "previous", "state", "target", "valid", "phase", "previous_phase")}
    for episode_index in range(93):
        for index, phase in enumerate(PHASES + PHASES[:4]):
            episode = f"demo_{episode_index}"
            previous = np.full(7, (index - 4) / 10)
            target = np.repeat((previous + .05)[None, :], 10, axis=0)
            cache["episode"].append(episode)
            cache["visual"].append(np.r_[previous, episode_index / 100])
            cache["previous"].append(previous)
            cache["state"].append(previous)
            cache["target"].append(target)
            cache["valid"].append(np.ones(10, bool))
            cache["phase"].append(phase)
            cache["previous_phase"].append("source_prefix")
    cache = {key: np.asarray(value) for key, value in cache.items()}
    calls = []
    result = fit_readouts(cache, tmp_path, lambda: calls.append(True))
    partition = json.loads((tmp_path / "partition.json").read_text())["partition"]
    assert partition == episode_partition([f"demo_{i}" for i in range(93)])
    assert result["status"] == "audit_scored_once"
    assert result["audit_reused_for_selection"] is False
    assert result["policy_optimizer_updates"] == 0
    assert set(result["baselines"]) == {"global_mean", "previous_action", "privileged_phase_mean"}
    assert len(result["visual_episode_relative_improvements"]) == 14
    assert len(calls) == 2
    assert (tmp_path / "audit_arrays.npz").is_file()
