import json
import numpy as np
import pytest

from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.rss_mechanism import PHASES, episode_partition
from lewam.rich_supervision.square import array_hash
from scripts.rich.diagnose_rss_mechanism import (
    development_evaluation_root, development_initializations, fit_phase, fit_readouts,
    native_loader_pair, phase_vector, predict_phase, reset_development_initialization,
)


def test_development_rollouts_use_results_not_evaluation_setup(tmp_path):
    assert development_evaluation_root(tmp_path) == (
        tmp_path / "results/rich_supervision/modal/rss-progress-20261024-v1/evaluations"
    )


def write_development_initializations(tmp_path):
    fresh = tmp_path / "results/rich_supervision/modal/rss-progress-20261024-v1/fresh-evaluation-v2"
    fresh.mkdir(parents=True)
    records = []
    for index in range(30):
        episode = f"development_{index:03d}"
        xml_path = fresh / f"{episode}.xml"
        state_path = fresh / f"{episode}.npy"
        xml_path.write_text(f"<mujoco><episode name='{episode}'/></mujoco>")
        np.save(state_path, np.asarray([index, index + .5]))
        records.append(dict(episode_id=episode, xml_file=xml_path.name, state_file=state_path.name,
            reset_seed=1000 + index, xml_sha256=file_sha256(xml_path),
            initial_state_sha256=array_hash(np.load(state_path))))
    (fresh / "development.json").write_text(json.dumps(dict(status="passed", partition="development", records=records)))
    (fresh / "manifest.json").write_text(json.dumps(dict(status="passed",
        partitions={"development": file_sha256(fresh / "development.json")})))
    return fresh


def test_development_reset_uses_saved_fresh_initialization(tmp_path):
    fresh = write_development_initializations(tmp_path)
    loaded_fresh, records = development_initializations(tmp_path)
    assert loaded_fresh == fresh

    class Runtime:
        def reset(self, xml, state, seed):
            return xml, state.copy(), seed

    item = records["development_000"]
    xml, state, seed = reset_development_initialization(Runtime(), fresh, item)
    assert xml == (fresh / item["xml_file"]).read_text()
    np.testing.assert_array_equal(state, np.load(fresh / item["state_file"]))
    assert seed == item["reset_seed"]


def test_development_initializations_require_manifest_linkage(tmp_path):
    fresh = write_development_initializations(tmp_path)
    partition = json.loads((fresh / "development.json").read_text())
    partition["records"][0]["reset_seed"] += 1
    (fresh / "development.json").write_text(json.dumps(partition))
    with pytest.raises(AssertionError):
        development_initializations(tmp_path)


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
