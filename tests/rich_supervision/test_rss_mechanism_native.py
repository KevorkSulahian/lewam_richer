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
    directory = fresh / "development"
    directory.mkdir(parents=True)
    records = []
    for index in range(30):
        episode = f"development_{index:03d}"
        xml_path = directory / f"{episode}.xml"
        state_path = directory / f"{episode}.npy"
        xml_path.write_text(f"<mujoco><episode name='{episode}'/></mujoco>")
        np.save(state_path, np.full(45, index, dtype=np.float64))
        records.append(dict(episode_id=episode, partition="development",
            xml_file=f"development/{episode}.xml", state_file=f"development/{episode}.npy",
            reset_seed=1000 + index, xml_sha256=file_sha256(xml_path),
            initial_state_sha256=array_hash(np.load(state_path))))
    (fresh / "development.json").write_text(json.dumps(dict(status="passed", partition="development", records=records)))
    (fresh / "manifest.json").write_text(json.dumps(dict(status="passed", development_cases=30,
        partitions={"development": file_sha256(fresh / "development.json")})))
    return fresh


def test_development_reset_uses_saved_fresh_initialization(tmp_path):
    fresh = write_development_initializations(tmp_path)
    loaded_fresh, records = development_initializations(tmp_path)
    assert loaded_fresh == fresh

    class Runtime:
        def reset(self, xml, state, seed):
            self.current = state.copy()
            return xml, state.copy(), seed

        def state(self):
            return self.current.copy()

    item = records["development_000"]
    xml, state, seed = reset_development_initialization(Runtime(), fresh, item)
    assert xml == (fresh / item["xml_file"]).read_text()
    np.testing.assert_array_equal(state, np.load(fresh / item["state_file"]))
    assert seed == item["reset_seed"]


def test_development_reset_rejects_inexact_runtime_state(tmp_path):
    fresh = write_development_initializations(tmp_path)
    _, records = development_initializations(tmp_path)

    class Runtime:
        def reset(self, xml, state, seed):
            self.current = state + 1

        def state(self):
            return self.current

    with pytest.raises(AssertionError):
        reset_development_initialization(Runtime(), fresh, records["development_000"])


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


def test_reconstruct_stages_end_to_end_with_saved_initializations(tmp_path, monkeypatch):
    import h5py
    from types import SimpleNamespace
    import scripts.rich.diagnose_rss_mechanism as diagnostic
    from lewam.rich_supervision import square_corrections, square_runtime

    fresh = write_development_initializations(tmp_path)
    _, initializations = development_initializations(tmp_path)
    root = development_evaluation_root(tmp_path)
    for noise in (8107001, 8107002):
        for fit_key, passes in (("frozen", 0), ("ordinary_s7_w0", 5), ("D_s7_w5", 5)):
            directory = root / f"development_{fit_key}_p{passes}_n{noise}"
            directory.mkdir(parents=True)
            records = []
            for index in range(30):
                episode = f"development_{index:03d}"
                initial = np.load(fresh / initializations[episode]["state_file"])
                states = initial[None, :] + np.arange(8)[:, None] / 1000
                actions = np.zeros((8, 7))
                if fit_key != "frozen":
                    actions[2:, 0] = .3
                trace_path = directory / f"{episode}.npz"
                np.savez_compressed(trace_path, states=states, actions=actions)
                records.append(dict(episode_id=episode, steps=8, success=False,
                    trace_sha256=file_sha256(trace_path)))
            (directory / "outcome.json").write_text(json.dumps(dict(status="passed",
                case_id=directory.name, partition="development", fit_key=fit_key, passes=passes,
                flow_seed=noise, episodes=30, records=records)))

    source = tmp_path / "datasets/square/ph/demo_v15.hdf5"
    source.parent.mkdir(parents=True)
    with h5py.File(source, "w") as raw:
        raw.create_group("data").attrs["env_args"] = "{}"
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "lewam_config.json").write_text(json.dumps(dict(
        action_mean=np.zeros(7).tolist(), action_std=np.ones(7).tolist())))

    class Runtime:
        instances = []

        def __init__(self, metadata):
            self.env = SimpleNamespace(env=self)
            self.resets = []
            self.restores = []
            self.closed = False
            self.current = None
            self.instances.append(self)

        def reset(self, xml, state, seed):
            self.resets.append((xml, state.copy(), seed))
            self.current = state.copy()
            return np.zeros((224, 224, 3), dtype=np.uint8)

        def restore(self, state):
            self.restores.append(state.copy())
            self.current = state.copy()

        def state(self):
            return self.current.copy()

        def close(self):
            self.closed = True

    def scene(runtime):
        pose = np.eye(4)
        pose[2, 3] = runtime.current[0]
        return dict(success=False, grasp=False, eef=pose, nut=pose, peg=pose)

    monkeypatch.setattr(diagnostic, "DATASET_SHA256", file_sha256(source))
    monkeypatch.setattr(diagnostic, "scene", scene)
    monkeypatch.setattr(square_runtime, "SquareRuntime", Runtime)
    monkeypatch.setattr(square_corrections, "source_root", lambda storage: checkpoint)
    output = tmp_path / "stage-output"
    output.mkdir()
    commits = []
    diagnostic.reconstruct_stages(tmp_path, output, lambda: commits.append(True))

    result = json.loads((output / "development_stages.json").read_text())
    assert result["status"] == "complete_saved_states_only"
    assert result["simulator_actions"] == result["rollouts"] == 0
    assert len(result["rows"]) == 180 and commits == [True]
    assert len({(r["episode_id"], r["noise_seed"], r["fit_key"]) for r in result["rows"]}) == 180
    assert all(r["divergence_step"] is None and r["reconstructed_step"] == 7
               for r in result["rows"] if r["fit_key"] == "frozen")
    assert all(r["divergence_step"] == r["reconstructed_step"] == 0
               for r in result["rows"] if r["fit_key"] != "frozen")
    assert all(r["stage"] == "not_grasped" and r["simulator_actions"] == 0 for r in result["rows"])
    runtime = Runtime.instances[0]
    assert runtime.closed and len(runtime.resets) == len(runtime.restores) == 180
    assert runtime.resets[0][2] == 1000
    np.testing.assert_array_equal(runtime.restores[0], np.full(45, 7 / 1000))
    np.testing.assert_array_equal(runtime.restores[30], np.zeros(45))
