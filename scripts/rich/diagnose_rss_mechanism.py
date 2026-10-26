"""One bounded TRAIN corrective observability/gradient audit. No policy updates or actions."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.rss_fitting import DEVELOPMENT_NOISE, EVALUATION_DIR
from lewam.rich_supervision.rss_mechanism import (
    RUN_ID, PHASES, PROBE_PARTITION_LABEL, PROBE_PARTITION_SEED, assert_train_records,
    episode_partition, episode_interval, evenly_spaced_starts, first_sustained_divergence,
    fit_masked_ridge, gradient_comparison, learnability_gate, masked_action_mse, mean_baseline,
    persistence_baseline, phase_scores, ridge_predict,
)
from lewam.rich_supervision.rss_study import output_root
from lewam.rich_supervision.square import DATASET_SHA256, array_hash, prepared_root
from lewam.rich_supervision.square_corrections import CONFIG_SHA, SOURCE_SHA, scene
from lewam.rich_supervision.transforms import stable_seed

RIDGE_ALPHAS = (1., 10., 100., 1000., 10000.)
GRADIENT_BATCHES = 8


def native_loader_pair(loaded):
    (base, base_metadata), (extra, extra_metadata) = loaded
    assert isinstance(base_metadata, dict) and isinstance(extra_metadata, dict)
    assert isinstance(base, (tuple, list)) and isinstance(extra, (tuple, list))
    assert len(base) == len(extra) == 8
    return base, extra


def development_evaluation_root(storage):
    return output_root(storage) / "evaluations"


def development_initializations(storage):
    fresh = output_root(storage) / EVALUATION_DIR
    manifest = json.loads((fresh / "manifest.json").read_text())
    partition = json.loads((fresh / "development.json").read_text())
    assert manifest["status"] == partition["status"] == "passed"
    assert manifest["development_cases"] == 30 and partition["partition"] == "development"
    assert file_sha256(fresh / "development.json") == manifest["partitions"]["development"]
    records = {row["episode_id"]: row for row in partition["records"]}
    expected = {f"development_{index:03d}" for index in range(30)}
    assert len(records) == len(partition["records"]) == 30 and set(records) == expected
    assert all(row["partition"] == "development" for row in records.values())
    return fresh, records


def reset_development_initialization(runtime, fresh, item):
    state_path = fresh / item["state_file"]
    xml_path = fresh / item["xml_file"]
    state = np.load(state_path, allow_pickle=False)
    assert state.shape == (45,) and np.isfinite(state).all()
    assert array_hash(state) == item["initial_state_sha256"]
    assert file_sha256(xml_path) == item["xml_sha256"]
    image = runtime.reset(xml_path.read_text(), state, seed=item["reset_seed"])
    assert np.array_equal(runtime.state(), state)
    return image


def development_records(directory, fit_key, passes, noise, initializations):
    outcome = json.loads((directory / "outcome.json").read_text())
    assert outcome["status"] == "passed"
    assert outcome["partition"] == "development" and outcome["case_id"] == directory.name
    assert outcome["fit_key"] == fit_key and outcome["passes"] == passes
    assert outcome["flow_seed"] == noise and outcome["episodes"] == len(outcome["records"]) == 30
    assert {row["episode_id"] for row in outcome["records"]} == set(initializations)
    for record in outcome["records"]:
        trace = directory / (record["episode_id"] + ".npz")
        assert file_sha256(trace) == record["trace_sha256"]
    return outcome["records"]


def restore_development_trace(runtime, trace, step, record):
    states = np.asarray(trace["states"])
    actions = np.asarray(trace["actions"])
    assert states.ndim == 2 and states.shape[1] == 45 and len(states) > 0
    assert actions.ndim == 2 and actions.shape[1:] == (7,) and len(actions) == len(states)
    assert record["steps"] == len(states) and 0 <= step < len(states)
    assert np.isfinite(states).all() and np.isfinite(actions).all()
    runtime.restore(states[step])
    assert np.array_equal(runtime.state(), states[step])


def phase_vector(labels):
    vocabulary = list(PHASES) + ["source_prefix", "frozen_policy"]
    unknown = set(labels) - set(vocabulary)
    assert not unknown, unknown
    return np.asarray([[float(label == phase) for phase in vocabulary] for label in labels])


def fit_phase(features, labels, alpha):
    x = np.asarray(features, dtype=np.float64)
    target = phase_vector(labels)[:, :len(PHASES)]
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    z = (x - mean) / scale
    target_mean = target.mean(0)
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (target - target_mean))
    return {"feature_mean": mean, "feature_scale": scale, "models": [(coef, target_mean)]}


def predict_phase(model, features):
    x = (np.asarray(features) - model["feature_mean"]) / model["feature_scale"]
    coef, mean = model["models"][0]
    return np.asarray(PHASES)[np.argmax(x @ coef + mean, axis=1)]


def per_episode_mse(prediction, target, valid, episodes):
    return [float(np.mean((prediction[np.asarray(episodes) == episode][valid[np.asarray(episodes) == episode]] -
                           target[np.asarray(episodes) == episode][valid[np.asarray(episodes) == episode]]) ** 2))
            for episode in sorted(set(episodes))]


def readout_metrics(prediction, target, valid, episodes, phases):
    result = {"mse": masked_action_mse(prediction, target, valid)}
    values = per_episode_mse(prediction, target, valid, episodes)
    result.update(per_episode_mse=values, episode_mean_mse=float(np.mean(values)),
                  episode_mean_95interval=episode_interval(values), by_phase={})
    for phase in PHASES:
        selected = np.asarray(phases) == phase
        if selected.any():
            result["by_phase"][phase] = {"windows": int(selected.sum()),
                "mse": masked_action_mse(prediction[selected], target[selected], valid[selected])}
    return result


def fit_readouts(cache, output, commit):
    episodes = sorted(set(cache["episode"]))
    partition = episode_partition(episodes)
    membership = {episode: role for role, values in partition.items() for episode in values}
    roles = np.asarray([membership[e] for e in cache["episode"]])
    assert set(roles) == {"fit", "development", "audit"}
    atomic_json(output / "partition.json", dict(label=PROBE_PARTITION_LABEL,
        seed=PROBE_PARTITION_SEED, partition=partition, episodes=93,
        source_pretraining_exposure="The source checkpoint saw the original TRAIN pool; this split measures new-readout episode generalization, not untouched-pretraining generalization."))
    arrays = {key: np.asarray(cache[key]) for key in ("visual", "previous", "state", "target", "valid", "phase", "previous_phase")}
    feature_sets = {"visual": arrays["visual"],
        "visual_previous_action": np.concatenate([arrays["visual"], arrays["previous"]], axis=1),
        "privileged_state_previous_phase": np.concatenate([arrays["state"], phase_vector(arrays["previous_phase"])], axis=1)}
    fit = roles == "fit"
    development = roles == "development"
    audit = roles == "audit"
    target, valid = arrays["target"], arrays["valid"]
    selected = {}
    development_results = {}
    for name, features in feature_sets.items():
        candidates = []
        for alpha in RIDGE_ALPHAS:
            model = fit_masked_ridge(features[fit], target[fit], valid[fit], alpha)
            prediction = ridge_predict(model, features[development])
            candidates.append({"alpha": alpha, "development": readout_metrics(prediction,
                target[development], valid[development], cache["episode"][development], cache["phase"][development])})
        choice = min(candidates, key=lambda row: (row["development"]["mse"], row["alpha"]))
        selected[name] = fit_masked_ridge(features[fit], target[fit], valid[fit], choice["alpha"])
        development_results[name] = {"candidates": candidates, "selected_alpha": choice["alpha"]}
        print(json.dumps({"readout": name, "selected_alpha": choice["alpha"],
            "development_mse": choice["development"]["mse"]}), flush=True)
    phase_candidates = []
    for alpha in RIDGE_ALPHAS:
        model = fit_phase(arrays["visual"][fit], arrays["phase"][fit], alpha)
        prediction = predict_phase(model, arrays["visual"][development])
        scores = phase_scores(arrays["phase"][development], prediction)
        phase_candidates.append(dict(alpha=alpha, development=scores))
    phase_choice = min(phase_candidates, key=lambda row: (-row["development"]["macro_f1"], row["alpha"]))
    phase_model = fit_phase(arrays["visual"][fit], arrays["phase"][fit], phase_choice["alpha"])
    atomic_json(output / "readout_development.json", dict(status="development_selection_complete",
        alphas=RIDGE_ALPHAS, action=development_results, visual_phase_candidates=phase_candidates,
        selected_phase_alpha=phase_choice["alpha"], audit_scored=False))
    commit()
    predictions = {name: ridge_predict(model, feature_sets[name][audit]) for name, model in selected.items()}
    phase_prediction = predict_phase(phase_model, arrays["visual"][audit])
    global_prediction = np.broadcast_to(target[fit][valid[fit]].mean(0), target[audit].shape)
    previous_prediction = np.repeat(arrays["previous"][audit, None, :], 10, axis=1)
    privileged_phase_prediction = np.empty_like(target[audit])
    for phase in PHASES:
        source = fit & (arrays["phase"] == phase)
        destination = audit & (arrays["phase"] == phase)
        if source.any() and destination.any():
            privileged_phase_prediction[destination[audit]] = target[source][valid[source]].mean(0)
    baselines = {"global_mean": readout_metrics(global_prediction, target[audit], valid[audit], cache["episode"][audit], cache["phase"][audit]),
        "previous_action": readout_metrics(previous_prediction, target[audit], valid[audit], cache["episode"][audit], cache["phase"][audit]),
        "privileged_phase_mean": readout_metrics(privileged_phase_prediction, target[audit], valid[audit], cache["episode"][audit], cache["phase"][audit])}
    action_results = {name: readout_metrics(prediction, target[audit], valid[audit], cache["episode"][audit], cache["phase"][audit])
                      for name, prediction in predictions.items()}
    baseline_name = min(("global_mean", "previous_action"), key=lambda name: baselines[name]["mse"])
    gate = learnability_gate(action_results["visual"]["mse"], baselines[baseline_name]["mse"])
    gate.update(baseline=baseline_name, adequate_phase_support=all(phase_scores(arrays["phase"][audit], phase_prediction)["support"][p] >= 10 for p in PHASES),
                audit_episodes=len(partition["audit"]), audit_windows=int(audit.sum()))
    gate["passed"] = bool(gate["passed"] and gate["adequate_phase_support"])
    improvements = (np.asarray(baselines[baseline_name]["per_episode_mse"]) - np.asarray(action_results["visual"]["per_episode_mse"])) / np.maximum(np.asarray(baselines[baseline_name]["per_episode_mse"]), 1e-12)
    majority = PHASES[int(np.argmax([np.sum(arrays["phase"][fit] == phase) for phase in PHASES]))]
    phase_result = {"visual": phase_scores(arrays["phase"][audit], phase_prediction),
        "majority": phase_scores(arrays["phase"][audit], np.repeat(majority, audit.sum())),
        "previous_phase_persistence_privileged": phase_scores(arrays["phase"][audit], arrays["previous_phase"][audit]),
        "per_episode": {}}
    for episode in partition["audit"]:
        selected_episode = np.asarray(cache["episode"])[audit] == episode
        phase_result["per_episode"][episode] = phase_scores(arrays["phase"][audit][selected_episode], phase_prediction[selected_episode])
    result = dict(status="audit_scored_once", created_at=utc_now(), partition=partition,
        alphas=RIDGE_ALPHAS, selected_action_alphas={name: row["selected_alpha"] for name, row in development_results.items()},
        selected_phase_alpha=phase_choice["alpha"], audit_action=action_results, baselines=baselines,
        gate=gate, visual_episode_relative_improvements=improvements.tolist(),
        visual_improvement_episode_95interval=episode_interval(improvements), phase=phase_result,
        original_source_pretraining_exposure=True, policy_optimizer_updates=0,
        readout_fits_are_not_policy_updates=True, audit_reused_for_selection=False)
    atomic_json(output / "readout_audit.json", result)
    np.savez_compressed(output / "audit_arrays.npz", episode=np.asarray(cache["episode"])[audit],
        phase=arrays["phase"][audit], previous_phase=arrays["previous_phase"][audit],
        target=target[audit], valid=valid[audit], global_mean=global_prediction,
        previous_action=previous_prediction, visual=predictions["visual"],
        visual_previous_action=predictions["visual_previous_action"],
        privileged_state_previous_phase=predictions["privileged_state_previous_phase"],
        privileged_phase_mean=privileged_phase_prediction, visual_phase_prediction=phase_prediction)
    atomic_json(output / "audit_arrays_receipt.json", dict(sha256=file_sha256(output / "audit_arrays.npz"),
        bytes=(output / "audit_arrays.npz").stat().st_size, audit_episodes=14))
    commit()
    return result


def extract_and_gradients(storage, output, commit):
    import h5py
    import torch
    from lewam.train.utils import _IMG_MEAN, _IMG_STD
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.rich_supervision.rss_training import RSSExperiment, freeze_running_statistics
    experiment = RSSExperiment(storage, "B", 7, 0)
    model = experiment.e.model
    original_hash = state_hash(model.state_dict())
    source_records = json.loads((experiment.root / "collection-v1/records.json").read_text())
    eligible = [row for row in source_records if row["reset_success"] and row["progress_success"] and row["restoration_verified"]]
    assert_train_records(eligible)
    assert len(eligible) == 131 and len({r["episode_id"] for r in eligible}) == 93
    inventory = {r["takeover_id"]: r for r in json.loads((experiment.prepared / "progress_inventory.json").read_text())}
    manifest = json.loads((experiment.prepared / "manifest.json").read_text())
    assert manifest["files"]["progress.h5"]["sha256"] == "719f7666ce81df278c42063aac44421ce8f52dcc786c404ec42b791f8583e103"
    mean = torch.tensor(experiment.e.stats["action_mean"], device="cuda")
    std = torch.tensor(experiment.e.stats["action_std"], device="cuda")
    cache = {key: [] for key in ("episode", "takeover", "step", "visual", "previous", "state", "target", "valid", "phase", "previous_phase", "frozen")}
    disagreement = {key: [] for key in ("target", "prediction", "decoded_target", "decoded_prediction", "phase", "episode", "dimension")}
    model.eval()
    with torch.no_grad():
        for ordinal, row in enumerate(eligible):
            key = row["takeover_id"]
            path = experiment.root / "collection-v1" / (key + "_progress.npz")
            telemetry = json.loads(path.with_suffix(".json").read_text())
            with np.load(path) as trace:
                starts = evenly_spaced_starts(inventory[key]["eligible_starts"], 12)
                pixels = np.stack([trace["pixels"][start-1:start+1, 11:213, 11:213] for start in starts])
                images = torch.from_numpy(pixels).cuda().float().reshape(-1, 3, 202, 202)
                visual = model.encode((images / 255 - _IMG_MEAN.cuda()) / _IMG_STD.cuda()).reshape(len(starts), 2, -1)
                padding = torch.zeros(len(starts), 2, dtype=torch.bool, device="cuda")
                generator = torch.Generator(device="cpu").manual_seed(stable_seed(20261025, key, "fixed-offline-flow-v1"))
                noise = torch.randn(len(starts), 10, 7, generator=generator).cuda()
                frozen = model.predict_actions(visual, padding, action_noise=noise)
                raw_target = np.stack([np.pad(trace["actions"][start:start+10], ((0, max(0, 10-len(trace["actions"])-start)), (0, 0))) for start in starts])
                valid = np.stack([np.arange(10) < len(trace["actions"])-start for start in starts])
                target = (torch.from_numpy(raw_target).cuda().float() - mean) / std
                decoded = frozen * std + mean
                previous = (torch.from_numpy(np.stack([trace["actions"][start-1] for start in starts])).cuda().float() - mean) / std
                for index, start in enumerate(starts):
                    phase = telemetry[start]["phase"]
                    assert phase in PHASES
                    cache["episode"].append(row["episode_id"]); cache["takeover"].append(key); cache["step"].append(int(start))
                    cache["visual"].append(visual[index].cpu().numpy().reshape(-1)); cache["previous"].append(previous[index].cpu().numpy())
                    cache["state"].append(trace["states"][start]); cache["target"].append(target[index].cpu().numpy()); cache["valid"].append(valid[index])
                    cache["phase"].append(phase); cache["previous_phase"].append(telemetry[start-1]["phase"] if start else "source_prefix")
                    cache["frozen"].append(frozen[index].cpu().numpy())
                disagreement["target"].append(target.cpu().numpy()); disagreement["prediction"].append(frozen.cpu().numpy())
                disagreement["decoded_target"].append(torch.from_numpy(raw_target).numpy()); disagreement["decoded_prediction"].append(decoded.cpu().numpy())
                disagreement["phase"].extend(telemetry[start]["phase"] for start in starts)
                disagreement["episode"].extend([row["episode_id"]] * len(starts)); disagreement["dimension"].append(np.broadcast_to(np.arange(7), (len(starts), 10, 7)))
            if (ordinal + 1) % 10 == 0 or ordinal + 1 == len(eligible):
                atomic_json(output / "extraction_progress.json", dict(cases=ordinal+1, total=131, windows=len(cache["episode"]), updated_at=utc_now()))
                print(json.dumps({"corrective_cases": ordinal+1, "windows": len(cache["episode"])}), flush=True)
                commit()
    cache = {key: np.asarray(value) for key, value in cache.items()}
    np.savez_compressed(output / "corrective_cache.npz", **cache)
    atomic_json(output / "corrective_cache_receipt.json", dict(sha256=file_sha256(output / "corrective_cache.npz"),
        cases=131, episodes=93, windows=len(cache["episode"]), source_state_sha256=original_hash,
        center_crop="pixels[:,11:213,11:213]", fixed_flow_draws="stable_seed(20261025,takeover,fixed-offline-flow-v1)",
        model_updates=0, simulator_actions=0))
    disagreement = {key: np.asarray(value) for key, value in disagreement.items()}
    np.savez_compressed(output / "disagreement_arrays.npz", **disagreement)
    normalized_error = (disagreement["prediction"] - disagreement["target"]) ** 2
    valid = cache["valid"]
    decoded_error = (disagreement["decoded_prediction"] - disagreement["decoded_target"]) ** 2
    metrics = dict(normalized_action_mse=masked_action_mse(disagreement["prediction"], disagreement["target"], valid),
        normalized_action_rmse=float(np.sqrt(normalized_error[valid].mean())),
        decoded_action_rmse=float(np.sqrt(decoded_error[valid].mean())),
        decoded_clipping_fraction=float(np.mean((np.abs(disagreement["decoded_prediction"]) > 1)[valid])),
        normalized_scale_ratio=float(np.sqrt(np.mean(disagreement["prediction"][valid] ** 2) / np.mean(disagreement["target"][valid] ** 2))),
        by_phase={}, per_dimension=[])
    for phase in PHASES:
        selected = disagreement["phase"] == phase
        metrics["by_phase"][phase] = dict(windows=int(selected.sum()),
            normalized_mse=masked_action_mse(disagreement["prediction"][selected], disagreement["target"][selected], valid[selected]),
            normalized_scale_ratio=float(np.sqrt(np.mean(disagreement["prediction"][selected][valid[selected]] ** 2) / np.mean(disagreement["target"][selected][valid[selected]] ** 2))))
    for dimension in range(7):
        selected = disagreement["dimension"] == dimension
        use = selected & valid[:, :, None]
        metrics["per_dimension"].append(dict(dimension=dimension, normalized_mse=float(np.mean(normalized_error[use])),
            decoded_rmse=float(np.sqrt(np.mean(decoded_error[use]))), clipping_fraction=float(np.mean((np.abs(disagreement["decoded_prediction"]) > 1)[use])),
            predicted_normalized_rms=float(np.sqrt(np.mean(disagreement["prediction"][use] ** 2))),
            teacher_normalized_rms=float(np.sqrt(np.mean(disagreement["target"][use] ** 2)))))
    atomic_json(output / "disagreement.json", metrics)
    commit()
    readout = fit_readouts(cache, output, commit)
    parameters = list(model.named_parameters())
    groups = {"encoder": [i for i, (name, _) in enumerate(parameters) if name.startswith("encoder.") and not name.startswith("encoder.projector.")],
        "projector": [i for i, (name, _) in enumerate(parameters) if name.startswith("encoder.projector.")],
        "action_decoder": [i for i, (name, _) in enumerate(parameters) if not name.startswith("encoder.")]}
    assert set(sum(groups.values(), [])) == set(range(len(parameters)))
    base_loader, extra_loader, order = experiment.loaders(0)
    selected_steps = set(np.linspace(0, experiment.steps-1, GRADIENT_BATCHES, dtype=int).tolist())
    gradient_rows = []
    for step, loaded in enumerate(zip(base_loader, extra_loader)):
        base, extra = native_loader_pair(loaded)
        if step not in selected_steps:
            continue
        batch = tuple(torch.cat([x, y], dim=0).cuda() for x, y in zip(base, extra))
        count = len(base[0]); extra_count = len(extra[0]); total = count + extra_count
        pixels = batch[0].float().reshape(-1, 3, 202, 202)
        model.train(); freeze_running_statistics(model)
        visual = model.encode((pixels / 255 - _IMG_MEAN.cuda()) / _IMG_STD.cuda()).reshape(total, 2, -1)
        generator = torch.Generator(device="cpu").manual_seed(stable_seed(20261025, step, "matched-gradient-flow-v1"))
        tau = (torch.rand(total, generator=generator) ** (1. / model.flow_alpha_act)).cuda()
        noise = torch.randn(total, 10, 7, generator=generator).cuda()
        noisy = torch.lerp(noise, batch[2].float(), tau[:, None, None])
        clean = torch.zeros(total, model.n_clean_actions, 7, device="cuda")
        states = torch.zeros(total, model.n_state_tokens, model.z_dim, device="cuda")
        prediction, _ = model.forward_mot(visual, batch[1], clean, noisy, states, tau, torch.ones(total, device="cuda"))
        per = ((prediction - (batch[2].float() - noise)).square().mean(-1) * batch[3]).sum(-1) / batch[3].sum(-1).clamp_min(1)
        ordinary = per[:count].mean(); corrective = per[count:].mean()
        left = torch.autograd.grad(ordinary, [p for _, p in parameters], retain_graph=True, allow_unused=True)
        right = torch.autograd.grad(corrective, [p for _, p in parameters], retain_graph=False, allow_unused=True)
        gradients = {}
        for name, indices in groups.items():
            gradients[name] = {"ordinary": np.concatenate([left[i].detach().float().cpu().numpy().ravel() for i in indices if left[i] is not None]),
                "corrective": np.concatenate([right[i].detach().float().cpu().numpy().ravel() for i in indices if right[i] is not None])}
        row = dict(step=step, ordinary_windows=count, corrective_windows=extra_count,
            ordinary_action_loss=float(ordinary.detach()), corrective_action_loss=float(corrective.detach()),
            groups=gradient_comparison({k: v["ordinary"] for k, v in gradients.items()}, {k: v["corrective"] for k, v in gradients.items()}))
        gradient_rows.append(row)
        atomic_json(output / "gradient_progress.json", dict(completed_batches=len(gradient_rows), total=GRADIENT_BATCHES,
            rows=gradient_rows, optimizer_updates=0, source_state_sha256=original_hash))
        print(json.dumps({"gradient_batch": len(gradient_rows), "groups": row["groups"]}), flush=True)
        model.zero_grad(set_to_none=True)
        del visual, prediction, left, right, gradients
        commit()
    assert len(gradient_rows) == GRADIENT_BATCHES
    assert state_hash(model.state_dict()) == original_hash
    atomic_json(output / "gradients.json", dict(status="complete_no_optimizer_step", batches=gradient_rows,
        batches_compared=GRADIENT_BATCHES, epoch=0, selected_steps=sorted(selected_steps),
        flow_noise_contract="Same tau/noise tensors for the concatenated ordinary/corrective forward; action loss only",
        raw_preclipping_gradients=True, parameter_groups=list(groups), source_state_sha256=original_hash,
        final_state_sha256=state_hash(model.state_dict()), optimizer_updates=0, simulator_actions=0,
        interpretation="Gradient conflict alone does not establish Adam displacement or task harm."))
    commit()
    return readout


def reconstruct_stages(storage, output, commit):
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square_corrections import source_root
    root = development_evaluation_root(storage)
    fresh, initializations = development_initializations(storage)
    config = json.loads((source_root(storage) / "lewam_config.json").read_text())
    rows = []
    source = storage / "datasets/square/ph/demo_v15.hdf5"
    assert file_sha256(source) == DATASET_SHA256
    with h5py.File(source, "r") as raw:
        runtime = SquareRuntime(json.loads(raw["data"].attrs["env_args"]))
        try:
            for noise in DEVELOPMENT_NOISE:
                for key, passes in (("frozen", 0), ("ordinary_s7_w0", 5), ("D_s7_w5", 5)):
                    directory = root / f"development_{key}_p{passes}_n{noise}"
                    records = development_records(directory, key, passes, noise, initializations)
                    for record in records:
                        with np.load(directory / (record["episode_id"] + ".npz"), allow_pickle=False) as trace:
                            episode = record["episode_id"]
                            reset_development_initialization(runtime, fresh, initializations[episode])
                            divergence = None
                            if key != "frozen":
                                frozen_path = root / f"development_frozen_p0_n{noise}" / (episode + ".npz")
                                with np.load(frozen_path, allow_pickle=False) as frozen:
                                    a = (trace["actions"] - config["action_mean"]) / config["action_std"]
                                    b = (frozen["actions"] - config["action_mean"]) / config["action_std"]
                                    divergence = first_sustained_divergence(a, b)
                            step = divergence if divergence is not None else min(len(trace["states"]), 30) - 1
                            restore_development_trace(runtime, trace, step, record)
                            current = scene(runtime.env.env)
                            task_stage = "released_success" if current["success"] and not current["grasp"] else "grasped" if current["grasp"] else "not_grasped"
                            rows.append(dict(episode_id=episode, noise_seed=noise, fit_key=key, divergence_step=divergence,
                                reconstructed_step=int(step), stage=task_stage, native_success=current["success"], native_grasp=current["grasp"],
                                nut_height_m=float(current["nut"][2, 3]), eef_nut_distance_m=float(np.linalg.norm(current["eef"][:3,3]-current["nut"][:3,3])),
                                nut_peg_distance_m=float(np.linalg.norm(current["nut"][:3,3]-current["peg"][:3,3])), simulator_actions=0))
            atomic_json(output / "development_stages.json", dict(status="complete_saved_states_only", rows=rows,
                method="Restore saved states only; summarize measured grasp/success/geometry. Absolute nut height is scene z, not lift above settled height.",
                simulator_actions=0, rollouts=0))
            commit()
        finally:
            runtime.close()


def native_preflight(storage, output, commit):
    import gc
    import h5py
    import torch
    from lewam.train.utils import _IMG_MEAN, _IMG_STD
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.rich_supervision.rss_training import RSSExperiment, freeze_running_statistics
    from lewam.rich_supervision.square_runtime import SquareRuntime
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    experiment = RSSExperiment(storage, "B", 7, 0)
    model = experiment.e.model
    initial = state_hash(model.state_dict())
    records = json.loads((experiment.root / "collection-v1/records.json").read_text())
    eligible = [r for r in records if r["reset_success"] and r["progress_success"] and r["restoration_verified"]]
    assert_train_records(eligible)
    row = eligible[0]
    key = row["takeover_id"]
    inventory = {r["takeover_id"]: r for r in json.loads((experiment.prepared / "progress_inventory.json").read_text())}
    path = experiment.root / "collection-v1" / (key + "_progress.npz")
    with np.load(path) as trace:
        start = int(inventory[key]["eligible_starts"][0])
        pixels = np.asarray(trace["pixels"][start-1:start+1, 11:213, 11:213])
        images = torch.from_numpy(pixels[None]).cuda().float().reshape(-1, 3, 202, 202)
        model.eval()
        with torch.no_grad():
            visual = model.encode((images / 255 - _IMG_MEAN.cuda()) / _IMG_STD.cuda()).reshape(1, 2, -1)
            noise = torch.randn(1, 10, 7, generator=torch.Generator().manual_seed(20261026)).cuda()
            padding = torch.zeros(1, 2, dtype=torch.bool, device="cuda")
            prediction = model.predict_actions(visual, padding, action_noise=noise)
            assert torch.isfinite(prediction).all()
    base_loader, extra_loader, _ = experiment.loaders(0)
    base, extra = native_loader_pair(next(iter(zip(base_loader, extra_loader))))
    batch = tuple(torch.cat([x, y], dim=0).cuda() for x, y in zip(base, extra))
    count = len(base[0]); total = len(batch[0])
    model.train(); freeze_running_statistics(model)
    pixels = batch[0].float().reshape(-1, 3, 202, 202)
    visual = model.encode((pixels / 255 - _IMG_MEAN.cuda()) / _IMG_STD.cuda()).reshape(total, 2, -1)
    generator = torch.Generator().manual_seed(20261026)
    tau = (torch.rand(total, generator=generator) ** (1. / model.flow_alpha_act)).cuda()
    noise = torch.randn(total, 10, 7, generator=generator).cuda()
    noisy = torch.lerp(noise, batch[2].float(), tau[:, None, None])
    clean = torch.zeros(total, model.n_clean_actions, 7, device="cuda")
    states = torch.zeros(total, model.n_state_tokens, model.z_dim, device="cuda")
    prediction, _ = model.forward_mot(visual, batch[1], clean, noisy, states, tau, torch.ones(total, device="cuda"))
    per = ((prediction - (batch[2].float() - noise)).square().mean(-1) * batch[3]).sum(-1) / batch[3].sum(-1).clamp_min(1)
    parameters = list(model.parameters())
    ordinary = torch.autograd.grad(per[:count].mean(), parameters, retain_graph=True, allow_unused=True)
    corrective = torch.autograd.grad(per[count:].mean(), parameters, retain_graph=False, allow_unused=True)
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in ordinary)
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in corrective)
    assert state_hash(model.state_dict()) == initial
    root = development_evaluation_root(storage)
    fresh, initializations = development_initializations(storage)
    directory = root / f"development_frozen_p0_n{DEVELOPMENT_NOISE[0]}"
    records = development_records(directory, "frozen", 0, DEVELOPMENT_NOISE[0], initializations)
    record = records[0]
    episode = record["episode_id"]
    with h5py.File(storage / "datasets/square/ph/demo_v15.hdf5", "r") as raw:
        runtime = SquareRuntime(json.loads(raw["data"].attrs["env_args"]))
        try:
            reset_development_initialization(runtime, fresh, initializations[episode])
            with np.load(directory / (episode + ".npz"), allow_pickle=False) as trace:
                restore_development_trace(runtime, trace, 0, record)
            measured = scene(runtime.env.env)
            assert set(measured) >= {"grasp", "success", "eef", "nut", "peg"}
        finally:
            runtime.close()
    receipt = dict(status="passed", created_at=utc_now(), source_state_sha256=initial,
        final_state_sha256=state_hash(model.state_dict()), corrective_case=key,
        visual_encode=True, fixed_noise_prediction=True, matched_forward_backward=True,
        finite_nonzero_ordinary_and_corrective_gradients=True, saved_state_restoration=True,
        deterministic_cuda=os.environ["CUBLAS_WORKSPACE_CONFIG"], optimizer_updates=0,
        simulator_actions=0, new_rollouts=0)
    atomic_json(output / "preflight.json", receipt)
    commit()
    del experiment, model, base_loader, extra_loader, base, extra, batch, visual, prediction, ordinary, corrective
    gc.collect(); torch.cuda.empty_cache()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()
    def commit():
        if args.commit:
            from modal_lewam import volume
            volume.commit()
    atomic_json(args.output / "started.json", dict(run_id=RUN_ID, created_at=utc_now(),
        script_sha256=file_sha256(__file__), gradient_batches=GRADIENT_BATCHES,
        native_preflight=args.preflight, cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        ridge_alphas=RIDGE_ALPHAS, policy_optimizer_updates=0, simulator_actions=0, new_rollouts=0))
    commit()
    if args.preflight:
        native_preflight(args.storage, args.output, commit)
    readout = extract_and_gradients(args.storage, args.output, commit)
    reconstruct_stages(args.storage, args.output, commit)
    summary = dict(status="complete_mechanism_diagnostic", run_id=RUN_ID, created_at=utc_now(),
        seconds=time.monotonic()-tick, source_sha256=SOURCE_SHA, config_sha256=CONFIG_SHA,
        native_preflight=args.preflight, corrective_cases=131, source_episodes=93, gradient_batches=GRADIENT_BATCHES,
        gate=readout["gate"], policy_optimizer_updates=0, simulator_actions=0, new_rollouts=0,
        confirmation_or_test_used=False, readout_gate_passed=bool(readout["gate"]["passed"]), pilot_authorized=False,
        automatic_next_stage=False, artifacts={path.name: file_sha256(path) for path in args.output.iterdir() if path.is_file()})
    atomic_json(args.output / "summary.json", summary)
    commit()
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
