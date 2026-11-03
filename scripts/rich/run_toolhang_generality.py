"""Run prospective Tool Hang native preflight or paired-source qualification."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.replay import array_sha256, seeded_base_initializer
from lewam.rich_supervision.toolhang_generality import (
    load_contract, qualification_plan, source_gate, validate_source_trace,
)
from scripts.rich.validate_recovery_expert import (
    VideoWriter, controller, object_action, pose,
)


def make_env(seed):
    from robosuite.environments.base import MujocoEnv
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    MujocoEnv.__init__ = seeded_base_initializer(MujocoEnv.__init__, lambda: 0, seed)
    return RoboMimicGCEnv(str(ROOT / "assets/robomimic_toolhang_env_meta.json"))


def load_model(storage):
    import torch
    from lewam.eval.loaders import load_lewam
    from lewam.rich_supervision.matched import verify_checkpoint
    policy, directory, checkpoint_sha = verify_checkpoint(storage, "frozen")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, config = load_lewam(policy)
    model = model.cuda().eval().requires_grad_(False)
    if config["goal_type"] != "none" or config["fs"] != 5:
        raise ValueError("Unexpected frozen Tool Hang configuration")
    return model, config, directory, checkpoint_sha


def policy_for(model, config, case, noise_trace):
    from lewam.rich_supervision.self_recovery import make_policy
    policy = make_policy(model, config, case["episode_id"], case["flow_seed"], noise_trace)
    policy.set_env(SimpleNamespace(num_envs=1, action_space=SimpleNamespace(shape=(1, 7))))
    return policy


def execute_policy(env, policy, count, trace, writer):
    import torch
    frame = trace["post_final_rgb"]
    with torch.no_grad():
        for _ in range(count):
            raw = np.asarray(policy.get_action({"pixels": frame[None, None]})[0], float)
            if raw.shape != (7,) or not np.isfinite(raw).all():
                raise ValueError("Nonfinite policy output")
            action = np.clip(raw, -1, 1)
            trace["states"].append(np.asarray(env.env.get_state()["states"]).copy())
            trace["rgb"].append(frame.copy())
            trace["actions"].append(action)
            trace["raw_actions"].append(raw)
            env.step(action)
            trace["native_success"].append(bool(env.env.is_success()["task"]))
            frame = np.ascontiguousarray(env.render())
            if len(trace["actions"]) % 4 == 0 or trace["native_success"][-1]:
                writer.append_data(frame)
    trace["post_final_state"] = np.asarray(env.env.get_state()["states"])
    trace["post_final_rgb"] = frame


def arrays(trace):
    return {key: np.asarray(value) for key, value in trace.items()}


def reference_trajectory(env, h, split, phases, episode_id):
    import mujoco
    info = next(r for r in split["episodes"] if r["episode_id"] == episode_id)
    states = np.asarray(h["state"][info["offset"]:info["offset"] + info["length"]])
    actions = np.asarray(h["action"][info["offset"]:info["offset"] + info["length"]])
    task = env.env.env
    scratch = mujoco.MjData(env._fk_model)
    positions, rotations, objects = [], [], []
    for state in states:
        scratch.qpos[:] = state[1:1 + env._fk_model.nq]
        scratch.qvel[:] = state[1 + env._fk_model.nq:]
        mujoco.mj_forward(env._fk_model, scratch)
        positions.append(scratch.site_xpos[env._eef_site].copy())
        rotations.append(scratch.site_xmat[env._eef_site].reshape(3, 3).copy())
        objects.append({key: pose(scratch.xpos[body], scratch.xmat[body])
                        for key, body in task.obj_body_id.items()})
    phase_sets = {key: set(values) for key, values in phases[episode_id]["positive_steps"].items()}
    for key in ("frame_finger_contact", "tool_finger_contact"):
        if not phase_sets[key]:
            raise ValueError(f"Reference {episode_id} lacks {key}")
        phase_sets[key] = set(range(min(phase_sets[key]), max(phase_sets[key]) + 1))
    return states, actions, positions, rotations, objects, phase_sets


def run_source(env, start, reference, source, budget, output, label):
    states, actions, positions, rotations, objects, phase_sets = reference
    env.set_state(start["state"])
    task = env.env.env
    ctrl = controller(task)
    site = env._eef_site
    step = min(phase_sets["tool_finger_contact"]) if source == "progress" and task._check_frame_assembled() else 0
    trace = dict(states=[], rgb=[], actions=[], native_success=[], source=[],
                 start_state=start["state"], post_final_state=None, post_final_rgb=None)
    frame = np.ascontiguousarray(start["rgb"])
    writer = VideoWriter(output / f"{label}.mp4")
    writer.append_data(frame)

    def execute(action):
        nonlocal frame
        action = np.clip(np.asarray(action, float), -1, 1)
        trace["states"].append(np.asarray(env.env.get_state()["states"]).copy())
        trace["rgb"].append(frame.copy())
        trace["actions"].append(action)
        trace["source"].append(True)
        env.step(action)
        trace["native_success"].append(bool(env.env.is_success()["task"]))
        frame = np.ascontiguousarray(env.render())
        if len(trace["actions"]) % 4 == 0 or trace["native_success"][-1]:
            writer.append_data(frame)

    from scripts.rich.validate_recovery_expert import tracking_action
    target = task.sim.data.site_xpos[site].copy() + np.array([0., 0., .10])
    for _ in range(min(8, budget)):
        eef_position = task.sim.data.site_xpos[site].copy()
        eef_rotation = task.sim.data.site_xmat[site].reshape(3, 3).copy()
        action = np.zeros(7); action[6] = -1.
        execute(tracking_action(action, target, eef_rotation, eef_position, eef_rotation, ctrl))
    waiting = False
    while len(trace["actions"]) < budget:
        if task._check_success():
            eef_position = task.sim.data.site_xpos[site].copy()
            eef_rotation = task.sim.data.site_xmat[site].reshape(3, 3).copy()
            target = eef_position + np.array([0., 0., .05])
            action = np.zeros(7); action[6] = -1.
            execute(tracking_action(action, target, eef_rotation, eef_position, eef_rotation, ctrl))
        elif step >= len(states):
            action = np.zeros(7); action[6] = -1.
            execute(action)
        else:
            raw = np.clip(actions[min(step, len(actions) - 1)], -1, 1)
            action, waiting = object_action(task, step, positions, rotations, objects,
                                            phase_sets, raw, ctrl, site)
            execute(action)
            if not waiting and len(trace["actions"]) % 2 == 1:
                step += 1
        if qualified(task, trace["native_success"], site):
            break
    writer.append_data(frame); writer.close()
    trace["post_final_state"] = np.asarray(env.env.get_state()["states"])
    trace["post_final_rgb"] = frame
    packed = arrays(trace)
    success = validate_source_trace(packed) and qualified(task, packed["native_success"], site)
    path = output / f"{label}.npz"
    np.savez_compressed(path, **packed)
    return dict(label=label, source=source, native_success=success,
                ever_native_success=bool(packed["native_success"].any()), steps=len(packed["actions"]),
                start_state_sha256=array_sha256(start["state"]), trace_sha256=file_sha256(path),
                video_sha256=file_sha256(output / f"{label}.mp4"),
                reference_final_step=step, finite_actions=bool(np.isfinite(packed["actions"]).all()))


def qualified(task, flags, site):
    if len(flags) < 3 or not all(flags[-3:]):
        return False
    eef = task.sim.data.site_xpos[site]
    distances = [np.linalg.norm(eef - task.sim.data.body_xpos[task.obj_body_id[key]])
                 for key in ("frame", "tool")]
    return min(distances) > .08


def preflight(args, contract, storage):
    import h5py
    import hdf5plugin
    split = json.loads((storage / contract["assets"]["split"]).read_text())
    dataset = storage / contract["assets"]["dataset"]
    if file_sha256(dataset) != split["dataset_sha256"]:
        raise ValueError("Tool Hang dataset hash differs")
    model, config, directory, checkpoint_sha = load_model(storage)
    env = make_env(contract["constructor_seed_base"])
    try:
        raw_state = np.asarray(env.env.get_state()["states"]).copy()
        raw_image = np.ascontiguousarray(env.render())
        env.set_state(raw_state)
        state = np.asarray(env.env.get_state()["states"]).copy()
        image = np.ascontiguousarray(env.render())
        env.set_state(state)
        if not np.array_equal(np.asarray(env.env.get_state()["states"]), state):
            raise ValueError("Canonical native state restoration differs")
        if not np.array_equal(np.ascontiguousarray(env.render()), image):
            raise ValueError("Canonical native RGB restoration differs")
        canonicalization = dict(raw_state_sha256=array_sha256(raw_state), raw_rgb_sha256=array_sha256(raw_image),
                                state_sha256=array_sha256(state), rgb_sha256=array_sha256(image),
                                raw_to_canonical_state_max_error=float(np.max(np.abs(raw_state-state))),
                                raw_to_canonical_rgb_mae=float(np.abs(raw_image.astype(float)-image.astype(float)).mean()))
        noise = []
        case = dict(episode_id="preflight", flow_seed=70007)
        policy = policy_for(model, config, case, noise)
        action = policy.get_action({"pixels": image[None, None]})
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite preflight proposal")
    finally:
        env.close()
    receipt = dict(status="passed", created_at=utc_now(), mode="canonical_no_update_preflight",
                   canonicalization=canonicalization, simulator_actions=0, optimizer_updates=0, checkpoint_sha256=checkpoint_sha,
                   dataset_sha256=split["dataset_sha256"], split_sha256=file_sha256(storage / contract["assets"]["split"]),
                   config_sha256=file_sha256(directory / "lewam_config.json"),
                   contract_sha256=file_sha256(args.contract), source_sha256=file_sha256(__file__))
    atomic_json(args.output / "preflight.json", receipt)
    print(json.dumps(receipt), flush=True)


def collect(args, contract, storage):
    import h5py
    import hdf5plugin
    from lewam.rich_supervision.splits import validate_split
    receipt = json.loads((args.output / "preflight.json").read_text())
    if receipt["status"] != "passed" or receipt["contract_sha256"] != file_sha256(args.contract):
        raise ValueError("Valid matching preflight required")
    split = json.loads((storage / contract["assets"]["split"]).read_text()); validate_split(split)
    dataset = storage / contract["assets"]["dataset"]
    if file_sha256(dataset) != split["dataset_sha256"]:
        raise ValueError("Dataset changed after preflight")
    phase_path = storage / contract["assets"]["phase_labels"]
    phases = {r["episode_id"]: r for r in json.loads(phase_path.read_text()) if r["partition"] == "train"}
    references = sorted(split["partitions"]["train"])[:contract["initializations"]]
    model, config, directory, checkpoint_sha = load_model(storage)
    random.seed(contract["model_seed"]); np.random.seed(contract["model_seed"])
    import torch
    torch.manual_seed(contract["model_seed"]); torch.cuda.manual_seed_all(contract["model_seed"])
    initial_dir = args.output / "initializations"; initial_dir.mkdir(exist_ok=True)
    prefix_dir = args.output / "prefixes"; prefix_dir.mkdir(exist_ok=True)
    source_dir = args.output / "sources"; source_dir.mkdir(exist_ok=True)
    starts, prefix_records = [], []
    with h5py.File(dataset, "r") as h:
        old_states = {array_sha256(np.asarray(h["state"][r["offset"]])) for r in split["episodes"]}
        for index in range(contract["initializations"]):
            episode_id = f"train_{index:03d}"
            seed = contract["constructor_seed_base"] + index
            env = make_env(seed)
            try:
                raw_state = np.asarray(env.env.get_state()["states"]).copy()
                raw_rgb = np.ascontiguousarray(env.render())
                env.set_state(raw_state)
                state = np.asarray(env.env.get_state()["states"]).copy()
                rgb = np.ascontiguousarray(env.render())
                env.set_state(state)
                if not np.array_equal(np.asarray(env.env.get_state()["states"]), state) or not np.array_equal(np.ascontiguousarray(env.render()), rgb):
                    raise ValueError("Canonical initialization is not exactly repeatable")
                if array_sha256(state) in old_states:
                    raise ValueError("New initialization duplicates an original demonstration")
                xml = env.env.env.sim.model.get_xml()
                np.savez_compressed(initial_dir / f"{episode_id}.npz", state=state, rgb=rgb)
                (initial_dir / f"{episode_id}.xml").write_text(xml)
                start_record = dict(episode_id=episode_id, constructor_seed=seed, reference_episode=references[index],
                                    state_sha256=array_sha256(state), rgb_sha256=array_sha256(rgb))
                starts.append(start_record)
                reference = reference_trajectory(env, h, split, phases, references[index])
                for takeover, flow_seed in zip(contract["takeover_actions"], contract["flow_seeds"]):
                    case = dict(episode_id=episode_id, takeover=takeover, flow_seed=flow_seed)
                    label = f"{episode_id}_t{takeover}_s{flow_seed}"
                    env.set_state(state)
                    policy = policy_for(model, config, case, [])
                    trace = dict(states=[], rgb=[], actions=[], raw_actions=[], native_success=[],
                                 post_final_state=state, post_final_rgb=rgb)
                    writer = VideoWriter(prefix_dir / f"{label}.mp4"); writer.append_data(rgb)
                    execute_policy(env, policy, takeover, trace, writer)
                    writer.append_data(trace["post_final_rgb"]); writer.close()
                    packed = arrays(trace)
                    np.savez_compressed(prefix_dir / f"{label}.npz", **packed)
                    finished = bool(packed["native_success"].any())
                    prefix_records.append(dict(**case, label=label, prefix_completed=finished,
                                               start_state_sha256=array_sha256(state),
                                               takeover_state_sha256=array_sha256(packed["post_final_state"]),
                                               trace_sha256=file_sha256(prefix_dir / f"{label}.npz")))
                    atomic_json(args.output / "prefixes.json", prefix_records)
                    if not finished:
                        np.savez_compressed(prefix_dir / f"{label}_takeover.npz",
                                            state=packed["post_final_state"], rgb=packed["post_final_rgb"])
            finally:
                env.close()
            atomic_json(args.output / "initializations.json", starts)
        unfinished = {(r["episode_id"], r["takeover"], r["flow_seed"])
                      for r in prefix_records if not r["prefix_completed"]}
        plan = qualification_plan(contract, unfinished)
        atomic_json(args.output / "source_plan.json", plan)
        records = []
        env = make_env(contract["constructor_seed_base"])
        try:
            for row in plan:
                start_path = prefix_dir / f"{row['episode_id']}_t{row['takeover']}_s{row['flow_seed']}_takeover.npz"
                with np.load(start_path) as data:
                    start = {key: data[key] for key in data.files}
                reference_index = int(row["episode_id"].split("_")[1])
                reference = reference_trajectory(env, h, split, phases, references[reference_index])
                prefix_length = row["takeover"]
                record = run_source(env, start, reference, row["source"],
                                    contract["native_action_budget"] - prefix_length,
                                    source_dir, row["label"])
                record.update({key: row[key] for key in ("episode_id", "takeover", "flow_seed")})
                records.append(record); atomic_json(args.output / "source_attempts.json", records)
                print(json.dumps(record), flush=True)
        finally:
            env.close()
    gate = source_gate(records, contract["initializations"])
    summary = dict(status="passed" if gate["passed"] else "source_gate_failed",
                   created_at=utc_now(), gate=gate, prefixes=prefix_records, records=records,
                   checkpoint_sha256=checkpoint_sha, dataset_sha256=split["dataset_sha256"],
                   contract_sha256=file_sha256(args.contract), source_sha256=file_sha256(__file__),
                   training=False, scored_policy_evaluation=False, paid_compute=False)
    atomic_json(args.output / "summary.json", summary)
    print(json.dumps(dict(status=summary["status"], gate=gate)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("preflight", "collect"), required=True)
    args = parser.parse_args()
    contract = load_contract(args.contract)
    expected_output = (ROOT.parent / contract["output"]).resolve()
    if args.output.resolve() != expected_output:
        raise ValueError("Output differs from the frozen Tool Hang contract")
    os.environ["STABLEWM_HOME"] = str(args.storage.resolve())
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "preflight":
        preflight(args, contract, args.storage)
    else:
        collect(args, contract, args.storage)


if __name__ == "__main__":
    main()
