"""Instrument 32 native actions on the fixed twenty-start validation batch.

This sidecar changes no protected source file and reports no task success score.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.replay import array_sha256, seeded_base_initializer

FIELDS = ("initial_joint", "goal_pos", "goal_ori", "origin_pos", "origin_ori", "ref_pos", "ref_ori_mat", "joint_pos", "joint_vel")
HIDDEN = ("qacc", "qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied", "act")


def controller_values(env):
    values = {}
    for index, robot in enumerate(env.env.env.robots):
        controllers = {}
        direct = getattr(robot, "controller", None)
        if direct is not None: controllers["direct"] = direct
        composite = getattr(robot, "composite_controller", None)
        if composite is not None:
            controllers["composite"] = composite
            controllers.update(getattr(composite, "part_controllers", {}) or {})
        for name, controller in controllers.items():
            for field in FIELDS:
                value = getattr(controller, field, None)
                if value is not None:
                    array = __import__("numpy").asarray(value)
                    if array.dtype.kind in "fiu": values[f"robot{index}.{name}.{field}"] = array.copy()
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["native", "seeded", "deterministic"], required=True)
    p.add_argument("--repeat", type=int, choices=[0, 1], required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    seeded = args.variant != "native"
    seed = 71000
    if seeded:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if args.variant == "deterministic":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    import stable_worldmodel as swm
    import stable_worldmodel.world.world as world_module
    native = importlib.import_module("scripts.eval_lewam")
    native.register_env("swm/RoboMimicGC-v0")
    module = importlib.import_module("lewam.envs.robomimic_gc_env")
    environment = module.RoboMimicGCEnv
    storage = Path(os.environ["STABLEWM_HOME"])
    artifacts = storage / "q/q-prepare-20261019-v4"
    manifest = json.loads((artifacts / "pilot_validation.json").read_text())
    split = json.loads((artifacts / "split.json").read_text())
    from lewam.rich_supervision.splits import validate_evaluation
    validate_evaluation(manifest, split, "validation")
    records = manifest["episodes"]
    assert len(records) == 20 and manifest["policy_seed"] == 70007
    original_policy = "stage_frozen_staged-dense-seed7-20261020-v1"
    source = storage / "checkpoints" / original_policy
    expected = json.loads((ROOT / "experiments/rich_supervision/evidence/modal/staged-dense-seed7-20261020-v1/staged_comparison/frozen/evaluation_outcome.json").read_text())["checkpoint_sha256"]
    assert file_sha256(source / "lewam_best.pt") == expected
    from lewam.rich_supervision.finetuning import validate_finetuning_run
    validate_finetuning_run(json.loads((source / "ft_run.json").read_text()), split["sha256"], "validation")
    # The original sampler sidecar verifies source initialization bytes, repeated here.
    import h5py
    inventory = {e["episode_id"]: e for e in split["episodes"]}
    import hashlib
    with h5py.File(storage / "datasets/toolhang.h5", "r") as h:
        for record in records:
            row = inventory[record["episode_id"]]["offset"]
            assert hashlib.sha256(np.ascontiguousarray(h["state"][row]).tobytes()).hexdigest() == record["state_sha256"]
    initial = []; arrays = {}; input_hashes = []; created = []; reset_calls = []
    original_factory = module.create_env_from_metadata
    def factory(*a, **kw):
        index = len(created)
        if seeded:
            np.random.seed(seed + index); random.seed(seed + index)
        env = original_factory(*a, **kw)
        if seeded: assert env.env.seed == seed + index
        created.append(env)
        return env
    if seeded:
        from robosuite.environments.base import MujocoEnv
        MujocoEnv.__init__ = seeded_base_initializer(MujocoEnv.__init__, lambda: len(created), seed)
    module.create_env_from_metadata = factory
    original_init = environment.__init__
    def init(self, *a, **kw):
        self._replay_index = len(created)
        original_init(self, *a, **kw)
    environment.__init__ = init
    original_reset = environment.reset
    def reset(self, *a, **kw):
        if seeded:
            np.random.seed(seed + self._replay_index); random.seed(seed + self._replay_index)
        reset_calls.append({"environment": self._replay_index, "seed_argument": kw.get("seed")})
        return original_reset(self, *a, **kw)
    environment.reset = reset
    original_set_state = environment.set_state
    def set_state(self, state):
        original_set_state(self, state)
        index = self._replay_index
        actual = np.asarray(self.env.get_state()["states"]).copy()
        controller = controller_values(self)
        simdata = self.env.env.sim.data
        hidden = {name: np.asarray(getattr(simdata, name)).copy() for name in HIDDEN if hasattr(simdata, name)}
        actual_rgb = np.asarray(self.render()).copy()
        initial.append({"environment": index, "state_sha256": array_sha256(actual),
                        "actual_rgb_sha256": array_sha256(actual_rgb),
                        "controller": {k: array_sha256(v) for k, v in controller.items()},
                        "hidden": {k: array_sha256(v) for k, v in hidden.items()},
                        "private_rng_state": deepcopy(self.env.env.rng.bit_generator.state)})
        arrays[f"initial_state_{index}"] = actual
        arrays[f"initial_rgb_{index}"] = actual_rgb
        for name, value in controller.items(): arrays[f"initial_controller_{index}_{name}"] = value
        for name, value in hidden.items(): arrays[f"initial_hidden_{index}_{name}"] = value
    environment.set_state = set_state
    original_get_actions = swm.World._get_actions
    actions = []; states = []; controller_rows = []
    def get_actions(self):
        pixels = self.infos["pixels"]
        input_hashes.append([array_sha256(np.asarray(pixels[i])) for i in range(20)])
        states.append(np.stack([np.asarray(env.unwrapped.env.get_state()["states"]).copy() for env in self.envs.envs]))
        controller_rows.append([controller_values(env.unwrapped) for env in self.envs.envs])
        result = original_get_actions(self)
        actions.append(np.asarray(result).copy())
        return result
    swm.World._get_actions = get_actions
    original_evaluate = swm.World.evaluate
    metrics = []
    def evaluate(self, *a, **kw):
        kw["eval_budget"] = 32; kw["video"] = None
        result = original_evaluate(self, *a, **kw)
        metrics.append("Native partial-prefix metrics intentionally not used as benchmark scores")
        return result
    swm.World.evaluate = evaluate
    def exact_allowlist(dataset, num_eval, policy_seed, goal_offset_steps, **kw):
        assert num_eval == 20 and policy_seed == 70007 and kw["full_traj"]
        return [r["ep_idx"] for r in records], [0] * 20, [r["goal_offset"] for r in records]
    native.sample_eval_episodes = exact_allowlist
    # Isolate the native text output; no previous result directory is overwritten.
    import stable_worldmodel.data.utils as data_utils
    original_cache = data_utils.get_cache_dir
    data_utils.get_cache_dir = lambda *a, **kw: str(args.output / "native_partial_output")
    # Dataset reads receive the actual cache explicitly in cfg below.
    from hydra import initialize_config_dir, compose
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs/eval")):
        cfg = compose(config_name="toolhang", overrides=[f"policy={original_policy}", "seed=70007", "eval.num_eval=20",
            "eval.mode=lewam_policy", "eval.full_traj=true", "eval.task_only=true", f"cache_dir={storage}"])
    try:
        native.main.__wrapped__(cfg)
    finally:
        data_utils.get_cache_dir = original_cache
    assert len(created) == len(initial) == 20 and len(actions) == 32
    arrays["actions"] = np.stack(actions); arrays["states"] = np.stack(states)
    # Consistent named controller fields across each env and timestep.
    controller_keys = sorted(controller_rows[0][0])
    assert all(sorted(row) == controller_keys for rows in controller_rows for row in rows)
    for key in controller_keys:
        arrays[f"controller_{key}"] = np.stack([np.stack([row[key] for row in rows]) for rows in controller_rows])
    np.savez_compressed(args.output / "traces.npz", **arrays)
    paths = {"native_evaluator": ROOT / "scripts/eval_lewam.py", "native_environment": Path(module.__file__),
             "native_policy": ROOT / "lewam/eval/policy.py", "world": Path(inspect.getsourcefile(swm.World)),
             "world_module": Path(world_module.__file__), "sidecar": Path(__file__)}
    for dependency in ["robosuite.environments.base", "robosuite.robots.robot", "robosuite.controllers.parts.arm.osc", "robomimic.envs.env_robosuite", "robomimic.utils.env_utils"]:
        paths[dependency] = Path(importlib.import_module(dependency).__file__)
    atomic_json(args.output / "outcome.json", {"status": "passed", "created_at": utc_now(),
        "variant": args.variant, "repeat": args.repeat, "prefix_actions": 32, "unique_starts": 20,
        "task_success_benchmark": False, "test_evaluated": False, "pretraining_overlap": True,
        "checkpoint_sha256": expected, "manifest_sha256": file_sha256(artifacts / "pilot_validation.json"),
        "flow_seed": 70007, "process_seed": seed if seeded else None,
        "constructor_seeds": list(range(seed, seed + 20)) if seeded else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "initial": initial, "policy_input_hashes": input_hashes, "reset_calls": reset_calls,
        "trace_sha256": file_sha256(args.output / "traces.npz"),
        "trace_keys": sorted(arrays), "source_sha256": {k: file_sha256(v) for k, v in paths.items()},
        "runtime": {name: importlib.metadata.version(name) for name in ["torch", "numpy", "mujoco", "robosuite", "stable-worldmodel", "robomimic"]},
        "gpu": torch.cuda.get_device_name(0), "metrics_usage": metrics})
    print(json.dumps({"status": "passed", "variant": args.variant, "repeat": args.repeat, "steps": len(actions)}), flush=True)


if __name__ == "__main__": main()
