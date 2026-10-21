"""Instrument a prefix or complete native trajectory on twenty validation starts.

This sidecar changes no protected source file. Full-trace scores are diagnostics.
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
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.replay import array_sha256, seeded_base_initializer, validate_execution_masks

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
    p.add_argument("--full-trajectory", action="store_true")
    p.add_argument("--arm", choices=["frozen", "ordinary", "staged"], default="frozen")
    p.add_argument("--interop-threads", type=int, choices=[4], default=None)
    p.add_argument("--candidate", choices=["blend25", "blend50", "blend75", "recipe", "anchored", "task"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    if args.interop_threads is not None:
        torch.set_num_threads(8)
        torch.set_num_interop_threads(args.interop_threads)
        assert torch.get_num_interop_threads() == args.interop_threads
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
    if args.arm != "frozen" and (not args.full_trajectory or args.variant != "native"):
        raise ValueError("Matched trained checkpoints require complete native evaluation")
    from lewam.rich_supervision.matched import verify_checkpoint
    if args.candidate:
        if not args.full_trajectory or args.variant != "native" or args.interop_threads != 4:
            raise ValueError("Study candidates require complete native evaluation with pinned inter-op")
        from lewam.rich_supervision.improvements import verify_candidate
        original_policy, source, expected = verify_candidate(storage, args.candidate)
    else:
        original_policy, source, expected = verify_checkpoint(storage, args.arm)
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
    actions = []; states = []; controller_rows = []; execution_masks = []; post_states = []; terminated = []; truncated = []; replans = []
    def get_actions(self):
        pixels = self.infos["pixels"]
        input_hashes.append([array_sha256(np.asarray(pixels[i])) for i in range(20)])
        states.append(np.stack([np.asarray(env.unwrapped.env.get_state()["states"]).copy() for env in self.envs.envs]))
        controller_rows.append([controller_values(env.unwrapped) for env in self.envs.envs])
        result = original_get_actions(self)
        actions.append(np.asarray(result).copy())
        return result
    swm.World._get_actions = get_actions
    if args.full_trajectory:
        from stable_worldmodel.world.env_pool import EnvPool
        from lewam.eval.policy import LeWAMPolicy
        pool_step = EnvPool.step
        def step(self, actions, mask=None):
            execution_masks.append(np.ones(self.num_envs, bool) if mask is None else np.asarray(mask, bool).copy())
            result = pool_step(self, actions, mask=mask)
            post_states.append(np.stack([np.asarray(env.unwrapped.env.get_state()["states"]).copy() for env in self.envs]))
            terminated.append(np.asarray(result[2]).copy()); truncated.append(np.asarray(result[3]).copy())
            return result
        EnvPool.step = step
        propose = LeWAMPolicy._propose
        def proposal(self, info_dict, replan, history, history_pad):
            generator = self._flow_generator(self.device)
            before = array_sha256(generator.get_state().cpu().numpy())
            latent_hashes = [array_sha256(row.detach().cpu().numpy()) for row in history]
            pad_hashes = [array_sha256(row.detach().cpu().numpy()) for row in history_pad]
            result = propose(self, info_dict, replan, history, history_pad)
            replans.append({"step": len(actions), "environments": list(replan), "latent_history_sha256": latent_hashes,
                "history_pad_sha256": pad_hashes, "proposal_sha256": [array_sha256(row.detach().cpu().numpy()) for row in result],
                "generator_before": before, "generator_after": array_sha256(generator.get_state().cpu().numpy())})
            return result
        LeWAMPolicy._propose = proposal
    original_evaluate = swm.World.evaluate
    metrics = []; full_result = {}; native_budget = []
    def evaluate(self, *a, **kw):
        native_budget.append(int(kw["eval_budget"]))
        if not args.full_trajectory:
            kw["eval_budget"] = 32; kw["video"] = None
        result = original_evaluate(self, *a, **kw)
        if args.full_trajectory:
            full_result.update({"episode_successes": np.asarray(result["episode_successes"], bool).tolist(),
                "success_rate": float(result["success_rate"]), "seeds": None if result.get("seeds") is None else np.asarray(result["seeds"]).tolist()})
            arrays["final_states"] = np.stack([np.asarray(env.unwrapped.env.get_state()["states"]).copy() for env in self.envs.envs])
            metrics.append("Full instrumented fixed-checkpoint replay; preserves all historical outcomes, no winner selection")
        else: metrics.append("Native partial-prefix metrics intentionally not used as benchmark scores")
        return result
    swm.World.evaluate = evaluate
    def exact_allowlist(dataset, num_eval, policy_seed, goal_offset_steps, **kw):
        assert num_eval == 20 and policy_seed == 70007 and kw["full_traj"]
        return [r["ep_idx"] for r in records], [0] * 20, [r["goal_offset"] for r in records]
    native.sample_eval_episodes = exact_allowlist
    # Isolate the native text output; no previous result directory is overwritten.
    import stable_worldmodel.data.utils as data_utils
    original_cache = data_utils.get_cache_dir
    data_utils.get_cache_dir = lambda *a, **kw: str(args.output / ("native_full_output" if args.full_trajectory else "native_partial_output"))
    # Dataset reads receive the actual cache explicitly in cfg below.
    from hydra import initialize_config_dir, compose
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs/eval")):
        cfg = compose(config_name="toolhang", overrides=[f"policy={original_policy}", "seed=70007", "eval.num_eval=20",
            "eval.mode=lewam_policy", "eval.full_traj=true", "eval.task_only=true", f"cache_dir={storage}"])
    try:
        native.main.__wrapped__(cfg)
    finally:
        data_utils.get_cache_dir = original_cache
    assert len(created) == len(initial) == 20
    if not args.full_trajectory: assert len(actions) == 32
    else:
        assert len(actions) > 32 and len(actions) <= native_budget[0]
        assert len(post_states) == len(terminated) == len(truncated) == len(actions)
        assert len(full_result["episode_successes"]) == 20
    arrays["actions"] = np.stack(actions); arrays["states"] = np.stack(states)
    # Consistent named controller fields across each env and timestep.
    controller_keys = sorted(controller_rows[0][0])
    assert all(sorted(row) == controller_keys for rows in controller_rows for row in rows)
    for key in controller_keys:
        arrays[f"controller_{key}"] = np.stack([np.stack([row[key] for row in rows]) for rows in controller_rows])
    if args.full_trajectory:
        arrays["execution_masks"] = np.stack(execution_masks)
        arrays["post_states"] = np.stack(post_states)
        arrays["terminated"] = np.stack(terminated); arrays["truncated"] = np.stack(truncated)
        arrays["policy_input_hashes"] = np.asarray(input_hashes, dtype="S64")
        validate_execution_masks(arrays["execution_masks"], arrays["terminated"], arrays["truncated"], [2 * r["goal_offset"] for r in records])
        assert np.array_equal(arrays["terminated"].any(axis=0), full_result["episode_successes"])
        assert np.isfinite(arrays["actions"][arrays["execution_masks"]]).all()
        assert np.isfinite(arrays["states"]).all() and np.isfinite(arrays["post_states"]).all()
        atomic_json(args.output / "replans.json", replans)
    np.savez_compressed(args.output / "traces.npz", **arrays)
    paths = {"native_evaluator": ROOT / "scripts/eval_lewam.py", "native_environment": Path(module.__file__),
             "native_policy": ROOT / "lewam/eval/policy.py", "world": Path(inspect.getsourcefile(swm.World)),
             "world_module": Path(world_module.__file__), "sidecar": Path(__file__)}
    for dependency in ["robosuite.environments.base", "robosuite.robots.robot", "robosuite.controllers.parts.arm.osc", "robomimic.envs.env_robosuite", "robomimic.utils.env_utils"]:
        paths[dependency] = Path(importlib.import_module(dependency).__file__)
    paths["task_definition"] = Path(inspect.getsourcefile(type(created[0].env)))
    hardware = {}
    if args.full_trajectory:
        hardware = {"nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"], text=True).strip(),
            "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), None),
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "cudnn_version": torch.backends.cudnn.version(), "matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "thread_environment": {key: os.environ.get(key) for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED"]}}
    native_dir = args.output / "native_full_output/eval/lewam_policy" / original_policy
    video_manifest = {path.name: {"sha256": file_sha256(path), "bytes": path.stat().st_size} for path in native_dir.glob("*.mp4")} if args.full_trajectory else {}
    if args.full_trajectory: assert set(video_manifest) == {f"env_{i}.mp4" for i in range(20)}
    atomic_json(args.output / "outcome.json", {"status": "passed", "created_at": utc_now(),
        "variant": args.variant, "repeat": args.repeat, "prefix_actions": None if args.full_trajectory else 32, "world_steps": len(actions), "full_trajectory": args.full_trajectory,
        "arm": args.candidate or args.arm, "policy": original_policy,
        "native_budget": native_budget[0], "unique_starts": 20, "full_result": full_result, "hardware": hardware,
        "video_manifest": video_manifest, "native_video_dir": str(native_dir) if args.full_trajectory else None,
        "replans_sha256": file_sha256(args.output / "replans.json") if args.full_trajectory else None,
        "task_success_benchmark": False, "test_evaluated": False, "pretraining_overlap": True,
        "checkpoint_sha256": expected, "manifest_sha256": file_sha256(artifacts / "pilot_validation.json"),
        "flow_seed": 70007, "process_seed": seed if seeded else None,
        "constructor_seeds": list(range(seed, seed + 20)) if seeded else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "initial": initial, "policy_input_hashes": [] if args.full_trajectory else input_hashes, "reset_calls": reset_calls,
        "trace_sha256": file_sha256(args.output / "traces.npz"),
        "trace_keys": sorted(arrays), "source_sha256": {k: file_sha256(v) for k, v in paths.items()},
        "runtime": {name: importlib.metadata.version(name) for name in ["torch", "numpy", "mujoco", "robosuite", "stable-worldmodel", "robomimic"]},
        "gpu": torch.cuda.get_device_name(0), "metrics_usage": metrics})
    print(json.dumps({"status": "passed", "variant": args.variant, "repeat": args.repeat, "steps": len(actions)}), flush=True)


if __name__ == "__main__": main()
