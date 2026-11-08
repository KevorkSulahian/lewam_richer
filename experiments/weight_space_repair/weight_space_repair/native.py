"""Native Square rollout capture. New research runs require an explicit contract.

This module reuses the source policy and simulator without changing either. Raw
RGB, pre-action states, histories, flow noise and complete action chunks are saved
losslessly; video is only a viewer artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from lewam.eval.policy import LeWAMPolicy
from lewam.models.lewam import build_model
from lewam.rich_supervision.provenance import atomic_json
from lewam.train.utils import _IMG_MEAN, _IMG_STD
from .checkpoints import load_state_dict, sha256_file


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def configure():
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch.manual_seed(20261108)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class CapturePolicy(LeWAMPolicy):
    """Draw the same native noise explicitly and retain the inputs to each replan."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.goal_type != "none" or self.model.action_head != "flow":
            raise ValueError("Paper 2 capture currently supports goal-free flow policies only")
        self.replans = []

    def _propose(self, info_dict, replan, history, history_pad):
        noise = self.model.sample_action_noise(len(replan), self.device, self._flow_generator(self.device))
        chunks = self.model.predict_actions(history, history_pad, action_noise=noise)
        self.replans.append(dict(step=int(self._step[0]), z=history.detach().cpu().numpy(),
            pad=history_pad.cpu().numpy(), noise=noise.cpu().numpy(), chunk=chunks.detach().cpu().numpy()))
        return chunks[:, :self.num_exec_actions]


def pixels_info(policy, image):
    pixels = torch.from_numpy(np.ascontiguousarray(image[11:213, 11:213])).permute(2, 0, 1)
    pixels = pixels.to(policy.device).float()[None] / 255
    return {policy.view_keys[0]: (pixels - _IMG_MEAN.to(policy.device)) / _IMG_STD.to(policy.device)}


def policy_env(policy):
    policy.set_env(SimpleNamespace(num_envs=1, action_space=SimpleNamespace(shape=(1, 7))))


def rollout(model, cfg, runtime, xml, state, case, output, *, maximum_seconds):
    """Single-use rollout; preserve partial evidence on any failure. No retry."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "intent.json", case)
    policy = CapturePolicy(model, cfg, frameskip=5, action_dim=7, num_exec_actions=2,
                           flow_seed=case["flow_seed"])
    policy_env(policy)
    states, actions, images = [], [], []
    start = time.monotonic()
    success = False
    def save(name):
        arrays = dict(states=np.asarray(states), actions=np.asarray(actions), rgb=np.asarray(images),
                      final_state=runtime.state())
        if policy.replans:
            arrays.update({key: np.concatenate([r[key] for r in policy.replans])
                           for key in ("z", "pad", "noise", "chunk")})
            arrays["replan_step"] = np.array([r["step"] for r in policy.replans])
        np.savez_compressed(output / name, **arrays)
    try:
        image = runtime.reset(xml, state, seed=case["environment_seed"])
        if digest(runtime.state()) != case["state_sha256"] or digest(image) != case["rgb_sha256"]:
            raise ValueError("native reset does not match the locked state/RGB")
        images.append(image)
        with torch.inference_mode():
            for _ in range(case["horizon"]):
                if time.monotonic() - start > maximum_seconds:
                    raise TimeoutError("rollout wall-time cap reached")
                command = np.clip(policy.get_action(pixels_info(policy, image))[0], -1, 1).astype(np.float32)
                states.append(runtime.state()); actions.append(command)
                image, success = runtime.step(command)
                images.append(image)
                if success:
                    break
        save("trace.npz")
        result = dict(success=bool(success), steps=len(actions), seconds=time.monotonic()-start,
                      trace_sha256=sha256_file(output / "trace.npz"), case=case,
                      exact_rgb=True, exact_flow_noise=True)
        atomic_json(output / "outcome.json", result)
        return result
    except BaseException as exc:
        save("partial_trace.npz")
        atomic_json(output / "failure.json", dict(error=f"{type(exc).__name__}: {exc}", steps=len(actions)))
        raise


def prepare_start(metadata, seed, flow_seed, horizon, output):
    from lewam.rich_supervision.square_runtime import SquareRuntime
    runtime = SquareRuntime(metadata, seed=seed)
    try:
        state = runtime.state()
        xml = runtime.env.get_state().get("model") or runtime.env.env.sim.model.get_xml()
        if isinstance(xml, bytes):
            xml = xml.decode()
        image = runtime.reset(xml, state, seed=seed)
        if not np.array_equal(state, runtime.state()):
            raise ValueError("native state restoration changed the factory start")
        repeated = runtime.reset(xml, state, seed=seed)
        if not np.array_equal(image, repeated) or not np.array_equal(state, runtime.state()) or runtime.success():
            raise ValueError("native repeat reset failed")
        output = Path(output); output.mkdir(parents=True, exist_ok=False)
        np.save(output / "state.npy", state)
        (output / "model.xml").write_text(xml)
        case = dict(environment_seed=seed, flow_seed=flow_seed, horizon=horizon,
                    state_sha256=digest(state), rgb_sha256=digest(image),
                    xml_sha256=hashlib.sha256(xml.encode()).hexdigest())
        atomic_json(output / "case.json", case)
        return case
    finally:
        runtime.close()


def smoke(checkpoint, config, dataset, output):
    """Four-action engineering prefixes, native/captured policy parity and zero-copy replay."""
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    atomic_json(output / "intent.json", dict(kind="engineering smoke", simulator_action_cap=8,
        scored_rollouts=0, llm_calls=0, paid_usd=0, checkpoint_sha256=sha256_file(checkpoint),
        config_sha256=sha256_file(config), dataset_sha256=sha256_file(dataset)))
    runtime = None
    try:
        cfg = json.loads(Path(config).read_text())
        with h5py.File(dataset) as h:
            metadata = json.loads(h["data"].attrs["env_args"])
        case = prepare_start(metadata, 511108000, 611108000, 4, output / "start")
        state = np.load(output / "start/state.npy")
        xml = (output / "start/model.xml").read_text()
        model = build_model(cfg).cuda().eval()
        model.load_state_dict(load_state_dict(checkpoint), strict=True)
        runtime = SquareRuntime(metadata, seed=case["environment_seed"])
        image = runtime.reset(xml, state, seed=case["environment_seed"])
        original = LeWAMPolicy(model, cfg, frameskip=5, action_dim=7, num_exec_actions=2, flow_seed=case["flow_seed"])
        captured = CapturePolicy(model, cfg, frameskip=5, action_dim=7, num_exec_actions=2, flow_seed=case["flow_seed"])
        for policy in (original, captured):
            policy_env(policy)
        # Exercise padding and history progression across three replans, no simulator actions.
        for _ in range(6):
            if not np.array_equal(original.get_action(pixels_info(original, image)),
                                  captured.get_action(pixels_info(captured, image))):
                raise ValueError("capture instrumentation changed native commands")
        first = rollout(model, cfg, runtime, xml, state, case, output / "source", maximum_seconds=120)
        copied = build_model(cfg).cuda().eval()
        copied.load_state_dict(load_state_dict(checkpoint), strict=True)
        second = rollout(copied, cfg, runtime, xml, state, case, output / "copy", maximum_seconds=120)
        with np.load(output / "source/trace.npz") as a, np.load(output / "copy/trace.npz") as b:
            equality = {k: np.array_equal(a[k], b[k]) for k in a.files}
        if not all(equality.values()):
            raise ValueError(f"copied checkpoint replay differs: {equality}")
        result = dict(status="complete", kind="engineering only", native_capture_command_parity=True,
                      equality=equality, gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-started,
                      simulator_actions=first["steps"]+second["steps"], scored_rollouts=0, llm_calls=0,
                      paid_usd=0, source_trace_sha256=first["trace_sha256"], copy_trace_sha256=second["trace_sha256"])
        atomic_json(output / "completion.json", result)
        return result
    except BaseException as exc:
        atomic_json(output / "failure.json", dict(error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        if runtime is not None:
            runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "config", "dataset", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    configure()
    print(json.dumps(smoke(args.checkpoint, args.config, args.dataset, args.output), indent=2))


if __name__ == "__main__":
    main()
