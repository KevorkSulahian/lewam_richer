"""Fixed sampling and independent episode-noise contracts for the coverage study."""
import hashlib
import numpy as np

RUN_ID = "coverage-duration-20261020-v1"
FLOW_SEEDS = (70007, 170007)
EPOCHS = (5, 10, 20)


def episode_seed(episode_id, flow_seed, replan):
    message = f"coverage-v1/{int(flow_seed)}/{episode_id}/{int(replan)}".encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "little") % (2**63 - 1)


def episode_action_noise(model, episode_ids, flow_seed, replans, device):
    """Return identical per-identity draws regardless of batch order/other stops."""
    import torch
    seeds = [episode_seed(key, flow_seed, count) for key, count in zip(episode_ids, replans)]
    noise = [model.sample_action_noise(1, device, torch.Generator(device=device).manual_seed(seed))[0]
             for seed in seeds]
    return torch.stack(noise), seeds


def persistence(flags):
    """Three consecutive recorded successes, no invented labels at episode ends."""
    flags = np.asarray(flags)
    success = (flags[:, 2] > .5) & (flags[:, 3] > .5)
    result = np.zeros(len(flags), np.float32)
    if len(flags) >= 3:
        result[:-2] = success[:-2] & success[1:-1] & success[2:]
    return result


def selected_steps(binary, training):
    """Unique real rows: uniform coverage, endings, and train-only positives/transitions."""
    binary = np.asarray(binary)
    length = len(binary) - 2  # persistence has no observable future for final two rows
    if length < 1:
        raise ValueError("Episode too short")
    chosen = set(np.linspace(0, length - 1, min(40 if training else 20, length), dtype=int))
    chosen.update(range(max(0, length - (24 if training else 10)), length))
    if training:
        for channel in range(binary.shape[1]):
            positives = np.flatnonzero(binary[:length, channel] > .5)
            if len(positives):
                chosen.update(positives[np.linspace(0, len(positives)-1, min(12, len(positives)), dtype=int)])
            transitions = np.flatnonzero(np.diff(binary[:length, channel]) != 0) + 1
            if len(transitions):
                transitions = transitions[np.linspace(0, len(transitions)-1, min(8, len(transitions)), dtype=int)]
                for step in transitions:
                    chosen.update(range(max(0, step-2), min(length, step+3)))
    return np.asarray(sorted(chosen), np.int64)


def supported_channels(binary, episode_ids):
    """Select losses only from training support; repeated presentations do not count."""
    binary = np.asarray(binary)
    ids = np.asarray(episode_ids)
    counts = (binary > .5).sum(axis=0)
    episodes = [len(set(ids[binary[:, i] > .5].tolist())) for i in range(binary.shape[1])]
    return ((counts >= 25) & (len(binary)-counts >= 25) & (np.asarray(episodes) >= 5)).tolist(), episodes
