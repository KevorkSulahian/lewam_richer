"""Temporal contracts for fitting verified continuations without disturbance targets."""
import numpy as np


def temporal_rows(frame_count, row):
    """There is one more RGB frame than executed actions, including the final frame."""
    terminal = frame_count-1
    if terminal < 1 or not 0 <= row < terminal: raise ValueError('Not an executed-action row')
    history = [max(0, row-1), row]
    pad = [row == 0, False]
    action_rows = np.minimum(np.arange(row, row+10), terminal-1)
    valid = np.arange(row, row+10) < terminal
    return history, pad, action_rows, valid, min(row+5, terminal), row+5 <= terminal


def qualifying_records(records):
    return [r for r in records if r['perturbed'] and r['native_success'] and r['control_success']
        and r['disturbance_eef_displacement_m'] >= .005 and r['finite_actions']
        and r['max_action_absolute'] <= 1.000001 and r['persistent_success']
        and not r['success_before_correction']]


def sample_batch(episodes, rng, count):
    """Sample demonstrations uniformly, then actual action rows within each episode."""
    import torch
    histories, pads, actions, valid, futures, future_valid, identities = [], [], [], [], [], [], []
    for _ in range(count):
        episode = episodes[int(rng.integers(len(episodes)))]
        frames, targets = episode['features'], episode['actions']
        row = int(rng.integers(len(frames)-1))
        h, p, a, v, f, fv = temporal_rows(len(frames), row)
        histories.append(frames[h]); pads.append(p)
        chunk = targets[a].clone(); chunk[~torch.tensor(v)] = 0; actions.append(chunk)
        valid.append(v); futures.append(frames[f:f+1]); future_valid.append([fv])
        identities.append([episode['identity'], row])
    return (torch.stack(histories), torch.tensor(pads, dtype=torch.bool), torch.stack(actions),
        torch.tensor(np.asarray(valid), dtype=torch.float32), torch.stack(futures),
        torch.tensor(future_valid, dtype=torch.float32)), identities


def latent_anchor(student, teacher, batch):
    """Same-noise native inference-style velocity preservation on shared ordinary histories."""
    import torch
    history, pad, target, valid = [x[:16] for x in batch[:4]]
    count = len(history); device = history.device
    tau = torch.rand(count, device=device)
    noise = torch.randn_like(target); noisy = noise*(1-tau[:,None,None])+target*tau[:,None,None]
    clean = torch.zeros(count,student.n_clean_actions,student.action_raw_dim,device=device)
    state = torch.zeros(count,student.n_state_tokens,student.z_dim,device=device)
    one = torch.ones(count,device=device)
    was_training = student.training; student.eval()
    try:
        with torch.no_grad(): desired, _ = teacher.forward_mot(history,pad,clean,noisy,state,tau,one)
        predicted, _ = student.forward_mot(history,pad,clean,noisy,state,tau,one)
        return student._masked_mse(predicted,desired,valid)
    finally:
        student.train(was_training); student.encoder.eval()
