"""Indexed executed-command history attached to the unchanged native loader."""
import torch


class ActionHistoryDataset:
    """Wrap a TrajectoryDataset with aligned raw executed commands.

    raw_actions has the native dataset's global row indexing, including each
    correction's original-policy prefix. Episode boundaries come from the native
    sampler, not from teacher takeover. Normalization is float32, independently
    of the legacy half-precision target storage.
    """
    def __init__(self, native, raw_actions, mean, std):
        self.native = native
        self.raw_actions = raw_actions
        self.mean = torch.as_tensor(mean, dtype=torch.float32).clone()
        self.std = torch.as_tensor(std, dtype=torch.float32).clone()
        if (self.mean.ndim != 1 or self.std.shape != self.mean.shape
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all()
                or not (self.std > 0).all()):
            raise ValueError('Finite source statistics with positive standard deviations required')
        if len(raw_actions) != len(native.actions):
            raise ValueError('Raw commands must use native global row indexing')

    def __len__(self):
        return len(self.native)

    def __getitem__(self, index):
        n = self.native
        row = int(n.possible_starts[index])
        start, boundary = int(n.frame_starts[row]), int(n.ep_starts[row])
        if not 0 <= boundary <= start < len(self.raw_actions):
            raise ValueError('Invalid episode/start boundary')
        previous = [start-k*n.history_stride-1 for k in range(n.history_len-1, -1, -1)]
        valid = torch.tensor([p >= boundary for p in previous], dtype=torch.bool)
        actions = torch.zeros(n.history_len, self.mean.numel(), dtype=torch.float32)
        for i, p in enumerate(previous):
            if valid[i]:
                value = torch.as_tensor(self.raw_actions[p], dtype=torch.float32)
                if value.shape != self.mean.shape or not torch.isfinite(value).all():
                    raise ValueError('Invalid executed command')
                actions[i] = (value-self.mean)/self.std
        return {'native': n[index], 'executed_history': (actions, valid)}
