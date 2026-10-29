"""Causal command history, independent of Torch and simulator internals.

Call record_executed only after the environment accepts one command. Predictions
and queued chunks never enter this object. Values are normalized using the source
checkpoint statistics; clipping must happen before recording the actual command.
"""
import numpy as np


class ExecutedActionHistory:
    def __init__(self, mean, std, history_len, history_stride=1):
        self.mean = np.array(mean, dtype=np.float32, copy=True)
        self.std = np.array(std, dtype=np.float32, copy=True)
        if (self.mean.ndim != 1 or not self.mean.size or self.std.shape != self.mean.shape
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or (self.std <= 0).any()):
            raise ValueError('Finite action statistics with positive standard deviations required')
        if any(type(x) is not int or x <= 0 for x in (history_len, history_stride)):
            raise ValueError('Positive integer history length and stride required')
        self.history_len, self.history_stride = history_len, history_stride
        self._environments = {}

    def reset(self, env_id):
        self._environments[env_id] = (0, {})

    def record_executed(self, env_id, step, raw_action):
        """Record u[step] after execution; step starts at zero after each reset."""
        if env_id not in self._environments:
            raise ValueError('Reset environment before recording actions')
        expected, actions = self._environments[env_id]
        value = np.asarray(raw_action, dtype=np.float32)
        if type(step) is not int or step != expected:
            raise ValueError('Executed actions must be recorded once, consecutively')
        if value.shape != self.mean.shape or not np.isfinite(value).all():
            raise ValueError('One finite executed command required, not a predicted chunk')
        actions[step] = ((value-self.mean)/self.std).copy()
        # Enough commands for every strided observation in the next history.
        oldest = step-(self.history_len-1)*self.history_stride
        for old in list(actions):
            if old < oldest:
                del actions[old]
        self._environments[env_id] = (expected+1, actions)

    def at_observation(self, env_id, step):
        """Return u[s-1] for observation times s=t-(H-1)*stride,...,t.

        Missing/reset history is normalized zero plus an explicit false mask.
        Requests must describe the current observation, never a future instant.
        """
        if env_id not in self._environments:
            raise ValueError('Reset environment before requesting history')
        expected, actions = self._environments[env_id]
        if type(step) is not int or step != expected:
            raise ValueError('Observation must follow exactly the recorded executed prefix')
        result = np.zeros((self.history_len, self.mean.size), dtype=np.float32)
        valid = np.zeros(self.history_len, dtype=bool)
        for i in range(self.history_len):
            index = step-(self.history_len-1-i)*self.history_stride-1
            if index in actions:
                result[i], valid[i] = actions[index], True
        return result, valid


def recorded_action_history(raw_actions, observation_step, mean, std, history_len, history_stride=1):
    """Training reference: only read the executed prefix before observation_step.

    Supply one episode's chronological executed commands, including its original
    policy prefix before corrective takeover. Never concatenate different episodes.
    """
    if type(observation_step) is not int or not 0 <= observation_step <= len(raw_actions):
        raise ValueError('Observation step outside episode')
    history = ExecutedActionHistory(mean, std, history_len, history_stride)
    history.reset(0)
    for step in range(observation_step):
        history.record_executed(0, step, raw_actions[step])
    return history.at_observation(0, observation_step)
