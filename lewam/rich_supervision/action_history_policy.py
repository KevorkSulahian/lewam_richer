"""Opt-in native policy with explicit, fail-closed execution acknowledgments."""
import numpy as np
import torch

from lewam.eval.policy import LeWAMPolicy
from .executed_action_history import ExecutedActionHistory


class ActionHistoryPolicy(LeWAMPolicy):
    def __init__(self, adapter, cfg, **kwargs):
        if cfg['goal_type'] != 'none' or adapter.resolved['tokens_per_view'] != 1:
            raise ValueError('This pilot supports native spatial tokens and task completion only')
        self.adapter = adapter.eval()
        self.executed = ExecutedActionHistory(cfg['action_mean'],
            np.maximum(cfg['action_std'], 1e-6), cfg['history_len'], cfg['history_stride'])
        self.pending = {}
        super().__init__(adapter.native, cfg, **kwargs)

    def set_env(self, env):
        super().set_env(env)
        self.pending.clear()
        for i in range(getattr(env, 'num_envs', 1)):
            self.executed.reset(i)

    def _flush_env(self, i):
        super()._flush_env(i)
        self.executed.reset(i)
        self.pending.pop(i, None)

    def get_action(self, info_dict, **kwargs):
        if self.pending:
            raise ValueError('Acknowledge executed commands or explicitly reset before requesting another action')
        actions = super().get_action(info_dict, **kwargs)
        for i, command in enumerate(actions.reshape(-1, self.action_dim)):
            if np.isfinite(command).all():
                self.pending[i] = int(self._step[i])-1
        return actions

    def acknowledge_executed(self, env_id, raw_command):
        """Call after successful env.step with the applied, post-clipping command."""
        if env_id not in self.pending:
            raise ValueError('No unacknowledged command for this environment')
        self.executed.record_executed(env_id, self.pending[env_id], raw_command)
        del self.pending[env_id]

    def step_and_acknowledge(self, step_function, applied_actions):
        """Run one vector step; acknowledge only after successful return.

        Caller applies known clipping before this boundary. The callback must not
        silently change commands. Auto-resets must be signaled before next input.
        An exception leaves pending state intact and blocks further predictions.
        """
        commands = np.asarray(applied_actions).reshape(-1, self.action_dim).copy()
        if len(commands) != self.env.num_envs or not self.pending:
            raise ValueError('One pending vector step required')
        for i in self.pending:
            if not np.isfinite(commands[i]).all():
                raise ValueError('Finite applied commands required')
        result = step_function(applied_actions)
        for i in list(self.pending):
            self.acknowledge_executed(i, commands[i])
        return result

    def _propose(self, info_dict, replan, history, history_pad):
        pairs = [self.executed.at_observation(i, int(self._step[i])) for i in replan]
        actions = torch.as_tensor(np.stack([p[0] for p in pairs]), device=self.device)
        valid = torch.as_tensor(np.stack([p[1] for p in pairs]), device=self.device)
        visual = history[:, None] if history.ndim == 3 else history
        conditioned = self.adapter.condition_history(visual, history_pad, (actions, valid))
        prediction = self.model.predict_actions(conditioned.flatten(1, 2), history_pad,
            generator=self._flow_generator(self.device))
        return prediction[:, :self.num_exec_actions]
