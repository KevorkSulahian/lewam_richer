"""Instrumented, adaptive, and pessimistic-ensemble subclasses of LeWAMPlanner.

All baseline modes ('reactive', 'best_of_k', 'grad') preserve bit-for-bit RNG parity with
vanilla LeWAMPolicy / LeWAMPlanner by using an isolated diagnostic RNG for any auxiliary reads.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from lewam.eval.planners import LeWAMPlanner
from lewam.eval.policy import LeWAMPolicy, history_steps
from lewam.models.lewam import LeWAM


VALID_AUDIT_MODES = (
    "reactive",
    "best_of_k",
    "grad",
    "cem",
    "steer",
    "adaptive_gate",
    "random_gate",
    "surprise_tr",
    "pessimistic_ensemble",
)


def _l2_latent_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row RMS L2 difference between latent tensors (R, D) or (R, V, D)."""
    diff = (a.float() - b.float()).reshape(a.shape[0], -1)
    return torch.linalg.vector_norm(diff, dim=-1) / math.sqrt(max(1, diff.shape[-1]))


def _extract_current_latent(history: torch.Tensor) -> torch.Tensor:
    """Extract newest real latent from history (R, H, D) or (R, V, H, D) -> (R, D) or (R, V, D)."""
    return history[:, -1] if history.dim() == 3 else history[:, :, -1]


class AuditedLeWAMPlanner(LeWAMPlanner):
    """Non-invasive wrapper around LeWAMPlanner for S1-S5 world-model auditing & control."""

    def __init__(
        self,
        model: LeWAM,
        cfg: dict,
        *args,
        audit_mode: str = "grad",
        gate_signal: str = "surprise_1step",
        gate_threshold: float = float("inf"),
        gate_warmup_replans: int = 1,
        random_gate_probs: list[float] | None = None,
        random_gate_seed: int = 0,
        tr_alpha: float = 5.0,
        tr_scale: float = 1.0,
        tr_high_surprise: float | None = None,
        tr_high_step_cap: int | None = None,
        ensemble_model: LeWAM | None = None,
        ensemble_lambda: float = 0.5,
        **kwargs,
    ):
        assert audit_mode in VALID_AUDIT_MODES, f"Unknown audit_mode={audit_mode!r}"
        base_plan_mode = audit_mode if audit_mode in ("best_of_k", "grad", "cem", "steer") else "grad"
        super().__init__(model, cfg, *args, plan_mode=base_plan_mode, **kwargs)
        self.audit_mode = audit_mode
        self.type = f"lewam_audit_{audit_mode}"

        # S3a: adaptive gating & matched random-timing control
        self.gate_signal = gate_signal
        self.gate_threshold = float(gate_threshold)
        self.gate_warmup_replans = int(gate_warmup_replans)
        self.random_gate_probs = list(random_gate_probs) if random_gate_probs is not None else []
        self._gate_rng = np.random.default_rng(int(random_gate_seed))

        # S3b: surprise-adaptive trust region
        self.tr_alpha = float(tr_alpha)
        self.tr_scale = max(float(tr_scale), 1e-6)
        self.tr_high_surprise = None if tr_high_surprise is None else float(tr_high_surprise)
        self.tr_high_step_cap = None if tr_high_step_cap is None else int(tr_high_step_cap)

        # S5: 2-member coordinate-invariant pessimistic latent ensemble
        self.ensemble_model = ensemble_model.to(self.device).eval().requires_grad_(False) if ensemble_model is not None else None
        self.ensemble_lambda = float(ensemble_lambda)
        if self.audit_mode == "pessimistic_ensemble":
            assert self.ensemble_model is not None, "pessimistic_ensemble requires ensemble_model"

        self._diag_rng: torch.Generator | None = None
        self._episode_traces: list[list[dict[str, Any]]] = []
        self._prev_pred_1step: list[torch.Tensor | None] = []
        self._open_loop_preds: list[list[torch.Tensor]] = []
        self._replan_count: list[int] = []
        self._latents_ens: list[dict[int, torch.Tensor]] = []

    def _diag_generator(self) -> torch.Generator:
        if self._diag_rng is None or self._diag_rng.device != self.device:
            self._diag_rng = torch.Generator(device=self.device)
            self._diag_rng.manual_seed(self._flow_seed + 99991)
        return self._diag_rng

    def set_env(self, env) -> None:
        super().set_env(env)
        num_envs = getattr(env, "num_envs", 1)
        self._episode_traces = [[] for _ in range(num_envs)]
        self._prev_pred_1step = [None for _ in range(num_envs)]
        self._open_loop_preds = [[] for _ in range(num_envs)]
        self._replan_count = [0 for _ in range(num_envs)]
        self._latents_ens = [{} for _ in range(num_envs)]

    def _flush_env(self, i: int) -> None:
        super()._flush_env(i)
        if i < len(self._prev_pred_1step):
            self._prev_pred_1step[i] = None
            self._open_loop_preds[i] = []
            self._replan_count[i] = 0
            self._latents_ens[i] = {}

    def get_traces(self) -> list[list[dict[str, Any]]]:
        """Return per-env list of replan diagnostic dicts (JSON-serializable)."""
        return self._episode_traces

    def _encode_ensemble_history(self, replan: list[int], info_dict: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode current history and goal using self.ensemble_model in its own coordinate system."""
        assert self.ensemble_model is not None
        hist_len = self.history_len
        n_views = len(self.view_keys)
        history_rows = {
            i: [s for s in history_steps(int(self._step[i]), hist_len, self.history_stride) if s >= 0]
            for i in replan
        }
        window = (hist_len - 1) * self.history_stride
        for i in replan:
            step = int(self._step[i])
            self._latents_ens[i] = {s: z for s, z in self._latents_ens[i].items() if s >= step - window}

        missing = [(i, s) for i in replan for s in history_rows[i] if s not in self._latents_ens[i]]
        if missing:
            pixels = torch.stack([self._frames[i][s] for i, s in missing])
            with torch.no_grad():
                latents = self.ensemble_model.encode(pixels.flatten(0, 1).to(self.device).float()).view(len(missing), n_views, -1)
            for (i, s), z in zip(missing, latents):
                self._latents_ens[i][s] = z

        R, D = len(replan), self.ensemble_model.z_dim
        history2 = torch.zeros(R, n_views, hist_len, D, device=self.device)
        pad2 = torch.ones(R, hist_len, dtype=torch.bool, device=self.device)
        for row, i in enumerate(replan):
            buf = [self._latents_ens[i][s] for s in history_rows[i]]
            history2[row, :, hist_len - len(buf):] = torch.stack(buf, dim=1)
            pad2[row, hist_len - len(buf):] = False
        if n_views == 1:
            history2 = history2[:, 0]

        goal_latents = []
        with torch.no_grad():
            for key in self.goal_keys:
                goal = info_dict[key][replan]
                goal_latents.append(self.ensemble_model.encode((goal[:, -1] if goal.ndim == 5 else goal).to(self.device).float()))
        z_goal2 = goal_latents[0] if len(goal_latents) == 1 else torch.stack(goal_latents, dim=1)
        return history2, pad2, z_goal2

    def _compute_realized_errors(
        self, replan: list[int], history: torch.Tensor, z_goal: torch.Tensor
    ) -> tuple[list[float | None], list[float | None], list[float]]:
        """Compute realized 1-step surprise, open-loop drift, and current goal distance."""
        z_now = _extract_current_latent(history)
        goal_dist_t = self._goal_cost(z_now, z_goal).sqrt()
        surprises: list[float | None] = []
        drifts: list[float | None] = []
        goal_dists: list[float] = [float(x) for x in goal_dist_t.detach().cpu().tolist()]

        for row, env_i in enumerate(replan):
            prev_pred = self._prev_pred_1step[env_i]
            if prev_pred is None:
                surprises.append(None)
            else:
                surprises.append(float(_l2_latent_diff(z_now[row:row + 1], prev_pred.unsqueeze(0)).item()))

            k_idx = self._replan_count[env_i] - 1
            open_preds = self._open_loop_preds[env_i]
            if k_idx >= 0 and open_preds:
                ref = open_preds[min(k_idx, len(open_preds) - 1)]
                drifts.append(float(_l2_latent_diff(z_now[row:row + 1], ref.unsqueeze(0)).item()))
            else:
                drifts.append(None)

        return surprises, drifts, goal_dists

    def _cache_forward_predictions(
        self,
        replan: list[int],
        history: torch.Tensor,
        history_pad: torch.Tensor,
        chosen_plan: torch.Tensor,
    ) -> None:
        """Predict 1-step ahead (and open-loop multi-step on replan 0) using isolated diagnostic RNG."""
        with torch.no_grad():
            n_envs = history.shape[0]
            first_chunk = chosen_plan[:, :self.frameskip]
            state_noise = (
                self.model.sample_state_noise(n_envs, self.device, self._diag_generator())
                if self.model.state_head == "flow" else None
            )
            pred_1 = self._next_latent(self.model.predict_states(history, history_pad, first_chunk, state_noise=state_noise))
            pred_1_sq = pred_1.squeeze(-2)
            for row, env_i in enumerate(replan):
                self._prev_pred_1step[env_i] = pred_1_sq[row].detach()

            # On replan 0, cache open-loop trajectory across available steps in chosen_plan
            first_rows = [row for row, env_i in enumerate(replan) if self._replan_count[env_i] == 0]
            if first_rows:
                idx = torch.tensor(first_rows, device=self.device, dtype=torch.long)
                h_cur = history[idx]
                p_cur = history_pad[idx]
                n_chunks = max(1, chosen_plan.shape[1] // self.frameskip)
                per_step: list[torch.Tensor] = []
                for step_k in range(n_chunks):
                    act_k = chosen_plan[idx, step_k * self.frameskip:(step_k + 1) * self.frameskip]
                    s_noise = (
                        self.model.sample_state_noise(len(first_rows), self.device, self._diag_generator())
                        if self.model.state_head == "flow" else None
                    )
                    nxt = self._next_latent(self.model.predict_states(h_cur, p_cur, act_k, state_noise=s_noise))
                    per_step.append(nxt.squeeze(-2).detach())
                    h_cur, p_cur = self._slide_history(h_cur, p_cur, nxt)
                for local_r, row in enumerate(first_rows):
                    env_i = replan[row]
                    self._open_loop_preds[env_i] = [s[local_r] for s in per_step]

    def _rollout_cost_model(
        self,
        model: LeWAM,
        history: torch.Tensor,
        history_pad: torch.Tensor,
        z_goal: torch.Tensor,
        steps_to_goal: torch.Tensor | None,
        plan: torch.Tensor,
        state_noise: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Differentiable planning cost through a given LeWAM dynamics model."""
        latents_per_step = []
        for step in range(plan.shape[1]):
            pred_states = model.predict_states(
                history, history_pad, plan[:, step],
                state_noise=None if state_noise is None else state_noise[step],
            )
            if model.num_views == 1:
                next_latent = pred_states[:, :1]
            else:
                next_latent = pred_states.view(pred_states.shape[0], model.num_views, model.num_states_pred, -1)[:, :, :1]
            latents_per_step.append(next_latent.squeeze(-2))
            history, history_pad = self._slide_history(history, history_pad, next_latent)
        state_at_goal = self._pred_state_at(torch.stack(latents_per_step, 1), self._goal_step_idx(steps_to_goal))
        return self._goal_cost(state_at_goal, z_goal)

    def _gradient_plan_audited(
        self,
        history: torch.Tensor,
        history_pad: torch.Tensor,
        z_goal: torch.Tensor,
        steps_to_goal: torch.Tensor | None,
        grad_tr_per_env: torch.Tensor | None = None,
        grad_steps_override: int | None = None,
        ens_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Gradient planning matching LeWAMPlanner._gradient_plan exactly when overrides are None."""
        n_envs, num_proposals, fs = history.shape[0], self.num_proposals, self.frameskip
        env_rows = torch.arange(n_envs, device=self.device)
        with torch.no_grad():
            history_rep = history.repeat_interleave(num_proposals, 0)
            pad_rep = history_pad.repeat_interleave(num_proposals, 0)
            goal_rep = z_goal.repeat_interleave(num_proposals, 0)
            steps_rep = steps_to_goal.repeat_interleave(num_proposals, 0) if steps_to_goal is not None else None
            rollout_actions, state_at_goal = self._imagine_rollout(history_rep, pad_rep, goal_rep, steps_rep)
            rollout_cost = self._goal_cost(state_at_goal, goal_rep).view(n_envs, num_proposals)
            cheapest = rollout_cost.argmin(1)
            rollout_plans = rollout_actions.view(n_envs, num_proposals, rollout_actions.shape[1], fs, -1)
            warm_plan = rollout_plans[env_rows, cheapest].detach()
            warm_cost = rollout_cost[env_rows, cheapest].detach()

            # Proposal epistemic dispersion across the K imagined goal latents
            sag = state_at_goal.view(n_envs, num_proposals, -1)
            prop_disp = sag.std(dim=1, correction=0).pow(2).mean(dim=-1).sqrt()

        n_steps = self.grad_steps if grad_steps_override is None else int(grad_steps_override)
        if n_steps <= 0:
            diag = dict(
                cost_warm=[float(x) for x in warm_cost.cpu().tolist()],
                cost_opt=[float(x) for x in warm_cost.cpu().tolist()],
                cost_drop=[0.0] * n_envs,
                proposal_dispersion=[float(x) for x in prop_disp.cpu().tolist()],
                plan_policy_drift=[0.0] * n_envs,
                ensemble_disagreement=[None] * n_envs,
            )
            return warm_plan.reshape(n_envs, warm_plan.shape[1] * fs, -1), diag

        generator = self._flow_generator(self.device)
        if self.grad_all_k:
            init_plan = rollout_plans.reshape(n_envs * num_proposals, rollout_actions.shape[1], fs, -1).detach()
            init_cost = rollout_cost.view(n_envs * num_proposals)
            opt_history, opt_pad, opt_goal, opt_steps = history_rep, pad_rep, goal_rep, steps_rep
            tr_vec = None if grad_tr_per_env is None else grad_tr_per_env.repeat_interleave(num_proposals, 0)
            ens_opt = None
            if ens_inputs is not None:
                h2, p2, g2 = ens_inputs
                ens_opt = (h2.repeat_interleave(num_proposals, 0), p2.repeat_interleave(num_proposals, 0), g2.repeat_interleave(num_proposals, 0))
        else:
            init_plan, init_cost = warm_plan, warm_cost
            opt_history, opt_pad, opt_goal, opt_steps = history, history_pad, z_goal, steps_to_goal
            tr_vec = grad_tr_per_env
            ens_opt = ens_inputs

        state_noise = [
            self.model.sample_state_noise(init_plan.shape[0], self.device, generator)
            for _ in range(self.rollout_steps)
        ]
        state_noise_2 = None
        if ens_opt is not None and self.ensemble_model is not None and self.ensemble_model.state_head == "flow":
            state_noise_2 = [
                self.ensemble_model.sample_state_noise(init_plan.shape[0], self.device, self._diag_generator())
                for _ in range(self.rollout_steps)
            ]

        best_plan, best_cost = init_plan.clone(), init_cost.clone()
        best_disagree = torch.zeros_like(init_cost)
        if ens_opt is not None:
            best_cost = torch.full_like(init_cost, float("inf"))

        plan = init_plan.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([plan], lr=self.grad_lr)
        with torch.enable_grad():
            for iteration in range(n_steps + 1):
                cost1 = self._rollout_cost_differentiable(opt_history, opt_pad, opt_goal, opt_steps, plan, state_noise)
                if ens_opt is not None and self.ensemble_model is not None:
                    h2, p2, g2 = ens_opt
                    cost2 = self._rollout_cost_model(self.ensemble_model, h2, p2, g2, opt_steps, plan, state_noise_2)
                    disagree = torch.sqrt((cost1 - cost2).pow(2) + 1e-8)
                    cost = 0.5 * (cost1 + cost2) + self.ensemble_lambda * disagree
                else:
                    cost = cost1
                    disagree = None

                with torch.no_grad():
                    better = cost < best_cost
                    best_cost = torch.where(better, cost.detach(), best_cost)
                    best_plan[better] = plan.detach()[better]
                    if disagree is not None:
                        best_disagree = torch.where(better, disagree.detach(), best_disagree)

                if iteration == n_steps:
                    break
                loss = cost.sum()
                if tr_vec is not None:
                    sq = ((plan - init_plan) ** 2).reshape(plan.shape[0], -1).sum(dim=-1)
                    loss = loss + (tr_vec * sq).sum()
                elif self.grad_tr > 0:
                    loss = loss + self.grad_tr * ((plan - init_plan) ** 2).sum()

                optimizer.zero_grad()
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_([plan], self.grad_clip)
                optimizer.step()
                if self.grad_action_clip > 0:
                    with torch.no_grad():
                        plan.clamp_(-self.grad_action_clip, self.grad_action_clip)

        if self.grad_all_k:
            cost_per_proposal = best_cost.view(n_envs, num_proposals)
            cheapest_opt = cost_per_proposal.argmin(1)
            best_plan = best_plan.view(n_envs, num_proposals, best_plan.shape[1], fs, -1)[env_rows, cheapest_opt]
            best_cost = cost_per_proposal[env_rows, cheapest_opt]
            if ens_opt is not None:
                best_disagree = best_disagree.view(n_envs, num_proposals)[env_rows, cheapest_opt]

        drift = (best_plan.reshape(n_envs, -1) - warm_plan.reshape(n_envs, -1)).norm(dim=1)
        diag = dict(
            cost_warm=[float(x) for x in warm_cost.detach().cpu().tolist()],
            cost_opt=[float(x) for x in best_cost.detach().cpu().tolist()],
            cost_drop=[float(w - o) for w, o in zip(warm_cost.detach().cpu().tolist(), best_cost.detach().cpu().tolist())],
            proposal_dispersion=[float(x) for x in prop_disp.detach().cpu().tolist()],
            plan_policy_drift=[float(x) for x in drift.detach().cpu().tolist()],
            ensemble_disagreement=(
                [float(x) for x in best_disagree.detach().cpu().tolist()] if ens_opt is not None else [None] * n_envs
            ),
        )
        return best_plan.detach().reshape(n_envs, best_plan.shape[1] * fs, -1), diag

    def _best_of_k_audited(
        self,
        history: torch.Tensor,
        history_pad: torch.Tensor,
        z_goal: torch.Tensor,
        h_norm: torch.Tensor | None,
        steps_to_goal: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Best-of-K matching LeWAMPlanner._best_of_k bit-for-bit plus diagnostic logging."""
        n_envs, num_proposals = history.shape[0], self.num_proposals
        history_rep = history.repeat_interleave(num_proposals, 0)
        pad_rep = history_pad.repeat_interleave(num_proposals, 0)
        goal_rep = z_goal.repeat_interleave(num_proposals, 0)
        env_rows = torch.arange(n_envs, device=self.device)

        if self.rollout_steps <= 1:
            assert self.model.num_views == 1, "one-step scoring imagines one camera"
            generator = self._flow_generator(self.device)
            actions = self.model.predict_actions(
                history_rep, pad_rep, generator=generator,
                **self._repeated_goal_inputs(z_goal, h_norm, num_proposals),
            )
            pred_states = self.model.predict_states(history_rep, pad_rep, actions, generator=generator)
            state_at_goal = pred_states[:, -1]
            cost = self._goal_cost(state_at_goal, goal_rep).view(n_envs, num_proposals)
            best_idx = cost.argmin(1)
            chosen = actions.view(n_envs, num_proposals, *actions.shape[1:])[env_rows, best_idx]
        else:
            steps_rep = steps_to_goal.repeat_interleave(num_proposals, 0) if steps_to_goal is not None else None
            random_proposals = None
            if self.plan_random_candidates:
                random_proposals = torch.randn(
                    n_envs * num_proposals, self.rollout_steps, self.frameskip, self.model.action_raw_dim,
                    device=self.device, generator=self._flow_generator(self.device),
                )
            rollout_actions, state_at_goal = self._imagine_rollout(
                history_rep, pad_rep, goal_rep, steps_rep, candidate_actions=random_proposals
            )
            cost = self._goal_cost(state_at_goal, goal_rep).view(n_envs, num_proposals)
            best_idx = cost.argmin(1)
            plans = rollout_actions.reshape(n_envs, num_proposals, -1, rollout_actions.shape[-1])
            chosen = plans[env_rows, best_idx]

        min_cost = cost[env_rows, best_idx]
        sag = state_at_goal.view(n_envs, num_proposals, -1)
        prop_disp = sag.std(dim=1, correction=0).pow(2).mean(dim=-1).sqrt()
        diag = dict(
            cost_warm=[float(x) for x in min_cost.detach().cpu().tolist()],
            cost_opt=[float(x) for x in min_cost.detach().cpu().tolist()],
            cost_drop=[0.0] * n_envs,
            proposal_dispersion=[float(x) for x in prop_disp.detach().cpu().tolist()],
            plan_policy_drift=[0.0] * n_envs,
            ensemble_disagreement=[None] * n_envs,
        )
        return chosen, diag

    def _propose(
        self, info_dict: dict, replan: list[int], history: torch.Tensor, history_pad: torch.Tensor
    ) -> torch.Tensor:
        t0 = time.perf_counter()
        n_envs = len(replan)
        z_goal = self._goal_latents(info_dict, replan)
        h_norm = steps_to_goal = None
        if self.model.goal_cond:
            steps_left = np.maximum(self._steps_left[replan], 1.0)
            h_norm = torch.tensor(np.minimum(steps_left, self.H_max) / self.H_max, device=self.device, dtype=torch.float32)
            steps_to_goal = torch.tensor(steps_left, device=self.device, dtype=torch.float32)

        surprises, drifts, goal_dists = self._compute_realized_errors(replan, history, z_goal)

        plan_called = [False] * n_envs
        grad_tr_eff = [float(self.grad_tr)] * n_envs
        diag: dict[str, list[Any]] = dict(
            cost_warm=[None] * n_envs,
            cost_opt=[None] * n_envs,
            cost_drop=[None] * n_envs,
            proposal_dispersion=[None] * n_envs,
            plan_policy_drift=[None] * n_envs,
            ensemble_disagreement=[None] * n_envs,
        )

        if self.audit_mode == "reactive":
            full_plan = LeWAMPolicy._propose(self, info_dict, replan, history, history_pad)
        elif self.audit_mode == "best_of_k":
            full_plan, diag = self._best_of_k_audited(history, history_pad, z_goal, h_norm, steps_to_goal)
            plan_called = [True] * n_envs
        elif self.audit_mode == "grad":
            full_plan, diag = self._gradient_plan_audited(history, history_pad, z_goal, steps_to_goal)
            plan_called = [True] * n_envs
        elif self.audit_mode in ("cem", "steer"):
            if self.audit_mode == "cem":
                full_plan = self._cem_plan(history, history_pad, z_goal, steps_to_goal)
            else:
                full_plan = self._steer_rollout(history, history_pad, z_goal, steps_to_goal)
            plan_called = [True] * n_envs
            # Compute imagined goal cost of the chosen plan using isolated diagnostic RNG
            with torch.no_grad():
                n_chunks = max(1, full_plan.shape[1] // self.frameskip)
                plan_4d = full_plan[:, :n_chunks * self.frameskip].reshape(n_envs, n_chunks, self.frameskip, -1)
                s_noise = (
                    [self.model.sample_state_noise(n_envs, self.device, self._diag_generator()) for _ in range(n_chunks)]
                    if self.model.state_head == "flow" else None
                )
                c_opt = self._rollout_cost_differentiable(history, history_pad, z_goal, steps_to_goal, plan_4d, s_noise)
                diag["cost_opt"] = [float(x) for x in c_opt.detach().cpu().tolist()]
        elif self.audit_mode == "surprise_tr":
            tr_vals = []
            high_count = 0
            for s in surprises:
                if s is None:
                    tr_vals.append(float(self.grad_tr))
                else:
                    excess = max(0.0, s / self.tr_scale - 1.0)
                    tr_vals.append(float(self.grad_tr * (1.0 + self.tr_alpha * excess)))
                    if self.tr_high_surprise is not None and s > self.tr_high_surprise:
                        high_count += 1
            grad_tr_eff = tr_vals
            tr_tensor = torch.tensor(tr_vals, device=self.device, dtype=torch.float32)
            step_override = None
            if self.tr_high_step_cap is not None and high_count == n_envs:
                step_override = self.tr_high_step_cap
            full_plan, diag = self._gradient_plan_audited(
                history, history_pad, z_goal, steps_to_goal,
                grad_tr_per_env=tr_tensor, grad_steps_override=step_override,
            )
            plan_called = [True] * n_envs
        elif self.audit_mode == "pessimistic_ensemble":
            ens_inputs = self._encode_ensemble_history(replan, info_dict)
            full_plan, diag = self._gradient_plan_audited(
                history, history_pad, z_goal, steps_to_goal, ens_inputs=ens_inputs
            )
            plan_called = [True] * n_envs
        elif self.audit_mode in ("adaptive_gate", "random_gate"):
            # Determine which replanning envs trigger the gradient planner
            trigger_rows: list[int] = []
            reactive_rows: list[int] = []
            for row, env_i in enumerate(replan):
                r_idx = self._replan_count[env_i]
                if self.audit_mode == "adaptive_gate":
                    sig_val: float | None = None
                    if self.gate_signal == "surprise_1step":
                        sig_val = surprises[row]
                    elif self.gate_signal == "open_loop_drift":
                        sig_val = drifts[row]
                    elif self.gate_signal == "goal_dist_now":
                        sig_val = goal_dists[row]
                    else:
                        raise ValueError(f"Unsupported online gate_signal={self.gate_signal!r}")
                    should_plan = (r_idx >= self.gate_warmup_replans) and (sig_val is not None) and (sig_val > self.gate_threshold)
                else:
                    p = self.random_gate_probs[min(r_idx, len(self.random_gate_probs) - 1)] if self.random_gate_probs else 0.0
                    should_plan = bool(self._gate_rng.random() < p)
                if should_plan:
                    trigger_rows.append(row)
                    plan_called[row] = True
                else:
                    reactive_rows.append(row)

            # Allocate output tensor of shape (n_envs, exec_actions_per_plan, action_dim)
            full_plan = torch.zeros(n_envs, self.exec_actions_per_plan, self.action_dim, device=self.device)
            if reactive_rows:
                idx_r = torch.tensor(reactive_rows, device=self.device, dtype=torch.long)
                sub_replan = [replan[r] for r in reactive_rows]
                act_r = LeWAMPolicy._propose(self, info_dict, sub_replan, history[idx_r], history_pad[idx_r])
                full_plan[idx_r] = act_r[:, :self.exec_actions_per_plan]
            if trigger_rows:
                idx_t = torch.tensor(trigger_rows, device=self.device, dtype=torch.long)
                sub_steps = None if steps_to_goal is None else steps_to_goal[idx_t]
                act_t, sub_diag = self._gradient_plan_audited(
                    history[idx_t], history_pad[idx_t], z_goal[idx_t], sub_steps
                )
                full_plan[idx_t] = act_t[:, :self.exec_actions_per_plan]
                for local_k, row in enumerate(trigger_rows):
                    for key in diag:
                        diag[key][row] = sub_diag[key][local_k]
        else:
            raise AssertionError(f"Unhandled audit_mode={self.audit_mode}")

        # Cache 1-step & open-loop predictions BEFORE returning executed slice
        self._cache_forward_predictions(replan, history, history_pad, full_plan)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_env_ms = elapsed_ms / max(1, n_envs)
        for row, env_i in enumerate(replan):
            self._episode_traces[env_i].append({
                "replan_idx": int(self._replan_count[env_i]),
                "env_step": int(self._step[env_i]),
                "plan_called": bool(plan_called[row]),
                "replan_ms": round(per_env_ms, 3),
                "surprise_1step": surprises[row],
                "open_loop_drift": drifts[row],
                "goal_dist_now": goal_dists[row],
                "cost_warm": diag["cost_warm"][row],
                "cost_opt": diag["cost_opt"][row],
                "cost_drop": diag["cost_drop"][row],
                "proposal_dispersion": diag["proposal_dispersion"][row],
                "plan_policy_drift": diag["plan_policy_drift"][row],
                "grad_tr_eff": grad_tr_eff[row],
                "ensemble_disagreement": diag["ensemble_disagreement"][row],
            })
            self._replan_count[env_i] += 1

        return full_plan[:, :self.exec_actions_per_plan]
