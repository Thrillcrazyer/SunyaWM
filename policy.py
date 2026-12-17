"""SunyaWM planning policies.

The planners share one model for goal-conditioned inpainting and forward
prediction. They differ in how they generate, refine, and rank candidates.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable

import numpy as np
import stable_worldmodel as swm
import torch
from einops import rearrange, reduce, repeat

from model import SunyaWM


class SunyaWMPolicy(swm.policy.BasePolicy):
    def __init__(
        self,
        model: SunyaWM,
        action_mean: np.ndarray,
        action_std: np.ndarray,
        transform: dict[str, Callable[[torch.Tensor], torch.Tensor]],
        mode: str = "verify",
        receding_steps: int = 5,        # Environment steps to execute before replanning
        ode_steps: int = 10,            # Flow steps for joint inpainting
        fwd_steps: int = 4,             # Flow steps for forward dynamics verification
        num_samples: int = 32,          # N parallel samples for verify / steer / cem
        steer_iters: int = 10,          # Gradient steps on noise eps (mode="steer")
        steer_lr: float = 0.2,
        cem_iters: int = 20,            # CEM iterations (mode="cem")
        cem_topk: int = 30,
        cost_mode: str = "min",         # Score the closest, final, or specified goal slot.
        dynamic_goal_slot: bool = False,  # Use the remaining horizon to choose a goal slot.
        goal_offset_steps: int = 25,
        elite_k: int = 1,               # Average top-k verified candidates (or all N for inpaint ensemble)
        warm_start_t: float = 0.45,     # Partial noise level t_start in (0, 1) for AR warm-start correction
        refine_rounds: int = 1,         # Number of predictor-corrector refinement rounds (mode="ar_refine")
        refine_t: float = 0.5,          # Re-noising level for iterative correction rounds
        refine_steps: int = 5,          # ODE steps per correction round
        samples_per_slot: int = 8,      # Candidates per goal slot in auto_slot mode
        use_history: bool = False,      # Condition slot 0 on real previous (W_{t-1}, A_{t-1}) when available
        open_loop: bool = False,        # Execute the full plan without replanning.
        device: str = "cuda",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        assert mode in {"inpaint", "verify", "unranked", "steer", "cem", "ar_warmstart", "ar_refine", "auto_slot", "ar_pyramid"}
        self.type = f"sunyawm_{mode}"
        self.model = model
        self.action_mean = np.asarray(action_mean, dtype=np.float32)
        self.action_std = np.asarray(action_std, dtype=np.float32)
        self.transform = transform
        self.mode = mode
        self.receding_steps = int(receding_steps)
        self.ode_steps = int(ode_steps)
        self.fwd_steps = int(fwd_steps)
        self.num_samples = int(num_samples)
        self.steer_iters = int(steer_iters)
        self.steer_lr = float(steer_lr)
        self.cem_iters = int(cem_iters)
        self.cem_topk = int(cem_topk)
        self.cost_mode = cost_mode
        self.dynamic_goal_slot = bool(dynamic_goal_slot)
        self.goal_offset_steps = int(goal_offset_steps)
        self.elite_k = int(elite_k)
        self.warm_start_t = float(warm_start_t)
        self.refine_rounds = int(refine_rounds)
        self.refine_t = float(refine_t)
        self.refine_steps = int(refine_steps)
        self.samples_per_slot = int(samples_per_slot)
        self.use_history = bool(use_history)
        self.open_loop = bool(open_loop)
        self.device = torch.device(device)

        self._action_buffer: list[deque[np.ndarray]] | None = None
        self._open_loop_done: list[bool] | None = None
        self._step_cnt: list[int] | None = None
        self._prev_w_plan: list[torch.Tensor | None] | None = None
        self._prev_a_plan: list[torch.Tensor | None] | None = None
        self._hist_w: list[torch.Tensor | None] | None = None
        self._hist_a_buf: list[list[np.ndarray]] | None = None
        self.chosen_slots_log: list[list[int]] = []
        self.plan_calls = 0

    def set_env(self, env: Any) -> None:
        self.env = env
        self.reset_plan_state(getattr(env, "num_envs", 1))

    def reset_plan_state(self, n_envs: int) -> None:
        """Clear per-env planner state (action buffers, AR warm-start plans, history) for `n_envs` envs."""
        self._action_buffer = [deque() for _ in range(n_envs)]
        self._open_loop_done = [False for _ in range(n_envs)]
        self._step_cnt = [0 for _ in range(n_envs)]
        self._prev_w_plan = [None for _ in range(n_envs)]
        self._prev_a_plan = [None for _ in range(n_envs)]
        self._hist_w = [None for _ in range(n_envs)]
        self._hist_a_buf = [[] for _ in range(n_envs)]
        self.chosen_slots_log = []
        self.plan_calls = 0

    @staticmethod
    def _extract_img(x: torch.Tensor) -> torch.Tensor:
        return x[:, -1] if x.ndim == 5 else x

    # einops helpers

    @staticmethod
    def _tile(x: torch.Tensor, S: int) -> torch.Tensor:
        """Replicate each env row S times:  (b ...) -> ((b s) ...)."""
        return repeat(x, "b ... -> (b s) ...", s=S)

    @staticmethod
    def _gather_samples(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Select samples per env:  x (b s t d), idx (b k) -> (b k t d)."""
        _, _, T, D = x.shape
        return torch.gather(x, 1, repeat(idx, "b k -> b k t d", t=T, d=D))

    def _elite_mean(self, x: torch.Tensor, costs: torch.Tensor, k: int) -> torch.Tensor:
        """Average of the k lowest-cost samples:  x ((b s) t d), costs (b s) -> (b t d)."""
        top_idx = costs.topk(k, dim=1, largest=False).indices  # (b, k)
        x_bs = rearrange(x, "(b s) t d -> b s t d", b=costs.size(0))
        return self._gather_samples(x_bs, top_idx).mean(dim=1)

    # problem / cost

    def _denorm_actions(self, a_norm: torch.Tensor) -> np.ndarray:
        """Unpack standardized action blocks into environment steps and restore their units."""
        T = self.model.cfg.num_steps
        # The first T-1 blocks connect the initial and final states.
        a_np = a_norm[:, : T - 1].detach().float().cpu().numpy()  # (B, T-1, D_a)
        a_np = rearrange(a_np, "b t (f c) -> b (t f) c", c=self.model.cfg.raw_action_dim)
        return a_np * self.action_std + self.action_mean

    def _goal_cost(self, w_pred: torch.Tensor, w_goal: torch.Tensor) -> torch.Tensor:
        """w_pred: (N, T, D_w), w_goal: (N, D_w) -> cost (N,).

        c_k = mean_d (W_k - W_goal)^2 for k = 1..T-1;  cost = min_k c_k ("min") or c_{T-1} ("last").
        """
        diff = (w_pred[:, 1:].float() - rearrange(w_goal.float(), "n d -> n 1 d")).pow(2).mean(dim=-1)  # (N, T-1)
        if self.cost_mode == "min":
            return diff.min(dim=-1).values
        return diff[:, -1]

    @staticmethod
    def _slot_cost(w_pred: torch.Tensor, w_goal: torch.Tensor, k_goal: torch.Tensor) -> torch.Tensor:
        """Per-row goal-slot cost  mean_d (W_{k_n} - W_goal)^2:  (N, T, D_w), (N, D_w), (N,) -> (N,)."""
        rows = torch.arange(w_pred.size(0), device=w_pred.device)
        return (w_pred[rows, k_goal].float() - w_goal.float()).pow(2).mean(dim=-1)

    def _plan_costs(self, w_fwd: torch.Tensor, w_goal: torch.Tensor, k_goal: torch.Tensor, B: int) -> torch.Tensor:
        """Cost of every candidate under `cost_mode`, reshaped to (B, S)."""
        if self.cost_mode == "slot":
            costs = self._slot_cost(w_fwd, w_goal, k_goal)
        else:
            costs = self._goal_cost(w_fwd, w_goal)
        return rearrange(costs, "(b s) -> b s", b=B)

    def _goal_problem(
        self, w_start: torch.Tensor, w_goal: torch.Tensor, k_goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Goal-conditioned inpainting problem per row n:  W_0 = w_start_n, W_{k_n} = w_goal_n visible;
        every other W and all actions A_0..A_{T-1} are holes.

        w_start, w_goal: (N, D_w), k_goal: (N,) -> w_cond (N, T, D_w), a_cond (N, T, D_a), w_mask, a_mask (N, T).
        """
        N, D_w = w_start.shape
        T = self.model.cfg.num_steps
        D_a = self.model.cfg.action_block_dim
        dev, dtype = w_start.device, w_start.dtype
        rows = torch.arange(N, device=dev)

        w_cond = torch.zeros((N, T, D_w), device=dev, dtype=dtype)
        a_cond = torch.zeros((N, T, D_a), device=dev, dtype=dtype)
        w_mask = torch.ones((N, T), dtype=torch.bool, device=dev)
        a_mask = torch.ones((N, T), dtype=torch.bool, device=dev)
        w_cond[:, 0] = w_start
        w_mask[:, 0] = False
        w_cond[rows, k_goal] = w_goal
        w_mask[rows, k_goal] = False
        return w_cond, a_cond, w_mask, a_mask

    def _goal_slot_for_env(self, env_i: int) -> int:
        T = self.model.cfg.num_steps
        fs = self.model.cfg.frameskip
        if not self.dynamic_goal_slot:
            return T - 1
        rem = max(fs, self.goal_offset_steps - self._step_cnt[env_i])
        return min(T - 1, max(1, (rem + fs - 1) // fs))

    # planning

    def _plan_batch(self, obs_imgs: torch.Tensor, goal_imgs: torch.Tensor, env_indices: list[int]) -> np.ndarray:
        B = obs_imgs.size(0)
        T = self.model.cfg.num_steps
        D_w = self.model.cfg.frame_latent_dim
        D_a = self.model.cfg.action_block_dim
        dev = self.device
        autocast = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")

        o_dev = obs_imgs.to(dev, non_blocking=True)
        g_dev = goal_imgs.to(dev, non_blocking=True)
        k_slots_t = torch.tensor([self._goal_slot_for_env(i) for i in env_indices], dtype=torch.long, device=dev)  # (B,)

        with torch.no_grad(), autocast():
            enc = self.model.encode_frames(torch.cat([o_dev, g_dev], dim=0), already_normalized=True)
            w_cur, w_goal = enc.split([B, B], dim=0)  # (B, D_w) each

        if self.mode == "inpaint":
            S = max(1, self.num_samples)
            with torch.no_grad(), autocast():
                problem = self._goal_problem(self._tile(w_cur, S), self._tile(w_goal, S), self._tile(k_slots_t, S))
                _, a_gen = self.model.sample_inpaint(*problem, num_steps=self.ode_steps)
                if S > 1:
                    a_gen = reduce(a_gen, "(b s) t d -> b t d", "mean", b=B)
            self.plan_calls += 1
            return self._denorm_actions(a_gen)

        elif self.mode in {"verify", "unranked"}:
            S = self.num_samples
            with torch.no_grad(), autocast():
                w_c_rep, w_g_rep, k_rep = self._tile(w_cur, S), self._tile(w_goal, S), self._tile(k_slots_t, S)
                problem = self._goal_problem(w_c_rep, w_g_rep, k_rep)

                eps_w = torch.randn((B * S, T, D_w), device=dev, dtype=w_cur.dtype)
                eps_a = torch.randn((B * S, T, D_a), device=dev, dtype=w_cur.dtype)
                _, a_cand = self.model.sample_inpaint(*problem, num_steps=self.ode_steps, eps_w=eps_w, eps_a=eps_a)

                k = min(max(1, self.elite_k), S)
                if self.mode == "unranked":
                    # Candidates are exchangeable. Keep the same ensemble size as verification.
                    a_best = a_cand.reshape(B, S, T, D_a)[:, :k].mean(dim=1)
                else:
                    w_fwd = self.model.predict_forward_states(
                        rearrange(w_c_rep, "n d -> n 1 d"), a_cand, num_steps=self.fwd_steps
                    )
                    costs = self._plan_costs(w_fwd, w_g_rep, k_rep, B)
                    a_best = self._elite_mean(a_cand, costs, k)

            self.plan_calls += 1
            return self._denorm_actions(a_best)

        elif self.mode == "auto_slot":
            # Verify all goal slots in one batch and select a horizon per environment.
            # Samples are laid out as (b k m): env b, goal slot k, candidate m.
            M = max(1, self.samples_per_slot)
            fs = self.model.cfg.frameskip

            # Check if 1-block real history (W_{t-1}, A_{t-1}) is available for all replanning envs
            can_use_hist = (
                self.use_history
                and all(self._hist_w[i] is not None and len(self._hist_a_buf[i]) == fs for i in env_indices)
            )

            with torch.no_grad(), autocast():
                if can_use_hist:
                    # Use slot 0 for history and slot 1 for the current state.
                    slots = torch.arange(2, T, device=dev)
                    S = len(slots) * M
                    hw = torch.stack([self._hist_w[i] for i in env_indices], dim=0).to(dev, dtype=w_cur.dtype)
                    ha_np = np.stack([np.stack(self._hist_a_buf[i], axis=0) for i in env_indices], axis=0)  # (B, frameskip, raw_action_dim)
                    ha_norm = rearrange((ha_np - self.action_mean) / self.action_std, "b f c -> b (f c)")
                    ha = torch.from_numpy(ha_norm).to(dev, dtype=w_cur.dtype)

                    w_c_rep, w_g_rep = self._tile(w_cur, S), self._tile(w_goal, S)
                    hw_rep, ha_rep = self._tile(hw, S), self._tile(ha, S)
                    k_vals = repeat(slots, "k -> (b k m)", b=B, m=M)  # (BS,)

                    w_cond, a_cond, w_mask, a_mask = self._goal_problem(hw_rep, w_g_rep, k_vals)
                    w_cond[:, 1] = w_c_rep
                    w_mask[:, 1] = False
                    a_cond[:, 0] = ha_rep
                    a_mask[:, 0] = False

                    _, a_cand = self.model.sample_inpaint(w_cond, a_cond, w_mask, a_mask, num_steps=self.ode_steps)
                    # Verify candidates using both observed states and the previous action block.
                    w_init2 = rearrange([hw_rep, w_c_rep], "c n d -> n c d")  # (BS, 2, D_w)
                    w_fwd = self.model.predict_forward_states(w_init2, a_cand, num_steps=self.fwd_steps)
                    # Skip the action block that has already been executed.
                    a_cand_out = torch.cat([a_cand[:, 1:], torch.zeros_like(a_cand[:, :1])], dim=1)
                else:
                    slots = torch.arange(1, T, device=dev)
                    S = len(slots) * M
                    w_c_rep, w_g_rep = self._tile(w_cur, S), self._tile(w_goal, S)
                    k_vals = repeat(slots, "k -> (b k m)", b=B, m=M)  # (BS,)

                    problem = self._goal_problem(w_c_rep, w_g_rep, k_vals)
                    _, a_cand = self.model.sample_inpaint(*problem, num_steps=self.ode_steps)
                    w_fwd = self.model.predict_forward_states(
                        rearrange(w_c_rep, "n d -> n 1 d"), a_cand, num_steps=self.fwd_steps
                    )
                    a_cand_out = a_cand
                slot_offset = 1  # horizon in blocks = slot_idx + 1

                slot_costs = rearrange(self._slot_cost(w_fwd, w_g_rep, k_vals), "(b k m) -> b k m", b=B, m=M)

                # For each env b, score each slot k by mean of its top `elite_k` candidates
                k_el = min(max(1, self.elite_k), M)
                top_vals, top_m = slot_costs.topk(k_el, dim=2, largest=False)  # (B, K_slots, k_el)
                best_k = top_vals.mean(dim=2).argmin(dim=1)                    # (B,)
                self.chosen_slots_log.append((best_k + slot_offset).detach().cpu().tolist())

                # Average the best actions within the selected horizon.
                a_grid = rearrange(a_cand_out, "(b k m) t d -> b k m t d", b=B, m=M)
                b_idx = torch.arange(B, device=dev)
                win_a = a_grid[b_idx, best_k]  # (B, M, T, D_a)
                win_m = top_m[b_idx, best_k]   # (B, k_el)
                a_best = self._gather_samples(win_a, win_m).mean(dim=1)

                # Update history buffers for next replan step
                if self.use_history:
                    for bi, env_i in enumerate(env_indices):
                        self._hist_w[env_i] = w_cur[bi].detach().cpu()
                        self._hist_a_buf[env_i] = []

            self.plan_calls += 1
            return self._denorm_actions(a_best)

        elif self.mode == "ar_pyramid":
            # Denoise earlier slots first, then verify the candidates.
            S = max(1, self.num_samples)
            with torch.no_grad(), autocast():
                w_c_rep, w_g_rep, k_rep = self._tile(w_cur, S), self._tile(w_goal, S), self._tile(k_slots_t, S)
                problem = self._goal_problem(w_c_rep, w_g_rep, k_rep)
                _, a_cand = self.model.sample_ar_pyramid(*problem, num_steps=self.ode_steps, lag=0.15)
                w_fwd = self.model.predict_forward_states(
                    rearrange(w_c_rep, "n d -> n 1 d"), a_cand, num_steps=self.fwd_steps
                )
                costs = self._plan_costs(w_fwd, w_g_rep, k_rep, B)
                a_best = self._elite_mean(a_cand, costs, min(max(1, self.elite_k), S))
            self.plan_calls += 1
            return self._denorm_actions(a_best)

        elif self.mode in {"ar_warmstart", "ar_refine"}:
            # Warm-start from the previous plan, optionally refining verified candidates.
            S = max(1, self.num_samples)
            with torch.no_grad(), autocast():
                w_c_rep, w_g_rep, k_rep = self._tile(w_cur, S), self._tile(w_goal, S), self._tile(k_slots_t, S)
                problem = self._goal_problem(w_c_rep, w_g_rep, k_rep)
                w_c_init = rearrange(w_c_rep, "n d -> n 1 d")

                # Build shifted warm-start guess if all replanning envs have a previous plan
                has_prev = all(self._prev_a_plan[i] is not None for i in env_indices)
                if has_prev and self.warm_start_t > 0.0:
                    pw = torch.stack([self._prev_w_plan[i] for i in env_indices]).to(device=dev, dtype=w_cur.dtype)  # (B, T, D_w)
                    pa = torch.stack([self._prev_a_plan[i] for i in env_indices]).to(device=dev, dtype=w_cur.dtype)  # (B, T, D_a)
                    # Shift by one block and append the goal and a zero action block.
                    w_guess = torch.cat([pw[:, 1:], rearrange(w_goal, "b d -> b 1 d")], dim=1)
                    a_guess = torch.cat([pa[:, 1:], torch.zeros_like(pa[:, :1])], dim=1)
                    w_cand, a_cand = self.model.sample_inpaint(
                        *problem,
                        num_steps=self.refine_steps,
                        t_start=self.warm_start_t,
                        w_init_guess=self._tile(w_guess, S),
                        a_init_guess=self._tile(a_guess, S),
                    )
                else:
                    w_cand, a_cand = self.model.sample_inpaint(*problem, num_steps=self.ode_steps)

                # Predict states under each candidate action sequence.
                w_fwd = self.model.predict_forward_states(w_c_init, a_cand, num_steps=self.fwd_steps)

                # Refine the best plans by adding noise and denoising again.
                if self.mode == "ar_refine" and self.refine_rounds > 0:
                    for _ in range(self.refine_rounds):
                        c_r = self._plan_costs(w_fwd, w_g_rep, k_rep, B)
                        # Keep top-half elite seeds and replicate them for focused local correction
                        half = max(1, S // 2)
                        e_idx = c_r.topk(half, dim=1, largest=False).indices  # (B, half)
                        wf_e = self._gather_samples(rearrange(w_fwd, "(b s) t d -> b s t d", b=B), e_idx)
                        ac_e = self._gather_samples(rearrange(a_cand, "(b s) t d -> b s t d", b=B), e_idx)
                        # Replicate elites to fill the candidate batch.
                        rep_factor = (S + half - 1) // half
                        w_seed = repeat(wf_e, "b e t d -> b (r e) t d", r=rep_factor)[:, :S]
                        a_seed = repeat(ac_e, "b e t d -> b (r e) t d", r=rep_factor)[:, :S]

                        w_cand, a_cand = self.model.sample_inpaint(
                            *problem,
                            num_steps=self.refine_steps,
                            t_start=self.refine_t,
                            w_init_guess=rearrange(w_seed, "b s t d -> (b s) t d"),
                            a_init_guess=rearrange(a_seed, "b s t d -> (b s) t d"),
                        )
                        w_fwd = self.model.predict_forward_states(w_c_init, a_cand, num_steps=self.fwd_steps)

                costs = self._plan_costs(w_fwd, w_g_rep, k_rep, B)
                k_el = min(max(1, self.elite_k), S)
                a_best = self._elite_mean(a_cand, costs, k_el)
                w_best = self._elite_mean(w_fwd, costs, k_el)

                # Store winning plan for next AR warm-start step
                for bi, env_i in enumerate(env_indices):
                    self._prev_w_plan[env_i] = w_best[bi].detach().cpu()
                    self._prev_a_plan[env_i] = a_best[bi].detach().cpu()

            self.plan_calls += 1
            return self._denorm_actions(a_best)

        elif self.mode == "steer":
            # Optimize the initial noise through the forward model.
            #   min_eps  cost(F(W_0, A(eps)), W_goal) + 0.01 * (||eps_a||^2 + 0.1 ||eps_w||^2)
            S = self.num_samples
            BS = B * S
            w_c_rep = self._tile(w_cur.detach(), S)
            w_g_rep = self._tile(w_goal.detach(), S)
            w_c_init = rearrange(w_c_rep, "n d -> n 1 d")
            problem = self._goal_problem(w_c_rep, w_g_rep, torch.full((BS,), T - 1, dtype=torch.long, device=dev))

            eps_w = torch.randn((BS, T, D_w), device=dev, dtype=torch.float32, requires_grad=True)
            eps_a = torch.randn((BS, T, D_a), device=dev, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.Adam([eps_w, eps_a], lr=self.steer_lr)

            for _ in range(self.steer_iters):
                opt.zero_grad()
                with autocast():
                    _, a_cand = self.model.sample_inpaint(
                        *problem, num_steps=max(4, self.ode_steps // 2), eps_w=eps_w, eps_a=eps_a
                    )
                    w_fwd = self.model.predict_forward_states(
                        w_c_init, a_cand, num_steps=max(2, self.fwd_steps // 2)
                    )
                    costs = self._goal_cost(w_fwd, w_g_rep)
                    # Penalize large deviations in the initial noise.
                    reg = 0.01 * (
                        reduce(eps_a.pow(2), "n t d -> n", "mean") + 0.1 * reduce(eps_w.pow(2), "n t d -> n", "mean")
                    )
                    loss = (costs + reg).sum()
                loss.backward()
                opt.step()

            with torch.no_grad(), autocast():
                _, a_cand = self.model.sample_inpaint(*problem, num_steps=self.ode_steps, eps_w=eps_w, eps_a=eps_a)
                w_fwd = self.model.predict_forward_states(w_c_init, a_cand, num_steps=self.fwd_steps)
                best_idx = rearrange(self._goal_cost(w_fwd, w_g_rep), "(b s) -> b s", b=B).argmin(dim=1)
                a_best = rearrange(a_cand, "(b s) t d -> b s t d", b=B)[torch.arange(B, device=dev), best_idx]

            self.plan_calls += 1
            return self._denorm_actions(a_best)

        else:  # "cem" — Pure CEM over the Forward World Model (LeWM-style ablation)
            #   A ~ N(mu, sigma^2);  (mu, sigma) <- mean/std of the top-k lowest-cost samples
            S = self.num_samples
            topk = min(self.cem_topk, S)
            mu = torch.zeros((B, T, D_a), device=dev, dtype=torch.float32)
            sigma = torch.ones((B, T, D_a), device=dev, dtype=torch.float32)

            w_c_init = rearrange(self._tile(w_cur, S), "n d -> n 1 d")
            w_g_rep = self._tile(w_goal, S)

            with torch.no_grad(), autocast():
                for _ in range(self.cem_iters):
                    noise = torch.randn((B, S, T, D_a), device=dev)
                    a_cand = rearrange(mu, "b t d -> b 1 t d") + rearrange(sigma, "b t d -> b 1 t d") * noise
                    w_fwd = self.model.predict_forward_states(
                        w_c_init, rearrange(a_cand, "b s t d -> (b s) t d"), num_steps=self.fwd_steps
                    )
                    costs = rearrange(self._goal_cost(w_fwd, w_g_rep), "(b s) -> b s", b=B)
                    elites = self._gather_samples(a_cand, costs.topk(topk, dim=1, largest=False).indices)
                    mu = elites.mean(dim=1)
                    sigma = elites.std(dim=1).clamp_min(1e-3)

            self.plan_calls += 1
            return self._denorm_actions(mu)

    def plan(self, obs_imgs: np.ndarray, goal_imgs: np.ndarray, env_indices: list[int]) -> np.ndarray:
        """Env-agnostic planning entry point (no swm env needed; call `reset_plan_state` first).

        obs_imgs, goal_imgs: uint8 (B, H, W, 3) at the model resolution; env_indices: per-row env slot (keys the
        AR warm-start / history state). Returns raw actions (B, (T-1) * frameskip, raw_action_dim).
        """
        to_chw = lambda x: rearrange(torch.from_numpy(np.ascontiguousarray(x)), "b h w c -> b c h w").to(self.device)
        obs = self.model.normalize_pixels(to_chw(obs_imgs))
        goal = self.model.normalize_pixels(to_chw(goal_imgs))
        return self._plan_batch(obs, goal, env_indices)

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        assert hasattr(self, "env")
        info = self._prepare_info(info_dict)
        n_envs = self.env.num_envs

        needs_flush = info.pop("_needs_flush", None)
        if needs_flush is not None:
            for i in range(n_envs):
                if needs_flush[i]:
                    self._action_buffer[i].clear()
                    self._open_loop_done[i] = False
                    self._step_cnt[i] = 0
                    self._prev_w_plan[i] = None
                    self._prev_a_plan[i] = None
                    self._hist_w[i] = None
                    self._hist_a_buf[i] = []

        terminated = info.get("terminated")
        dead = (
            np.asarray(terminated, dtype=bool)
            if terminated is not None
            else np.zeros(n_envs, dtype=bool)
        )

        replan_idx = []
        for i in range(n_envs):
            if dead[i]:
                continue
            if len(self._action_buffer[i]) == 0:
                if self.open_loop and self._open_loop_done[i]:
                    self._action_buffer[i].append(np.zeros((self.model.cfg.raw_action_dim,), dtype=np.float32))
                else:
                    replan_idx.append(i)

        if replan_idx:
            obs_all = self._extract_img(info["pixels"])
            goal_all = self._extract_img(info["goal"])
            idx_t = torch.as_tensor(replan_idx, dtype=torch.long)
            plans = self._plan_batch(obs_all[idx_t], goal_all[idx_t], replan_idx)

            keep = plans.shape[1] if self.open_loop else min(self.receding_steps, plans.shape[1])
            for row, env_i in enumerate(replan_idx):
                for a_step in plans[row, :keep]:
                    self._action_buffer[env_i].append(a_step.astype(np.float32))
                if self.open_loop:
                    self._open_loop_done[env_i] = True

        action_dim = self.env.single_action_space.shape[-1]
        action = np.full((n_envs, action_dim), np.nan, dtype=np.float32)
        for i in range(n_envs):
            if not dead[i]:
                a_pop = self._action_buffer[i].popleft()
                action[i] = a_pop
                self._step_cnt[i] += 1
                if self.use_history:
                    self._hist_a_buf[i].append(a_pop)

        return action.reshape(*self.env.action_space.shape)

