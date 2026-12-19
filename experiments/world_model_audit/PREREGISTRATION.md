# Pre-Registration: World-Model Planning Over-Optimization, Failure Warning, and Remedies in LeWAM (ICWM 2027)

- **Date:** 2026-12-19 (committed prior to any full GPU sweep)
- **Target Venue:** International Conference on World Models (ICWM 2027, deadline 2027-01-08 AoE)
- **Independence Declaration:** This study evaluates **only** publicly released official `LeWAM` (`arXiv:2610.12818`) benchmarks, datasets, and newly trained controlled ablations. It shares zero private checkpoints, zero experimental results, and zero manuscript overlap with Paper 1 (IEEE RA-L `26-7499`) or Paper 2 (RSS 2027).

## 1. Benchmarks (8 Official Released `LeWAM` `gr` Checkpoints)

All 8 checkpoints are downloaded unmodified from `huggingface.co/LeWAM`:

| Task | HF Checkpoint | Domain | Default `goal_offset` / `budget` | Long-Horizon `goal_offset` / `budget` |
|---|---|---|---|---|
| `pusht` | `LeWAM/lewam-pusht` | 2D contact pushing | 25 / 50 | 50 / 100 |
| `pointmaze` | `LeWAM/lewam-pointmaze-large` | 2D long-horizon navigation | 50 / 100 | 75 / 150 |
| `tworoom` | `LeWAM/lewam-tworoom` | 2D room navigation | 100 / 150 | 125 / 200 |
| `reacher` | `LeWAM/lewam-reacher` | 2D continuous control | 25 / 50 | 50 / 100 |
| `cube` | `LeWAM/lewam-cube` | 3D manipulation (OGBench) | 25 / 50 | 50 / 100 |
| `scene` | `LeWAM/lewam-scene` | 3D multi-object (OGBench) | 25 / 50 | 50 / 100 |
| `puzzle` | `LeWAM/lewam-puzzle` | 3D combinatorial (OGBench 3x3) | 25 / 50 | 50 / 100 |
| `drawer` | `LeWAM/lewam-drawer` | 3D dexterous manipulation | 50 / 100 | 75 / 150 |

*(Supplementary compact manipulation benchmark `toolhang` [`LeWAM/lewam-toolhang`, 5.0 GB h5] is included in S4 stream dissection and serves as the pre-registered S5 fallback if Phase 0 timing projects `drawer` training > 2.0 hrs/run.)*

## 2. Frozen Seed Split (Strict Out-of-Sample Calibration)

Every evaluation uses LeWAM's official 3-seed protocol (`num_eval = 50` episodes per seed):
- **Calibration split:** `seed = 42` (50 episodes/task). All alarm thresholds ($\tau$), surprise baseline medians ($s_{\text{med}}$), high-surprise caps ($s_{90}$), and escalation trigger rates are fit **strictly** on `seed = 42`.
- **Held-out test split:** `seed = 0` and `seed = 1` (100 held-out episodes/task = 800 episodes across 8 benchmarks). All primary paper claims and confidence intervals are reported strictly on `seed ∈ {0, 1}`.

## 3. Pre-Registered Hypotheses & Evaluation Protocol

### H1 — Latent-Planning Over-Optimization ("World-Model Goodharting", Exp S1)
- **Design:** Sweep `grad_steps ∈ {0 (reactive), 1, 5, 15, 30}` × `grad_tr ∈ {0.0, 0.01, 0.1}` and `best_of_k` (`K ∈ {1, 8, 32, 64}`), plus long-horizon stress tests on near-ceiling tasks (`cube`, `scene`, `pusht`).
- **Metrics:** Paired closed-loop success rate (95% Wilson + paired bootstrap CI + exact McNemar $p$-value), imagined latent goal cost before/after optimization ($J_{\text{warm}}, J_{\text{opt}}$), imagined cost drop $\Delta J = J_{\text{warm}} - J_{\text{opt}}$, and realized 1-step prediction error.
- **Decision rule:** Goodharting is confirmed on a benchmark if increasing optimization (`grad_steps=15` or `30` with `grad_tr=0.0` vs. `grad_steps=5, grad_tr=0.01` or `reactive`) strictly reduces mean imagined cost $J_{\text{opt}}$ while decreasing closed-loop success with 95% paired CI below 0 (or pooled across all 8 benchmarks).

### H2 — Zero-Training Within-Task Early Warning (Exp S2)
- **5 zero-training world-model signals** logged at every replan during S1 (zero extra simulator rollouts):
  1. `surprise_1step`: $\|z_t^{\text{real}} - \hat{z}_t^{\text{imag}}(t-1)\|_2$
  2. `open_loop_drift`: $\|z_t^{\text{real}} - \hat{z}_t^{\text{open}}(0)\|_2$
  3. `cost_opt`: $\min_k J_k$ (imagined latent goal cost)
  4. `proposal_dispersion`: $\text{RMS}(\text{std}_k(\hat{z}_{\text{goal}}^{(k)}))$ across 32 flow proposals
  5. `plan_policy_drift`: $\|a_{\text{opt}} - a_{\text{warm}}\|_2$
- **Anti-leakage protocol:**
  - Never report pooled-only AUROC as within-task warning. Primary metric is **within-task, fixed-horizon AUROC** at fixed replan horizons (`@2`, `@4`, `@6` and 40% of episode budget) on held-out seeds `0, 1`, aggregated only over tasks with both successes and failures (≥5 each).
  - Online alarm comparison at **95% calibration-split success retention** (`seed = 42` threshold applied unchanged to `seeds = 0, 1`), reporting **wasted failing steps saved** and **test successes kept** against two mandatory baselines: **Timer** (replan index) and **Task-Only Prior** (seed-42 task failure rate).

### H3 — Compute-Gated Adaptive Planning vs. Matched Random-Timing Control (Exp S3a)
- **Design:** Run reactive `lewam_policy` by default; invoke `LeWAMPlanner (grad, grad_steps=5, grad_tr=0.01)` only when the top seed-42-selected zero-training signal exceeds the seed-42 threshold targeting ~30% planning calls.
- **4 matched arms on held-out seeds `0, 1`:**
  1. `Always-Reactive`
  2. `Always-Plan` (`grad_steps=5, grad_tr=0.01`)
  3. `Adaptive-WM-Triggered`
  4. `Random-Timing` (exact same per-replan-step empirical call probability $p_t$ as `Adaptive-WM-Triggered`, seeded RNG)
- **Decision rule:** Selective triggering is supported only if `Adaptive-WM-Triggered` outperforms `Random-Timing` on paired held-out success (95% bootstrap CI > 0) at matched planning call budget. Otherwise we report honestly that compute savings come from partial planning while the world-model trigger does not beat random timing.

### H4 — Surprise-Adaptive Trust-Region / Anti-Goodharting Control (Exp S3b)
- **Design:** At each replan $t$ and env $i$, set per-env trust-region weight:
  $$\lambda_{\text{tr}}(i, t) = \lambda_0 \cdot \left(1 + \alpha \cdot \max\!\left(0, \frac{e_{\text{surp}}(i, t)}{s_{\text{med}}} - 1\right)\right)$$
  with fixed $\lambda_0 = 0.01$, $\alpha = 5.0$, and $s_{\text{med}}$ = median 1-step surprise on `seed = 42` (zero test-set tuning). Evaluated on `grad_steps=15` and `grad_steps=5` paired against fixed `grad_tr=0.01` and unregularized `grad_tr=0.0`.

### H5 — Causal MoT Stream Dissection (Exp S4)
- **Design:** Matched relative-Frobenius-norm Gaussian perturbations ($\sigma \in \{0.02, 0.05, 0.10\}$, 2 perturbation seeds) applied strictly to `dynamics` (`param_group_of(name) == "dynamics"`) vs. `policy` (`param_group_of(name) == "policy"`) on `pusht`, `drawer`, and `toolhang`, evaluated under both `lewam_policy` and `lewam_plan (grad)`.

### H6 — Controlled Training-Time Remedies & SIGReg Ablation (Exp S5)
- **Benchmarks:** 2 contrasting compact tasks — `tworoom` (12.8 GB h5, 2D long-horizon navigation) and `drawer` (18.5 GB h5, 3D manipulation; automatic fallback to `toolhang` [5.0 GB h5] if Phase 0 timing projects `drawer` > 2.0 hrs/run).
- **3 trained variants × 2 seeds (`0, 1`) = 12 runs** (shared `configs/train/gr.yaml`, `train.precision=bf16`):
  1. `Default LeWAM`: `train.w_reg=0.04 model.num_states_pred=1`
  2. `No-SIGReg`: `train.w_reg=0.0 model.num_states_pred=1`
  3. `Multi-Step Dynamics`: `train.w_reg=0.04 model.num_states_pred=2` (predicts `t+fs` and `t+2fs` while keeping `num_actions_pred=10` identical)
- **4th remedy (zero extra training):** `2-Member Pessimistic Latent Ensemble` pairing trained `Default LeWAM` `seed 0` + `seed 1` inside `LeWAMPlanner (grad)` with epistemic disagreement penalty $\lambda_{\text{ens}} \in \{0.5, 2.0\} \cdot \|\hat{z}^{(1)}_{\text{goal}} - \hat{z}^{(2)}_{\text{goal}}\|_2^2$.
- **Evaluation:** Every trained checkpoint (and the 2-member ensemble) is evaluated on held-out seeds `0, 1` across `grad_steps ∈ {0, 5, 15, 30}` × `grad_tr ∈ {0.0, 0.01}` plus S3b (`surprise_tr`).

## 4. Budget & Smoke Gate

- **Phase 0 Smoke Gate (`< $2`):** Run 10 episodes on `pusht` and `drawer` verifying parity with `docs/REPRODUCE.md`, valid 5-signal traces, and 2-epoch training throughput on `tworoom`, `drawer`, and `toolhang`.
- **Hard Spend Cap:** `$92` on Lor `4× L40S` (`$9.549/hr` with 24 vCPU / 128 GiB RAM, strictly inside the `$98.59` credit expiring 2027-01-01). Modal reserve (`~$100`) untouched unless explicitly authorized.

## 5. Pre-Registered Amendments (Logged Prior to Block 2 Launch)

- **Amendment 1 (2026-12-19, triggered by Phase 0 Smoke Gate before Block 2):**
  - Phase 0 measured GPU-bound `bf16` training speed on 1× L40S: `tworoom` = `1,449.4 s/ep` (20.13 hrs/run; 2-ep val action loss `1.301 -> 1.324`), `drawer` = `498.2 s/ep` (6.92 hrs/run; val `0.480 -> 0.407`), `toolhang` = `168.3 s/ep` (2.34 hrs/run; val `0.569 -> 0.511`).
  - Uncapped 50-epoch full passes (`steps_per_epoch=0`) on `tworoom` (~$382) or `drawer` (~$134) exceed the `$92` hard cap, and `tworoom` showed no 2-epoch convergence within 12k steps.
  - Therefore, Block 2 (Exp S5) uses **`drawer` and `toolhang`** with a matched optimizer-step budget of `train.steps_per_epoch=450` (or `500` if post-Block-1 budget permits) × `50 epochs` (`22,500–25,000` gradient updates/run, identical across `Default`, `No-SIGReg`, and `Multi-Step Dynamics`, 2 seeds each = 12 runs).
  - Parallel Colab Pro add-ons (zero overlap with Lor): Add-on #1 sweeps `CEM` (`iters ∈ {1, 3, 8}`) and `SteerMPC` (`steps ∈ {5, 20, 40}`) on `toolhang`, `reacher`, `tworoom`; Add-on #2a evaluates the 10th official benchmark (`transport`); Add-on #2b trains `IDM-Auxiliary` (`train.w_idm=0.1`) on `toolhang`.
- **Amendment 2 (2026-12-19, Wave 2 Expansion utilizing remaining expiring Lor balance <= $82 cap):**
  - **10/10 Official Benchmarks:** Runs full Block 1 (`S1–S3b`) on `transport` (`LeWAM/lewam-transport`).
  - **All 4 Planner Families:** Evaluates derivative-free `CEM` (`iters ∈ {1, 3, 8}`) and latent-space `SteerMPC` (`steps ∈ {5, 20, 40}`) on held-out seeds `0, 1` across 6 tasks (`transport`, `drawer`, `puzzle`, `reacher`, `pusht`, `toolhang`).
  - **Multi-Task & Full-Convergence S5 + M=4 Ensemble:** Runs `run_wave2_lor.py --stage s5_wave2`: (i) `drawer` 25,000-update `Default` vs. `No-SIGReg` + `S3b`, (ii) `toolhang` 40-epoch (~26.7k updates) 4-variant × 2-seed (`Default`, `No-SIGReg`, `Multi-Step`, `IDM-Aux w_idm=0.1`) + `M=2` Ensemble + `S3b`, and (iii) `drawer` 7k-step `IDM-Aux` (2 seeds) + `M=4` Coordinate-Invariant Pessimistic Latent Ensemble ($\mu + \lambda_{\text{ens}}\sqrt{\text{Var}(J)+\epsilon}$, $\lambda_{\text{ens}} \in \{0.5, 1.0\}$).


