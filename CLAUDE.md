# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Read first

- `AGENTS.md` (this directory) is the authoritative experiment ledger, **newest entry first**. Read its top entries before running, launching or resuming anything; they record the current authorization state, consumed scopes and runs that must not be repeated.
- The workspace root (`../`) is *not* part of this Git checkout. `../AGENTS.md` holds the long-form workspace guide; `../artifacts/` holds bulky off-Git outputs referenced by receipts. Edits outside `lewam/` cannot be committed here.
- Entry docs: `README.md`, `docs/DATA.md`, `docs/REPRODUCE.md`, `docs/MODEL_AND_GITHUB_GUIDE.md`, `robot/README.md`.

## Three codebases in one checkout

1. **Native simulation package** `lewam/` (import `lewam`, Python >=3.10, Torch, Hydra, stable-worldmodel, MuJoCo/robosuite). Installed via `bash install.sh lewam cu128` (Conda, Python 3.11). Keep the pinned simulator deps (`mujoco==3.8.1`, `dm_control==1.0.41`) — newer versions break robosuite 1.5.x.
2. **Real-robot project** `robot/` — separate distribution `lewam-real-robot` (Python >=3.12, `uv`, Accelerate, LeRobot fork). Own venv: `cd robot && uv venv && uv pip install -e ".[all]"`. No tests exist for it; hardware scripts move a physical arm.
3. **Research layers** wrapped around the native pipeline:
   - Paper 1 / rich supervision: `lewam/rich_supervision/`, scripts in `scripts/rich/`, contracts/evidence in `experiments/rich_supervision/`, tests in `tests/rich_supervision/`.
   - Paper 2 / weight-space repair (current active track): self-contained package at `experiments/weight_space_repair/weight_space_repair/` (not importable without `PYTHONPATH`), tests in `experiments/weight_space_repair/tests/`, start with `experiments/weight_space_repair/README.md`.
   - `modal_*.py`: Modal launchers for cloud jobs (dedicated `lewam-rich-supervision-storage` Volume).

## Commands (run from `lewam/`)

The local `.venv` is a lightweight Python 3.12 audit/test env (no CUDA/MuJoCo; some Torch tests skip). Never run bare `pytest` from the checkout — archived `source/tests/` snapshots under `experiments/` cause duplicate-module collection errors. Always pass explicit paths.

```bash
# Rich-supervision unit/contract suite
.venv/bin/python -m pytest tests/rich_supervision -q
# Single test
.venv/bin/python -m pytest tests/rich_supervision/test_corrective_weight_runner.py::<test_function> -q

# Weight-space-repair suite (needs PYTHONPATH)
PYTHONPATH=experiments/weight_space_repair .venv/bin/python -m pytest experiments/weight_space_repair/tests -q

# Native data/env tests — only in a full simulation install
python -m pytest tests/test_decompressed_data.py tests/test_eef_success.py tests/test_egl_device.py -q
MUJOCO_GL=egl python scripts/check_envs.py
```

Native train/eval (full install; `STABLEWM_HOME` holds `datasets/ decomp/ checkpoints/<run>/ eval/`):

```bash
python scripts/decompress_h5.py --dataset_path "$STABLEWM_HOME/datasets/x.h5" --decomp_dir "$STABLEWM_HOME/decomp"
python scripts/train_lewam.py --config-name tc dataset_path=... run_name=tc_toolhang   # or --config-name gr (goal-reaching)
python scripts/eval_lewam.py --config-name toolhang policy=tc_toolhang eval.mode=lewam_policy eval.full_traj=true eval.task_only=true
python scripts/eval_lewam.py --config-name pusht policy=gr_pusht eval.mode=lewam_plan eval.plan_mode=grad   # planners: best_of_k|grad|steer|cem
```

No formatter, linter, CI or lockfile is configured; match the surrounding file's style.

## Native architecture (big picture)

`train/datasets.py` produces episode-aligned windows (history frames, action chunk targets, future image targets, optional goal, validity masks) → `models/encoders.py` encodes each camera view to a latent (DP-ResNet18, ResNet18, ViT, frozen DINOv3) → `models/lewam.py` is a mixture-of-transformers with separate state and action streams (per-block `qkv_action`/`out_action`/`mlp_action` etc.) under a fixed attention layout, with flow-matching or MSE heads (`action_out`, `state_out`) → `scripts/train_lewam.py` jointly optimizes action, latent-dynamics, optional SIGReg and inverse-dynamics losses with per-group LRs and saves `lewam_best.pt`/`lewam_latest.pt`/`lewam_full.pt` plus `lewam_config.json` (including per-dim action z-score stats).

Inference: `eval/policy.py` does reactive chunked execution with per-env history/action buffers and de-normalizes with the checkpoint's own stats; `eval/planners.py` imagines candidate action sequences through latent dynamics and scores distance to goal latents. `scripts/eval_lewam.py` binds these to `stable_worldmodel.World` and the adapters in `envs/`.

Camera ordering, token/history layout, masking, action units, flow-noise seeding and checkpoint normalization must stay identical between training and inference; research comparisons rely on exact replay parity (shared flow noise, trace hashes).

## Operating rules specific to this repo

- **Paid compute is on hold.** No Modal jobs, training, inference, collection or paid API calls without fresh explicit authorization of a concrete scope and spend cap. Read-only status checks and local analysis of saved data are fine. Older/unused authorizations are not permission; consumed scopes (see `AGENTS.md`) must not be retried.
- Never resubmit cloud work because status is ambiguous — resolve the saved app/call ID and run contract first. A local waiter or report is not proof of cloud completion.
- Preserve evidence: failed gates, negative results, partial artifacts, receipts and hashes stay visible; never delete evidence or volumes. Do not edit pinned/archived run sources or historical drivers — add new versioned modules instead.
- Keep TRAIN/validation/TEST (and H/C/D/V/T partition) boundaries; never train on exposed/held-out corrections or use sealed labels for selection. Synthetic tests are not evidence of real learning or robot success.
- Do not use RLM project files, volumes or budgets for LeWAM work.
- Commit and push completed milestones. The working branch `rich-supervision-native` is pushed to `origin/rich-supervision-native` (its configured upstream is `origin/main`, so push explicitly: `git push origin rich-supervision-native`). Never force-push. Datasets, checkpoints, videos and bulky outputs go in `$STABLEWM_HOME` or `../artifacts/`, never Git.
