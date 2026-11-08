# Run LeWAM and push your work to GitHub

This beginner guide covers the simulation model: evaluate a ready checkpoint, optionally train a model, and publish code or documentation. Run commands from the repository checkout:

```bash
cd /home/hero/lewam_richer/lewam
```

The folder above `lewam/` is the workspace, not the Git repository.

## 1. Read current instructions

Before a research run or code change, read `AGENTS.md`. For a specific research experiment, also read its current contract, status, and latest report under `experiments/rich_supervision/`. These say whether a run is complete, what it needs, and whether training/evaluation is allowed. Do not launch an old contract just because its command exists. Paid Modal runs require separate current scope; they are different from local runs.

## 2. Set up the simulation environment

The supported installer creates a Conda environment with Python 3.11, CUDA PyTorch, and pinned simulator dependencies. Change `cu128` to match your CUDA setup:

```bash
bash install.sh lewam cu128
conda activate lewam

export STABLEWM_HOME=/path/to/lewam-storage
export MUJOCO_GL=egl

python --version
nvidia-smi
MUJOCO_GL=egl python scripts/check_envs.py
```

`STABLEWM_HOME` stores datasets, checkpoints, and evaluation outputs outside Git. Set it and `MUJOCO_GL` in each new terminal. The repository `.venv` is for lightweight audits/tests, not the full CUDA and simulator runtime.

## 3. Run a released model

Start by evaluating a released checkpoint, so you can confirm inference works without training:

```bash
mkdir -p "$STABLEWM_HOME/checkpoints/lewam-pusht"
hf download LeWAM/lewam-pusht \
  --local-dir "$STABLEWM_HOME/checkpoints/lewam-pusht"

python scripts/eval_lewam.py --config-name pusht \
  policy=lewam-pusht \
  eval.mode=lewam_plan \
  eval.plan_mode=grad \
  eval.grad_all_k=true \
  eval.grad_tr=0.01 \
  eval.grad_steps=5 \
  eval.exec_actions=5
```

This runs gradient-based planning on Push-T. The task config comes from `configs/eval/pusht.yaml`; `policy` must name a checkpoint directory under `$STABLEWM_HOME/checkpoints/`. Outputs go under `$STABLEWM_HOME/eval/`.

To run a task-completion policy after training it, for example:

```bash
python scripts/eval_lewam.py --config-name toolhang \
  policy=tc_toolhang \
  eval.mode=lewam_policy \
  eval.full_traj=true \
  eval.task_only=true
```

Task names and options are documented in `configs/eval/`. Record the exact command, checkpoint hash, seeds, and settings with results; changing these can change the evaluation.

## 4. Train a model (optional)

First download the matching dataset and prepare its HDF5 file as described in [DATA.md](DATA.md). Check free disk space before decompressing; decoded arrays can be very large. Then use one of the two training protocols:

```bash
# Goal-conditioned planning
python scripts/train_lewam.py --config-name gr \
  dataset_path="$STABLEWM_HOME/datasets/pusht.h5" \
  run_name=gr_pusht

# Goal-free behavior cloning / task completion
python scripts/train_lewam.py --config-name tc \
  dataset_path="$STABLEWM_HOME/datasets/toolhang.h5" \
  run_name=tc_toolhang
```

`gr` conditions on a visual goal; `tc` does not. Training writes checkpoints to `$STABLEWM_HOME/checkpoints/<run_name>/`. Training can take substantial time and GPU/storage resources. Preserve the run configuration, dataset identity, logs, and checkpoint hash.

## 5. Review what Git will publish

The checkout is on branch `rich-supervision-native`; the project publishes to GitHub `origin` branch `main`. Inspect branch and worktree:

```bash
git status -sb
git branch -vv
```

Review changes before staging:

```bash
git diff --check
git diff
git status --short
```

Add only intended code and small reports/docs. Never commit datasets, decoded frames, checkpoints, videos, virtual environments, credentials, or bulky run outputs. Keep them in `STABLEWM_HOME` or workspace `artifacts/`; track small manifests/hashes when useful.

Stage specific files, then inspect the staged patch:

```bash
git add path/to/file.py path/to/report.md
git diff --cached --check
git diff --cached
git status -sb
```

Replace the example paths with the files you intend to publish. If a large/private file is staged, unstage it with `git restore --staged path/to/file`.

## 6. Commit and push

Commit with a short description:

```bash
git commit -m "Describe the completed change"
```

Fetch GitHub's latest state and inspect the difference:

```bash
git fetch origin
git log --oneline --left-right origin/main...HEAD
```

Lines beginning with `>` are local commits; `<` are commits on GitHub that are not local. If GitHub has commits you lack, integrate them before pushing and resolve conflicts while preserving both histories. Never force-push or rewrite shared history.

Push the current branch to the project's `main` branch:

```bash
git push origin HEAD:main
```

Verify the push:

```bash
git rev-parse HEAD
git ls-remote origin refs/heads/main
git status -sb
```

The local commit hash and the hash beside `refs/heads/main` should match. Confirm the worktree has no unintended changes, then include the commit hash in your handoff.

If authentication fails, use the machine's normal GitHub SSH or credential-manager setup. Never paste tokens into commands, source files, or chat.

## 7. Record the result

Tell the next person which task/data/checkpoint/command you used, whether it was training or evaluation, the result and its limits, where large outputs and hashes are saved, and the commit pushed. For research runs, verify the saved execution receipts and update the matching report/roadmap. A passing unit test alone does not establish learning or task-success improvement.
