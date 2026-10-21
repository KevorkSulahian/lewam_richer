# Recovery data: diagnosis and expert feasibility

**Measured result:** The corrected expert qualifies on 1/8 training demonstrations; the minimum is four. The gate failed. Recovery-data collection and model fine-tuning were not started.

The learned model has not changed. Frozen P remains our reference. The work here
checks whether an automated expert can supply trustworthy corrective action examples.

![Existing frozen-policy failure stages](figures/recovery_failure_stages.png)

Of sixteen failed recordings, **nine never insert the frame, six fail to hang the
tool, and one never grasps the tool**. No failure is classified as never grasping
the frame or losing an already assembled frame. The sixty recordings reuse thirty
familiar starts at two noise seeds; the original P model saw this pool during
pretraining. Native success remains authoritative. Source: the
[verified audit](evidence/modal/recovery-20261021-v1/recovery/audit_v3/summary.json).

![Measured expert checks](figures/recovery_expert_checks.png)

| Expert version | Undisturbed control | Disturbed attempt | Eligible paired recoveries |
|---|---:|---:|---:|
| Recorded actions | 1/8 | 0/8 | 0/8 |
| Hand-path tracking | 3/8 | 2/8 | 2/8 |
| Object v1 · guard bug | 0/8 | 1/8 | 0/8 |
| Object v2 · release fix | 2/8 | 4/8 | 1/8 |

The corrected controller completes 4 disturbed attempts,
but only 1 also has a successful undisturbed control. Those successful
attempts are retained; the automated generator has not passed this pilot's
predeclared reliability gate. **Recovery training remains untested.** This result
does not establish that learning from good recovery examples would fail.

Each case reuses the same eight training demonstrations and source segment starts.
The disturbance is four executed bounded actions, not a teleported object. No
live state reset occurs after an attempt begins. Corrective examples must finish
the full task for three consecutive native observations, have a successful same-
expert control, displace the hand by at least 5mm and respect finite [-1,1] action
bounds. A success during the disturbance cannot qualify. The gate requires four
distinct training demonstrations and was not lowered after seeing outcomes.

The initial hand-path tracker qualifies on two demonstrations. Object v1 retained
an invalid wait-for-assembly-before-release guard. All eight source demonstrations
end finger contact before assembly completes. Object v2 fixes this ordering using
the recorded placement pose, retaining the same IDs, disturbances and quality gate.
Every control, failed attempt and intermediate version remains available. These
are disturbed demonstration continuations, not actual learner-visited failure
states; expert success cannot establish an improvement of the learned policy.

## Recorded attempts

The [local paired player](http://127.0.0.1:4183/) contains all **64 attempts** across
eight training demonstrations and eight method/control combinations. Select any
demonstration and controller. Videos record every fourth action at 5fps, with
extra success/final frames; different versions follow the reference at different
speeds. Playback aligns elapsed recording time rather than semantic stage.

The example below uses the first training demonstration in the fixed source order,
not the best-scoring outcome. Left: original hand tracker; right: corrected object
tracker, both disturbed. Playback is 4×; shorter recordings hold their final frame.

![First-source expert comparison](figures/recovery_expert_first_demo.gif)

## Verification and limitations

The audit repair passes **60/60 exact initial images and 60/60 native terminal
flags**. A complete 469-action stored replay reproduced every packed state exactly.
A normal forward refresh changed a terminal flag at unchanged packed coordinates.
The verified Euler reconstruction recovered the live cached geometry within
4.44e-16 and identical contact pairs. This is explained by geometry being cached
before the last 2ms position integration in the
[MuJoCo 3.8.1 source](https://github.com/google-deepmind/mujoco/blob/3.8.1/src/engine/engine_forward.c).
No live evaluator, historical score or threshold was changed. The second stored
action replay diverged by 1.11e-16 at step zero and remains a failed diagnostic;
historical native evaluation variation is still unresolved.

The benchmark's robosuite-1.4.1 metadata versus the pinned 1.5.1 runtime remains a
limitation for replaying recorded demonstration actions. Expert feedback uses
privileged simulator state only to generate data; it is not available to the
deployed image-only policy. All expert episodes are in the training partition;
validation failures guide diagnosis but supply no training corrections. No test
trajectory was opened for labels or evaluated. No new learned-policy result is
claimed by these engineering checks.

Independent verification reads actual state/action/flag arrays and original
videos, checks successful controls, temporal continuity, action bounds, hashes,
episode membership and gate calculations. Canonical expert tests passed without
skips. See the [comparison receipt](evidence/modal/recovery-20261021-v1/recovery/comparison.json),
[run contract](RECOVERY_RUN.md), and [artifact/shutdown receipt](evidence/modal/recovery-20261021-v1/recovery/artifact_verification.json).

Requested-function resource proxy: **$0.732**,
not an invoice; build/startup/storage/egress excluded. Raw traces and videos persist
on Modal Volume `lewam-rich-supervision-storage` under
`/results/rich_supervision/modal/recovery-20261021-v1/recovery/`. Source snapshots and failed
checks are preserved; RLM resources are unchanged.
