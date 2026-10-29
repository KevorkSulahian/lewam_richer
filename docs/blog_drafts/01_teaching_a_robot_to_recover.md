# Teaching a robot to recover: what we tried and what we learned

Working blog draft, 29 October 2026. This is a plain-language account of the
research, separate from the frozen paper. Numerical results describe particular
experiments, not universal claims about robot learning. The paper is prepared
but has not been submitted. Links at the end lead to the research records.

We started with a robot policy that could already complete a task. We tried to
make it better by giving it better teaching examples. Our main study did not
improve its overall success. Since then, we have been investigating why.

Imagine teaching a student to solve a physical puzzle. Showing the student a
better solution is useful only if the student can see what matters, understand
what changed, and reproduce the right movement. Our research separates those
questions.

## 1. What were we trying to improve?

One task involves placing a square ring onto a peg. Small mistakes in approach,
grip or alignment can spoil the attempt. We wanted extra teaching information
to help the robot recover instead of repeating a mistake.

Extra information can mean successful corrections, object positions, task-stage
labels or previous actions. The final goal is more completed tasks. Lower
prediction error alone does not meet that goal.

## 2. What is inside the robot's model?

LeWAM has several cooperating parts:

| Part | Everyday explanation |
|---|---|
| Visual encoder | Turns a camera picture into numbers |
| Embedding | A compact numerical summary of that picture |
| Transformer | Combines information to make predictions |
| World model | Predicts how the situation will change |
| Action model | Predicts a sequence of robot commands |

Compressing a picture is like taking notes. Good notes preserve the important
details. Bad notes might omit the slight tilt that makes insertion fail. A
larger model might help, but we first need evidence about what information is
missing or unused.

## 3. How does training work?

An example contains observations and actions. The model predicts an answer,
measures its error, and changes its internal parameters. The resulting rule for
choosing actions is called a policy. A saved copy is a checkpoint.

We kept an unchanged original checkpoint as a reference. Otherwise, we could
mistake ordinary variation for an improvement.

## 4. Why divide the data?

Think of practice exercises, practice exams and a final exam:

| Partition | Purpose |
|---|---|
| Fit | Learn parameters |
| Development | Compare ideas and make design choices |
| Audit or confirmation | Assess a decision without using the result to tune it |

An episode is a whole attempt. A window is a short piece of an attempt. Many
windows from one episode are related, so thousands of windows are not thousands
of independent experiments. Some diagnostic episodes were also seen during the
original checkpoint's pretraining; later partitioning does not erase that exposure.

## 5. What did the earlier work try?

We explored location labels, recovery examples, longer training and methods for
preserving the original policy's behavior. We also ran smaller state-information
checks. These taught an important lesson: learning to predict a useful label is
different from using it to control a robot successfully.

The broader original Tool Hang study remains incomplete and deferred. We should
not describe the entire original research program as finished.

## 6. What were the two corrective teachers?

One teacher largely reset the approach and tried again. Another tried to preserve
useful progress: if the robot had already done something right, keep it.

These teachers had privileged simulator information, such as exact state. The
image-based student did not necessarily have that information. A teacher can
therefore produce a good command that the student cannot infer from its inputs.

## 7. Was the progress-preserving teacher better?

Yes, in the measured source comparison. Of 240 planned cases, 16 were already
complete, leaving 224 paired cases. The reset teacher succeeded in 131; the
progress-preserving teacher succeeded in 190. A human review of 40 pairs also
supported the progress-preservation distinction.

That establishes a better source of successful corrections in this setting.
It does not yet establish a better learned policy.

## 8. Which corrections entered the main policy comparison?

The main matched comparison used the 131 cases where both teachers succeeded.
That made their coverage comparable. The additional 59 successes of the
progress-preserving teacher were excluded from that matched training comparison.

Consequently, the main study did not test the policy benefit of using all 190
successful corrections. Later diagnostics include those extra cases.

## 9. Did the trained student improve?

The main confirmation results were:

| Policy | Success rate |
|---|---:|
| Unchanged original | 82% |
| Ordinary continued training | 80% |
| Progress-preserving corrections plus preservation | 75% |
| Reset corrections plus preservation | 73% |
| Progress-preserving corrections | 69% |
| Reset corrections | 67.7% |
| Balanced corrective recipe | 66.3% |

The completed study included 20 fits, 1,500 development rollouts and 1,900
confirmation rollouts. Several evaluations shared starting situations, so those
counts must not be interpreted as entirely independent trials.

## 10. What does a negative result mean?

It means the tested recipes did not achieve the improvement target. It does not
mean extra information can never help.

For the primary progress-plus-preservation comparison, the estimated difference
from the original was minus seven percentage points. Its interval extended from
about minus 15.7 to plus 1.3 points. That does not establish a definite seven-point
harm, nor does it establish equivalence. We retain every outcome rather than
promoting the most favorable seed.

## 11. Why keep this as the first paper?

A carefully measured negative result can be informative: a better corrective
teacher did not automatically produce a better student under the tested setup.
We preserved that paper as Step 1 and separated subsequent research from it.
The manuscript is frozen for this purpose and remains unsubmitted.

## 12. Did we check that learning works at all?

A tiny eight-example memorization check reduced error by about 99.58%. That
shows that the tested learning path can fit a tiny set. It is like memorizing
eight homework answers; it does not prove success on a new exam.

Small state-information and unfreezing comparisons also did not establish a
benefit. Those are limited checks, not an exhaustive architecture search.

## 13. What happened to the failed cloud diagnostics?

Earlier mechanism runs encountered runtime, determinism, loader, state-path and
submission problems. The old mechanism audit stopped incomplete, with its gate
unmeasured. An execution failure is not evidence that a scientific hypothesis
is false. We retain failed receipts and do not relabel later local work as
completion of that old run.

## 14. Why move to local diagnostics?

A local RTX 4090 Laptop GPU was available. We restored a pinned runtime and
checked model behavior, masks, representations, gradients and state restoration.
That enabled useful saved-data investigations without new paid cloud jobs.

These engineering checks establish that particular paths run correctly. They
do not establish a better robot policy.

## 15. What is an information probe?

A probe is a small reader trained to answer a question using a model's internal
numbers. It is like asking what can be reconstructed from the student's notes.

We cached 3,720 TRAIN-only windows across fit, development and audit episode
groups and inspected several stages of visual processing. A probe can show that
information is accessible. It cannot show that the policy actually uses it.

## 16. Why compare against simple baselines?

Predicting an average answer is one baseline. Predicting that the next answer
will resemble the previous answer is another: persistence.

Physical movement is often smooth. A fancy image reader can beat an average
guess while still losing badly to “almost the same as a moment ago.” That is
why the temporal baseline matters.

## 17. What label-timing mistake did we find?

The original geometry and stage targets referred to the previous instant, while
the geometry baseline used the current instant. That made the comparison
misaligned. We preserved the old evidence, corrected the producer and rebuilt
fit/development labels. Corrective-action targets were unaffected.

With corrected labels, the best visual geometry ridge error was 0.1698, versus
0.0038 for causal previous geometry. The best visual nonlinear stage reader
reached about 94% accuracy. Exact previous geometry is a privileged diagnostic
baseline, not automatically an input available to a deployed image-only robot.

## 18. Did pictures add anything beyond previous actions?

In an exploratory pooled development comparison, previous-action plus visual
information reached error 0.0895, versus 0.1236 for the best learned
previous-action-only reader: about 27.6% lower prediction error.

One approach predicts a change and adds it to the previous action. This is
called a residual prediction. The percentage improvement is in an offline error
measure, not robot task success.

## 19. Why inspect when the teacher took over?

Of 444 development windows in that comparison, 277 preceded teacher takeover.
Only 167 contained actual post-takeover corrections. Mixing them could obscure
the question we wanted to answer.

On the post-takeover subset, visual-plus-history error was 0.0829, compared with
0.0901 for a matched history ridge reader and 0.0936 for persistence. The
advantage was smaller and uncertain. Sharp changes looked promising but involved
only 16 windows; smooth changes favored persistence.

## 20. What if action history is inaccurate?

The visual-plus-history reader's error rose from 0.0829 with clean history to
0.1313 at noise level 0.25 and 0.2746 at noise level 0.50. Missing and delayed
history caused substantial degradation. At a four-step delay, the history-only
MLP did slightly better: 0.7325 versus 0.7457.

Robustness is therefore mixed. These are offline perturbations with fixed
visual features, not tests of a robot responding to its own mistakes.

## 21. What are component gradients?

A gradient is a proposed direction for changing the model. Imagine several
teachers giving editing instructions: “change this more,” or “change that less.”
We measured how large those instructions were and whether they pointed in
similar directions.

The local diagnostic used 12 fit episodes, 24 ordinary windows and 24 strictly
post-takeover corrective windows, with two matched flow-noise draws. It did not
update the policy.

## 22. What did the gradients show?

Corrective-action gradient norms were roughly 7.6–10.8 times ordinary-action
norms across parameter groups. Median directional similarities were weakly
positive. We did not establish broad, systematic opposition between the two.

Large corrective gradients could reflect unfamiliar or difficult examples,
different stages or masks, and the original model's greater familiarity with
ordinary examples. Optimizer scaling and clipping also matter. Raw gradient
size is not the same as the eventual parameter change, and is not a proven
cause of the policy failures.

## 23. Why all the tests and hashes?

Tests check implementation behavior. Hashes identify exact files. Receipts
record what ran and what did not. Together they form a laboratory notebook
that helps prevent accidental changes or repeated scoring from being mistaken
for a new finding.

At the component-gradient milestone, the lightweight suite had 261 passing
tests and 10 documented skips, plus four native targeted checks. Passing
software tests does not mean the robot got better.

## 24. What do we know, and what remains unknown?

| Supported by these measurements | Not established |
|---|---|
| The progress-preserving teacher succeeded more often | Its student succeeds more often |
| Tested corrective recipes missed the improvement target | Richer information is universally useless |
| Stage information can be read from visual features | The controller uses it effectively |
| Visual information sometimes adds to action history | That advantage survives closed-loop execution |
| Action-history readouts are fragile in some conditions | A history-conditioned policy fixes the problem |
| Corrective gradients are larger in the selected sample | Their size caused the negative result |

Bigger models, alternative visual encoders, embedding designs, extra views and
other substitutions remain research directions. They have not all received a
full, matched task-success study.

## 25. What is the next experiment?

First, give the model previous **executed** actions. A robot may predict ten
commands but execute only a few before replanning. Unexecuted commands must not
be presented as history. Episode resets, missing values, units and separate
environments must also be handled correctly.

The proposed comparison has four trained arms: original architecture with
ordinary or richer training, and history-conditioned architecture with ordinary
or richer training. The unchanged original remains a reference. This separates
an architecture benefit from a richer-data benefit. Changing action targets,
encoders or gradient balancing at the same time would make the answer harder
to interpret, so those belong in separate later comparisons.

The immediate work is implementation, alignment checks and a concrete resource
and evaluation contract. No new policy pilot has been launched. Paid compute
remains on hold. We have a completed negative study and a narrower next
question; we still do not have a reproducible task-success improvement.

## Research records

- [Research closeout](../../experiments/rich_supervision/RESEARCH_CLOSEOUT.md)
- [Corrected labels](../../experiments/rich_supervision/research_v2/CORRECTED_LABEL_EVIDENCE_REPORT.md)
- [Action-history robustness](../../experiments/rich_supervision/research_v2/ACTION_HISTORY_ROBUSTNESS_REPORT.md)
- [Component gradients](../../experiments/rich_supervision/research_v2/COMPONENT_GRADIENT_REPORT.md)
- [Matched pilot preparation](../../experiments/rich_supervision/research_v2/next_steps/03_MATCHED_PILOT_PREPARATION.md)
