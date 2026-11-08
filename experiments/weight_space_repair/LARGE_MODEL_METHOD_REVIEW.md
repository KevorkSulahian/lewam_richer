# Larger-model weight editing: source review, 2026-11-08

User narrowed scope on2026-11-09: use [WSP_METHOD_NOTES.md](WSP_METHOD_NOTES.md)
for the current shortlist. Generic model-editing entries below are historical
background. OpenWSP, identified in the narrowed search, is a direct relevant
large-model WSP implementation.

The strongest directly relevant precedent is the reference's own Experiment8:
weights stay in a Python kernel, outside the language-model context. Independent
work also uses executable editors or targeted numerical updates, rather than
placing an entire large checkpoint into a text prompt. These are distinct methods;
none makes a restricted text summary equivalent to full weight access.

This review follows the user's request to check larger-model precedents before
choosing the next LeWAM repair setup. No new LLM call, simulator rollout, model
update, or paid job was launched. The actual repair request remains outstanding.

## Verified precedents

| Work | Target size | How weight access scales | Relation to our question |
|---|---:|---|---|
| Reference Experiment8, Qwen3.5 | 0.8 billion | Persistent CPU Python kernel; named tensor loading/saving; separate budgeted inference service | Closest precedent for direct LLM-directed repair at larger than LeWAM scale |
| WeightLoop, November5 preprint | 3,604,535 deployed network parameters | LLM writes an editor; numerical execution uses cached features and feedback; only128 readout weights are editable | Larger than the car network, smaller than LeWAM; restricted-interface editing rather than unrestricted whole-model inspection |
| MEMIT | GPT-J6B / GPT-NeoX20B | Causal localization and computed updates to selected MLP matrices | Established large-model editing, but the editor is an algorithm, not a general LLM reading/writing weights |

**Reference Experiment8.** It uses Astra at **max** reasoning effort, not the car
experiment's high. Its kernel permits tensor analysis and direct saves; forward
passes run only through a separate service with10/25/50-pass conditions. Training,
autograd, optimizers and internet are prohibited. Practice data is separate from
final benchmarks. Built-in Codex tools remain disabled; the research harness
executes the returned code/requests. This is a multi-turn feedback protocol.
[Published setup](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md)
and [actual initial50-pass prompt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/turns/t001/prompt.txt).

**WeightLoop.** Astra constructs a reusable editing program. Its neural example
freezes the representation and exposes only the128-dimensional functional output
vector. Measured support and validation select attenuations of connections; its
deployment example changes16 weights. It is a recent preprint, not independent
evidence that an LLM can inspect and repair every component of a large policy.
[Full paper, sections2.1–2.2 and3.3](https://arxiv.org/html/2611.07319v1).

**MEMIT.** The method scales factual edits to6B/20B language models by computing
updates in causally relevant layers. It supports targeted rather than exhaustive
text access as a scaling strategy, but is not an LLM weight-programming experiment
and cannot stand in for that claim.
[Paper](https://arxiv.org/abs/2210.07229) and
[authors' method description](https://memit.baulab.info/).

The independent Turing replication mainly studies small-network writing/reading
and limited weight-only auditing. It does not establish whole-policy visual robot
repair at LeWAM scale. Its emphasis on testing semantic explanations is relevant
to our mechanism claims.
[Working note](https://www.turing.ac.uk/sites/default/files/2026-11/paper.pdf).

## What this implies for LeWAM

Local restricted loading of original SHA9a4b1e29 counts15,891,308 stored tensor
entries, including buffers:11,293,345 under encoder and4,597,963 outside it.
These are stored-entry counts, not exact trainable-parameter counts or tokenizer
measurements. This is roughly93 times the car actor's171,664 weights. The
reference's car command declares an872,000-token context. No complete-weight
serialization/tokenizer preflight was completed during this research-first steer;
we must not claim a measured token count.

The earlier top-eight entries per tensor omit most weights and connections. They
are insufficient access for a faithful full-network weight-reading experiment.
The earlier diagnosis prompt also asked no actual edit. Neither limitation is
resolved by merely copying the car prompt's opening instruction.

Recommended direction: **a LeWAM adaptation of the reference's large-model
Experiment8**, with its prompt structure and rules preserved where applicable:

1. Give exact architecture/computation, full named checkpoint access, and the
   native observation/action normalization and chunk-execution contract.
2. Use a persistent numerical kernel; keep simulator/model inference in a separate
   counted service. Disable gradients, training, internet and built-in agent tools.
3. Ask for an actual failure-specific weight repair and evidence, not only a
   nomination. Support paired original/edited native trials with fixed starts/noise.
4. Retain all candidates, failures, code, prompts, usage and checkpoint hashes.
   Keep selection/practice separate from untouched evaluation.
5. Make original/new FIT-rich comparisons under the same tools and budgets;
   preserve each model's own encoder and explicit lineage.

This is a **recommendation**, not an executed or frozen protocol. The LeWAM task,
runtime resources, forward-pass unit, pass count, editable parameters and final
evaluation size require explicit mapping. A full rollout, a batch of rollouts and
a chunk prediction must not silently count as equivalent. Matching Experiment8
means max effort and feedback; it must not be described as the one-shot,
tool-free Experiment4. A restricted subnetwork variant is another experiment and
must name the omitted/frozen parts.

## Provenance and limits

Primary pages, reference READMEs, exact Experiment4/8 initial prompts and local
checkpoint counts were inspected. Search also found trained-editor approaches;
they are not evidence for the same no-training general-LLM method. This bounded
review found no verified independent demonstration of a tool-free, entire
LeWAM-sized visual-policy repair with all weights supplied as text. That is not
an exhaustive absence claim.

[Source snapshot manifest](LARGE_MODEL_SOURCE_MANIFEST.json) records saved files
and any direct-fetch failures. Web retrieval supplied the paper text when a
direct arXiv request returned403. Large snapshots stay outside Git.
