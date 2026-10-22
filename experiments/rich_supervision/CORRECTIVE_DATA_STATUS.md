# Verified corrective data

Status: source-quality audit complete; no independent corrective dataset is ready.

| Existing source | What it establishes | Remaining gap |
|---|---|---|
| Tool Hang scripted object expert | Only1/8 distinct demonstrations qualifies; required4 | Fails existing reliability gate |
| Square recorded expert replay |12/12 TRAIN demonstration controls succeed | No demonstrated adaptive recovery from learner-visited states |
| Tool Hang recovery traces | Verified successful frozen-policy continuations | Success-filtered self-imitation, not independent expert corrections |

[Source hashes and gate receipt](evidence/corrective-source-audit-20261023/source_inventory.json). Existing failed attempts and gates are preserved. No extra data collection or training was launched by this audit.

The next collection milestone needs TRAIN-only learner rollouts with saved complete state/RGB/controller/noise traces, a genuinely independent correction source (adaptive expert or human), verified successful replay/control, and the existing finite-action/native-success/source-integrity gates. Fix the candidate population and acceptance thresholds before collection; retain failures, deduplicate by source episode and count distinct demonstrations. Validation failures can guide diagnosis but cannot be relabeled as training corrections.

Only after that source passes should matched ordinary-versus-corrective fits use the same old-data anchor, updates, complete data-pass accounting and native validation protocol. No guaranteed gain is claimed. Semantic-teacher feasibility and current Square checkpoint/cadence scoring are separate work.
