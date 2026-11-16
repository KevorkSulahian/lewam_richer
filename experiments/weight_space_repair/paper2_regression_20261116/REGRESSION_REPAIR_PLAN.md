# Regression repair with a known-good reference (pre-registered 2026-11-16, before any new data)

## Why
Online research (2026-11-16): the one robot weight edit with a large held-out gain (arXiv 2611.11894, pi0.5,
+61.7 pp on 128 held-out seeds) distilled a **known-good input** into weights with a closed-form key/value solve;
blind editors without that recipe passed held-out scoring 1/7. Language-model WSP follow-ups (arXiv 2611.09382)
report development gains that vanish held out unless validated on fresh items. Our natural-failure editors had no
known-good reference. We now have one: on panel K (299 shared starts) the **original** checkpoint beats the **rich**
checkpoint, 36 vs 20 discordant starts (74.6% vs 69.0%, exact McNemar p = 0.044). Rich training caused a regression.
Caveat: this gap was found post hoc on panel K, so panel L re-tests it.

## Question
Can a small closed-form edit of the rich policy's action pathway, distilling the original checkpoint's action
velocity on states the rich policy itself visits, recover the regression on fresh starts, beyond a norm-matched
random edit? (Step 2 then asks whether the LLM editor, given the same reference, can find such an edit.)

## Partitions (fresh, verified disjoint from the H/C/D/V/T registry, panel K and every saved case.json seed)
- **Dev** (construction and selection only): env seeds 814160000-127, flow seeds 914160000-127.
- **Panel L** (confirmation only; never used for construction or selection): env 815160000-499, flow 915160000-499,
  horizon 400, one flow seed per start shared by all endpoints. T stays sealed.

## Step 1 method (no gradients, no optimizer)
1. Roll out the rich policy on dev starts with the native capture; an original-checkpoint shadow policy sees the same
   frames in lockstep (its actions are discarded), so at every replan both models' history latents are recorded.
2. Offline, for each recorded replan, integrate the rich flow ODE with the recorded noise; at each of the 8 flow steps
   record the rich action-slot features entering the edited tensor and the original model's velocity at the same
   noisy actions and flow time.
3. Closed-form ridge solve for the edited tensor so the rich model's velocity matches the original's
   (candidate tensors and ridge strengths below). Optionally one on-policy refresh (collect with the edited policy,
   refit) - DAgger style, still closed form.
4. Selection, dev only: held-out dev velocity error (split by dev start) and a paired closed-loop dev check
   (edited vs rich on dev starts not used for fitting). Candidate set fixed now: tensor in {action_out.1 (head),
   blocks.3.mlp_action.3 (down-projection, target pulled back through the frozen head)}, ridge
   lambda in {1e-3, 1e-2, 1e-1} x trace-normalized, refresh in {0, 1}. Exactly one edit is frozen.

## Panel L endpoints (contract committed before any panel-L episode)
A_rich, A_original, CF (the frozen edit), CF_B0 (norm-matched random edit on the same tensor, seed fixed in the
contract). LLM endpoints from step 2 and their B0 controls are added by a separate contract committed before their
evaluation.

## Pre-registered tests (exact two-sided McNemar on paired starts, alpha 0.05)
- **H1 (primary):** CF vs A_rich.
- **H2:** CF vs CF_B0.
- **H0-check:** A_original vs A_rich (does the regression replicate on fresh starts?).
- Reported, not tested: fraction of the gap recovered, (CF - A_rich) / (A_original - A_rich).
- Holm over H1 and H2. Step-2 tests are specified in their own contract.

## Size
n = 500 starts. Planning approximation: discordance about 0.19 (panel K, rich vs original) gives 80% power for a
paired difference of about 5.5 pp; a CF edit recovering the whole gap is near that limit. Fixed n; never extended
after outcomes.

## Rules
Each episode once; failures recorded, never rerun. No panel-L outcome is read before the panel-L contract is
committed. Every result, including a null, is reported. Local compute only for step 1 ($0).
