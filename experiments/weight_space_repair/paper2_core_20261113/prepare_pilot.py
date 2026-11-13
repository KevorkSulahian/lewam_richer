"""Prepare the P2 E/F pilot: practice catalogs, rendered prompts, access audits and the execution contract.

Runs after ``run_d_baselines.py`` completes. Local only: no API call, no inference.
Usage (from lewam/): prepare_pilot.py D_BASELINE_DIR SETUP_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WSR = HERE.parent
REPO = HERE.parents[2]
ART = REPO.parent / 'artifacts/research_v2'
DISCOVERY = dict(original=ART / 'weight_space_repair_discovery_20261108_v1',
                 rich=ART / 'weight_space_repair_new_rich_discovery_20261108_v1')
STARTS = ART / 'weight_space_repair_discovery_20261108_v1/starts'  # both sources share these starts
CHECKPOINTS = dict(original=ART / 'preflight_inputs/lewam_best.pt',
                   rich=ART / 'weight_space_repair_retrain_20261108_v2/lewam_pass5.pt')
CONFIG = ART / 'preflight_inputs/lewam_config.json'
DATASET = REPO.parent / 'artifacts/square/source/demo_v15.hdf5'
INITIAL_CAP = 80000
SESSIONS = ['original_E', 'original_F', 'rich_E', 'rich_F']


def sha(path):
    d = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''):
            d.update(block)
    return d.hexdigest()


def section(text, start, stop=None):
    """Exact excerpt between two heading/line markers (start inclusive, stop exclusive)."""
    i = text.index(start)
    j = text.index(stop, i) if stop else len(text)
    return text[i:j].rstrip() + '\n'


def evidence_blocks(arm):
    """E receives no added evidence (as in the reference); F adds only the four pre-existing causal reports."""
    read = lambda p: (WSR / p).read_text()
    three = read('three_stage_20261110/RESULTS.md')
    causal = [
        ('causal_activation_ablation', 'ACTIVATION_DIAGNOSTIC.md', read('ACTIVATION_DIAGNOSTIC.md')),
        ('causal_event_local_screen', 'three_stage_20261110/RESULTS.md (event-local screen sections only; '
         'diagnosis-audit summaries excluded)',
         section(three, 'The new local causal screen completed', '![All event-local')
         + section(three, '## What we measured', '## Identifiability and compilation')),
        ('causal_transport_screen', 'transport_causal_20261111/RESULTS.md', read('transport_causal_20261111/RESULTS.md')),
        ('causal_placement_oracle', 'oracle_bottleneck_20261112/REPORT.md', read('oracle_bottleneck_20261112/REPORT.md')),
    ]
    blocks = causal if arm == 'F' else []
    for _, _, text in blocks:
        for banned in ('Astra', 'GPT-6', 'gpt-6', 'DIAGNOSIS_RESULTS', 'Diagnosis audits'):
            if banned in text:
                raise ValueError(f'prior-editor material in rendered evidence: {banned}')
    return blocks


def catalogs(source, d_dir, subset):
    private, public = {}, {}
    records = json.loads((DISCOVERY[source] / 'records.json').read_text())
    def snapshots(prefix, trace, outcome, label):
        with np.load(trace) as z:
            steps = z['replan_step']
        trace_sha = sha(trace)
        for k, step in enumerate([int(steps[0]), int(steps[len(steps) // 2]), int(steps[-1])]):
            cid = f'{prefix}_s{k}'
            private[cid] = dict(kind='snapshot', partition='practice', step=step, trace=str(trace), trace_sha256=trace_sha)
            public[cid] = dict(kind='snapshot', episode=prefix, action_index=step, episode_success=outcome)
    for r in records:
        i = r['index']
        cid = f'disc{i:03d}'
        start = STARTS / f'{i:03d}'
        private[cid] = dict(kind='rollout', partition='practice', case=r['case'], state=str(start / 'state.npy'),
                            xml=str(start / 'model.xml'), state_file_sha256=sha(start / 'state.npy'),
                            xml_file_sha256=sha(start / 'model.xml'))
        public[cid] = dict(kind='rollout', recorded_success=r['success'], recorded_actions=r['steps'])
        trace = DISCOVERY[source] / 'episodes' / f'{i:03d}' / 'trace.npz'
        if sha(trace) != r['trace_sha256']:
            raise ValueError('discovery trace changed')
        snapshots(cid, trace, r['success'], 'historical discovery (exposed)')
    d_catalog = json.loads((d_dir / 'practice_catalog_private.json').read_text())
    rows = {(r['source'], r['case_id']): r for r in json.loads((d_dir / 'rows.json').read_text())}
    for index in subset[source]['failures'] + subset[source]['successes']:
        cid = f'D{index:03d}'
        row = rows[(source, cid)]
        entry = {k: v for k, v in d_catalog[cid].items() if k not in ('research_partition', 'index')}
        private[cid] = entry
        public[cid] = dict(kind='rollout', recorded_success=row['success'], recorded_actions=row['steps'])
        trace = d_dir / 'episodes' / source / cid / 'trace.npz'
        if sha(trace) != row['trace_sha256']:
            raise ValueError('D trace changed')
        snapshots(cid, trace, row['success'], 'D practice (frozen subset rule)')
    return private, public


def render(source, arm, public, support, limits, budgets):
    """Exp. 8 initial prompt (pinned b676831f...) adapted section by section to LeWAM.

    Wording is kept from the reference wherever the domain allows. Differences are only
    domain substitutions (task, measurement, tools, budgets) and are listed in
    PROMPT_ALIGNMENT.md. No model source, analysis reports or hints beyond the reference.
    F differs from E only by the appended ADDITIONAL EVIDENCE section.
    """
    b = budgets
    lim = limits
    text = f"""TASK. You are given the weights of a visual robot policy, LeWAM (a ResNet-18 image encoder with group norm maps each 224x224 RGB camera frame to a 192-dimensional latent; a 4-block transformer of width 192 with 4 heads has separate parameters for a state stream (the latents of the current and previous frame) and an action stream (10 future actions), and the streams attend to each other through a fixed mask; the action stream is a flow-matching head that turns Gaussian noise into a chunk of 10 normalized 7-dimensional actions in 8 integration steps; action_out maps the action stream to the 7 action dimensions). Your job is to make it better at the robomimic Square task (pick up a square nut and fit it onto a square peg) by EDITING ITS WEIGHTS DIRECTLY: find out what goes wrong inside the network when it fails at the task and repair that with targeted changes.

HOW IT WILL BE MEASURED. After you finish, your edited model and the unedited model are evaluated in the MuJoCo simulator on new initial states of the task with this fixed protocol: the policy sees only the RGB camera image (current and previous frame); it predicts 10 normalized actions (z-scored per dimension: xyz translation, xyz rotation, gripper of an operational-space controller at 20 Hz), which are unnormalized with the stored mean and standard deviation, clipped to [-1, 1]; the first 2 are executed and the policy predicts again; the flow noise is drawn from a fixed seed per initial state; an episode succeeds when the nut is on the peg within 400 actions. Both models see the same initial states and the same flow-noise seeds. The config, normalization, controller and execution settings are fixed: only weight values can change (same tensor names and shapes). You never see these evaluation states.

WHAT COUNTS. We want edits that come from understanding the network: find out what goes wrong when it fails at the task, identify the components responsible (specific neurons, heads, directions or circuits) and change them in a way you can justify with evidence. Repairing a specific failure mechanism is in scope. Out of scope, and refused by save_edit: every tensor except the action stream and action head (editable: {', '.join(support)}; the encoder, the state stream, the shared conditioning and the state head are frozen), any edit that only multiplies a whole tensor by a constant, and edits beyond these cumulative limits: at most {lim['max_changed_parameters']:,} changed entries, at most {lim['max_abs_delta']} absolute change per entry and at most {lim['max_l2_delta']} L2 norm of all changes together. Global knobs (making every action larger or smaller, or shifting one action dimension regardless of the situation) are not what we are looking for.

WHAT YOU HAVE.
1. A persistent Python kernel (no internet, no GPU): variables survive between your code blocks, like a notebook. Available: PyTorch (CPU), numpy and math; there is no file access. Defined in advance: NAMES (all tensor names), load(name) (a float32 torch tensor: your current edit if there is one, else the original), load_original(name), save_edit(name, tensor), drop_edit(name), edited() and read_result(path) (loads a saved .npz result of the forward-pass tool as a dict of arrays). Gradients are disabled. To run code, reply with exactly one block that starts with ```python and nothing else; if its last line is an expression, its value is shown. One execution may take up to {b['cell_seconds']} seconds and {b['kernel_memory_gib']} GB; output is cut at 10,000 characters. You may run code up to {b['kernel_cells']} times. If an execution exceeds the time or memory limit, the kernel and the session stop.
2. Practice initial states (none of them is in the evaluation), listed under PRACTICE below with the unedited policy's recorded outcome from one earlier episode each. The rollout IDs are initial states; the snapshot IDs are saved decision points (replans) of those recorded episodes.
3. A forward-pass tool with a budget of {b['episode_units']} episode units and {b['snapshot_units']} snapshot units in total. Reply with exactly one block that starts with ```forward and contains JSON. Running one model on one item costs one unit; "both" costs two.
 (a) ROLLOUT: complete simulated episodes with the evaluation's protocol from practice initial states:
 {{"kind": "rollout", "model": "original", "edited" or "both", "case_ids": ["<rollout id>", ...]}}
 "original" runs the unedited weights, "edited" your current edits, and "both" runs both from the same states with the same flow-noise seed and reports, for every case, the success and number of actions of each model and the paired count of cases that went from failure to success and back. Each rollout also returns descriptive simulator measurements (stage of the task, grasp and nut-peg geometry at a few steps) and saves the full trace (simulator states, executed actions, RGB frames, encoder latents, flow noise, predicted chunks, replan steps) as an .npz file whose path is given for read_result.
 (b) SNAPSHOT: one prediction at a saved decision point:
 {{"kind": "snapshot", "model": "original", "edited" or "both", "case_ids": ["<snapshot id>", ...], "capture_attention": true or false}}
 The model reads the saved RGB history with the saved flow noise and predicts its action chunk; the latents, noise, chunk, RGB history and the action-stream activations (block outputs and the inputs and outputs of out_action and of the last action-MLP layer, at every flow step) are saved as .npz; with "capture_attention" the attention maps of every block and flow step are saved too. A request that fails still counts against the budget. One episode takes up to {b['episode_seconds']} seconds.

HOW TO WORK.
1. Diagnose first. Look at how the policy fails on practice states: the rollout results report success, the number of actions and descriptive measurements; read the saved traces of failing episodes. Go after the largest failure category you can explain.
2. Localize causally. That a component is more active in successful episodes is not enough. Before relying on a component, show that changing it changes the behaviour you predicted, and try several strengths to see a dose-response.
3. Measure with enough power. A success rate over n episodes has a standard error of about 50/sqrt(n) percentage points: about 12.5 points at 16 episodes. Compare original and edited weights on the SAME initial states: a rollout with "model": "both" does this with the same flow-noise seeds and reports the paired outcomes; do not compare with a success rate measured on other states. Keep an edit only if its gain is clearly larger than its uncertainty on states that were not used to choose it. A change in the predicted actions does not by itself mean more successes: judge edits by task success.
4. Plan your forward passes (see the budget above): {b['reserved_units']} episode units are kept for the paired check of your final edit, so a single-model rollout that would leave fewer is refused.
5. Work efficiently: state the hypothesis of each code block in its first comment line; work through the model in parts; load things once into kernel variables; print compact summaries, never whole arrays.

RULES. Not allowed: (a) gradient descent or any other training: no backward passes, autograd or optimizers, and no iterative fitting of weights to a loss; (b) running the model other than through the forward-pass tool: do not implement or simulate the network's computation on any input in the kernel; (c) internet access or search (there is none). Allowed: any analysis of the weights and of forward-pass results, any use of the practice states, and any direct edit of the weights that you compute and that is in scope.

HOW THE SESSION RUNS. Each reply is one turn; there are at most {b['max_api_calls']} turns, and the last one is announced as the FINAL TURN. Replying without a code block ends the session: your current edit (or the unedited weights if you have none) is submitted, and you say what you changed, the evidence for it and why you expect it to help. An edit is accepted only if this exact edit has been run with "model": "both" on at least {b['min_validation_cases']} different practice rollout states.

PRACTICE
{json.dumps(public, sort_keys=True, separators=(',', ':'))}
"""
    blocks = evidence_blocks(arm)
    if blocks:
        text += ('\nADDITIONAL EVIDENCE. Reports of earlier causal experiments on this policy and a related one, run on '
                 'practice states before this session (figures are not attached):\n')
        for ident, origin, body in blocks:
            text += f'\n===== {ident} ({origin}) =====\n{body}'
    return text, blocks


def main(d_dir, setup):
    d_dir, setup = Path(d_dir), Path(setup)
    done = json.loads((d_dir / 'completion.json').read_text())
    if done['status'] != 'complete_d_baselines' or not all(v['complete'] for v in done['practice_subset'].values()):
        raise ValueError('D baselines incomplete or subset rule cannot be satisfied')
    protocol = json.loads((HERE / 'CORE_PROTOCOL.json').read_text())
    support, limits = protocol['support']['tensors'], protocol['support']['limits']
    per = protocol['pilot_P2']['per_session']
    budgets = dict(max_api_calls=per['max_api_calls'], kernel_cells=per['kernel_cells'], cell_seconds=per['cell_seconds'],
                   kernel_memory_gib=per['kernel_memory_gib'], snapshot_units=per['snapshot_policy_units'],
                   episode_units=per['native_episode_policy_units'], episode_seconds=per['episode_seconds'],
                   min_validation_cases=4, reserved_units=8)
    setup.mkdir(parents=True, exist_ok=False)
    sessions = {}
    for source in ('original', 'rich'):
        private, public = catalogs(source, d_dir, done['practice_subset'])
        (setup / f'{source}_catalog_private.json').write_text(json.dumps(private, indent=1, sort_keys=True))
        (setup / f'{source}_catalog_public.json').write_text(json.dumps(public, indent=1, sort_keys=True))
        for arm in ('E', 'F'):
            text, blocks = render(source, arm, public, support, limits, budgets)
            size = len(text.encode())
            if size > INITIAL_CAP:
                raise ValueError(f'{source}_{arm} prompt {size} bytes exceeds {INITIAL_CAP}')
            path = setup / f'{source}_{arm}_prompt.txt'
            path.write_text(text)
            audit = dict(session=f'{source}_{arm}', prompt_bytes=size, prompt_sha256=sha(path),
                         evidence_ids=[b[0] for b in blocks], evidence_origins=[b[1] for b in blocks],
                         evidence_sha256={b[0]: hashlib.sha256(b[2].encode()).hexdigest() for b in blocks},
                         practice_ids=sorted(public), excluded=['H outcomes', 'C/V/T outcomes', 'prior Astra outputs',
                         'diagnosis-audit summaries', 'old final-test material'],
                         not_given_to_either_arm=['model source code', 'descriptive analysis reports of the '
                             'discovery episodes (failure taxonomy, phase/speed audits)', 'failure categories in the catalog'],
                         reference_prompt='Exp. 8 p50c turn 1, sha256 b676831f...; see PROMPT_ALIGNMENT.md')
            (setup / f'{source}_{arm}_access_audit.json').write_text(json.dumps(audit, indent=1))
            sessions[f'{source}_{arm}'] = dict(source=source, arm=arm, prompt=str(path), prompt_sha256=audit['prompt_sha256'],
                prompt_bytes=size, catalog=str(setup / f'{source}_catalog_private.json'),
                catalog_sha256=sha(setup / f'{source}_catalog_private.json'),
                checkpoint=str(CHECKPOINTS[source]), checkpoint_sha256=sha(CHECKPOINTS[source]))
    e_ids = {s: json.loads((setup / f'{s}_E_access_audit.json').read_text())['evidence_ids'] for s in ('original', 'rich')}
    f_ids = {s: json.loads((setup / f'{s}_F_access_audit.json').read_text())['evidence_ids'] for s in ('original', 'rich')}
    for s in e_ids:
        extra = [i for i in f_ids[s] if i not in e_ids[s]]
        if f_ids[s][:len(e_ids[s])] != e_ids[s] or not all(i.startswith('causal_') for i in extra) or len(extra) != 4:
            raise ValueError('E must be a prefix subset of F and F may add only the four causal tables')
    summary = dict(status='prepared', d_baselines=str(d_dir), d_completion_sha256=sha(d_dir / 'completion.json'),
                   practice_subset=done['practice_subset'], sessions=sessions, budgets=budgets, support=support,
                   limits=limits, config=str(CONFIG), config_sha256=sha(CONFIG), dataset=str(DATASET),
                   dataset_sha256=sha(DATASET))
    (setup / 'SETUP.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps({k: dict(bytes=v['prompt_bytes'], sha=v['prompt_sha256'][:12]) for k, v in sessions.items()}))
    return summary


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
