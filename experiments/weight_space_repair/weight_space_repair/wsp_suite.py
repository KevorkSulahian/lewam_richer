"""Prepare all four WSP setups from saved assets. No model/env/LLM execution."""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
import re

from .checkpoints import load_state_dict,sha256_file
from .wsp_controls import blind_plan
from .wsp_io import atomic_json

EDITABLE=re.compile(r"^(?:action_out\.[01]|blocks\.\d+\.(?:qkv_action|out_action|mlp_action\.[03]))\.(?:weight|bias)$")


def build_prompt(label,inventory,context,implementation,reference_text):
    """Experiment8 section structure, LeWAM task/tool substitutions made explicit."""
    prompt=f'''TASK. You are given the weights of a visual robot policy, network {label}. Your job is to make it better at Square nut assembly by EDITING ITS WEIGHTS DIRECTLY: find out what goes wrong inside the network when it fails and repair that with targeted changes.

HOW IT WILL BE MEASURED. After you finish, your edited model and the unedited model are evaluated on separately locked episodes, with the same initial states and flow-noise seeds. Observation preprocessing, action normalization, task success criterion, control frequency, action chunk execution and architecture are fixed: only permitted weight values can change, with the same tensor names and shapes. You never see final evaluation outcomes. Success rate, repaired and regressed cases, preservation of successful behavior and uncertainty clustered by initial state are reported. The final evaluation size is fixed in the execution contract, not chosen using outcomes.

WHAT COUNTS. We want edits that come from understanding the network: identify components responsible for a specific failure (neurons, heads, directions or circuits) and change them in a way justified by evidence. Explain the failure and preserve what already works. A tensor's large activation or ablation effect does not establish responsibility for failure. Read access covers ALL state tensors. The inventory marks the explicitly editable action-path tensors; the encoder and all other tensors remain fixed. Report inability to repair honestly; there is no requirement to invent a fault or an edit. The full weight arrays are accessed numerically through the kernel, not reduced to selected entries.

WHAT YOU HAVE.
1. A persistent CPU Python kernel with torch, numpy and math, no internet and no GPU. NAMES contains all tensor names; load(name) and load_original(name) return copies; save_edit(name,tensor), drop_edit(name) and edited() manage cumulative source-dtype edits. Variables survive between cells. read_result(relative_name) reads saved NPZ arrays below the private forward-result directory. No model object or inference function is available in this kernel. To run code, reply with exactly one fenced python block. Put the hypothesis in its first comment. Kernel resource limits and cumulative patch limits come from the frozen execution contract; all current setup documents are disabled drafts.
2. Practice inputs and saved discovery context, separate from final evaluation. The public case catalog lists available IDs. Native state and geometry may be diagnostic context; deployment input remains RGB only. Source-trajectory outcomes are not automatically outcomes of another network on those images.
3. A separate counted inference service. Reply with one fenced forward block containing JSON: {{"kind":"snapshot" or "rollout","model":"original" or "edited" or "both","case_ids":["catalog ID"],"capture_attention":false}}. A snapshot produces an action chunk at an actual saved replan with the saved flow noise; rollout measures native task completion. For snapshots, capture_attention=true records reconstructed per-head attention from executed Q/K and the effective mask. Both models receive the same RGB/noise and encode images independently. Each model x snapshot counts one snapshot unit; each model x episode counts one rollout unit; both costs two. These units differ from the reference's language-generation batches. Failed dispatches remain counted under our explicit conservative accounting. Budgets are fixed before a run.

HOW TO WORK.
1. Diagnose first. Examine how the policy fails in practice episodes and find a failure category you can explain.
2. Localize causally. Activity differences alone are insufficient. Change the proposed component and check the predicted behavior; test several strengths and matched controls.
3. Measure paired task success on the SAME starts with the same flow-noise schedule. Prediction drift or attention differences alone do not establish repair. Use separate selection and evaluation cases; retain unsuccessful edits and regressions.
4. Plan inference calls before spending the budget. Keep diagnostic snapshots distinct from full episodes. Confirm promising edits on cases not used to choose them.
5. Work through the network in parts; load tensors once, print compact summaries and keep track of hypotheses, candidate edits and measured results. Action weights use PyTorch [output,input] matrix convention. A direction edit in output space and an input-space edit act on different axes.

RULES. No training, backward passes, autograd, optimizers or iterative loss fitting. Do not run, implement or simulate the policy in the numerical kernel; inference runs only through the counted service. No internet. Direct weight analysis and in-scope edits are permitted. Kernel AST/API restrictions and OS isolation are our implementation, not a recovered original harness. The kernel permits imports only from torch, numpy and math. Do not access private operator files or identity keys.

HOW THE SESSION RUNS. Each turn contains exactly one python or forward block, or a final explanation submitting the current valid patch. Final submission is allowed only after the minimum native validation specified by the execution contract; reaching a resource limit is not a successful submission. Say what changed, what evidence supports it and what remains uncertain. No execution is authorized by this draft prompt.

TASK, NATIVE CONTROL AND SAVED EVIDENCE\n{json.dumps(context,sort_keys=True)}

FULL TENSOR INVENTORY (arrays available through load)\n{json.dumps(inventory,sort_keys=True)}

MODEL IMPLEMENTATION\n{implementation}
'''

    # Retain the reference's domain-independent rules verbatim except the practice
    # noun. The full diff records replacements; this is not the original car prompt.
    original_rules=reference_text.split("RULES. ",1)[1].split("\n\nHOW THE SESSION RUNS.",1)[0]
    rules=original_rules.replace("practice problems","practice inputs")
    rules += " Kernel imports are restricted to torch, numpy and math; private operator files are unavailable."
    start=prompt.index("RULES. ");end=prompt.index("\n\nHOW THE SESSION RUNS.",start)
    prompt=prompt[:start]+"RULES. "+rules+prompt[end:]
    return prompt



def prepare(workspace,output):
    workspace=Path(workspace).resolve();repo=workspace/"lewam";assets=workspace/"artifacts/research_v2"
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False,mode=0o700)
    models=dict(original=assets/"preflight_inputs/lewam_best.pt",
                rich=assets/"weight_space_repair_retrain_20261108_v2/lewam_pass5.pt")
    expected=dict(original="9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae",
                  rich="8c48940543f57b38673aefd4a44feb296483ddb8a8c0744c91f425f6fa99d7ad")
    config=assets/"preflight_inputs/lewam_config.json"
    cfg=json.loads(config.read_text())
    evidence_path=assets/"weight_space_repair_llm_ready_20261108_v2/evidence.json"
    if sha256_file(evidence_path)!="0906af416fcaf101b5be64bb6714f8e1e4af9f4f52ff06d3295dc68e2561b968":
        raise ValueError("saved evidence changed")
    evidence=json.loads(evidence_path.read_text())
    reference=assets/"weight_space_repair_large_model_review_20261108_v1/reference_exp8_prompt.txt"
    source_manifest=json.loads((repo/"experiments/weight_space_repair/LARGE_MODEL_SOURCE_MANIFEST.json").read_text())
    if sha256_file(reference)!=source_manifest["sources"]["reference_exp8_prompt.txt"]["sha256"]:
        raise ValueError("reference prompt changed")
    implementation_files=[repo/f"lewam/models/{name}.py" for name in ("lewam","encoders","module")]
    implementation="\n\n".join(f"FILE {p.name}\n{p.read_text()}" for p in implementation_files)
    inventories={};profiles={};labels=dict(X="original",Y="rich")
    for label,identity in labels.items():
        path=models[identity]
        if sha256_file(path)!=expected[identity]:
            raise ValueError("checkpoint identity mismatch")
        state=load_state_dict(path)
        inventory={n:dict(shape=list(t.shape),dtype=str(t.dtype),numel=t.numel(),editable=bool(EDITABLE.fullmatch(n)))
                   for n,t in state.items()}
        inventories[identity]=inventory
        model_evidence=evidence["models"][identity]
        own=[o for o in model_evidence["observations"] if o["trajectory_slot"]==model_evidence["self_trajectory_slot"]]
        outcomes={o["case_index"]:o["trajectory_outcome"] for o in own}
        first_failure=min(case for case,success in outcomes.items() if not success)
        context=dict(task=evidence["task"],execution=evidence["execution"],architecture=evidence["architecture"],
            discovery_case_outcomes=outcomes,discovery_successes=sum(outcomes.values()),
            recorded_failure=[o for o in own if o["case_index"]==first_failure],
            failure_sampling="lowest-index failure, not selected by a diagnostic score",
            limitations=evidence["limitations"],public_catalog="practice_catalog_public.json")
        prompt=build_prompt(label,inventory,context,implementation,reference.read_text())
        (output/f"{label}_repair_prompt.txt").write_text(prompt)
        diff="".join(difflib.unified_diff(reference.read_text().splitlines(True),prompt.splitlines(True),
                                        fromfile="reference_exp8_p50_initial",tofile=f"LeWAM_{label}_draft"))
        (output/f"{label}_prompt.diff").write_text(diff)
        profiles[label]=dict(identity=identity,checkpoint=str(path),checkpoint_sha256=expected[identity],
            editable=[n for n,r in inventory.items() if r["editable"]],inventory=inventory,
            prompt_sha256=sha256_file(output/f"{label}_repair_prompt.txt"))
        del state
    if inventories["original"].keys()!=inventories["rich"].keys():
        raise ValueError("model inventories differ")
    original=assets/"weight_space_repair_discovery_20261108_v1"
    rich=assets/"weight_space_repair_new_rich_discovery_20261108_v1"
    catalog={}
    for i,obs in enumerate(evidence["models"]["original"]["observations"]):
        root=(original,rich)[obs["trajectory_slot"]]
        trace=root/"episodes"/f"{obs['case_index']:03d}"/"trace.npz"
        catalog[f"snapshot_{i:03d}"]=dict(kind="snapshot",partition="practice",trace=str(trace),
            trace_sha256=obs["input_trace_sha256"],step=obs["step"])
    starts=json.loads((original/"initializations.json").read_text())["records"]
    for i,case in enumerate(starts):
        directory=original/"starts"/f"{i:03d}"
        state=directory/"state.npy";xml=directory/"model.xml"
        catalog[f"episode_{i:03d}"]=dict(kind="rollout",partition="practice",case=case,
            state=str(state),xml=str(xml),state_file_sha256=sha256_file(state),xml_file_sha256=sha256_file(xml))
    atomic_json(output/"practice_catalog_private.json",catalog)
    atomic_json(output/"practice_catalog_public.json",{n:dict(kind=r["kind"],partition="practice") for n,r in catalog.items()})
    public,key=blind_plan(list(models),20261109)
    atomic_json(output/"blind_controls_public.json",public)
    atomic_json(output/"blind_controls_private.json",key)
    atomic_json(output/"profiles_private.json",profiles)
    for row in public:
        identity=key[row["label"]]["identity"]
        prompt=build_prompt(row["label"],inventories[identity],
            dict(task=evidence["task"],execution=evidence["execution"],architecture=evidence["architecture"],
                 scope="blinded controlled audit; do not assume every network contains a localized defect",
                 qualification="native behavior and injection ground truth are withheld from the editor; natural baseline limitations may remain"),
            implementation,reference.read_text())
        prompt += ('\nCALIBRATION AUDIT RESPONSE. In the final explanation, distinguish a localized defect, '
            'no specific defect supported, and insufficient evidence. Cite the intervention and native behavior '
            'supporting any claimed defect. Abstention and an unchanged patch are valid. Do not infer an '
            'introduced fault merely because some episodes fail.\n')
        (output/f"{row['label']}_audit_prompt.txt").write_text(prompt)
    controls=dict(bias_shift=dict(parameter="action_out.1.bias",index=[0],amount=.25),
        head_suppression=dict(parameter="blocks.3.out_action.weight",input_columns=[0,cfg["d_model"]//cfg["n_heads"]]),
        qualification="pending future native behavior; these are proposed injected changes, not established defects")
    contract=dict(schema_version=1,status="prepared_disabled",execution_enabled=False,paid_cap_usd=0,
        model="gpt-6-astra",reasoning_effort="max",reference="Experiment8; explicit LeWAM adaptation",
        config=str(config),config_sha256=sha256_file(config),profiles="profiles_private.json",
        draft_proposals_not_authorization=dict(kernel_code_runs=300,cell_timeout_seconds=900,kernel_memory_gib=8,
            max_llm_turns=200,feedback_character_limit=10000,snapshot_policy_predictions=256,
            practice_policy_episodes=64,patch_limits=None,minimum_native_validation_episodes=None,
            direction_strengths=[0,.5,1,2,6],attention_heads_per_model_to_intervene=2,
            calibration_blind_copies_per_source=3,final_evaluation_starts=None,flow_draws=None),
        injected_change_families=controls,
        stages=["synthetic_setup_tests","blind_control_qualification","matched_attention_and_interventions",
                "directional_repair_and_baselines","separate_native_evaluation"],
        required_before_execution=["freeze cumulative patch limits and actual resource/episode budget",
            "bind practice/selection/evaluation catalogs and disjoint initialization receipts",
            "freeze minimum native validation and final submission contract",
            "approve a concrete run scope; setup instruction does not authorize a run"],
        source_hashes={str(p.relative_to(repo)):sha256_file(p) for p in
            [*implementation_files,*sorted(Path(__file__).parent.glob('wsp_*.py')),
             *(Path(__file__).parent/name for name in ('llm_harness.py','checkpoints.py','proposals.py')),
             repo/'experiments/weight_space_repair/harness/codex_config.toml',
             repo/'experiments/weight_space_repair/harness/instructions_neutral.md']},
        reference_prompt_sha256=sha256_file(reference),preparation_activity=dict(llm_calls=0,
            model_predictions=0,simulator_actions=0,optimizer_updates=0,real_checkpoint_edits=0))
    atomic_json(output/"SETUP_CONTRACT.json",contract)
    atomic_json(output/"EXECUTION_TEMPLATE.json",dict(status="draft_disabled",execution_enabled=False,paid_cap_usd=0,
        model="gpt-6-astra",reasoning_effort="max",
        setup_root=str(output),setup_receipt_sha256=None,profile="X",prompt_sha256=profiles["X"]["prompt_sha256"],
        python=str(assets/"native_runtime/bin/python"),codex_home=str(assets/"codex_harness_home"),
        dataset=str(workspace/"artifacts/square/source/demo_v15.hdf5"),
        dataset_sha256="3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596",
        patch_limits=None,minimum_native_validation_episodes=None,max_llm_turns=200,
        kernel_code_runs=300,cell_timeout_seconds=900,kernel_memory_gib=8,feedback_character_limit=10000,
        snapshot_policy_predictions=256,practice_policy_episodes=64,maximum_episode_seconds=90,llm_timeout_seconds=900,
        planning_note="draft proposals, not permission to execute; freeze in a separately named immutable contract"))
    atomic_json(output/"preparation_receipt.json",dict(status="prepared_disabled",profiles=2,
        tensor_read_access="all state tensors; initial edit allowlist narrower",snapshots=sum(r["kind"]=="snapshot" for r in catalog.values()),
        practice_starts=len(starts),blind_copies_planned=len(public),
        files={p.name:sha256_file(p) for p in output.iterdir() if p.is_file()}))
    return contract


def check(output):
    output=Path(output)
    receipt=json.loads((output/"preparation_receipt.json").read_text())
    for name,digest in receipt["files"].items():
        if sha256_file(output/name)!=digest:
            raise ValueError(f"prepared file changed: {name}")
    contract=json.loads((output/"SETUP_CONTRACT.json").read_text())
    if contract["execution_enabled"] is not False:
        raise ValueError("preparation contract must remain disabled")
    repo=Path(__file__).resolve().parents[3]
    for name,digest in contract["source_hashes"].items():
        if sha256_file(repo/name)!=digest:
            raise ValueError(f"prepared source changed: {name}")
    return dict(status="verified_prepared_disabled",preparation=receipt,
                pending_execution=contract["required_before_execution"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare","check"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workspace",type=Path)
    args=parser.parse_args()
    result=prepare(args.workspace,args.output) if args.mode=="prepare" else check(args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in {"source_hashes","preparation"}},indent=2))
