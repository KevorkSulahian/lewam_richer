"""Write CORE_PROTOCOL.json (P0 review draft). Reads hashes/tensor scales locally; no API/native calls.

Usage (from lewam/, native runtime for torch):
  PYTHONPATH=experiments/weight_space_repair python experiments/weight_space_repair/paper2_core_20261113/build_core_protocol.py
"""
import json
import math
from pathlib import Path

from weight_space_repair.checkpoints import load_state_dict, sha256_file
from weight_space_repair.wsp_api_bounded import PUBLISHED_RATES_20261113

HERE = Path(__file__).resolve().parent
WSR = HERE.parent
ART = Path('/home/hero/lewam_richer/artifacts')
SOURCES = {
    'original': ART / 'research_v2/preflight_inputs/lewam_best.pt',
    'rich': ART / 'research_v2/weight_space_repair_retrain_20261108_v2/lewam_pass5.pt',
}
INPUTS = {
    'config': ART / 'research_v2/preflight_inputs/lewam_config.json',
    'train_demonstrations': ART / 'square/source/demo_v15.hdf5',
    'partition_registry': WSR / 'three_stage_execution_20261113/PARTITIONS.json',
    'historical_exposure_registry': WSR / 'calibration_preparation_20261110/exposure_registry.json',
    'neutral_instructions': WSR / 'harness/instructions_neutral.md',
    'reference_exp8_prompt': ART / 'research_v2/weight_space_repair_large_model_review_20261108_v1/reference_exp8_prompt.txt',
    'reference_exp4_prompt': ART / 'research_v2/weight_space_repair_large_model_review_20261108_v1/reference_exp4_prompt.txt',
    'budget_table': HERE / 'BUDGET_TABLE.json',
    'bound_validation': HERE / 'bound_validation.json',
}
SUPPORT = [f'blocks.{b}.{m}.{p}' for b in range(4)
           for m in ('qkv_action', 'out_action', 'mlp_action.0', 'mlp_action.3') for p in ('weight', 'bias')]
SUPPORT += ['action_out.0.weight', 'action_out.0.bias', 'action_out.1.weight', 'action_out.1.bias']


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(WSR.parent.parent.parent))
    except ValueError:
        return str(path)


def main():
    sources = {}
    for name, path in SOURCES.items():
        state = load_state_dict(path)
        support_l2 = math.sqrt(sum(float(state[n].double().square().sum()) for n in SUPPORT))
        sources[name] = dict(path=str(path), sha256=sha256_file(path),
            floating_entries=sum(t.numel() for t in state.values() if t.is_floating_point()),
            support_entries=sum(state[n].numel() for n in SUPPORT), support_l2=round(support_l2, 4),
            per_tensor_rms={n: round(float(state[n].double().square().mean().sqrt()), 6) for n in SUPPORT})
    protocol = dict(
        schema='paper2_core_protocol_v1',
        status='review_draft_not_launchable',
        execution_enabled=False,
        authorizes_nothing='No API call, native rollout, training or submission is authorized by this file.',
        supersedes_for_future_wsp='THREE_STAGE_WSP_PLAN_20261113 ordering (not its historical contracts/results)',
        plan='experiments/weight_space_repair/PAPER2_COMPLETION_PLAN_20261113.md',
        question=('Can Astra write persistent weight edits that repair natural Square motor failures without '
                  'unacceptable regressions, and do causal diagnostics (F) help relative to standard evidence (E)?'),
        inputs={k: dict(path=rel(p), sha256=sha256_file(p)) for k, p in INPUTS.items()},
        sources=sources,
        source_caveat='original and rich share ancestry (rich is a five-pass FIT-only continuation); not independent seeds',
        task=dict(environment='robomimic Square (nut-on-peg)', horizon_actions=400, control='direct predict_actions',
                  flow_steps=8, executed_actions_per_replan=2, observation='RGB only at deployment',
                  scope_note='Direct policy behavior only; latent dynamics/planning quality is not evaluated.'),
        arms={
            'A': dict(kind='frozen_source', replicas_per_source=1),
            'B': dict(kind='support_and_per_tensor_norm_matched_random', draws_per_E_F_endpoint=3,
                      generated_from='E/F endpoint support masks and per-tensor delta norms only; never TEST feedback',
                      abstained_endpoint_rule='no nonzero random match for an unchanged endpoint'),
            'C': dict(kind='action_out.1.bias mean-residual calibration', replicas_per_source=3,
                      data='disjoint thirds of ordinary TRAIN demonstration windows (development only)',
                      implementation='weight_space_repair.proposals.mean_residual_bias_proposal'),
            'D': dict(kind='controlled gradient adaptation', replicas_per_source=3,
                      support='identical E/F support (support-matched variant is primary)',
                      loss='native flow-matching action loss on ordinary TRAIN demonstration windows',
                      preservation_anchor='MSE to frozen-source action predictions on a disjoint TRAIN window set, weight 1.0',
                      steps=500, batch=64, optimizer='AdamW, weight_decay 0',
                      learning_rate_candidates=[1e-5, 3e-5, 1e-4],
                      selection='lowest held-out TRAIN-demonstration action loss; no rollout outcomes',
                      access_difference='uses gradients and demonstration targets; E/F do not',
                      status='recipe proposed for review; to be frozen before any D run'),
            'E': dict(kind='Astra weight edits, standard evidence', model='gpt-6-astra', effort='max',
                      evidence='see ACCESS_MATRIX.md column E'),
            'F': dict(kind='Astra weight edits, E evidence + causal diagnostic tables (null results included)',
                      model='gpt-6-astra', effort='max', evidence='see ACCESS_MATRIX.md column F'),
        },
        central_contrast='F vs E (information ablation); F vs A and F vs D per source',
        optional_extensions_not_core=['recovery-informed Astra', 'recovery fine-tuning', 'LP/ridge compilation',
                                      'redesigned helper', 'planning/world-model evaluation', 'physical deployment'],
        support=dict(tensors=SUPPORT, frozen='encoder, state stream, shared/AdaLN, state_out and all buffers',
            limits=dict(max_changed_parameters=65536, max_fraction=0.01, max_abs_delta=5.0, max_l2_delta=53.0),
            justification=('Action-stream support used by every 2026-11-10 API session. Coordinate cap 65,536 kept from '
                           'those sessions (3.7% of the 1,778,119-entry support; binds before the 1% whole-checkpoint '
                           'fraction). |delta|<=5 kept (covers zeroing the earlier +1 injected bias and the ~1.0 '
                           'action_out.0 LayerNorm gain). Cumulative L2 tightened from 500 to 53, i.e. about the L2 norm '
                           'of the entire support in either source, so no candidate can exceed a full support rewrite. '
                           'No 64-coordinate cap. Chosen before any E/F outcome.'),
            whole_tensor_scalar_rescaling='rejected by WeightStore'),
        partitions=dict(
            registry='three_stage_execution_20261113/PARTITIONS.json',
            H=dict(seeds='813113000-813113063', role='closed helper assessment; never editor evidence or training'),
            C=dict(seeds='813113064-813113191', role='reserved for the optional recovery extension; untouched'),
            D=dict(seeds='813113192-813113223', role='editor/adaptation practice',
                   practice_subset_rule=('After one frozen-source baseline rollout per D start and source: per source, '
                                         'the two lowest-index failures and two lowest-index successes. Fixed before E/F.'),
                   status='baseline rollouts not yet run (64 local episodes, needs local native authorization)'),
            V=dict(seeds='813113224-813113239', role='numerical integrity/replay/loading only; outcomes never select or revise'),
            T=dict(seeds='813113240-813113303', role='sealed; too small for the planned precision; enlargement must be frozen before opening'),
            historical_discovery=dict(cases=16, seeds='811108000-811108015',
                role='exposed practice evidence (both sources); never confirmation or training targets'),
            excluded=['H outcomes as editor examples', 'old final-test material', '122 historical case files from fitting']),
        pilot_P2=dict(
            sessions=['original_E', 'original_F', 'rich_E', 'rich_F'], replicas_per_cell=1,
            aggregate_cap_usd=50.0, session_cap_usd=10.0, unallocated_usd=10.0,
            unallocated_rule='never reassigned to a favourable arm; no automatic retry',
            transport='direct OpenAI Responses API via wsp_api_bounded.BoundedResponsesTransport; no subscription, no paid Modal',
            rates=PUBLISHED_RATES_20261113,
            per_session=dict(max_api_calls=12, max_output_tokens_per_call=16000, initial_prompt_byte_cap=80000,
                             feedback_byte_cap=12000, kernel_cells=10, cell_seconds=300, kernel_memory_gib=8,
                             snapshot_policy_units=16, native_episode_policy_units=16,
                             reserved_final_practice_units=4, episode_seconds=180),
            guaranteed_calls_worst_case='3 ordinary + 1 final-only (BUDGET_TABLE.json)',
            final_turn_rule=('When the ledger cannot admit an ordinary call plus the final reserve, the driver sends one '
                             'declared final-only turn asking for the submission; no further calls.'),
            run_all_declared_sessions=True,
            endpoint_classes=['valid_edited', 'valid_unchanged', 'rejected', 'infrastructure_stopped', 'budget_stopped'],
            evidence_partitions=['historical_discovery', 'D practice subset'],
            test_outcomes_opened=False,
            interpretation='feasibility pilot, not the replicated comparison'),
        full_core_P3=dict(status='not authorized; budget unknown until P1/P2 accounting',
            editor_sessions='E/F x original/rich x 3 fresh sessions = 12', fixed_recipe=True,
            pilot_sessions_counted_as_replicas='only if the frozen recipe is byte-identical; otherwise not'),
        confirmation_P4=dict(status='not authorized',
            planning_target_starts_per_source=300, one_flow_seed_per_start=True,
            endpoints_per_source_worst_case=31, episodes_total_at_300=18600,
            rule='freeze n by exact/simulated power before opening any T outcome; never extend after an unfavourable test'),
        stop_behavior=dict(retries=0, ambiguous_charge='retained and locks that session', failed_gate='stops dependents',
                           historical_runs_repeated=False),
        open_decisions=[
            'User authorization of the P2 pilot scope and the existing $50 ceiling for it',
            'Local native authorization for 64 D baseline rollouts (zero paid)',
            'Rendered E/F prompts and their SHA-256 (P1)',
            'Final-only driver integration for wsp_api_bounded (P1)',
            'D recipe and C/B seeds freeze before any D/C/B run',
            'Primary endpoint margins, multiplicity correction and T size (before P4)',
        ],
    )
    out = HERE / 'CORE_PROTOCOL.json'
    out.write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n')
    print(out, {k: (v['sha256'][:12], v['support_entries'], v['support_l2']) for k, v in sources.items()})


if __name__ == '__main__':
    main()
