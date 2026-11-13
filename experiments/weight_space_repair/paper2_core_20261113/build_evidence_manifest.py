"""Write EVIDENCE_MANIFEST.json: hashed E/F evidence sources and the E-vs-F access audit (P1).

Read-only over saved files; no API/native calls. Usage (from lewam/):
  python experiments/weight_space_repair/paper2_core_20261113/build_evidence_manifest.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WSR = HERE.parent
ART = Path('/home/hero/lewam_richer/artifacts/research_v2')

# (id, files, arms, description). Paths relative to experiments/weight_space_repair unless absolute.
SOURCES = [
    ('discovery_original', ['DISCOVERY_RESULTS.md', 'discovery_results/summary.json'], 'EF',
     'Original source on 16 exposed discovery starts: outcomes, failure categories (10/16)'),
    ('discovery_rich', ['NEW_RICH_RESULTS.md', 'new_rich_results/summary.json', 'new_rich_results/cases.json'], 'EF',
     'Rich source on the same 16 starts (11/16), paired with original'),
    ('discovery_trajectory_arrays', [ART / 'three_stage_diagnosis_20261110_v1_preparation/catalog.json'], 'EF',
     'Catalog binding exposed practice cases to hashed start states, RGB and per-step arrays served by the forward service'),
    ('descriptive_trajectory_audit', ['evidence_refresh_20261111/REPORT.md', 'evidence_refresh_20261111/results.json',
                                      'evidence_refresh_20261111/phase_results.json'], 'EF',
     'Descriptive first-loss/phase audit of all 32 discovery trajectories (no interventions)'),
    ('saved_failure_separation', ['oracle_bottleneck_20261112/separation.json'], 'EF',
     'Descriptive failure taxonomy from saved trajectories (transport grasp loss / held near peg / no raised grasp)'),
    ('causal_activation_ablation', ['ACTIVATION_DIAGNOSTIC.md'], 'F',
     'Fixed-input zeroing of each action-stream module (12 exposed cases x 3 frames); prediction-level, decoded frames'),
    ('causal_event_local_screen', ['three_stage_20261110/RESULTS.md', 'three_stage_20261110/results.json'], 'F',
     'Event-local gripper +/-1 and coordinate-4 control branches, 16 episodes: 0 repairs / 0 regressions (null)'),
    ('causal_transport_screen', ['transport_causal_20261111/RESULTS.md', 'transport_causal_20261111/results.json'], 'F',
     'XY attenuation with Z control, 120 episodes: not supported (repairs also under the Z control)'),
    ('causal_placement_oracle', ['oracle_bottleneck_20261112/REPORT.md', 'oracle_bottleneck_20261112/results.json'], 'F',
     'Placement oracle/release-only screen, 128 episodes: one original lead, rich regression'),
]
EXCLUDED = [
    ('helper_assessment_H', 'three_stage_execution_20261113/H_REPORT.md', 'H is assessment-only; never editor evidence'),
    ('prior_astra_edit_audit', 'trajectory_audit_20261110/REPORT.md', 'audits an earlier Astra-written edit'),
    ('diagnosis_only_answers', 'three_stage_20261110/DIAGNOSIS_RESULTS.md', 'earlier Astra outputs on injected faults'),
    ('final_test_material', 'qualified_blind_test_20261110', 'old final-test material'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    rows = []
    for ident, files, arms, description in SOURCES:
        entries = []
        for f in files:
            path = Path(f) if Path(f).is_absolute() else WSR / f
            entries.append(dict(path=str(path.relative_to(WSR)) if not Path(f).is_absolute() else str(path),
                                sha256=sha(path), bytes=path.stat().st_size))
        rows.append(dict(id=ident, arms=list(arms), files=entries, description=description,
                         partition='historical exposed (discovery / earlier FIT screens); never confirmation'))
    e = {r['id'] for r in rows if 'E' in r['arms']}
    f = {r['id'] for r in rows if 'F' in r['arms']}
    audit = dict(E_subset_of_F=e <= f, F_only=sorted(f - e),
                 F_only_all_causal=all(i.startswith('causal_') for i in f - e),
                 null_or_negative_results_included=['causal_event_local_screen', 'causal_transport_screen'])
    if not (audit['E_subset_of_F'] and audit['F_only_all_causal']):
        raise SystemExit('access rule violated: F must equal E plus causal tables only')
    manifest = dict(schema='paper2_evidence_manifest_v1', status='review_draft', sources=rows,
        excluded=[dict(id=i, path=p, reason=r) for i, p, r in EXCLUDED], access_audit=audit,
        privileged_simulator_information=('Stage flags and object/gripper geometry appear in descriptive and causal '
                                          'evidence; deployment remains RGB-only. Disclosed to both arms.'),
        selection_rule='All 16 discovery starts for both sources; no case chosen by editor response.',
        pending=['D practice subset (needs 64 local baseline rollouts)',
                 'rendered per-session E/F prompts with byte counts against the 80 KB initial cap'])
    out = HERE / 'EVIDENCE_MANIFEST.json'
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps(audit), sum(len(r['files']) for r in rows), 'files hashed')


if __name__ == '__main__':
    main()
