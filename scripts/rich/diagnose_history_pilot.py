"""Read-only checkpoint/trajectory diagnosis; never constructs a policy or simulator."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new

RUN = ROOT.parent / 'artifacts/research_v2/history_pilot_execution_v1'
REPORT = ROOT / 'experiments/rich_supervision/research_v2'


def parameter_group(key):
    if key.startswith('encoder.trunk.'): return 'visual trunk'
    if key.startswith('encoder.projector.'): return 'visual projector'
    if key.startswith('encoder.'): return 'other encoder'
    if key.startswith('blocks.'): return 'transformer'
    if key.startswith('action_out.'): return 'action head'
    if key.startswith('state_out.'): return 'state head'
    return 'embeddings and other'


def main():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    torch.set_num_threads(2)
    contract = json.loads((REPORT / 'HISTORY_PILOT_CONTRACT.json').read_text())
    audit = json.loads((RUN / 'independent_validation.json').read_text())
    assert audit['status'] == 'passed_saved_artifact_validation'
    assert audit['contract_sha256'] == file_sha256(REPORT / 'HISTORY_PILOT_CONTRACT.json')
    source_path = ROOT.parent / 'artifacts/research_v2/information_cache_inputs_v1/lewam_best.pt'
    assert file_sha256(source_path) == contract['assets']['lewam_best.pt']
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    sources = {str(source_path.relative_to(ROOT.parent)): file_sha256(source_path)}
    drift = {}; rows = {}; paired = {}
    arms = ['frozen'] + contract['arms']
    for arm in contract['arms']:
        path = RUN / 'fit' / arm / 'latest.pt'
        digest = file_sha256(path)
        assert digest == audit['files'][str(path.relative_to(RUN))]
        sources[str(path.relative_to(ROOT.parent))] = digest
        saved = torch.load(path, map_location='cpu', weights_only=False)
        native = {k.removeprefix('native.'): v for k, v in saved['model'].items() if k.startswith('native.')}
        assert native.keys() == source.keys()
        groups = {}; buffers = {}
        for key, before in source.items():
            after = native[key]
            assert before.shape == after.shape and torch.isfinite(after).all()
            if key == 'attends':
                assert torch.equal(before, after)
                continue
            if any(x in key for x in ('running_mean', 'running_var', 'num_batches_tracked')):
                a, b = before.double(), after.double()
                buffers[key] = dict(source_norm=float(a.norm()), delta_norm=float((b-a).norm()),
                    relative_l2=float((b-a).norm()/a.norm()) if a.norm() else None,
                    source_min=float(a.min()), source_max=float(a.max()), final_min=float(b.min()), final_max=float(b.max()))
                continue
            a, b = before.double(), after.double()
            g = groups.setdefault(parameter_group(key), dict(source_squared=0., delta_squared=0., elements=0, tensors=0))
            g['source_squared'] += float(a.square().sum()); g['delta_squared'] += float((b-a).square().sum())
            g['elements'] += a.numel(); g['tensors'] += 1
        for g in groups.values():
            g['relative_l2'] = (g['delta_squared']/g['source_squared'])**.5 if g['source_squared'] else None
            g['rms_delta'] = (g['delta_squared']/g['elements'])**.5
        drift[arm] = dict(parameters=groups, buffers=buffers)
        del saved, native
    for arm in arms:
        path = RUN / 'evaluate' / arm / 'summary.json'
        assert file_sha256(path) == audit['files'][str(path.relative_to(RUN))]
        sources[str(path.relative_to(ROOT.parent))] = file_sha256(path)
        outcomes = json.loads(path.read_text())['outcomes']
        assert [r['case'] for r in outcomes] == contract['evaluation']['cases']
        rows[arm] = []
        for index, outcome in enumerate(outcomes):
            p = path.parent / f'case_{index:03d}' / 'trace.npz'
            digest = file_sha256(p)
            assert digest == audit['files'][str(p.relative_to(RUN))]
            sources[str(p.relative_to(ROOT.parent))] = digest
            with np.load(p) as trace:
                a = trace['actions']; assert len(a) == outcome['steps']
                # Recorded commands only; saturation is not evidence of clipping before execution.
                rows[arm].append(dict(episode=outcome['case']['episode_id'], flow_seed=outcome['case']['flow_seed'],
                    success=outcome['success'], steps=outcome['steps'],
                    xyz_saturation_fraction=float(np.mean(np.abs(a[:, :3]) >= .999)),
                    xyz_mean_step_change=float(np.mean(np.abs(np.diff(a[:, :3], axis=0))))))
    for arm in contract['arms']:
        f = np.array([r['success'] for r in rows['frozen']]); a = np.array([r['success'] for r in rows[arm]])
        paired[arm] = dict(retained=int((f&a).sum()), lost=int((f&~a).sum()), gained=int((~f&a).sum()), both_failed=int((~f&~a).sum()))
    out = REPORT / 'history_pilot_diagnosis'; out.mkdir(exist_ok=False)
    stats = {arm: dict(successful_steps_median=float(np.median([r['steps'] for r in rs if r['success']])),
        xyz_saturation_mean=float(np.mean([r['xyz_saturation_fraction'] for r in rs])),
        xyz_step_change_mean=float(np.mean([r['xyz_mean_step_change'] for r in rs]))) for arm, rs in rows.items()}
    write_new(out / 'diagnosis.json', dict(drift=drift, paired_vs_frozen=paired, trajectory_summary=stats,
        trajectory_rows=rows, sources=sources, training_statistics=audit['fit_statistics'],
        scope='Saved artifacts only; reused development cases; no causal intervention',
        new_policy_updates=0, new_simulator_actions=0, new_scored_rollouts=0, paid_jobs=0))
    labels = ['Frozen', 'Original ordinary', 'Original rich', 'History ordinary', 'History rich']
    colors = ['#647184', '#b77d19', '#2867a8', '#b77d19', '#2867a8']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for i, arm in enumerate(contract['arms'], 1):
        ps = audit['fit_statistics'][arm]['passes']
        axes[0].plot(range(1, 11), [p['ordinary'] for p in ps], color=colors[i],
            linestyle='--' if arm.startswith('history') else '-', label=labels[i])
    axes[0].set(xlabel='Completed training pass', ylabel='Ordinary native training objective', title='Training objective falls in every arm', xticks=range(1, 11))
    axes[0].legend(fontsize=9)
    groups = list(drift[contract['arms'][0]]['parameters'])
    for i, arm in enumerate(contract['arms']):
        axes[1].barh(np.arange(len(groups)) + (i-1.5)*.19,
            [100*drift[arm]['parameters'][g]['relative_l2'] for g in groups], height=.18,
            color=colors[i+1], hatch='//' if arm.startswith('history') else None)
    axes[1].set_yticks(range(len(groups)), groups)
    axes[1].set(xlabel='Weight change / source weight norm (%)', title='Source-to-final parameter drift')
    fig.suptitle('Saved-checkpoint diagnostics — one adaptation seed; drift does not establish causality')
    fig.savefig(out / 'training_and_drift.png', dpi=160); plt.close(fig)
    episodes = list(dict.fromkeys(r['episode'] for r in rows['frozen']))
    matrix = np.array([[sum(r['success'] for r in rows[a] if r['episode']==ep) for ep in episodes] for a in arms])
    fig, ax = plt.subplots(figsize=(14, 4), layout='constrained')
    cmap = ListedColormap(['#f2eee5', '#b7cde4', '#2867a8'])
    ax.imshow(matrix, cmap=cmap, norm=BoundaryNorm([-.5,.5,1.5,2.5], 3), aspect='auto')
    for i in range(5):
        for j in range(24): ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]==2 else '#222222')
    ax.set_yticks(range(5), labels); ax.set_xticks(range(24), [e.removeprefix('demo_') for e in episodes], rotation=45)
    ax.set(xlabel='Development demonstration ID (two fixed flow seeds per start)', title='Recorded successes per starting situation: 0, 1 or 2 — no new scoring')
    fig.savefig(out / 'paired_outcomes.png', dpi=160); plt.close(fig)
    print(json.dumps(dict(drift=drift, paired=paired, trajectory_summary=stats), indent=2))


if __name__ == '__main__':
    main()
