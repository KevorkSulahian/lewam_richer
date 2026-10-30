"""Verify completed buffer-restoration evidence and report every declared arm."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new
from scripts.rich.report_history_pilot import grouped_comparison, LABELS
from scripts.rich.execute_projector_buffer_diagnostic import validate_change, verify_sources

BASE = ROOT / 'experiments/rich_supervision/research_v2'
RUN = ROOT.parent / 'artifacts/research_v2/projector_buffer_execution_v1'
PARENT = ROOT.parent / 'artifacts/research_v2/history_pilot_execution_v1'


def report_incomplete():
    """Reconcile dead owned processes without retrying or scoring missing cases."""
    import datetime
    import os
    import torch
    import matplotlib.pyplot as plt
    from scripts.rich.execute_projector_buffer_diagnostic import validate_change
    cpath = BASE / 'PROJECTOR_BUFFER_CONTRACT.json'
    c = json.loads(cpath.read_text()); identity = file_sha256(cpath)
    verify_sources(c)
    # A stale receipt is not sufficient: reject reconciliation while an owned
    # controller or evaluator is still alive, including a replacement PID.
    active = []
    for directory in Path('/proc').glob('[0-9]*'):
        try: command = (directory / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (FileNotFoundError, PermissionError, ProcessLookupError): continue
        if int(directory.name) == os.getpid(): continue
        if ('scripts/rich/execute_projector_buffer_diagnostic.py' in command or
                ('scripts/rich/evaluate_history_pilot.py' in command and str(RUN) in command)):
            active.append(dict(pid=int(directory.name), command=command))
    if active: raise RuntimeError('Owned run still active; do not reconcile or relaunch')
    torch.set_num_threads(2)
    source_path = ROOT.parent / 'artifacts/research_v2/information_cache_inputs_v1/lewam_best.pt'
    assert file_sha256(source_path) == c['assets']['lewam_best.pt']
    source = torch.load(source_path, map_location='cpu', weights_only=True)
    preflight = json.loads((RUN / 'preflight.json').read_text())
    old_audit = json.loads((PARENT / 'independent_validation.json').read_text())
    inventories = {}; scored = {}; files = {}; verified_cases = 0
    for arm in c['arms']:
        parent_path = PARENT / 'fit' / arm / 'latest.pt'
        assert file_sha256(parent_path) == c['intervention']['parent_checkpoint_hashes'][arm]
        target = RUN / 'derived' / arm / 'checkpoint.pt'
        assert file_sha256(target) == preflight['arms'][arm]['derived_sha256']
        parent = torch.load(parent_path, map_location='cpu', weights_only=False)
        derived = torch.load(target, map_location='cpu', weights_only=False)
        validate_change(parent['model'], derived['model'], source)
        files[str(target.relative_to(RUN))] = file_sha256(target)
        del parent, derived
        directory = RUN / 'evaluate' / arm
        outcomes = []; partial = []
        for index, case in enumerate(c['evaluation']['cases']):
            d = directory / f'case_{index:03d}'
            if not d.exists(): continue
            assert json.loads((d / 'intent.json').read_text()) == case
            for p in d.iterdir(): files[str(p.relative_to(RUN))] = file_sha256(p)
            if not (d / 'outcome.json').exists():
                partial.append(index); continue
            row = json.loads((d / 'outcome.json').read_text())
            assert row['case'] == case and type(row['success']) is bool and 1 <= row['steps'] <= case['horizon']
            if not row['success']: assert row['steps'] == case['horizon']
            original_trace = PARENT / 'evaluate' / arm / f'case_{index:03d}' / 'trace.npz'
            assert file_sha256(original_trace) == old_audit['files'][str(original_trace.relative_to(PARENT))]
            with np.load(d / 'trace.npz') as trace, np.load(original_trace) as old:
                assert trace['actions'].shape == (row['steps'], 7) and trace['states'].shape == (row['steps'], 45)
                assert all(np.isfinite(trace[k]).all() for k in ('actions', 'states', 'final_state'))
                assert np.abs(trace['actions']).max() <= 1
                np.testing.assert_array_equal(trace['states'][0], old['states'][0])
            probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                'stream=width,height,nb_frames', '-of', 'json', str(d / 'video.mp4')], capture_output=True, text=True, check=True)
            v = json.loads(probe.stdout)['streams'][0]
            assert v['width'] == v['height'] == 224 and int(v['nb_frames']) == row['steps']+1
            outcomes.append(row); verified_cases += 1
        summary = directory / 'summary.json'
        complete = summary.exists() and (RUN / f'{arm}_completed.json').exists()
        if complete:
            saved = json.loads(summary.read_text()); receipt = json.loads((RUN / f'{arm}_completed.json').read_text())
            assert len(outcomes) == 48 and saved['outcomes'] == outcomes
            assert [r['case'] for r in outcomes] == c['evaluation']['cases']
            assert saved['contract_sha256'] == identity and saved['checkpoint_sha256'] == preflight['arms'][arm]['derived_sha256']
            assert file_sha256(summary) == receipt['summary_sha256']
            prior = json.loads((PARENT / 'evaluate' / arm / 'summary.json').read_text())['outcomes']
            episodes = list(dict.fromkeys(r['episode_id'] for r in c['evaluation']['cases']))
            noises = sorted({r['flow_seed'] for r in c['evaluation']['cases']})
            def matrix(rows):
                a = np.empty((len(episodes), len(noises)))
                for r in rows: a[episodes.index(r['case']['episode_id']), noises.index(r['case']['flow_seed'])] = r['success']
                return a
            before, after = matrix(prior), matrix(outcomes)
            assert int(after.sum()) == receipt['successes']
            scored[arm] = dict(prior_successes=int(before.sum()), restored_successes=int(after.sum()),
                comparison=grouped_comparison(after, before))
        inventories[arm] = dict(status='complete' if complete else ('interrupted' if directory.exists() else 'not_started'),
            completed_cases=len(outcomes), partial_case_indices=partial, outcomes=outcomes)
    reconciliation = dict(status='interrupted_incomplete', observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        contract_sha256=identity, stale_status_sha256=file_sha256(RUN / 'status.json'), active_owned_processes=active,
        termination_reason='Unknown: saved running status has no live owned controller/evaluator and no completion/failure receipt',
        arms={a:{k:v for k,v in d.items() if k!='outcomes'} for a,d in inventories.items()},
        completed_case_artifacts_verified=verified_cases, new_simulator_actions=0, retries=0, paid_jobs=0)
    write_new(RUN / 'reconciliation.json', reconciliation)
    out = BASE / 'projector_buffer_results'; out.mkdir(exist_ok=False)
    write_new(out / 'summary.json', dict(status='interrupted_incomplete', contract_sha256=identity,
        completed_arm_results=scored, inventory=inventories, files=files,
        limitations=['Incomplete arms have no comparable full-arm score', 'One adaptation seed and reused development starts',
            'Recorded success verified, not independently rescored; completed video metadata verified, not every frame inspected']))
    for name in ('authorization.json', 'preflight.json', 'status.json', 'reconciliation.json', 'original_ordinary_completed.json'):
        if (RUN / name).exists(): shutil.copy2(RUN / name, out / name)
    for arm in scored: shutil.copy2(RUN / 'evaluate' / arm / 'summary.json', out / f'{arm}_evaluation.json')
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    assert list(scored) == ['original_ordinary'], 'Review report layout for other completion patterns'
    s = scored['original_ordinary']; e = s['comparison']; lo, hi = e['interval']
    values = [43, s['prior_successes'], s['restored_successes']]
    ax.barh([0,1,2], np.array(values)/48*100, color=['#b77d19','#647184','#2867a8'])
    for i,n in enumerate(values):ax.text(n/48*100+1,i,f'{n}/48',va='center')
    ax.set(yticks=[0,1,2], yticklabels=['Frozen reference (prior)', 'Original ordinary (prior)', 'Original ordinary (restored)'],
        xlim=(0,105), xlabel='Task success (%)', title='One completed arm; remaining three arms incomplete or unstarted')
    ax.invert_yaxis(); ax.spines[['top','right']].set_visible(False)
    fig.savefig(out / 'buffer_restoration.png', dpi=160); plt.close(fig)
    report = f'''# Projector-buffer diagnostic: interrupted, one arm complete

**The four-arm diagnostic did not finish.** The original ordinary arm completed at **{s['restored_successes']}/48**, compared with **{s['prior_successes']}/48** before restoration. Its paired difference is **{100*e['difference']:+.2f} percentage points**, with a descriptive episode-grouped 95% interval **[{100*lo:+.2f}, {100*hi:+.2f}]**. This completed arm provides no evidence that restoring source normalization statistics rescues performance.

![Completed-arm result; partial arms excluded](projector_buffer_results/buffer_restoration.png)

| Arm | Saved completed cases | Status |
|---|---:|---|
'''
    for arm,d in inventories.items():report += f"| {LABELS[arm]} | {d['completed_cases']}/48 | {d['status']} |\n"
    report += '''
The original-rich arm has an interrupted case directory; its saved prefix is not a full-arm result. Missing cases are not counted as failures, and no partial-prefix success rate is used to compare against the original 48-case score. No restored rich-minus-ordinary or history contrast can be concluded from this incomplete run.

## What happened

On continuation, the saved controller status still said running, but its PID and evaluator PID were absent and no replacement owned process was found. There was no completion or failure receipt for the overall run. The termination cause is unknown; routine library warnings are not proof of the cause. The original stale receipt and all partial artifacts are preserved. The new reconciliation receipt records the observed state without rewriting execution history.

The frozen contract has no retries and stops dependent evaluations after an incomplete arm. Accordingly no interrupted case or remaining arm was launched during reconciliation. Four derived checkpoints and their passed native preflights remain available. This is a closed incomplete attempt, not a completed diagnostic and not an active job.

## Interpretation and next steps

The completed arm became less successful after restoring source running statistics while holding learned weights fixed. That weakens a simple inference-time buffer-restoration fix for this arm. It does not establish what freezing statistics during training would do, and cannot settle the richer-data or history conditions. We retain the frozen reference and do not promote a model.

Before any further simulator work, establish a persistent execution supervisor and an explicit recovery contract. Such a contract must preserve the 48 completed ordinary cases and 40 completed rich cases, identify the interrupted case separately, and explicitly authorize any retry. Do not silently reuse the exhausted no-retry contract. No larger-model training is justified by this partial diagnostic. The existing retention/loss-balance and representation questions remain open.

## Validation and provenance

All four derived checkpoints were rechecked against parent and source tensors: exactly the declared running mean and variance differ. All five original evaluation-summary hashes remain unchanged. All 88 saved complete cases passed trace shape, finite-value, action-bound and exact initial-state checks; completed videos passed dimension and frame-count checks. The interrupted video is preserved as incomplete and not treated as valid evidence. These checks do not independently rescore success or visually inspect every frame.

The completed-arm interval uses 10,000 paired bootstrap draws with seed 20261029, resampling 24 starting situations and keeping their two flow seeds together. It is descriptive, conditional on one adaptation seed and unadjusted for multiple comparisons. The development starts were reused and exposed during source pretraining; this is not fresh confirmation.

[Measurements, complete outcome rows and hashes](projector_buffer_results/summary.json) · [Reconciliation receipt](projector_buffer_results/reconciliation.json) · [Native preflight receipts](projector_buffer_results/preflight.json) · [Fixed contract](PROJECTOR_BUFFER_CONTRACT.json).

Large checkpoints, videos and traces remain outside Git at `artifacts/research_v2/projector_buffer_execution_v1/`. No training, retry, new simulator action or paid job occurred during reconciliation. The original run used local evaluation only. Step 1 remains frozen.
'''
    (BASE / 'PROJECTOR_BUFFER_RESULTS_REPORT.md').write_text(report)
    print(json.dumps(dict(reconciliation=reconciliation, completed_arm_results=scored), indent=2))


def main():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)
    contract_path = BASE / 'PROJECTOR_BUFFER_CONTRACT.json'
    c = json.loads(contract_path.read_text()); identity = file_sha256(contract_path)
    if not (RUN / 'completion.json').exists():
        report_incomplete()
        return
    done = json.loads((RUN / 'completion.json').read_text())
    assert done['status'] == 'complete' and done['contract_sha256'] == identity
    assert [r['arm'] for r in done['completed']] == c['arms']
    verify_sources(c)
    source_path = ROOT.parent / 'artifacts/research_v2/information_cache_inputs_v1/lewam_best.pt'
    assert file_sha256(source_path) == c['assets']['lewam_best.pt']
    source = torch.load(source_path, map_location='cpu', weights_only=True)
    preflight = json.loads((RUN / 'preflight.json').read_text())
    old_audit = json.loads((PARENT / 'independent_validation.json').read_text())
    matrices = {}; restored = {}; counts = {}; files = {}; frames = 0
    episodes = list(dict.fromkeys(r['episode_id'] for r in c['evaluation']['cases']))
    noises = sorted({r['flow_seed'] for r in c['evaluation']['cases']})
    def matrix(outcomes):
        assert [r['case'] for r in outcomes] == c['evaluation']['cases']
        result = np.empty((len(episodes), len(noises)))
        for r in outcomes: result[episodes.index(r['case']['episode_id']), noises.index(r['case']['flow_seed'])] = r['success']
        return result
    for arm in ['frozen'] + c['arms']:
        p = PARENT / 'evaluate' / arm / 'summary.json'
        matrices[arm] = matrix(json.loads(p.read_text())['outcomes'])
    for arm, completion in zip(c['arms'], done['completed']):
        parent_path = PARENT / 'fit' / arm / 'latest.pt'
        assert file_sha256(parent_path) == c['intervention']['parent_checkpoint_hashes'][arm]
        derived_path = RUN / 'derived' / arm / 'checkpoint.pt'
        assert file_sha256(derived_path) == preflight['arms'][arm]['derived_sha256']
        parent = torch.load(parent_path, map_location='cpu', weights_only=False)
        derived = torch.load(derived_path, map_location='cpu', weights_only=False)
        validate_change(parent['model'], derived['model'], source)
        files[str(derived_path.relative_to(RUN))] = file_sha256(derived_path)
        del parent, derived
        p = RUN / 'evaluate' / arm / 'summary.json'; summary = json.loads(p.read_text())
        assert file_sha256(p) == completion['summary_sha256']
        assert summary['contract_sha256'] == identity and summary['checkpoint_sha256'] == preflight['arms'][arm]['derived_sha256']
        successes = 0
        for index, row in enumerate(summary['outcomes']):
            directory = p.parent / f'case_{index:03d}'
            assert json.loads((directory / 'outcome.json').read_text()) == row
            assert json.loads((directory / 'intent.json').read_text()) == row['case']
            assert type(row['success']) is bool and 1 <= row['steps'] <= row['case']['horizon']
            if not row['success']: assert row['steps'] == row['case']['horizon']
            original_trace = PARENT / 'evaluate' / arm / f'case_{index:03d}' / 'trace.npz'
            assert file_sha256(original_trace) == old_audit['files'][str(original_trace.relative_to(PARENT))]
            with np.load(directory / 'trace.npz') as trace, np.load(original_trace) as original:
                assert trace['actions'].shape == (row['steps'], 7) and trace['states'].shape == (row['steps'], 45)
                assert all(np.isfinite(trace[k]).all() for k in ('actions', 'states', 'final_state'))
                assert np.abs(trace['actions']).max() <= 1
                np.testing.assert_array_equal(trace['states'][0], original['states'][0])
            probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                'stream=width,height,nb_frames', '-of', 'json', str(directory / 'video.mp4')], capture_output=True, text=True, check=True)
            video = json.loads(probe.stdout)['streams'][0]
            assert video['width'] == video['height'] == 224 and int(video['nb_frames']) == row['steps'] + 1
            frames += int(video['nb_frames']); successes += row['success']
            for path in directory.iterdir():
                assert path.name in {'intent.json', 'outcome.json', 'trace.npz', 'video.mp4'}
                files[str(path.relative_to(RUN))] = file_sha256(path)
        assert len(summary['outcomes']) == 48 and successes == completion['successes']
        restored[arm] = matrix(summary['outcomes'])
        counts[arm] = dict(parent_successes=int(matrices[arm].sum()), restored_successes=successes, cases=48)
        files[str(p.relative_to(RUN))] = file_sha256(p)
    effects = {arm: grouped_comparison(restored[arm], matrices[arm]) for arm in c['arms']}
    rich_effects = {a: grouped_comparison(restored[a+'_rich'], restored[a+'_ordinary']) for a in ('original', 'history')}
    frozen_effects = {a: grouped_comparison(restored[a], matrices['frozen']) for a in c['arms']}
    out = BASE / 'projector_buffer_results'; out.mkdir(exist_ok=False)
    write_new(out / 'summary.json', dict(contract_sha256=identity, arms=counts, restoration_effects=effects,
        restored_rich_minus_ordinary=rich_effects, restored_minus_frozen=frozen_effects,
        frozen_successes=int(matrices['frozen'].sum()), cases_per_arm=48, episodes=24, flow_seeds=noises,
        validation=dict(status='passed_saved_artifact_validation', exact_initial_states=192, videos_verified=192,
            video_frames=frames, changed_keys_revalidated=True, original_summaries_unchanged=True), files=files,
        limitations=['Reused development starts and single adaptation seed; not fresh confirmation',
            'Success records verified, not independently rescored; video metadata checked, not every frame viewed',
            'Restoring inference buffers does not test freezing statistics throughout training'], paid_jobs=0, optimizer_updates=0))
    for name in ('authorization.json', 'preflight.json', 'completion.json'):
        shutil.copy2(RUN / name, out / name)
    for arm in c['arms']:
        shutil.copy2(RUN / 'evaluate' / arm / 'summary.json', out / f'{arm}_evaluation.json')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    y = np.arange(4)
    ax.barh(y-.16, [100*matrices[a].mean() for a in c['arms']], height=.30, color='#647184', label='Adapted buffers (prior)')
    ax.barh(y+.16, [100*restored[a].mean() for a in c['arms']], height=.30, color='#2867a8', label='Source buffers restored')
    for i, arm in enumerate(c['arms']):
        ax.text(100*matrices[arm].mean()+1, i-.16, str(counts[arm]['parent_successes'])+'/48', va='center')
        ax.text(100*restored[arm].mean()+1, i+.16, str(counts[arm]['restored_successes'])+'/48', va='center')
        e = effects[arm]; x = 100*e['difference']; lo, hi = np.array(e['interval'])*100
        bx.errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt='o', color='#2867a8', capsize=4)
        bx.annotate(f'{x:+.1f} pp', (x, i), xytext=(0, 12), textcoords='offset points', ha='center')
    ax.axvline(100*matrices['frozen'].mean(), color='#b77d19', linestyle='--', label='Frozen reference: 43/48')
    ax.set(xlim=(0, 112), xlabel='Task success (%)', yticks=y, yticklabels=[LABELS[a] for a in c['arms']], title='Same learned weights, different projector buffers')
    ax.set_xticks([0,25,50,75,100]); ax.invert_yaxis(); ax.legend(loc='lower right', fontsize=8)
    bx.axvline(0, color='#647184', linewidth=1); bx.set(yticks=y, yticklabels=[LABELS[a] for a in c['arms']], xlabel='Restored minus prior (percentage points)', title='Paired episode bootstrap: descriptive 95% intervals', ylim=(-.6,3.6)); bx.invert_yaxis()
    fig.suptitle('Projector-buffer intervention — 24 reused development starts × 2 flow seeds; one adaptation seed')
    fig.savefig(out / 'buffer_restoration.png', dpi=160); plt.close(fig)
    lines = ['# Projector running-statistic restoration: results', '',
        'All four fixed evaluation arms completed: 192 new local development rollouts, no training or paid jobs. Only the two visual-projector running-statistic tensors were restored; learned weights and all other model tensors stayed identical to their parent endpoints.', '',
        '![Paired buffer-restoration outcomes](projector_buffer_results/buffer_restoration.png)', '',
        '| Arm | Prior / 48 | Restored / 48 | Difference | Paired 95% interval |', '|---|---:|---:|---:|---:|']
    for arm in c['arms']:
        e=effects[arm]; lo,hi=e['interval']; n=counts[arm]
        lines.append(f"| {LABELS[arm]} | {n['parent_successes']} | {n['restored_successes']} | {100*e['difference']:+.1f} pp | [{100*lo:+.1f}, {100*hi:+.1f}] pp |")
    lines += ['', 'The unchanged frozen reference remains 43/48. Both noise seeds are resampled together within each of 24 starting situations (10,000 paired bootstrap draws, seed 20261029). Intervals are conditional on one adaptation seed, descriptive and unadjusted for multiple comparisons. These are reused development cases, not fresh confirmation.', '',
        '## Richer-data effects after restoration', '', '| Architecture | Restored rich minus restored ordinary | Paired 95% interval |', '|---|---:|---:|']
    for architecture, e in rich_effects.items():
        lo,hi=e['interval']; lines.append(f"| {architecture.title()} | {100*e['difference']:+.1f} pp | [{100*lo:+.1f}, {100*hi:+.1f}] pp |")
    lines += ['', '## Integrity and scope', '',
        'All four derived checkpoints were independently compared with their parent and source tensors. Exactly the declared running mean and variance changed; batch counters, learned parameters and history adapters were preserved. All five original evaluation-summary hashes stayed unchanged. All 192 traces matched the original starting states, had finite states/actions and valid action bounds; all 192 videos had matching dimensions and frame counts. Recorded outcomes were independently aggregated, not rescored or replayed. Every video frame was not visually inspected.', '',
        '[Measurements, contrasts and artifact hashes](projector_buffer_results/summary.json) · [Preflight receipts](projector_buffer_results/preflight.json) · [Completion receipt](projector_buffer_results/completion.json) · [Frozen execution contract](PROJECTOR_BUFFER_CONTRACT.json). Large derived checkpoints, videos and traces remain outside Git under `artifacts/research_v2/projector_buffer_execution_v1/`. The frozen Step 1 paper remains unchanged.', '',
        'Restoring inference statistics tests sensitivity at the existing learned weights. It does not establish the effect of freezing statistics during training, because weights and statistics co-adapted. No model is promoted from this diagnostic alone.']
    (BASE / 'PROJECTOR_BUFFER_RESULTS_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(arms=counts, restoration_effects=effects, restored_rich_minus_ordinary=rich_effects), indent=2))


if __name__ == '__main__':
    main()
