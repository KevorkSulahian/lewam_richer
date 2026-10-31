"""Verify and combine 88 preserved plus 104 recovery outcomes; never replay a case."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.buffer_recovery import validate_inventory
from scripts.rich.research_program import write_new
from scripts.rich.report_history_pilot import grouped_comparison, LABELS
from scripts.rich.execute_projector_buffer_diagnostic import validate_change
BASE = ROOT / 'experiments/rich_supervision/research_v2'
OLD = ROOT.parent / 'artifacts/research_v2/projector_buffer_execution_v1'
RUN = ROOT.parent / 'artifacts/research_v2/projector_buffer_recovery_v1'
PARENT = ROOT.parent / 'artifacts/research_v2/history_pilot_execution_v1'
SUPERVISOR = ROOT.parent / 'artifacts/research_v2/buffer_recovery_supervisor_v1'


def main():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)
    contract_path = BASE / 'PROJECTOR_BUFFER_RECOVERY_CONTRACT.json'
    r = json.loads(contract_path.read_text()); identity = file_sha256(contract_path)
    completion = json.loads((RUN / 'completion.json').read_text())
    assert completion['status'] == 'complete' and completion['contract_sha256'] == identity
    assert [v['arm'] for v in completion['completed']] == r['arm_order'] and completion['new_attempts'] == 104
    exit_receipt = json.loads((SUPERVISOR / 'recovery_exit.json').read_text())
    assert exit_receipt['service_result'] == 'success' and exit_receipt['exit_status'] == '0'
    assert exit_receipt['invocation_id'] == json.loads((RUN / 'authorization.json').read_text())['invocation_id']
    validate_inventory(r, OLD)
    for name, sha in r['source_hashes'].items(): assert file_sha256(ROOT / name) == sha
    parent_contract = ROOT / r['parent_contract_path']
    assert file_sha256(parent_contract) == r['parent_contract_sha256']
    c = json.loads(parent_contract.read_text()); arms = c['arms']
    source_path = ROOT.parent / 'artifacts/research_v2/information_cache_inputs_v1/lewam_best.pt'
    assert file_sha256(source_path) == c['assets']['lewam_best.pt']
    source = torch.load(source_path, map_location='cpu', weights_only=True)
    episodes = list(dict.fromkeys(v['episode_id'] for v in c['evaluation']['cases']))
    noises = sorted({v['flow_seed'] for v in c['evaluation']['cases']})
    def matrix(rows):
        assert [v['case'] for v in rows] == c['evaluation']['cases']
        result = np.empty((len(episodes), len(noises)))
        for row in rows: result[episodes.index(row['case']['episode_id']), noises.index(row['case']['flow_seed'])] = row['success']
        return result
    prior_audit = json.loads((PARENT / 'independent_validation.json').read_text())
    original = {}; restored = {}; joined = {}; origins = {}; files = {}; frame_count = 0
    for arm in ['frozen'] + arms:
        p = PARENT / 'evaluate' / arm / 'summary.json'
        assert file_sha256(p) == c['intervention']['original_summary_hashes'][arm]
        original[arm] = matrix(json.loads(p.read_text())['outcomes'])
    for arm in arms:
        p = PARENT / 'fit' / arm / 'latest.pt'; derived_path = OLD / 'derived' / arm / 'checkpoint.pt'
        assert file_sha256(p) == c['intervention']['parent_checkpoint_hashes'][arm]
        assert file_sha256(derived_path) == r['checkpoint_hashes'][arm]
        parent = torch.load(p, map_location='cpu', weights_only=False)
        derived = torch.load(derived_path, map_location='cpu', weights_only=False)
        validate_change(parent['model'], derived['model'], source)
        del parent, derived
        new_indices = r['new_case_indices'].get(arm, [])
        if new_indices:
            summary_path = RUN / 'evaluate' / arm / 'summary.json'
            new_summary = json.loads(summary_path.read_text())
            receipt = next(v for v in completion['completed'] if v['arm'] == arm)
            assert file_sha256(summary_path) == receipt['summary_sha256']
            assert new_summary['case_indices'] == new_indices and new_summary['contract_sha256'] == identity
            assert new_summary['checkpoint_sha256'] == r['checkpoint_hashes'][arm]
            assert [v['case'] for v in new_summary['outcomes']] == [c['evaluation']['cases'][i] for i in new_indices]
        joined[arm] = []; origins[arm] = []
        for index, case in enumerate(c['evaluation']['cases']):
            root = RUN if index in new_indices else OLD
            directory = root / 'evaluate' / arm / f'case_{index:03d}'
            outcome = json.loads((directory / 'outcome.json').read_text())
            assert outcome['case'] == case and json.loads((directory / 'intent.json').read_text()) == case
            assert type(outcome['success']) is bool and 1 <= outcome['steps'] <= case['horizon']
            if not outcome['success']: assert outcome['steps'] == case['horizon']
            if index in new_indices: assert outcome == new_summary['outcomes'][new_indices.index(index)]
            prior_trace = PARENT / 'evaluate' / arm / f'case_{index:03d}' / 'trace.npz'
            assert file_sha256(prior_trace) == prior_audit['files'][str(prior_trace.relative_to(PARENT))]
            with np.load(directory / 'trace.npz') as trace, np.load(prior_trace) as prior:
                assert trace['actions'].shape == (outcome['steps'], 7) and trace['states'].shape == (outcome['steps'], 45)
                assert all(np.isfinite(trace[k]).all() for k in ('actions','states','final_state'))
                assert np.abs(trace['actions']).max() <= 1
                np.testing.assert_array_equal(trace['states'][0], prior['states'][0])
            probe = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames','-of','json',str(directory/'video.mp4')], check=True, text=True, capture_output=True)
            v = json.loads(probe.stdout)['streams'][0]
            assert v['width'] == v['height'] == 224 and int(v['nb_frames']) == outcome['steps']+1
            frame_count += int(v['nb_frames'])
            for path in directory.iterdir(): files[str(path.relative_to(ROOT.parent))] = file_sha256(path)
            joined[arm].append(outcome); origins[arm].append(dict(case_index=index, directory=str(directory.relative_to(ROOT.parent))))
        restored[arm] = matrix(joined[arm])
    assert sum(len(v) for v in r['new_case_indices'].values()) == 104
    effects = {a: grouped_comparison(restored[a], original[a]) for a in arms}
    rich = {a: grouped_comparison(restored[a+'_rich'], restored[a+'_ordinary']) for a in ['original','history']}
    frozen = {a: grouped_comparison(restored[a], original['frozen']) for a in arms}
    counts = {a: dict(prior_successes=int(original[a].sum()), restored_successes=int(restored[a].sum()), total=48) for a in arms}
    out = BASE / 'projector_buffer_recovery_results'; out.mkdir(exist_ok=False)
    write_new(out / 'summary.json', dict(status='complete_combined_diagnostic', arms=counts,
        restoration_effects=effects, restored_rich_minus_ordinary=rich, restored_minus_frozen=frozen,
        contract_sha256=identity, preserved_completed_cases=88, recovery_completed_cases=104, unique_completed_cases=192,
        explicit_interrupted_case_retries=1, frozen_successes=43, origins=origins, files=files,
        validation=dict(changed_keys_reverified=True, original_summaries_unchanged=True, exact_initial_states=192,
            completed_videos_verified=192, video_frames=frame_count, supervisor_clean_exit=True),
        limitations=['One adaptation seed; reused development starts; not fresh confirmation',
            'Original-rich case040 retried once after interruption, not because of an observed outcome',
            'Recorded success verified, not independently rescored; not every video frame visually inspected'],paid_jobs=0,optimizer_updates=0))
    for arm in arms: write_new(out / f'{arm}_combined.json', dict(arm=arm,outcomes=joined[arm],origins=origins[arm],checkpoint_sha256=r['checkpoint_hashes'][arm]))
    for name in ['authorization.json','completion.json','status.json']: shutil.copy2(RUN/name,out/name)
    for name in ['synthetic_launch.json','synthetic_started.json','synthetic_complete.json','synthetic_exit.json','recovery_launch.json','recovery_launch_result.json','recovery_exit.json']:shutil.copy2(SUPERVISOR/name,out/name)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(14,5),layout='constrained'); y=np.arange(4)
    a.barh(y-.16,[100*original[x].mean() for x in arms],height=.3,color='#647184',label='Adapted buffers (prior)')
    a.barh(y+.16,[100*restored[x].mean() for x in arms],height=.3,color='#2867a8',label='Source buffers restored')
    for i,arm in enumerate(arms):
        for offset,m in [(-.16,original[arm]),(.16,restored[arm])]:a.text(100*m.mean()+1,i+offset,f'{int(m.sum())}/48',va='center')
        e=effects[arm];x=100*e['difference'];lo,hi=np.array(e['interval'])*100
        b.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',color='#2867a8',capsize=4)
        b.annotate(f'{x:+.1f} pp',(x,i),xytext=(0,12),textcoords='offset points',ha='center')
    a.axvline(43/48*100,color='#b77d19',linestyle='--',label='Frozen: 43/48')
    a.set(yticks=y,yticklabels=[LABELS[x] for x in arms],xlim=(0,112),xlabel='Task success (%)',title='Same learned weights; only two buffers restored')
    a.set_xticks([0,25,50,75,100]);a.invert_yaxis();a.legend(loc='lower right',fontsize=8)
    b.axvline(0,color='#647184',linewidth=1);b.set(yticks=y,yticklabels=[LABELS[x] for x in arms],ylim=(-.6,3.6),xlabel='Restored minus prior (percentage points)',title='Paired episode bootstrap: descriptive 95% intervals');b.invert_yaxis()
    fig.suptitle('Completed buffer diagnostic — 24 reused starts × 2 flow seeds; one adaptation seed')
    fig.savefig(out/'buffer_restoration.png',dpi=160);plt.close(fig)
    lines=['# Projector-buffer diagnostic: recovery complete','',
        'All 192 unique declared cases are now complete: 88 preserved outcomes plus 104 recovery outcomes. Original-rich case040 was explicitly retried once after an interruption with no saved outcome; its partial first attempt remains preserved. No completed case was rerun. No training or paid compute was used.','',
        '![Complete paired buffer-restoration results](projector_buffer_recovery_results/buffer_restoration.png)','',
        '| Arm | Prior /48 | Restored /48 | Restored minus prior | Paired 95% interval |','|---|---:|---:|---:|---:|']
    for arm in arms:
        n=counts[arm];e=effects[arm];lo,hi=e['interval']
        lines.append(f"| {LABELS[arm]} | {n['prior_successes']} | {n['restored_successes']} | {100*e['difference']:+.2f} pp | [{100*lo:+.2f}, {100*hi:+.2f}] pp |")
    lines+=['','The unchanged frozen reference remains 43/48. The intervals resample 24 episodes, keeping both flow seeds together, using 10,000 draws and seed 20261029. They are descriptive, conditional on one adaptation seed, and unadjusted for multiple comparisons. Reused development cases and source-pretraining exposure preclude a fresh-confirmation claim.','',
        '## Richer-data comparisons after restoration','','| Architecture | Restored rich minus restored ordinary | Paired 95% interval |','|---|---:|---:|']
    for name,e in rich.items():
        lo,hi=e['interval'];lines.append(f"| {name.title()} | {100*e['difference']:+.2f} pp | [{100*lo:+.2f}, {100*hi:+.2f}] pp |")
    lines+=['','## Execution and independent integrity checks','',
        'The systemd user supervisor passed a synthetic survival/heartbeat/exit-receipt test before launch. The real service recorded a clean exit with a matching invocation identity. The recovery contract authorized exactly 104 additional attempts, local only, with no further retry. All preserved file hashes stayed unchanged, including the interrupted attempt. User-service supervision is not a guarantee of survival through host shutdown or logout.','',
        'All four derived checkpoints were re-compared with their parent and source tensors: exactly the projector running mean and variance differ. All learned parameters, history adapters and other buffers remain unchanged. All five original evaluation-summary hashes match. All 192 completed traces passed shape, finite-value, command-bound and exact initial-state checks; all completed videos passed dimensions and frame-count checks. Success records were verified and aggregated, not independently rescored. Every video frame was not visually reviewed.','',
        '[Exact measurements, paired intervals, provenance map and artifact hashes](projector_buffer_recovery_results/summary.json) · [Recovery completion](projector_buffer_recovery_results/completion.json) · [Supervisor exit receipt](projector_buffer_recovery_results/recovery_exit.json) · [Recovery contract](PROJECTOR_BUFFER_RECOVERY_CONTRACT.json) · [Original interrupted report](PROJECTOR_BUFFER_RESULTS_REPORT.md).','',
        'Large artifacts remain in `artifacts/research_v2/projector_buffer_execution_v1/` and `artifacts/research_v2/projector_buffer_recovery_v1/`. Each combined outcome links to its exact source directory. The partial historical report is retained. Step 1 remains frozen.','',
        'This intervention tests inference-time sensitivity of already adapted models. It does not test freezing statistics during training, because learned weights co-adapted with their normalization. No policy is promoted from this diagnostic alone.']
    (BASE/'PROJECTOR_BUFFER_RECOVERY_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(arms=counts,restoration_effects=effects,restored_rich_minus_ordinary=rich),indent=2))


if __name__ == '__main__':
    main()
