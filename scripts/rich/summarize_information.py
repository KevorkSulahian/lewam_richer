"""Summarize completed local feature probes without fitting or execution."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256, utc_now
from scripts.rich.research_program import write_new


def read(path):
    return json.loads(Path(path).read_text())


def regression_rows(result):
    rows = []
    for feature, report in result['representations'].items():
        row = dict(feature=feature)
        for kind in ('ridge', 'mlp'):
            readout = report['readouts'][kind]
            row[kind] = dict(audit=readout['audit_mean'], mean_baseline=readout['mean_baseline_audit'],
                persistence_baseline=readout.get('persistence_baseline_audit'),
                baseline_minus_probe_interval=readout['paired_mean_baseline_minus_probe_interval'],
                development=readout['development_episode_mse'])
        rows.append(row)
    return rows


def classification_rows(result):
    rows = []
    for feature, report in result['representations'].items():
        row = dict(feature=feature)
        for kind in ('linear', 'mlp'):
            readout = report['readouts'][kind]
            row[kind] = dict(audit=readout['audit'], baseline=readout['fit_prior_baseline_audit'],
                development=readout['development_episode_log_loss'], temperature=readout['temperature'])
        rows.append(row)
    return rows


def markdown(summary):
    lines = ['# Local information diagnostic', '',
        'Measured readouts of the frozen Square source on TRAIN-only adaptation groups. '
        'These are not policy fits, causal findings or task-success improvements.', '',
        f"Windows: {summary['cache']['windows']}; extraction seconds: {summary['cache']['seconds']:.1f}; "
        f"cloud jobs: {summary['cloud_jobs']}; policy updates: {summary['policy_optimizer_updates']}; "
        f"simulator actions: {summary['simulator_actions']}.", '']
    for target in ('geometry', 'corrective_action'):
        lines += [f'## {target}', '', 'Normalized episode MSE; lower is better. Mean and persistence baselines use fit/audit targets only.', '',
                  '| Feature | Ridge | Nonlinear | Mean | Persistence |', '|---|---:|---:|---:|---:|']
        for row in summary['targets'][target]['rows']:
            values = [row['ridge']['audit'], row['mlp']['audit'], row['ridge']['mean_baseline'], row['ridge']['persistence_baseline']]
            lines.append('| '+row['feature']+' | '+' | '.join('—' if v is None else f'{v:.4f}' for v in values)+' |')
        lines.append('')
    lines += ['## task stage', '', 'Audit classification metrics; privileged state is a diagnostic upper reference, not a deployable input.', '',
              '| Feature | Linear accuracy | Linear macro-F1 | Nonlinear accuracy | Nonlinear macro-F1 |',
              '|---|---:|---:|---:|---:|']
    for row in summary['targets']['stage']['rows']:
        lines.append(f"| {row['feature']} | {row['linear']['audit']['accuracy']:.4f} | {row['linear']['audit']['macro_f1']:.4f} | "
                     f"{row['mlp']['audit']['accuracy']:.4f} | {row['mlp']['audit']['macro_f1']:.4f} |")
    lines += ['', 'Readout and calibration selection used development episodes only. Audit episodes were scored after that selection. '
        'Source pretraining exposure and the local ordinary-renderer limitation remain. No matched ordinary/rich policy comparison, '
        'fresh confirmation, Tool Hang replication or next-stage launch follows automatically.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--actions', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cache = read(args.cache_dir/'summary.json')
    if cache['status'] != 'completed_real_feature_cache' or cache['cloud_jobs'] or cache['policy_optimizer_updates'] or cache['simulator_actions']:
        raise ValueError('Invalid cache execution receipt')
    paths = dict(geometry=args.geometry, corrective_action=args.actions, stage=args.stage)
    results = {name: read(path) for name, path in paths.items()}
    for name, result in results.items():
        if result['status'] != 'completed_cached_feature_probes' or result['evidence_kind'] != 'real':
            raise ValueError('Invalid real probe receipt')
        expected = file_sha256(args.cache_dir/(name+'_manifest.json'))
        if result['manifest_sha256'] != expected:
            raise ValueError(f'Probe/cache mismatch: {name}')
    summary = dict(status='completed_local_information_probes', created_at=utc_now(),
        cache=dict(windows=cache['windows'], seconds=cache['seconds'], peak_rss_bytes=cache['peak_rss_bytes']),
        targets={name: dict(manifest_sha256=result['manifest_sha256'],
            rows=classification_rows(result) if name == 'stage' else regression_rows(result)) for name, result in results.items()},
        cloud_jobs=0, policy_optimizer_updates=0, simulator_actions=0, scored_rollouts=0,
        improved_task_success_established=False, automatic_next_stage=False,
        limitations=['all adaptation groups may have source-pretraining exposure',
                     'ordinary images use the local renderer, not historical pixel parity',
                     'readout information does not establish policy utility or causation'])
    write_new(args.output_dir/'summary.json', summary)
    (args.output_dir/'REPORT.md').write_text(markdown(summary))
    print(json.dumps(dict(status=summary['status'], output=str(args.output_dir))))


if __name__ == '__main__':
    main()
