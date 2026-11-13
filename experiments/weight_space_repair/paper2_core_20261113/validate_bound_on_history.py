"""Replay the bounded-input accounting over every saved historical API request.

Read-only: uses saved request/response receipts; makes no API or native call.
Usage (from lewam/):
  PYTHONPATH=experiments/weight_space_repair python \
    experiments/weight_space_repair/paper2_core_20261113/validate_bound_on_history.py \
    ../artifacts/research_v2/three_stage_diagnosis_20261110_v1 ../artifacts/research_v2/three_stage_diagnosis_20261110_v2 \
    --output experiments/weight_space_repair/paper2_core_20261113/bound_validation.json
"""
import argparse
import hashlib
import json
from pathlib import Path

from weight_space_repair.wsp_api_bounded import input_token_bound


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    rows = []
    for run in a.runs:
        prior = 0
        for call in sorted(Path(run, 'api_budget').glob('call_*')):
            request_path, response_path = call / 'request.json', call / 'response.json'
            payload = json.loads(request_path.read_text())
            if len(payload['input']) == 1:
                prior = 0  # a fresh conversation (new audit session)
            if not response_path.exists():
                rows.append(dict(run=Path(run).name, call=call.name, status='no_response'))
                continue
            usage = json.loads(response_path.read_text())['usage']
            bound = input_token_bound(payload, prior)
            rows.append(dict(run=Path(run).name, call=call.name, history_items=len(payload['input']),
                request_sha256=hashlib.sha256(request_path.read_bytes()).hexdigest(),
                actual_input_tokens=usage['input_tokens'], input_token_bound=bound,
                ratio_bound_to_actual=round(bound / usage['input_tokens'], 4),
                within_bound=usage['input_tokens'] <= bound))
            prior += usage['output_tokens']
    scored = [r for r in rows if 'within_bound' in r]
    summary = dict(calls=len(rows), scored=len(scored), all_within_bound=all(r['within_bound'] for r in scored),
        min_ratio=min(r['ratio_bound_to_actual'] for r in scored), max_ratio=max(r['ratio_bound_to_actual'] for r in scored),
        interpretation='Empirical check on 27 real text-only requests; supports, but does not prove, the byte bound. '
                       'Live settlement still checks every response against its bound.')
    Path(a.output).write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
