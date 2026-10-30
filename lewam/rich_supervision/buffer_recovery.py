"""Strict inventory and single-use execution helpers for the 104-case recovery."""
import json
from pathlib import Path
from .provenance import file_sha256

EXPECTED = {'original_rich': list(range(40, 48)), 'history_ordinary': list(range(48)), 'history_rich': list(range(48))}


def validate_inventory(contract, original):
    original = Path(original)
    if contract['new_case_indices'] != EXPECTED or contract['maximum_new_attempts'] != 104:
        raise ValueError('Recovery scope must be exactly the 104 authorized cases')
    for relative, sha in contract['preserved_files'].items():
        if file_sha256(original / relative) != sha:
            raise ValueError('Preserved evidence changed: ' + relative)
    for arm, indices in EXPECTED.items():
        for index in indices:
            case = original / 'evaluate' / arm / f'case_{index:03d}'
            if (case / 'outcome.json').exists():
                raise ValueError('Completed case cannot be retried')
            if case.exists() and (arm, index) != ('original_rich', 40):
                raise ValueError('Unexpected partial attempt; stop instead of retrying')
    return True


def run_selected(indices, cases, output, evaluate, write_receipt):
    """Create exclusive arm/case paths; a failed callback stops all dependents."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    outcomes = []
    for index in indices:
        target = output / f'case_{index:03d}'
        if target.exists(): raise FileExistsError('Attempt directory already exists')
        write_receipt(output / f'attempt_{index:03d}.json', dict(case_index=index, case=cases[index],
            prior_attempt='projector_buffer_execution_v1/evaluate/original_rich/case_040' if output.name == 'original_rich' and index == 40 else None))
        outcomes.append(evaluate(index, cases[index], target))
    return outcomes
