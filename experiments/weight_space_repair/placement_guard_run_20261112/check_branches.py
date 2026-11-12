"""Recheck the two posthoc handback comparisons from immutable saved traces."""
import json
from pathlib import Path
import numpy as np
from weight_space_repair.causal_branch import assert_prefix

here=Path(__file__).resolve().parent
contract=json.loads((here/'LOCAL_CONTRACT.json').read_text());root=Path(contract['output'])
records=json.loads((here/'branch_comparison.json').read_text())['comparisons']
for record in records:
    i=record['index'];step=record['exact_shared_prefix_actions'];traces=[]
    for arm in ['trigger_only','combined']:
        p=root/f'original_{i:03d}'/arm
        with np.load(p/'trace.npz') as z:traces.append({k:z[k] for k in z.files})
        log=json.loads((p/'teacher.json').read_text())
        assert log[step]==record[f'{arm}_at_stop']
        np.testing.assert_array_equal(traces[-1]['actions'][step],record[f'{arm}_command'])
    assert_prefix(traces[0],traces[1],step)
    np.testing.assert_array_equal(traces[0]['states'][step],traces[1]['states'][step])
    assert not np.array_equal(traces[0]['actions'][step],traces[1]['actions'][step])
print('Both paired switch prefixes, states, commands and diagnostic logs verified.')
