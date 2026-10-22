"""Frozen candidate registry for validation checkpoint and feedback comparisons."""
from pathlib import Path
RUN_ID='square-score-20261023-v1'
SOURCE_RUN_ID='square-from-scratch-20261022-v1'
SEEDS=(70007,170007)
ARMS=('vanilla','location')

def output_root(storage):return Path(storage)/'results/rich_supervision/modal'/RUN_ID

def cases():
    return [dict(case_id=f'{arm}_p{number}_e{execute}_s{seed}',arm=arm,pass_number=number,execute=execute,flow_seed=seed)
            for number,execute in ((60,5),(90,5),(120,2),(120,1)) for seed in SEEDS for arm in ARMS]

def case_by_id(case_id):
    found=[row for row in cases() if row['case_id']==case_id]
    if len(found)!=1:raise ValueError('Undeclared validation candidate')
    return found[0]

def candidate_key(case):return f"{case['arm']}_p{case['pass_number']}_e{case['execute']}"

def checkpoint_key(case):return f"{case['arm']}_p{case['pass_number']}"
