"""Bounded missing-pair recovery and strict FP32 numerical-parity diagnostics."""
import numpy as np

RUN_ID='state-flexibility-recovery-v1'
PRIOR_RUN_ID='state-flexibility-v1'
MISSING=('block_image_only','block_image_state')
REUSED=('frozen_image_only','frozen_image_state')
ATOL=5e-7
RTOL=2e-6


def initial_parity(reference,candidate):
    if set(reference)!=set(candidate) or set(reference)!={'fit','holdout'}:
        raise ValueError('Both fixed evaluation populations are required')
    report={}
    for role in ('fit','holdout'):
        a=np.asarray(reference[role]);b=np.asarray(candidate[role])
        if a.shape!=b.shape or a.shape != (4,128 if role=='fit' else 240) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Numerical parity needs matching finite fixed-draw arrays')
        difference=np.abs(a.astype(float)-b.astype(float))
        report[role]=dict(exact=bool(np.array_equal(a,b)),max_absolute_difference=float(difference.max()),
            mean_absolute_difference=float(difference.mean()),
            within_tolerance=bool(np.allclose(a,b,atol=ATOL,rtol=RTOL)))
    return dict(passed=all(row['within_tolerance'] for row in report.values()),
        atol=ATOL,rtol=RTOL,populations=report,weights_must_still_match_exactly=True)


def validate_approval(record):
    required=dict(run_id=RUN_ID,status='approved',user_explicitly_approved=True,budget_usd=.75,
        cpu_only=True,cpu_cores=8,memory_gib=16,execution_seconds=3600,startup_seconds=600,
        gpu_allowed=False,new_fits=2,reused_fits=2,passes_per_fit=10,retries_allowed=0,
        simulator_actions_allowed=0,recovery_checkpoints_allowed=True,automatic_next_stage=False)
    if any(record.get(k)!=v or type(record.get(k)) is not type(v) for k,v in required.items()):
        raise ValueError('Exact scoped missing-pair CPU recovery approval required')
