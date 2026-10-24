"""Pure sampling/fit contracts for the matched RSS continuation experiment."""
import math
import numpy as np
from .transforms import stable_seed

ARMS=('A','B','C','D','ordinary','balanced')
FIT_SEEDS=(0,1,7)
DURATIONS=(2,5,10)
DEVELOPMENT_NOISE=(8107001,8107002)
CONFIRMATION_NOISE=(9107001,9107002)
BASE_BATCH=48
EXTRA_BATCH=16
EVALUATION_DIR='fresh-evaluation-v2'
ENGINEERING_DIR='engineering-v2'


def fit_key(arm,seed,weight=0):
    if arm not in ARMS or seed not in FIT_SEEDS:raise ValueError('Undeclared fit arm/seed')
    if (arm in ('C','D') and weight not in (1,5)) or (arm not in ('C','D') and weight!=0):
        raise ValueError('Invalid preservation coefficient')
    return f'{arm}_s{seed}_w{weight}'


def source_arm(arm):
    if arm not in ARMS:raise ValueError('Unknown arm')
    return 'reset' if arm in ('A','C') else 'progress' if arm in ('B','D','balanced') else 'ordinary'


def anchor_order(count,seed,epoch):
    if count<1 or seed not in FIT_SEEDS or not 0<=epoch<10:raise ValueError('Invalid pass')
    return np.random.default_rng(stable_seed(seed,epoch,'rss-anchor')).permutation(count)


def supplementary_event(position,cases,seed):
    if position<0 or cases<1 or seed not in FIT_SEEDS:raise ValueError('Invalid supplementary stream')
    order=np.random.default_rng(stable_seed(seed,'rss-source-order')).permutation(cases)
    case=int(order[position%cases]);occurrence=position//cases
    u=stable_seed(seed,case,occurrence,'rss-source-window')/(2**63-1)
    return case,float(u),occurrence


def supplementary_count(ordinary_starts,passes=1):
    return math.ceil(ordinary_starts/BASE_BATCH)*EXTRA_BATCH*passes


def human_gate(receipt,manifest_sha):
    if receipt.get('status')!='complete' or receipt.get('completion_gate') is not True or receipt.get('review_count')!=40:
        raise ValueError('Forty real user clip-pair judgments are required')
    if receipt.get('manifest_sha256')!=manifest_sha or not receipt.get('archive_readback'):
        raise ValueError('Human review provenance/readback mismatch')
    return True
