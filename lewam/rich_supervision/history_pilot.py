"""Deterministic complete-pass schedule for the four-arm history pilot."""
import math
import numpy as np

ARMS = ('original_ordinary', 'original_rich', 'history_ordinary', 'history_rich')


def population(inventory, source):
    rows = []
    for item in inventory:
        if item['source'] == source:
            first = item.get('first_start', 0)
            rows.extend((item.get('case_id', item['episode_id']), step)
                        for step in range(first, first+item['starts']))
    if len(rows) != len(set(rows)) or not rows:
        raise ValueError('Nonempty unique source starts required')
    return rows


def epoch_schedule(ordinary_count, corrective_count, batch_size, seed, epoch):
    """One complete pass of each source; corrective batches spread across updates.

    The ordinary rows and optimizer-update count are identical in all arms.
    Rich arms add one corrective microbatch on a fixed subset of these updates.
    Last batches are not duplicated or padded with additional training examples.
    """
    if any(type(x) is not int or x <= 0 for x in (ordinary_count, corrective_count, batch_size)):
        raise ValueError('Positive source counts and batch size required')
    if type(epoch) is not int or epoch < 0 or type(seed) is not int or seed < 0:
        raise ValueError('Nonnegative integer seed and epoch required')
    ordinary = np.random.default_rng(np.random.SeedSequence([seed,epoch,0])).permutation(ordinary_count)
    corrective = np.random.default_rng(np.random.SeedSequence([seed,epoch,1])).permutation(corrective_count)
    n, m = math.ceil(ordinary_count/batch_size), math.ceil(corrective_count/batch_size)
    if m > n:
        raise ValueError('This pilot requires at most one corrective microbatch per ordinary update')
    slots = {j*n//m:j for j in range(m)}
    return [(ordinary[i*batch_size:(i+1)*batch_size].tolist(),
             corrective[slots[i]*batch_size:(slots[i]+1)*batch_size].tolist() if i in slots else [])
            for i in range(n)]
