"""Fixed improvement-study registry and conservative state interpolation."""
import json
from pathlib import Path
from .matched import CHECKPOINTS, checkpoint_spec
from .provenance import file_sha256

RUN_ID = 'improve-three-20261020-v1'
BLENDS = {'blend25': .25, 'blend50': .5, 'blend75': .75}
FITS = ('recipe', 'anchored', 'task')


def blend_state(base, tuned, parameter_names, alpha):
    import torch
    if alpha not in BLENDS.values(): raise ValueError('Only the three declared blend fractions')
    if set(base) != set(tuned): raise ValueError('State keys differ')
    result = {}
    for name, value in base.items():
        other = tuned[name]
        if value.shape != other.shape or value.dtype != other.dtype: raise ValueError('State shape/dtype differs')
        if name not in parameter_names or not value.is_floating_point():
            if not torch.equal(value, other): raise ValueError(f'Noninterpolated state differs: {name}')
            result[name] = value.clone()
        else:
            if not torch.isfinite(value).all() or not torch.isfinite(other).all(): raise ValueError('Nonfinite parameter')
            result[name] = value.clone() if torch.equal(value, other) else value.lerp(other, alpha)
    return result


def verify_candidate(storage: Path, candidate: str):
    if candidate not in (*BLENDS, *FITS): raise ValueError('Unknown declared candidate')
    registry_path = storage / 'results/rich_supervision/modal' / RUN_ID / 'improvements/checkpoints.json'
    registry = json.loads(registry_path.read_text())
    if registry['run_id'] != RUN_ID or registry['source_sha256'] != CHECKPOINTS['frozen']:
        raise ValueError('Registry source differs')
    row = registry['candidates'][candidate]
    policy = f'improve_{candidate}_{RUN_ID}'
    if row['policy'] != policy: raise ValueError('Policy namespace differs')
    folder = storage / 'checkpoints' / policy
    if file_sha256(folder/'lewam_best.pt') != row['sha256']: raise ValueError('Candidate checkpoint differs')
    original, _ = checkpoint_spec('frozen')
    if json.loads((folder/'lewam_config.json').read_text()) != json.loads((storage/'checkpoints'/original/'lewam_config.json').read_text()):
        raise ValueError('Candidate changes architecture or action normalization')
    if candidate in BLENDS and (row['alpha'] != BLENDS[candidate] or row['tuned_source_sha256'] != CHECKPOINTS['staged']):
        raise ValueError('Blend provenance differs')
    return policy, folder, row['sha256']
