"""Verified execution manifests; no automatic promotion to training targets."""
import hashlib,json
from pathlib import Path
import numpy as np
from .research_partitions import require_collection_partition


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_collection_episode(record, registry, qualification, config):
    """Join a C episode to locked provenance and export action ownership.

    Execution verification is distinct from target-quality approval. The caller
    must freeze both record and qualification receipts in its stage contract.
    No policy inference, file mutation, or training occurs here.
    """
    require_collection_partition(record)
    source=record['source']
    if not qualification[source]['collection_enabled']:raise ValueError('source not qualified for collection')
    match=[r for r in registry if r['partition']=='C' and r['index']==record['index']]
    if len(match)!=1:raise ValueError('collection case absent or duplicated')
    for key in ['environment_seed','flow_seed','horizon']:
        if record[key]!=match[0][key]:raise ValueError('seed/horizon differs from registry')
    for key in ['checkpoint_sha256','config_sha256','candidate_sha256','initial_state_sha256','qualification_sha256']:
        value=record.get(key)
        if not isinstance(value,str) or len(value)!=64 or any(v not in '0123456789abcdef' for v in value):raise ValueError('missing provenance hash')
    if type(record.get('baseline_success')) is not bool:raise ValueError('matched baseline outcome required')
    root=Path(record['directory']);outcome_path=root/'outcome.json'
    if sha(outcome_path)!=record['outcome_sha256']:raise ValueError('outcome hash differs')
    o=json.loads(outcome_path.read_text())
    if type(o.get('success')) is not bool:raise ValueError('native outcome required')
    if (root/'failure.json').exists():raise ValueError('failed/ambiguous episode')
    for filename,digest in o['hashes'].items():
        if Path(filename).name!=filename or sha(root/filename)!=digest:raise ValueError('artifact hash/path differs')
    required={'trace.npz','raw_commands.npz','teacher.json','stages.json'}
    if not required.issubset(o['hashes']):raise ValueError('missing native artifacts')
    with np.load(root/'trace.npz',allow_pickle=False) as z:
        actions=z['actions'].copy();frames=z['rgb'];states=z['states']
        if len(frames)!=len(actions)+1 or len(states)!=len(actions):raise ValueError('pre-action alignment differs')
    with np.load(root/'raw_commands.npz',allow_pickle=False) as z:proposals=z['raw'].copy()
    n=len(actions);logs=json.loads((root/'teacher.json').read_text());stages=json.loads((root/'stages.json').read_text())
    if not(0<n<=record['horizon'] and n==o['steps']==len(logs)==len(stages)):raise ValueError('episode lengths differ')
    if actions.shape!=(n,7) or proposals.shape!=(n,7) or not np.isfinite(actions).all() or not np.isfinite(proposals).all():raise ValueError('invalid action arrays')
    if np.abs(actions).max()>1.000001:raise ValueError('executed command exceeds native limits')
    if [x['step'] for x in logs]!=list(range(n)):raise ValueError('teacher log order differs')
    mask=np.array([x['phase']!='policy' for x in logs]);teacher_indices=np.flatnonzero(mask)
    if len(teacher_indices)!=o['intervention_actions']:raise ValueError('teacher action accounting differs')
    if len(teacher_indices) and not np.array_equal(teacher_indices,np.arange(teacher_indices[0],teacher_indices[-1]+1)):raise ValueError('teacher rearms or has gaps')
    if len(teacher_indices) and teacher_indices[0]!=o['trigger']:raise ValueError('trigger/action alignment differs')
    mean=np.asarray(config['action_mean'],dtype=np.float64);std=np.asarray(config['action_std'],dtype=np.float64)
    if mean.shape!=(7,) or std.shape!=(7,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():raise ValueError('invalid normalization')
    normalized=(actions.astype(np.float64)-mean)/std
    np.testing.assert_allclose(normalized*std+mean,actions,rtol=0,atol=1e-12)
    last=int(teacher_indices[-1]) if len(teacher_indices) else None
    ownership=['teacher' if mask[i] else 'post_handback_policy' if last is not None and i>last else 'ordinary_policy' for i in range(n)]
    return dict(source=source,index=record['index'],partition='C',category='repair' if not record['baseline_success'] and o['success'] else 'preservation' if record['baseline_success'] and o['success'] else 'regression' if record['baseline_success'] else 'persistent_failure',actions=n,teacher_actions=int(mask.sum()),ownership=ownership,executed_normalized_actions=normalized.tolist(),native_action_proposals_are_not_targets=True,pre_action_rgb_indices=list(range(n)),outcome_sha256=record['outcome_sha256'],training_target_quality_approved=False,warning='Execution and normalization checked only; frozen segment-quality and native-window checks still required.')
