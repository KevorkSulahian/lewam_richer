"""Reuse V1 labels unchanged; exclude only unsupported persistent-success loss."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.improvements import RUN_ID
from lewam.rich_supervision.staged import WARM_RUN
from lewam.rich_supervision.splits import validate_split,content_hash
from lewam.rich_supervision.replay import array_sha256
from lewam.rich_supervision.task_supervision import REGRESSION_NAMES,BINARY_NAMES
FAILED_SHA='12e7077e9a3b0b42104ec260e6010f0013a1baa06aff6851fccd1b83bb534403'


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);args=p.parse_args()
    root=args.storage/'results/rich_supervision/modal'/RUN_ID/'improvements'
    source=root/'task_labels/task_targets.npz';out=root/'task_labels_v2';out.mkdir(exist_ok=False)
    if file_sha256(source)!=FAILED_SHA:raise ValueError('Failed label cache changed')
    snapshot=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'training_source/source_manifest.json'
    old=json.loads(snapshot.read_text());producer='scripts/rich/prepare_task_labels.py'
    if file_sha256(ROOT/producer)!=old[producer]:raise ValueError('Original label producer changed')
    split=json.loads((args.storage/'q/q-prepare-20261019-v4/split.json').read_text());validate_split(split)
    prior=args.storage/'results/rich_supervision/modal'/WARM_RUN/'grounding_diagnostics'
    cache=prior/'frozen_features.pt';prior_manifest=json.loads((prior/'persistent_artifacts.json').read_text())
    if file_sha256(cache)!=prior_manifest[cache.name]['sha256']:raise ValueError('Dense cache changed')
    records=torch.load(cache,map_location='cpu',weights_only=False);arrays=np.load(source)
    counts={};identity={};row_hashes={};sizes={}
    for part in ['train','validation']:
        rows=records[part]['records'];actual=arrays[part+'_rows'];geometry=arrays[part+'_geometry'];binary=arrays[part+'_binary']
        if not np.array_equal(actual,[r['row'] for r in rows]):raise ValueError('Dense row order changed')
        if any(r['episode_id'] not in split['partitions'][part] or r['partition']!=part for r in rows):raise ValueError('Partition identity differs')
        if geometry.shape!=(len(rows),15) or not np.isfinite(geometry).all():raise ValueError('Invalid geometry')
        if binary.shape!=(len(rows),5) or not np.isin(binary,[0,1]).all():raise ValueError('Invalid binary targets')
        counts[part]=binary.sum(0).tolist();identity[part]=content_hash(rows);row_hashes[part]=array_sha256(actual);sizes[part]=len(rows)
    positive=np.asarray(counts['train']);n=sizes['train'];mask=(positive>=10)&(n-positive>=10)
    if mask.tolist()!=[True,True,True,True,False]:raise ValueError('Unexpected unsupported target; no broader relaxation')
    if counts['train']!=[969.,567.,988.,10.,1.] or sizes!={'train':2385,'validation':299}:raise ValueError('Declared repair counts changed')
    shutil.copyfile(source,out/'task_targets.npz')
    manifest={'status':'passed','repair':'Exclude unsupported persistent-success channel from training/learning metrics; values unchanged',
        'split_sha256':split['sha256'],'source_dataset_sha256':split['dataset_sha256'],'cache_sha256':file_sha256(cache),
        'source_failed_cache_sha256':FAILED_SHA,'source_failed_cache_path':str(source),'label_sha256':file_sha256(out/'task_targets.npz'),
        'record_identity_sha256':identity,'record_counts':sizes,'row_array_sha256':row_hashes,
        'regression_names':REGRESSION_NAMES,'binary_names':BINARY_NAMES,'binary_loss_mask':mask.tolist(),
        'excluded_binary_targets':{'persistent_task_success':{'reason':'Only one positive training row; requires at least ten positives and ten negatives','positive_train_rows':1,'loss_weight':0}},
        'positive_counts':counts,'pos_weight_train_only':np.clip((n-positive)/positive,.5,20).tolist(),
        'support_rule':'Training counts only; unchanged minimum ten positives/negatives; mandatory other four channels pass',
        'translation_scale_m':.1,'persistent_frames':3,'test_labels_generated':False,'new_simulation_steps':0,'target_values_changed':False,
        'contact_semantics':'Reconstructed contact/hanging proxies; hanging has only ten train positives. Persistence excluded, not repaired into fabricated positives.',
        'state_image_alignment_gate':'Original V1 producer verified source/decoded/cache and each image/row before saving this exact NPZ; reused passed Q alignment, known 1.4.1/1.5.1 mismatch.',
        'original_producer_sha256':old[producer],'original_task_helper_sha256':old['lewam/rich_supervision/task_supervision.py'],
        'producer_sha256':file_sha256(Path(__file__))}
    atomic_json(out/'manifest.json',manifest);print(json.dumps({'status':'passed','binary_loss_mask':mask.tolist(),'positive_counts':counts,'label_sha256':FAILED_SHA},indent=2))


if __name__=='__main__':main()
