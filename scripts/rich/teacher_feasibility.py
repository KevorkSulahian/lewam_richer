"""Prepare 96 exact Tool Hang Q crops, then run an isolated frozen image teacher."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from lewam.rich_supervision.teacher_feasibility import *
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.teacher_cache import write_shard, read_shard

def rgb_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def prepare(storage):
    import h5py
    import hdf5plugin  # noqa: F401
    from PIL import Image
    root = output_root(storage)
    q = storage / 'q' / Q_RUN_ID
    model = model_root(storage)
    receipt = json.loads((model / 'upload_manifest.json').read_text())
    assert receipt['revision'] == REVISION
    for name, digest in receipt['files'].items():
        assert file_sha256(model / name) == digest
    assert file_sha256(model / 'model.safetensors') == WEIGHTS_SHA256
    assert file_sha256(storage / 'datasets/toolhang.h5') == DATA_SHA256
    assert file_sha256(q / 'split.json') == '7a756920335af6bbbaefcccca11196b0d906bfb0bd6f06dc2549e9c008c8298c'
    split = json.loads((q / 'split.json').read_text())
    from lewam.rich_supervision.splits import validate_split
    validate_split(split)
    assert split['dataset_sha256'] == DATA_SHA256
    assert file_sha256(q / 'crop_bank.npy') == 'e8162e7d139c8254ff078990591363d7a6f2df00c5f32d4ad2eab51d13358b2f'
    crop = json.loads((q / 'crop_manifest.json').read_text())
    assert crop['sha256'] == file_sha256(q / 'crop_bank.npy') and crop['split_sha256'] == split['sha256']
    bank = np.load(q / 'crop_bank.npy', mmap_mode='r')
    frames = np.load(storage / 'decomp/toolhang/pixels.npy', mmap_mode='r')
    inventory = {r['episode_id']: r for r in split['episodes']}
    rows = []
    with h5py.File(storage / 'datasets/toolhang.h5', 'r') as h:
        for partition in ('train', 'validation'):
            for episode_id in split['partitions'][partition][:4]:
                episode = inventory[episode_id]
                for fraction in (0., .5, .9):
                    step = int((episode['length'] - 6) * fraction)
                    index = episode['offset'] + step
                    rgb = np.ascontiguousarray(frames[index].transpose(1, 2, 0))
                    original = np.asarray(h['pixels'][index])
                    if original.shape == (3, 224, 224):
                        original = original.transpose(1, 2, 0)
                    assert rgb.dtype == np.uint8 and np.array_equal(rgb, original)
                    for k, (top, left) in enumerate(bank[index]):
                        top, left = int(top), int(left)
                        image = np.ascontiguousarray(rgb[top:top+202, left:left+202])
                        assert image.shape == (202, 202, 3)
                        name = f'{partition}/{episode_id}_{step}_{k}.png'
                        path = root / 'inputs' / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(image).save(path)
                        rows.append(dict(file=name, partition=partition, episode_id=episode_id,
                            frame_index_episode=step, crop_index=k, crop_top_left=[top, left],
                            source_rgb_sha256=rgb_sha(rgb), crop_rgb_sha256=rgb_sha(image),
                            png_sha256=file_sha256(path)))
    assert len(rows) == 96 and all(r['partition'] != 'test' for r in rows)
    atomic_json(root / 'inputs/split.json', split)
    atomic_json(root / 'prepared.json', dict(status='passed', created_at=utc_now(), rows=rows,
        split_sha256=split['sha256'], dataset_sha256=DATA_SHA256,
        crop_bank_sha256=crop['sha256'], model_revision=REVISION, model_weights_sha256=WEIGHTS_SHA256,
        source_selection='First four episodes per TRAIN/VAL partition; fixed fractions 0,.5,.9; all four Q crops',
        test_access=False, policy_updates=0))

def smoke(storage):
    import torch
    from PIL import Image
    from sentence_transformers import SentenceTransformer
    root = output_root(storage)
    prepared = json.loads((root / 'prepared.json').read_text())
    assert prepared['status'] == 'passed' and not prepared['test_access']
    split = json.loads((root / 'inputs/split.json').read_text())
    model_path = model_root(storage)
    assert file_sha256(model_path / 'model.safetensors') == WEIGHTS_SHA256
    torch.set_num_threads(8)
    torch.manual_seed(42)
    assert torch.cuda.is_bf16_supported()
    runtime = dict(packages={name: importlib.metadata.version(name) for name in
        ('torch', 'torchvision', 'transformers', 'sentence-transformers', 'numpy', 'Pillow', 'safetensors', 'tokenizers', 'huggingface-hub')},
        gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, precision='bfloat16',
        python=sys.version, pip_freeze=subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines())
    atomic_json(root / 'runtime.json', runtime)
    teacher = SentenceTransformer(str(model_path), device='cuda', local_files_only=True,
        trust_remote_code=False, config_kwargs={'audio_config': None},
        model_kwargs={'torch_dtype': torch.bfloat16, 'attn_implementation': 'eager'})
    teacher.eval()
    teacher.requires_grad_(False)
    assert not any(p.requires_grad for p in teacher.parameters())
    assert teacher.get_sentence_embedding_dimension() == 768
    preprocessing = dict(files={name: file_sha256(model_path / name) for name in
        ('processor_config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'chat_template.jinja')},
        input='RGB 202x202 exact Q whole-observation crop; image placeholder only, no task prefix',
        processor=teacher[0].processor.to_dict(), image_api='list of {text:<|image|>,image:[PIL RGB]}',
        batch_size=4, output='float32 L2 normalized 768 dimensions')
    atomic_json(root / 'preprocessing.json', preprocessing)
    identities, inputs = [], []
    for row in prepared['rows']:
        path = root / 'inputs' / row['file']
        assert file_sha256(path) == row['png_sha256']
        image = Image.open(path).convert('RGB')
        assert rgb_sha(np.asarray(image)) == row['crop_rgb_sha256']
        inputs.append({'text': '<|image|>', 'image': [image]})
        identities.append(dict(dataset_sha256=DATA_SHA256, split_sha256=split['sha256'],
            partition=row['partition'], episode_id=row['episode_id'], frame_index_episode=row['frame_index_episode'],
            camera_view='pixels', source_rgb_sha256=row['source_rgb_sha256'],
            crop_bank_sha256=prepared['crop_bank_sha256'], crop_index=row['crop_index'],
            crop_top_left=row['crop_top_left'], crop_size=202, crop_rgb_sha256=row['crop_rgb_sha256'],
            preprocessing_sha256=file_sha256(root / 'preprocessing.json'), teacher_revision=REVISION,
            teacher_weights_sha256=WEIGHTS_SHA256, runtime_sha256=file_sha256(root / 'runtime.json'),
            precision='bfloat16', dimension=768))
    def encode(items):
        with torch.inference_mode():
            encoded = teacher.encode(items, batch_size=4, show_progress_bar=False,
                normalize_embeddings=True, convert_to_tensor=True).float()
            return torch.nn.functional.normalize(encoded, dim=-1, eps=1e-12).cpu().numpy()
    encode(inputs[:4])  # warm-up is excluded from throughput; still billed
    torch.cuda.synchronize()
    tick = time.monotonic()
    vectors = encode(inputs)
    torch.cuda.synchronize()
    seconds = time.monotonic() - tick
    repeated = encode(inputs[:4])
    repeat_error = float(np.abs(repeated - vectors[:4]).max())
    assert repeat_error <= 2e-4, repeat_error
    # Text API smoke only: these phrases are not reviewed task labels.
    text = encode(['task: sentence similarity | query: a robotic arm holding a tool',
                   'task: sentence similarity | query: a landscape with mountains'])
    assert text.shape == (2, 768) and np.isfinite(text).all()
    for partition in ('train', 'validation'):
        mask = [i for i, row in enumerate(identities) if row['partition'] == partition]
        rows = [identities[i] for i in mask]
        shard = root / 'cache' / partition
        write_shard(shard, rows, vectors[mask], split, partition)
        assert np.array_equal(read_shard(shard, rows, split, partition), vectors[mask])
    # Descriptive similarities across all fixed VAL frame/crop pairs, no pose accuracy claim.
    val = [i for i, r in enumerate(identities) if r['partition'] == 'validation']
    similarities = vectors[val] @ vectors[val].T
    np.save(root / 'validation_similarity.npy', similarities, allow_pickle=False)
    atomic_json(root / 'smoke.json', dict(status='passed', created_at=utc_now(), image_rows=len(vectors),
        dimension=768, partitions={'train': 48, 'validation': 48}, repeated_max_absolute_error=repeat_error,
        repeat_tolerance=2e-4, norm_min=float(np.linalg.norm(vectors, axis=1).min()),
        norm_max=float(np.linalg.norm(vectors, axis=1).max()), image_seconds=seconds,
        images_per_second=len(vectors)/seconds, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        text_smoke=True, teacher_trainable_parameters=0, policy_updates=0, test_access=False,
        semantic_quality_gate='PENDING: no human-reviewed retrieval gold; technical smoke is not G4 completion',
        full_cache_extracted=False, cd_policy_fits=False,
        files={str(p.relative_to(root)):file_sha256(p) for p in [root/'runtime.json',root/'preprocessing.json',root/'validation_similarity.npy',*sorted((root/'cache').rglob('*'))] if p.is_file()}))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True)
    p.add_argument('--stage', choices=['prepare', 'smoke'], required=True)
    a = p.parse_args()
    prepare(a.storage) if a.stage == 'prepare' else smoke(a.storage)
