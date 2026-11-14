"""Extract per-column |delta| norms of the three submitted pilot edits into edit_footprints.json.

Reads off-Git patches and source checkpoints (paths from the pilot completion receipts and SETUP.json).
Local, CPU only, $0. Usage (from lewam/): <native python> docs/rss2027_paper2/extract_footprints.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[2] / 'artifacts/research_v2/paper2_pilot_20261113_v2'
SETUP = HERE.parents[1] / 'experiments/weight_space_repair/paper2_core_20261113/rendered_prompts/SETUP.json'
setup = json.loads(SETUP.read_text())
out = {}
for s in ('original_E', 'rich_E', 'rich_F'):
    comp = json.loads((PILOT / s / 'session/completion.json').read_text())
    patch_file = Path(comp['patch']) / 'patch.pt'
    (name, edited), = torch.load(patch_file, map_location='cpu', weights_only=False).items()
    ckpt = torch.load(setup['sessions'][s]['checkpoint'], map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt.get('state_dict', ckpt)) if isinstance(ckpt, dict) else ckpt
    base = state[name] if name in state else next(v for k, v in state.items() if k.endswith(name))
    delta = (edited.double() - base.double()).numpy()
    out[s] = dict(tensor=name, shape=list(delta.shape), entries=int((delta != 0).sum()),
                  l2=float(np.linalg.norm(delta)), column_norms=[float(x) for x in np.linalg.norm(delta, axis=0)],
                  patch_sha256=hashlib.sha256(patch_file.read_bytes()).hexdigest())
(HERE / 'edit_footprints.json').write_text(json.dumps(out, indent=1) + '\n')
for s, v in out.items():
    nz = [i for i, x in enumerate(v['column_norms']) if x > 0]
    print(s, v['tensor'], v['shape'], v['entries'], round(v['l2'], 3), len(nz), nz[:10])
