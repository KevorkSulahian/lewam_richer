"""Hash-verified fit-only RGB cache; keeps expensive rendering out of training."""
import json
from pathlib import Path
import numpy as np
import torch
from .history_pilot import population
from .history_pilot_data import PilotData
from .provenance import file_sha256


class CachedPilotData(PilotData):
    def __init__(self, directory, cfg, *, device='cuda'):
        self.directory=Path(directory)
        self.manifest=json.loads((self.directory/'manifest.json').read_text())
        if self.manifest['status']!='complete_fit_cache' or self.manifest['config']!=cfg:
            raise ValueError('Incomplete or incompatible fit cache')
        self.inventory=self.manifest['inventory']
        self.rows={s:population(self.inventory,s) for s in ('ordinary','corrective')}
        self.meta={r.get('case_id',r['episode_id']):r for r in self.inventory}
        self.cfg,self.device=cfg,device
        self.mean,self.std=np.asarray(cfg['action_mean'],np.float32),np.asarray(cfg['action_std'],np.float32)
        self.current=None;self.verified=set()

    def _case(self, case):
        if case==self.current:return
        directory=self.directory/case
        if case not in self.verified:
            for name,sha in self.manifest['shards'][case]['files'].items():
                if file_sha256(directory/name)!=sha:raise ValueError('Cached shard hash mismatch')
            self.verified.add(case)
        self.actions=np.load(directory/'actions.npy',mmap_mode='r')
        self.images=np.load(directory/'images.npy',mmap_mode='r')
        if len(self.images)!=len(self.actions):raise ValueError('Cached action/frame indexing mismatch')
        self.current=case

    def frame(self, step):
        return torch.from_numpy(np.array(self.images[step],copy=True))

    def close(self):
        self.actions=None;self.images=None
