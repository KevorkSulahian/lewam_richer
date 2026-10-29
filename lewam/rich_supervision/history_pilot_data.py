"""Fit-only native pilot batch provider with a bounded per-case image cache."""
import json
from pathlib import Path
import numpy as np
import torch
from .provenance import file_sha256
from .history_pilot import population
from .action_history_data import ActionHistoryDataset
from .square_runtime import SquareRuntime
from lewam.train.datasets import TrajectoryDataset
from lewam.train.utils import _IMG_MEAN, _IMG_STD


class PilotData:
    def __init__(self, workspace, cfg, *, device='cuda'):
        import h5py
        self.base = Path(workspace)/'artifacts/research_v2'
        contract_path = self.base/'information_cache_contract_v1.json'
        self.contract = json.loads(contract_path.read_text())
        inventory_path = self.base/'action_history_native_v1/inventory.json'
        receipt_path = Path(workspace)/'lewam/experiments/rich_supervision/research_v2/action_history_native_evidence/validation.json'
        expected = json.loads(receipt_path.read_text())['files']['inventory.json']
        if file_sha256(inventory_path)!=expected:
            raise ValueError('Pilot inventory differs from verified source manifest')
        self.inventory = json.loads(inventory_path.read_text())
        self.rows = {s:population(self.inventory,s) for s in ('ordinary','corrective')}
        self.meta = {r.get('case_id',r['episode_id']):r for r in self.inventory}
        fit = set(self.contract['split']['partitions']['fit'])
        if any(r['episode_id'] not in fit for r in self.inventory):
            raise ValueError('Non-fit source in pilot inventory')
        self.assets = self.base/'information_cache_inputs_v1'
        for name in ('lewam_best.pt','lewam_config.json'):
            if file_sha256(self.assets/name)!=self.contract['assets'][name]['sha256']:
                raise ValueError('Source asset mismatch')
        if cfg != json.loads((self.assets/'lewam_config.json').read_text()):
            raise ValueError('Pilot provider requires the unchanged source model configuration')
        path = Path(workspace)/'artifacts/square/source/demo_v15.hdf5'
        if file_sha256(path)!=self.contract['dataset_sha256']: raise ValueError('Dataset mismatch')
        self.h5 = h5py.File(path,'r')
        self.runtime = SquareRuntime(json.loads(self.h5['data'].attrs['env_args']))
        self.cfg, self.device = cfg, device
        self.mean, self.std = np.asarray(cfg['action_mean'],np.float32),np.asarray(cfg['action_std'],np.float32)
        self.current = None

    def close(self):
        self.runtime.close(); self.h5.close()

    def _case(self, case):
        if case == self.current: return
        row = self.meta[case]; demo = self.h5['data'][row['episode_id']]
        self.runtime.reset(demo.attrs['model_file'],demo['states'][0])
        if row['source']=='ordinary':
            self.actions = np.asarray(demo['actions'])
            self.states = np.asarray(demo['states']); self.pixels = None
        else:
            path = self.assets/(case+'.npz')
            if file_sha256(path)!=row['trace_sha256']: raise ValueError('Correction hash mismatch')
            with np.load(path) as z:
                self.actions = np.concatenate([z['actions'],np.zeros((1,7),np.float32)])
                self.states = np.concatenate([z['states'],z['post_states'][-1:]])
                self.pixels = z['pixels']
        self.frames = {}; self.current = case

    def frame(self, step):
        if step not in self.frames:
            if self.pixels is None:
                self.runtime.restore(self.states[step]); image = self.runtime.image()
            else: image = self.pixels[step]
            self.frames[step] = torch.from_numpy(np.ascontiguousarray(image[11:213,11:213])).permute(2,0,1)
        return self.frames[step]

    def example(self, source, index):
        case,start = self.rows[source][index]; self._case(case)
        provider = self
        class Frames:
            def __getitem__(self, indices): return torch.stack([provider.frame(int(i)) for i in indices])
        c = self.cfg
        native = TrajectoryDataset(Frames(),torch.tensor((self.actions-self.mean)/self.std).half(),
            torch.tensor([start]),torch.tensor([0]),torch.tensor([len(self.actions)-1-start]),torch.tensor([0]),
            c['history_len'],c['history_stride'],c['num_actions_pred'],c['num_states_pred'],c['fs'],'none',10)
        return ActionHistoryDataset(native,self.actions,self.mean,self.std)[0]

    def __call__(self, source, indices):
        rows = [self.example(source,index) for index in indices]
        native = [torch.stack([r['native'][i] for r in rows]).to(self.device) for i in range(8)]
        norm = lambda x:(x.float()/255-_IMG_MEAN.to(self.device))/_IMG_STD.to(self.device)
        return dict(images=norm(native[0])[:,None], history_pad=native[1],actions=native[2],
            action_valid=native[3],future_images=norm(native[4])[:,None],future_valid=native[5],
            executed_history=tuple(torch.stack([r['executed_history'][i] for r in rows]).to(self.device) for i in range(2)))
