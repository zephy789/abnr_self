import numpy as np
import torch
from torch.utils import data as data
from utils import scandir
from utils.registry import DATASET_REGISTRY

@DATASET_REGISTRY.register()
class FixedLinearRawValidationDataset(data.Dataset):
    """Read deterministic, offline-generated LinearRaw validation samples."""
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.paths = sorted(scandir(opt['dataroot'], suffix='.npz', recursive=False, full_path=True))
        if not self.paths:
            raise FileNotFoundError(f"No .npz validation samples found in {opt['dataroot']}")

    def __getitem__(self, index):
        path = self.paths[index]
        with np.load(path) as sample:
            result = {key: torch.from_numpy(sample[key].astype(np.float32))
                      for key in ('lq', 'gt', 'mv', 'wbg', 'bl_tmp')}
            if 'detail_map' in sample:
                result['detail_map'] = torch.from_numpy(sample['detail_map'].astype(np.float32))
        result['lq_path'] = path
        return result

    def __len__(self):
        return len(self.paths)
