from torch.utils import data as data
from torchvision.transforms.functional import normalize

from data.data_util import paths_from_folder, paired_paths_from_lmdb, paired_paths_from_meta_info_file
from data.transforms import augment, paired_random_crop
from utils import FileClient, bgr2ycbcr, imfrombytes, img2tensor, img_util
from utils.registry import DATASET_REGISTRY
import numpy as np
import torch

@DATASET_REGISTRY.register()
class RealDataset(data.Dataset):
    """imx623 real raw data for inference

    Args:
        opt (dict): Config for train datasets. It contains the following keys:
        dataroot_gt (str): Data root path for gt.
        dataroot_lq (str): Data root path for lq.
        meta_info_file (str): Path for meta information file.
        io_backend (dict): IO backend type and other kwarg.
        filename_tmpl (str): Template for each filename. Note that the template excludes the file extension.
            Default: '{}'.
        gt_size (int): Cropped patched size for gt patches.
        use_hflip (bool): Use horizontal flips.
        use_rot (bool): Use rotation (use vertical flip and transposing h and w for implementation).
        scale (bool): Scale, which will be added automatically.
        phase (str): 'train' or 'val'.
    """

    def __init__(self, opt):
        super(RealDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None

        self.lq_folder = opt['dataroot_lq']
        self.paths = paths_from_folder(self.lq_folder, 'raw')

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

        # Load lq raw.
        hei, wid = self.opt['size']
        white_levl = self.opt['white_level']
        lq_path = self.paths[index]
        frm_start = self.opt['frm_start']
        frm_end = self.opt['frm_end']
        frm_count = self.opt['frm_count']
        blc = self.opt['blc']
        lq_raw = np.fromfile(lq_path,dtype='uint16').astype(np.float32)

        lq_raw = lq_raw.reshape(frm_count, hei, wid)
        lq_raw = lq_raw[frm_start:frm_end]

        lq_raw = lq_raw - blc
        lq_raw = lq_raw/white_levl

        frm_count = frm_end - frm_start

        hei_pad = int(np.floor((hei//2)/4 + 0.5)*4)
        wid_pad = int(np.floor((wid//2)/4 + 0.5)*4)

        lq_rggb = np.zeros((frm_count, hei_pad, wid_pad, 4), dtype=np.float32)
        lq_rggb[:, :hei//2,:wid//2,0] = lq_raw[:, 0::2,0::2]
        lq_rggb[:, :hei//2,:wid//2,1] = lq_raw[:, 0::2,1::2]
        lq_rggb[:, :hei//2,:wid//2,2] = lq_raw[:, 1::2,0::2]
        lq_rggb[:, :hei//2,:wid//2,3] = lq_raw[:, 1::2,1::2]
        if frm_count < 100:
            lq_rggb = np.concatenate((lq_rggb,lq_rggb,lq_rggb), axis=0)

            # for i in range(300):
            #     print(np.mean(lq_rggb[i,:,:,1]))

        img_lq_tensor = torch.from_numpy(lq_rggb.transpose(0, 3, 1, 2))

        return {'lq': img_lq_tensor, 'lq_path': lq_path}

    def __len__(self):
        return len(self.paths)
