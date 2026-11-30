from os import path as osp
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import torch
import cv2

from data.data_util import paths_from_lmdb, pre_read_lmdb
from utils import FileClient, imfrombytes, img2tensor, rgb2ycbcr, scandir
from data.transforms import seq_augment, seq_random_mv_crop, add_local_mv, seq_pre_random_crop
from data.raw_process import blc, pre_gen_gau, quantize, gen_poi_ns, sel_ns_random, inverse_wdr, gaussianblur, bright_decline, pre_read_gau, add_gau_ns, align_luma, wdr_623mode
from utils.registry import DATASET_REGISTRY
import numpy as np
import time, random
from torch.nn import functional as F
import matplotlib.pyplot as plot

@DATASET_REGISTRY.register()
class CapturedDataset(data.Dataset):
    """Read only lq images in the test phase.

    Read LQ (Low Quality, e.g. LR (Low Resolution), blurry, noisy, etc).

    There are two modes:
    1. 'meta_info_file': Use meta information file to generate paths.
    2. 'folder': Scan folders to generate paths.

    Args:
        opt (dict): Config for train datasets. It contains the following keys:
            dataroot_lq (str): Data root path for lq.
            meta_info_file (str): Path for meta information file.
            io_backend (dict): IO backend type and other kwarg.
    """

    def __init__(self, opt):
        super(CapturedDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client_gt = None
        self.file_client_ns = None
        self.io_backend_opt_gt = opt['io_backend_gt']
        self.io_backend_opt_ns = opt['io_backend_ns']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None
        self.gt_folder = opt['dataroot_gt']
        self.ns_folder = opt['dataroot_ns']
        self.has_read = False
        self.debug_en = opt['debug']
        

        if self.io_backend_opt_gt['type'] == 'lmdb':
            self.io_backend_opt_gt['db_paths'] = [self.gt_folder]
            self.io_backend_opt_gt['client_keys'] = ['gt']
            self.paths_gt, self.sizes_gt = paths_from_lmdb(self.gt_folder)
            if self.debug_en:
                self.paths_gt = self.paths_gt[0:150]
                self.sizes_gt = self.sizes_gt[0:150]
            self.data_type = 'lmdb'
            if self.has_read == False:
                if self.file_client_gt is None:
                    self.file_client_gt = FileClient(self.io_backend_opt_gt.pop('type'), **self.io_backend_opt_gt)
                self.gt_set = pre_read_lmdb(self.paths_gt, self.sizes_gt, self.file_client_gt, 'uint16', 'gt')
                
                # self.gt_set = self.gt_set.transpose(0,3,1,2)
                
        if self.io_backend_opt_ns['type'] == 'lmdb':
            self.io_backend_opt_ns['db_paths'] = [self.ns_folder]
            self.io_backend_opt_ns['client_keys'] = ['ns']
            self.paths_ns, self.sizes_ns = paths_from_lmdb(self.ns_folder)
            if self.debug_en:
                self.paths_ns = self.paths_ns[0:150]
                self.sizes_ns = self.sizes_ns[0:150]
            self.data_type = 'lmdb'
            if self.has_read == False:
                if self.file_client_ns is None:
                    self.file_client_ns = FileClient(self.io_backend_opt_ns.pop('type'), **self.io_backend_opt_ns)
                self.ns_set = pre_read_lmdb(self.paths_ns, self.sizes_ns, self.file_client_ns, 'uint16', 'ns', 10)
                
                # self.ns_set = self.ns_set.transpose(0,4,2,3,1)
        
            

    def __getitem__(self, index):

        # if self.file_client is None:
        #     self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
        # str_time = time.time()


        # load raw
        
        raw_gt = self.gt_set[index].astype(np.float32)
        raw_ns = self.ns_set[index].astype(np.float32)
        
        size_patch = self.opt['gt_size']        
        recur_frm_num = self.opt['recur_frm_num']
        mv_mode=self.opt['mv_mode']
        wi_bl_en = self.opt['wi_bl_en']
        # sta_t = time.time()
        # prepare seq pair
        raw_ns = sel_ns_random(raw_ns, recur_frm_num)
        # end_t = time.time()
        # print(end_t - sta_t)
        # raw_ns = raw_ns.transpose(0,2,3,1)
        # raw_gt = np.expand_dims(raw_gt, 0).repeat(5, 0)
        # raw_gt = raw_gt.transpose(0,2,3,1)
        
        
        # # data augment: flip, rotation
        # raw_ns, raw_gt = seq_pre_random_crop(raw_ns, raw_gt)
        # sta_t = time.time()
        raw_gt, raw_ns = seq_augment( raw_gt , raw_ns, self.opt['use_hflip'], self.opt['use_rot'])
        raw_gt = np.expand_dims(raw_gt, 0).repeat(5, 0)
        # end_t = time.time()
        # print(end_t - sta_t)
        # random crop
        # sta_t = time.time()
        patch_gt, patch_ns, h_step, w_step = seq_random_mv_crop(raw_ns, raw_gt, size_patch, max_step=5, mv_mode=mv_mode)
        mv_step = np.array([h_step, w_step])
        # end_t = time.time()
        # print(end_t - sta_t)
        
        #alignment luma
        # sta_t = time.time()
        seq, hei, wid, cha = patch_gt.shape
        
        #black level correct
        if wi_bl_en == False:
            patch_ns = blc(patch_ns)
            patch_gt = blc(patch_gt)
        
        patch_gt = patch_gt / 65535
        patch_ns = patch_ns / 65535
        for i in range(seq):
            patch_gt[i] = patch_gt[i] * (np.mean(patch_ns[i])/np.mean(patch_gt[i]))
            
        patch_gt[1] = patch_gt[1] * 0.5 + patch_ns[1] * 0.5
        patch_gt[2] = patch_gt[2] * 0.75 + patch_ns[2] * 0.25
        
        # end_t = time.time()
        # print(end_t - sta_t)
        gt_tr = torch.from_numpy(patch_gt.transpose(0,3,1,2).astype(np.float32))
        ns_tr = torch.from_numpy(patch_ns.transpose(0,3,1,2).astype(np.float32))
        mv_step = torch.from_numpy(mv_step.astype(np.float32))
        
        return {'gt_tr': gt_tr, 'ns_tr':ns_tr, 'mv_step':mv_step}
        

    def __len__(self):
        return len(self.paths_gt)
