from os import path as osp
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import torch
import cv2

from data.data_util import paths_from_lmdb, pre_read_lmdb
from utils import FileClient, imfrombytes, img2tensor, rgb2ycbcr, scandir
from data.transforms import augment, raw_random_crop
from data.raw_process import inverse_wbg, pre_gen_gau, gen_poi_ns, sel_gau_random, enhance
from utils.registry import DATASET_REGISTRY
import numpy as np
import time
import random

@DATASET_REGISTRY.register()
class SharpenDataset(data.Dataset):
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
        super(SharpenDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None
        self.gt_folder = opt['dataroot_gt']
        attach_folder = opt['attach_gt']
        self.has_read = False
        debug_en = opt['debug']

        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.gt_folder]
            self.io_backend_opt['client_keys'] = ['gt']
            self.paths, self.sizes = paths_from_lmdb(self.gt_folder)
            if debug_en:
                self.paths = self.paths[0:15]
                self.sizes = self.sizes[0:15]
            self.data_type = 'lmdb'
            if self.has_read == False:
                if self.file_client is None:
                    self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
                self.raw_set = pre_read_lmdb(self.paths, self.sizes, self.file_client)
                self.attach_set = np.load(attach_folder).astype(np.float32)/255
                self.length_att, hei, wid, cha = self.attach_set.shape
                # self.attach_set = np.zeros((self.length_att, hei//2, wid//2, 4), dtype=np.float32)
                # self.attach_set[:,:,:,0] = attach_raw[:,0::2,0::2]
                # self.attach_set[:,:,:,1] = attach_raw[:,0::2,1::2]
                # self.attach_set[:,:,:,2] = attach_raw[:,1::2,0::2]
                # self.attach_set[:,:,:,3] = attach_raw[:,1::2,1::2]
        # elif 'meta_info_file' in self.opt:
        #     with open(self.opt['meta_info_file'], 'r') as fin:
        #         self.paths = [osp.join(self.lq_folder, line.rstrip().split(' ')[0]) for line in fin]
        # else:
        #     self.paths = sorted(list(scandir(self.lq_folder, full_path=True)))

    def __getitem__(self, index):

        # if self.file_client is None:
        #     self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
        # str_time = time.time()
        # load raw

        path_raw = self.paths[index]
        raw = self.raw_set[index]
        size_patch = self.opt['gt_size']
        bld_ratio = self.opt['bld_ratio']
        blur_en = True
        if random.random() < self.opt['attach_ratio']:
            tmp = random.randrange(0, self.length_att)
            raw = self.attach_set[tmp]
            blur_en = False

        # random crop
        patch_ori = raw_random_crop(raw, size_patch)
        # data augment: flip, rotation
        patch_ori = augment([patch_ori], self.opt['use_hflip'], self.opt['use_rot']) # *5**(0.45)
        patch_ori = inverse_wbg(patch_ori)
        # lq
        hei, wid, cha = patch_ori.shape
        patch_gt = np.copy(patch_ori)
        # patch_lq = np.copy(patch_ori)
        patch_lq = np.zeros((hei//2, wid//2, cha), dtype=np.float32)

        #downsample
        patch_lq[:,:,0] = cv2.resize(patch_ori[:,:,0], (wid//2, hei//2), interpolation=cv2.INTER_CUBIC)
        patch_lq[:,:,1] = cv2.resize(patch_ori[:,:,1], (wid//2, hei//2), interpolation=cv2.INTER_CUBIC)
        patch_lq[:,:,2] = cv2.resize(patch_ori[:,:,2], (wid//2, hei//2), interpolation=cv2.INTER_CUBIC)
        patch_lq[:,:,3] = cv2.resize(patch_ori[:,:,3], (wid//2, hei//2), interpolation=cv2.INTER_CUBIC)

        patch_lq[:,:,0] = cv2.GaussianBlur(patch_lq[:,:,0], [3,3], 0)
        patch_lq[:,:,1] = cv2.GaussianBlur(patch_lq[:,:,1], [3,3], 0)
        patch_lq[:,:,2] = cv2.GaussianBlur(patch_lq[:,:,2], [3,3], 0)
        patch_lq[:,:,3] = cv2.GaussianBlur(patch_lq[:,:,3], [3,3], 0)
        # patch_lq = patch_lq * bld_ratio + patch_gt * (1-bld_ratio)

        # if blur_en:
        #     patch_lq[:,:,0] = cv2.GaussianBlur(patch_lq[:,:,0], [5,5], 0)
        #     patch_lq[:,:,1] = cv2.GaussianBlur(patch_lq[:,:,1], [5,5], 0)
        #     patch_lq[:,:,2] = cv2.GaussianBlur(patch_lq[:,:,2], [5,5], 0)
        #     patch_lq[:,:,3] = cv2.GaussianBlur(patch_lq[:,:,3], [5,5], 0)

        #     patch_lq = patch_lq * bld_ratio + patch_gt * (1-bld_ratio)
        # else:
        #     patch_blur = np.copy(patch_ori)
        #     patch_blur[:,:,0] = cv2.GaussianBlur(patch_lq[:,:,0], [5,5], 0)
        #     patch_blur[:,:,1] = cv2.GaussianBlur(patch_lq[:,:,1], [5,5], 0)
        #     patch_blur[:,:,2] = cv2.GaussianBlur(patch_lq[:,:,2], [5,5], 0)
        #     patch_blur[:,:,3] = cv2.GaussianBlur(patch_lq[:,:,3], [5,5], 0)
        #     bld_ratio = random.random()
        #     print(bld_ratio)
        #     patch_lq = patch_blur * bld_ratio + patch_gt * (1-bld_ratio)
        #     bld_ratio = bld_ratio / 3
        #     print(bld_ratio)
        #     patch_gt = patch_blur * bld_ratio + patch_gt * (1-bld_ratio)

            # patch_gt = patch_lq

        # HWC to CHW, numpy to tensor
        img_gt = torch.from_numpy(patch_gt.transpose(2, 0, 1))
        img_lq = torch.from_numpy(patch_lq.transpose(2, 0, 1))

        # dump patch
        if 0:
            rgb = np.zeros((size_patch*2, size_patch*2, 3), dtype=np.float32)
            #demosaic
            rgb[:,:,0] = cv2.resize(patch_lq[:,:,0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(patch_lq[:,:,3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(patch_lq[:,:,1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(patch_lq[:,:,2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/blur_lq.bmp', np.clip(((rgb)**0.45) * 255, 0, 255)[:,:,::-1])

            rgb[:,:,0] = cv2.resize(patch_gt[:,:,0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(patch_gt[:,:,3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(patch_gt[:,:,1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(patch_gt[:,:,2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/gt.bmp', np.clip(((rgb)**0.45) * 255, 0, 255)[:,:,::-1])
        # end_time = time.time()
        # print('data:',end_time - str_time)
        return {'gt': img_gt, 'lq':img_lq, 'gt_path': path_raw}

    def __len__(self):
        return len(self.paths)
