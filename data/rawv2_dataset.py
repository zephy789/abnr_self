from os import path as osp
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import torch
import cv2

from data.data_util import paths_from_lmdb, pre_read_lmdb
from utils import FileClient, imfrombytes, img2tensor, rgb2ycbcr, scandir
from data.transforms import augment, raw_random_crop
from data.raw_process import inverse_wbg, pre_gen_gau, quantize, gen_poi_ns, sel_gau_random, enhance, gaussianblur, add_hf_random, bright_decline
from utils.registry import DATASET_REGISTRY
import numpy as np
import time

@DATASET_REGISTRY.register()
class RawV2Dataset(data.Dataset):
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
        super(RawV2Dataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None
        self.gt_folder = opt['dataroot_gt']
        self.has_read = False
        debug_en = opt['debug']
        gau_std = self.opt['gau_std']
        self.gt_attach = opt['dataroot_att']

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
                self.has_read = True
                self.gau_ns_bank = pre_gen_gau(self.sizes, gau_std)
        raw_att_12b = np.load(self.gt_attach).astype(np.float32)/16 #65535
        pwl_y = np.array([0, 96, 208, 448, 960, 2032, 4288, 9104, 19312, 40960, 86880, 184272, 390864, 829008, 1758320, 3729392, 7910048, 16777215], np.float32)
        pwl_x = np.array([0, 96, 176, 304, 416, 624, 768, 1008, 1168, 1456, 1648, 2000, 2240, 2640, 2928, 3424, 3760, 4095], np.float32)
        self.raw_att = np.zeros(raw_att_12b.shape, dtype=np.float32)
        for i in range(0, 17):
            left = pwl_x[i]
            right = pwl_x[i+1]
            left_o = pwl_y[i]
            right_o = pwl_y[i+1]

            self.raw_att = np.where((raw_att_12b > left) & (raw_att_12b <= right), (raw_att_12b - left) * (right_o - left_o) / (right - left) + left_o, self.raw_att)
        self.raw_att = self.raw_att/16777215

    def __getitem__(self, index):

        # if self.file_client is None:
        #     self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
        # str_time = time.time()
        # load raw

        path_raw = self.paths[index]
        raw = self.raw_set[index]
        size_patch = self.opt['gt_size']
        size_raw = self.sizes[index]
        max_raw_level = self.opt['max_raw_level']
        again = self.opt['again']
        # again = np.array(again)*0.5
        black_level = self.opt['black_level']
        white_level = self.opt['white_level'] - np.floor(np.mean(black_level)+0.5)
        # sat_enh_ratio = self.opt['sat_enh_ratio']
        add_num = self.opt['add_num']
        blur_en = self.opt['lq_blur_en']

        # generate gaussian noise
        ns_gau = raw_random_crop(sel_gau_random(self.gau_ns_bank), size_patch)

        # random crop
        patch_ori = raw_random_crop(raw, size_patch)

        # random select hf patch
        patch_ori = add_hf_random(self.raw_att, patch_ori, add_num)

        # print(np.mean(patch_ori))
        # data augment: flip, rotation
        patch_ori = augment([patch_ori], self.opt['use_hflip'], self.opt['use_rot'])
        # try sat enhance
        # patch_ori = enhance(patch_ori, sat_enh_ratio)

        # inverse wb, via random a color temperature
        patch_ori = inverse_wbg(patch_ori)
        # bright decline, and add poisson noise, 12bits white_level

        if 0:
            patch_gt = bright_decline(patch_ori, max_raw_level, white_level)
            patch_lq = patch_gt
        else:
            patch_gt, patch_lq = quantize(patch_ori, white_level, blur_en)
        # generate poisson noise
        poi_ns = gen_poi_ns(patch_lq, again)
        # poisson + gaussian, add bl
        patch_ns = np.copy(poi_ns)
        patch_ns[:,:,0] = (poi_ns[:,:,0] + ns_gau[:,:,0] + black_level[0]) / (white_level + black_level[0])
        patch_ns[:,:,1] = (poi_ns[:,:,1] + ns_gau[:,:,1] + black_level[1]) / (white_level + black_level[1])
        patch_ns[:,:,2] = (poi_ns[:,:,2] + ns_gau[:,:,2] + black_level[2]) / (white_level + black_level[2])
        patch_ns[:,:,3] = (poi_ns[:,:,3] + ns_gau[:,:,3] + black_level[3]) / (white_level + black_level[3])
        patch_ns = np.clip(patch_ns, 0, 1)
        # align gt black level
        patch_gt[:,:,0] = (patch_gt[:,:,0] + np.mean(ns_gau[:,:,0]) + black_level[0]) / (white_level + black_level[0])
        patch_gt[:,:,1] = (patch_gt[:,:,1] + np.mean(ns_gau[:,:,1]) + black_level[1]) / (white_level + black_level[1])
        patch_gt[:,:,2] = (patch_gt[:,:,2] + np.mean(ns_gau[:,:,2]) + black_level[2]) / (white_level + black_level[2])
        patch_gt[:,:,3] = (patch_gt[:,:,3] + np.mean(ns_gau[:,:,3]) + black_level[3]) / (white_level + black_level[3])
        patch_gt = np.clip(patch_gt, 0, 1)
        # HWC to CHW, numpy to tensor
        img_gt = torch.from_numpy(patch_gt.transpose(2, 0, 1))
        img_ns = torch.from_numpy(patch_ns.transpose(2, 0, 1))

        # dump patch
        if 0:
            rgb = np.zeros((size_patch*2, size_patch*2, 3), dtype=np.float32)
            #demosaic
            rgb[:,:,0] = cv2.resize(patch_ns[:,:,0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(patch_ns[:,:,3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(patch_ns[:,:,1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(patch_ns[:,:,2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/ns.bmp', np.clip(((rgb)**0.45) * 255, 0, 255)[:,:,::-1])

            rgb[:,:,0] = cv2.resize(patch_gt[:,:,0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(patch_gt[:,:,3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(patch_gt[:,:,1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(patch_gt[:,:,2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/gt.bmp', np.clip(((rgb)**0.45) * 255, 0, 255)[:,:,::-1])
        # end_time = time.time()
        # print('data:',end_time - str_time)
        return {'gt': img_gt, 'lq':img_ns, 'gt_path': path_raw}

    def __len__(self):
        return len(self.paths)
