from os import path as osp
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import torch
import cv2
import sys

from data.data_util import pre_read_npy, pre_read_filename
from utils import FileClient, imfrombytes, img2tensor, rgb2ycbcr, scandir
from data.transforms import (add_local_mv_patch_fix, add_local_mv_patch_nmap, enhance_sat, seq_augment, 
                            seq_random_mv_crop, augment, raw_seq_random_crop, 
                            raw_random_mv_crop, add_local_mv_patch, add_dot, 
                            add_color, add_color2, add_text, add_text2, enhance_detail_raw)

from data.raw_process import blc, sel_ns_random, inverse_wbg, pre_gen_gau, quantize, gen_poi_ns, prepare_gau_ns_bl, inverse_wdr, gaussianblur, bright_decline, pre_read_gau, add_gau_ns, align_luma, wdr_623mode, add_defective_pixel,add_defective_pixel_lq
from utils.registry import DATASET_REGISTRY
import numpy as np
import time, random
from torch.nn import functional as F
import matplotlib.pyplot as plot

@DATASET_REGISTRY.register()
class LinearRawDataset(data.Dataset):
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
        super(LinearRawDataset, self).__init__()
        self.opt = opt
        self.gt_folder = opt['gt']
        self.map_folder = opt.get('map', None)
        self.bias_frame_folder = opt['bias_frame']
        self.localpatch_folder = opt['local_patch']
        self.mv_mode = self.opt['mv_mode']
        self.size_patch = self.opt['gt_size']
        self.recur_frm_num = self.opt['recur_frm_num']
        self.use_hflip = self.opt['use_hflip']
        self.use_rot = self.opt['use_rot']
        self.addback_mode = self.opt['addback_mode']
        self.again = self.opt['again']
        self.localmv_ratio = self.opt['localmv_ratio']
        self.local_patch_num = self.opt['local_patch_num']
        self.add_dp_num = self.opt['add_dp_num']
        self.decline_range = self.opt['decline_range']
        self.decline_ratio = self.opt['decline_ratio']
        self.decline_change_point_num_range = self.opt.get('decline_change_point_num_range', None)
        self.decline_min_segment_len = self.opt.get('decline_min_segment_len', 1)
        self.decline_range2 = self.opt.get('decline_range2', None)  # 可选第二个range
        self.lq_blur_ratio = self.opt['lq_blur_ratio']
        self.add_dpc_en = self.opt['add_dpc_en']

        self.white_level = 4095
        self.black_level = -4095

        self.gt_set = pre_read_filename(self.gt_folder)
        self.local_set = pre_read_filename(self.localpatch_folder)
        self.length = len(self.gt_set)

        # Load gt2 if configured
        self.gt2_folder = opt.get('gt2', None)
        self.map2_folder = opt.get('map2', None)
        if self.gt2_folder is not None:
            self.gt2_set = pre_read_filename(self.gt2_folder)
            self.gt2_ratio = opt.get('gt2_ratio', 0.3)  # default 30% probability
        else:
            self.gt2_set = []
            self.gt2_ratio = 0

        self.bias_set = pre_read_filename(self.bias_frame_folder)

        self.enhance_sat_en = self.opt['enhance_sat_en']
        self.enhance_detail_en = self.opt['enhance_detail_en']
        self.enhance_detail_ratio = self.opt['enhance_detail_ratio']

    def __getitem__(self, index):

        # index = 494

        # Determine whether to use gt2 data (30% probability)
        use_gt2 = (len(self.gt2_set) > 0) and (random.random() < self.gt2_ratio)

        if use_gt2:
            # Use gt2 data with corresponding index (wrap around if gt2 is smaller)
            gt2_index = index % len(self.gt2_set)
            gt_filename = self.gt2_set[gt2_index]
            raw_gt = np.load(osp.join(self.gt2_folder, gt_filename)).astype('float32')
            # gt2 has shape (1, 4, H, W) or (4, H, W), squeeze to (4, H, W)
            if raw_gt.ndim == 3:
                raw_gt = raw_gt.squeeze(0)
            elif raw_gt.ndim == 4 and raw_gt.shape[0] == 1:
                raw_gt = raw_gt.squeeze(0)
        else:
            gt_filename = self.gt_set[index]
            raw_gt = np.load(osp.join(self.gt_folder, gt_filename)).astype('float32')

        map_folder = self.map2_folder if use_gt2 else self.map_folder
        raw_map = None
        if map_folder is not None:
            map_path = osp.join(map_folder, gt_filename)
            if not osp.isfile(map_path):
                raise FileNotFoundError(f'Edge/detail map not found: {map_path}')
            raw_map = np.load(map_path).astype('float32')
            if raw_map.ndim == 2:
                raw_map = raw_map[None, ...]
            if raw_map.ndim != 3 or raw_map.shape[0] not in (1, 2):
                raise ValueError(
                    f'Expected map shape [1|2, H, W], got {raw_map.shape}: {map_path}')
            if raw_map.shape[-2:] != raw_gt.shape[-2:]:
                raise ValueError(
                    f'GT/map spatial mismatch for {gt_filename}: '
                    f'{raw_gt.shape} vs {raw_map.shape}')
            raw_map = np.clip(raw_map, 0, 1)
        #prepare gaussian noise
        patch_gau_ns = prepare_gau_ns_bl(self.bias_frame_folder, self.bias_set, self.recur_frm_num, self.size_patch)

        # data augment: flip, rotation
        if raw_map is not None:
            augmented = augment(
                np.concatenate([raw_gt, raw_map], axis=0),
                self.use_hflip,
                self.use_rot)
            raw_gt = augmented[:4]
            raw_map = augmented[4:]
        else:
            raw_gt = augment(raw_gt, self.use_hflip, self.use_rot)

        # enhance sat
        if self.enhance_sat_en:
            raw_gt = enhance_sat(raw_gt, [1,3], 0, self.white_level)

        if 0:
            cha, hei, wid = raw_gt.shape
            rgb_gt = np.zeros((hei, wid, 3), dtype='float32')
            rgb_gt[:,:,0] = raw_gt[0,:,:]/self.white_level
            rgb_gt[:,:,1] = raw_gt[1,:,:]/self.white_level
            rgb_gt[:,:,2] = raw_gt[3,:,:]/self.white_level

            rgb_gt_out = np.clip((rgb_gt[:,:,::-1] **0.45) * 255, 0, 255).astype(np.uint8)

            cv2.imwrite('/defaultShare/oritek_datasets/user-fs/h0256/ABNR/dump/rgb_gt_in.png', rgb_gt_out)

        if self.enhance_detail_en:
            raw_gt = enhance_detail_raw(raw_gt, detail_strength=[1, 1.5], 
                                        white_level=4095, sigma=1.2, 
                                        decline_ratio=self.enhance_detail_ratio)

        if 0:
            cha, hei, wid = raw_gt.shape
            rgb_gt = np.zeros((hei, wid, 3), dtype='float32')
            rgb_gt[:,:,0] = raw_gt[0,:,:]/self.white_level
            rgb_gt[:,:,1] = raw_gt[1,:,:]/self.white_level
            rgb_gt[:,:,2] = raw_gt[3,:,:]/self.white_level

            rgb_gt_out = np.clip((rgb_gt[:,:,::-1] **0.45) * 255, 0, 255).astype(np.uint8)

            cv2.imwrite('/defaultShare/oritek_datasets/user-fs/h0256/ABNR/dump/rgb_gt_detail.png', rgb_gt_out)

        # random crop
        crop_input = (np.concatenate([raw_gt, raw_map], axis=0)
                      if raw_map is not None else raw_gt)
        patch_all, h_step, w_step = raw_random_mv_crop(
            crop_input, self.size_patch,
            frm_num=self.recur_frm_num,
            mv_mode=self.mv_mode)
        patch_gt = patch_all[:, :4]
        patch_map = patch_all[:, 4:] if raw_map is not None else None
        mv_step = np.array([h_step, w_step])

        if 0:
            frm_num, cha, hei, wid = patch_gt.shape
            rgb_gt = np.zeros((hei, wid, 3), dtype='float32')
            rgb_gt[:,:,0] = patch_gt[0,0]/self.white_level
            rgb_gt[:,:,1] = patch_gt[0,1]/self.white_level
            rgb_gt[:,:,2] = patch_gt[0,3]/self.white_level

            cv2.imwrite('/defaultShare/oritek_datasets/user-fs/h0256/ABNR/dump/rgb_gt.png', (rgb_gt[:,:,::-1] **0.45) * 255)
                # cv2.imwrite('/LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/' + str(i) + '_ns.png', (patch_lq[i, 1] **0.45) * 255)

        # local mv
        # patch_gt, addback_map = add_local_mv_patch_fix(patch_gt, self.localpatch_folder, self.local_set, self.localmv_ratio, self.local_patch_num, 20)
        patch_gt, patch_map = add_local_mv_patch_nmap(
            patch_gt,
            self.localpatch_folder,
            self.local_set,
            self.localmv_ratio,
            self.local_patch_num,
            20,
            detail_map=patch_map)

        # inverse wb
        patch_gt, wb_gain = inverse_wbg(patch_gt)
        # patch_gt = np.clip(patch_gt + 447, 0, self.white_level)
        # luma decline
        #
        patch_gt = bright_decline(patch_gt/self.white_level,
                                max_level=self.decline_range[1]/self.white_level,
                                min_level=self.decline_range[0]/self.white_level,
                                decline_ratio=self.decline_ratio,
                                change_point_num_range=self.decline_change_point_num_range,
                                min_segment_len=self.decline_min_segment_len,
                                max_level2=self.decline_range2[1]/self.white_level if self.decline_range2 is not None else None,
                                min_level2=self.decline_range2[0]/self.white_level if self.decline_range2 is not None else None)
        # # patch_gt = np.clip(np.floor(patch_gt *self.white_level +0.5), 0, self.white_level)
        patch_gt = np.clip(np.floor((patch_gt) *self.white_level +0.5), self.black_level, self.white_level)

        patch_poi_ns = gen_poi_ns(patch_gt, self.again)
        patch_poi_ns = np.clip(patch_poi_ns, self.black_level, self.white_level)

        # ns_gau = np.zeros((self.recur_frm_num, 4, self.size_patch, self.size_patch), dtype='float32')
        # patch_lq = add_gau_ns(patch_poi_ns, patch_gau_ns, offset_gau=0, black_level=self.black_level, white_level=self.white_level)
        
        ########## gau_bl####################
        scale = random.random()+0.5
        mean_gau = np.mean(patch_gau_ns)
        rd_blc = np.random.randint(-10,10)
        # rd_blc = 0
        patch_gau_ns = (patch_gau_ns - mean_gau) * scale + mean_gau + rd_blc
        patch_lq = patch_poi_ns + patch_gau_ns
        patch_lq = np.clip(patch_lq, self.black_level, self.white_level)
        mean_gau = np.mean(patch_gau_ns,axis=(0,2,3), keepdims=True)
        patch_gt = patch_gt + mean_gau + rd_blc
        # 添加额外的高斯噪声 (mean=0, std=86)
        # noise = np.random.normal(0, 86, patch_gt.shape).astype(np.float32)
        # patch_gt = patch_gt + noise * 0.1
        # addback_map=0.2
        # patch_gt = patch_gt * (1 - addback_map) + (patch_poi_ns+mean_gau) * addback_map

        patch_gt = patch_gt / self.white_level
        patch_lq = patch_lq / self.white_level

        addback_map=0.1
        patch_gt = patch_gt * (1 - addback_map) + patch_lq * addback_map

        # add defective pixel to lq
        if self.add_dpc_en:
            patch_lq, patch_gt  = add_defective_pixel(patch_lq, patch_gt, dp_num = 100, add_times = self.add_dp_num//100)
            # patch_lq = add_defective_pixel_lq(patch_lq, dp_num = 100, add_times = self.add_dp_num//100)

        patch_gt = np.clip(patch_gt, 0, 1)
        patch_lq = np.clip(patch_lq, 0, 1)

        patch_gt_tr = torch.from_numpy(patch_gt.astype(np.float32))
        patch_lq_tr = torch.from_numpy(patch_lq.astype(np.float32))
        bl_tmp = torch.from_numpy((np.asarray(mean_gau + rd_blc, dtype=np.float32) / self.white_level).reshape(4, 1, 1))

        mv_step = torch.from_numpy(mv_step.astype(np.float32))
        wb_gain = torch.from_numpy(wb_gain.astype(np.float32))

        result = {
            'gt': patch_gt_tr,
            'lq': patch_lq_tr,
            'mv': mv_step,
            'wbg': wb_gain,
            'bl_tmp': bl_tmp
        }
        if patch_map is not None:
            result['detail_map'] = torch.from_numpy(patch_map.astype(np.float32))
        return result
 

    def __len__(self):
        return self.length #self.real_num #
