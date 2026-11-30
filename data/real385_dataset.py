from os import path as osp
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import torch
import cv2
import sys

from data.data_util import pre_read_npy, pre_read_filename
from utils import FileClient, imfrombytes, img2tensor, rgb2ycbcr, scandir
from data.transforms import enhance_sat, seq_augment, seq_random_mv_crop, augment, raw_seq_random_crop, raw_random_mv_crop, add_local_mv_patch, add_dot, add_color, add_color2, add_text, add_text2
from data.raw_process import blc, sel_ns_random, inverse_wbg, pre_gen_gau, quantize, gen_poi_ns, prepare_gau_ns, inverse_wdr, gaussianblur, bright_decline, pre_read_gau, add_gau_ns, align_luma, wdr_623mode, add_defective_pixel
from utils.registry import DATASET_REGISTRY
import numpy as np
import time, random
from torch.nn import functional as F
import matplotlib.pyplot as plot

@DATASET_REGISTRY.register()
class Real385Dataset(data.Dataset):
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
        super(Real385Dataset, self).__init__()
        self.opt = opt
        self.gt_folder = opt['gt']
        self.ns_frame_folder = opt['ns_frame']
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
        self.lq_blur_ratio = self.opt['lq_blur_ratio']
        self.blc = self.opt['blc']

        self.white_level = 4095

        self.gt_set = pre_read_filename(self.gt_folder)
        self.local_set = pre_read_filename(self.localpatch_folder)
        self.length = len(self.gt_set)

        self.ns_set = pre_read_filename(self.ns_frame_folder)

        self.enhance_sat_en = self.opt['enhance_sat_en']

    def __getitem__(self, index):

        len_list = len(self.ns_set)
        idx_npy = random.randint(0, len_list - 1)

        idx_npy = 0

        ns_file_name = self.ns_set[idx_npy]

        seq_num = ns_file_name.split('_')[0]

        # 在GT文件列表中查找匹配的序号
        gt_file_name = None
        for gt_name in self.gt_set:
            gt_seq_num = gt_name.split('_')[0]
            if gt_seq_num == seq_num:
                gt_file_name = gt_name
                break

        if gt_file_name is None:
            raise ValueError(f'未找到与 {ns_file_name} 匹配的GT文件 (序号: {seq_num})')

        raw_ns = np.load(osp.join(self.ns_frame_folder, ns_file_name)).astype('float32')
        seq_ns, cha_ns, hei_ns, wid_ns = raw_ns.shape

        # 加载GT数据
        raw_gt = np.load(osp.join(self.gt_folder, gt_file_name)).astype('float32')
        if raw_gt.ndim == 3:
            raw_gt = raw_gt[np.newaxis, ...]
        _, cha_gt, hei_gt, wid_gt = raw_gt.shape

        # 初始化输出数组
        sel_ns = np.zeros((self.recur_frm_num, cha_ns, self.size_patch, self.size_patch), dtype=np.float32)
        sel_gt = np.zeros((self.recur_frm_num, cha_gt, self.size_patch, self.size_patch), dtype=np.float32)

        # 随机选择 frm_num 帧的索引
        idx_list = random.sample(range(0, seq_ns), self.recur_frm_num)

        # 随机裁剪位置
        left = random.randint(0, wid_ns - self.size_patch)
        top = random.randint(0, hei_ns - self.size_patch)

        # 裁剪噪声帧
        for i in range(self.recur_frm_num):
            sel_ns[i, :] = raw_ns[idx_list[i], :, top:top+self.size_patch, left:left+self.size_patch]

        # 裁剪GT帧 (同一位置重复 frm_num 次)
        for i in range(self.recur_frm_num):
            sel_gt[i, :] = raw_gt[0, :, top:top+self.size_patch, left:left+self.size_patch]

        # data augment: flip, rotation
        sel_gt, sel_ns = seq_augment(sel_gt, sel_ns,  self.use_hflip, self.use_rot)

        # sel_gt = sel_gt / self.white_level
        # sel_ns = sel_ns / self.white_level
        sel_gt = (sel_gt - self.blc) / self.white_level
        sel_gt = np.clip(sel_gt, 0, None)

        sel_ns = (sel_ns - self.blc) / self.white_level

        # # addback
        # addback_ratio = [1, 1, 0.8, 0.6, 0.4, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]    # must < self.recur_frm_num
        # # addback_ratio = [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]
        # alphas = np.array(addback_ratio).astype(np.float32)
        # for i in range(len(alphas)):
        #     sel_gt[i, :] = sel_gt[i, :] * (1.0 - alphas[i]) + sel_ns[i, :] * alphas[i]

        wb_gain_ = np.ones((1,4,1,1), dtype='float32')
        wb_gain_[:,0] = 1
        wb_gain_[:,3] = 1

        mv_step = np.array([0, 0])

        patch_gt_tr = torch.from_numpy(sel_gt.astype(np.float32))
        patch_lq_tr = torch.from_numpy(sel_ns.astype(np.float32))
        mv_step = torch.from_numpy(mv_step.astype(np.float32))
        wb_gain = torch.from_numpy(wb_gain_.astype(np.float32))

        return {'gt': patch_gt_tr, 'lq':patch_lq_tr, 'mv':mv_step, 'wbg':wb_gain}

    def __len__(self):
        return self.length #self.real_num #
