from os import path as osp
from torch.utils import data as data
import torch
import cv2
import numpy as np
import random

from data.data_util import pre_read_filename
from data.transforms import (
    raw_random_mv_crop, add_local_mv_patch_fix,
    enhance_sat, enhance_detail_raw
)
from data.raw_process import (
    prepare_gau_ns, add_gau_ns, gen_poi_ns, inverse_wbg,
    bright_decline, blc, add_defective_pixel, prepare_gau_ns_bl
)
from utils.registry import DATASET_REGISTRY

@DATASET_REGISTRY.register()
class LinearRawTestDataset(data.Dataset):
    """Test dataset - 完全对齐 LinearRawDataset 的数据处理流程"""

    def __init__(self, opt):
        super(LinearRawTestDataset, self).__init__()
        self.opt = opt
        self.gt_folder = opt['gt']
        self.bias_frame_folder = opt['bias_frame']
        self.localpatch_folder = opt['local_patch']
        self.mv_mode = self.opt.get('mv_mode', 0)
        self.size_patch = self.opt['gt_size']
        self.recur_frm_num = self.opt['recur_frm_num']
        self.use_hflip = self.opt.get('use_hflip', False)
        self.use_rot = self.opt.get('use_rot', False)
        self.addback_mode = self.opt.get('addback_mode', 4)
        self.again = self.opt.get('again', 0.95)
        # Convert to list format for gen_poi_ns function
        if isinstance(self.again, float):
            self.again = [self.again] * 4
        self.localmv_ratio = self.opt.get('localmv_ratio', 0.5)
        self.local_patch_num = self.opt.get('local_patch_num', 0)
        self.add_dp_num = self.opt.get('add_dp_num', 0)
        self.decline_range = self.opt.get('decline_range', [20, 220])
        self.decline_ratio = self.opt.get('decline_ratio', 0.8)
        self.lq_blur_ratio = self.opt.get('lq_blur_ratio', 0)

        self.white_level = opt.get('white_level', 4095)
        self.black_level = -opt.get('white_level', 4095)

        self.gt_set = pre_read_filename(self.gt_folder)
        self.local_set = pre_read_filename(self.localpatch_folder)
        self.bias_set = pre_read_filename(self.bias_frame_folder)
        self.length = len(self.gt_set)

        # 测试模式：指定要测试的 index 列表
        self.test_indices = self.opt.get('test_indices', None)
        if self.test_indices is not None:
            self.length = len(self.test_indices)

        self.enhance_sat_en = self.opt.get('enhance_sat_en', False)
        self.enhance_detail_en = self.opt.get('enhance_detail_en', False)
        self.enhance_detail_ratio = self.opt.get('enhance_detail_ratio', 0.3)

    def __getitem__(self, index):
        # 如果指定了 test_indices，将 index 映射到实际的 gt index
        if self.test_indices is not None:
            actual_index = self.test_indices[index]
        else:
            actual_index = index

        # ==== 加载 GT 数据 (完全对齐 LinearRawDataset) ====
        raw_gt = np.load(osp.join(self.gt_folder, self.gt_set[actual_index])).astype('float32')
        if raw_gt.ndim == 4 and raw_gt.shape[0] == 1:
            raw_gt = raw_gt.squeeze(0)
        elif raw_gt.ndim == 3 and raw_gt.shape[0] != 4:
            if raw_gt.shape[2] == 4:
                raw_gt = np.transpose(raw_gt, (2, 0, 1))

        # 准备高斯噪声帧
        # patch_gau_ns = prepare_gau_ns(self.bias_frame_folder, self.bias_set, self.recur_frm_num, self.size_patch)
        patch_gau_ns = prepare_gau_ns_bl(self.bias_frame_folder, self.bias_set, self.recur_frm_num, self.size_patch)

        # ==== 增强处理 ====
        # enhance_sat
        if self.enhance_sat_en:
            raw_gt = enhance_sat(raw_gt, [1, 3], 0, self.white_level)

        # enhance_detail
        if self.enhance_detail_en:
            raw_gt = enhance_detail_raw(raw_gt, detail_strength=[1, 1.5], white_level=4095, sigma=1.2, decline_ratio=self.enhance_detail_ratio)

        # ==== 随机裁剪 ====
        patch_gt, h_step, w_step = raw_random_mv_crop(raw_gt, self.size_patch, frm_num=self.recur_frm_num, mv_mode=self.mv_mode)
        mv_step = np.array([h_step, w_step])

        # ==== 局部运动 patch ====
        # When local_patch_num=0, add_local_mv_patch_fix returns zeros but may still try to access addback_map_tmp
        # Force localmv_ratio=0 to ensure early return with valid addback_map
        patch_gt_lm, addback_map = add_local_mv_patch_fix(patch_gt, self.localpatch_folder, self.local_set, 1, self.local_patch_num, 0)

        # ==== 逆白平衡 ====
        patch_gt, wb_gain = inverse_wbg(patch_gt_lm)

        # ==== 亮度衰减 (bright_decline) ====
        patch_gt = bright_decline(patch_gt / self.white_level,
                                  max_level=self.decline_range[1] / self.white_level,
                                  min_level=self.decline_range[0] / self.white_level,
                                  decline_ratio=self.decline_ratio)
        patch_gt = np.clip(np.floor(patch_gt * self.white_level + 0.5), self.black_level, self.white_level)
    
        # ==== 泊松噪声 (gen_poi_ns) ====
        patch_poi_ns = gen_poi_ns(patch_gt, self.again)
        patch_poi_ns = np.clip(patch_poi_ns, self.black_level, self.white_level)

        # ==== 高斯噪声 (add_gau_ns) ====
        # patch_lq = add_gau_ns(patch_poi_ns, patch_gau_ns, offset_gau=0, black_level=self.black_level, white_level=self.white_level)
        patch_lq = patch_poi_ns + patch_gau_ns
        patch_lq = np.clip(patch_lq, self.black_level, self.white_level)
        mean_gau = np.mean(patch_gau_ns,axis=(0,2,3), keepdims=True)
        patch_gt = patch_gt + mean_gau

        # ==== 归一化调整 ====
        patch_gt = patch_gt / self.white_level
        patch_lq = patch_lq / self.white_level

        # 通道增益调整
        if np.mean(patch_gt[:, 0]) > 0.000001:
            patch_gt[:, 0] = patch_gt[:, 0] * (np.mean(patch_lq[:, 0]) / np.mean(patch_gt[:, 0]))
        if np.mean(patch_gt[:, 1]) > 0.000001:
            patch_gt[:, 1] = patch_gt[:, 1] * (np.mean(patch_lq[:, 1]) / np.mean(patch_gt[:, 1]))
        if np.mean(patch_gt[:, 2]) > 0.000001:
            patch_gt[:, 2] = patch_gt[:, 2] * (np.mean(patch_lq[:, 2]) / np.mean(patch_gt[:, 2]))
        if np.mean(patch_gt[:, 3]) > 0.000001:
            patch_gt[:, 3] = patch_gt[:, 3] * (np.mean(patch_lq[:, 3]) / np.mean(patch_gt[:, 3]))

        # ==== 计算噪声差异 ====
        patch_ns = patch_lq - patch_gt

        # ==== addback_map 处理 ====
        if self.addback_mode == 0:
            addback_map[np.where(addback_map < 0.2)] = 0.2
        elif self.addback_mode == 3:
            addback_map[np.where(addback_map < 0.1)] = 0.1
        elif self.addback_mode == 4:
            # 模式4：全局值从1开始每帧下降0.05，下降到0.1为止
            frm_num = addback_map.shape[0]
            global_addback = np.zeros_like(addback_map)
            for j in range(frm_num):
                global_value = max(1.0 - j * 0.05, 0.1)
                global_addback[j] = global_value
            addback_map = global_addback
            addback_map = np.clip(addback_map, 0, 1)

        # ==== 混合 GT 和 LQ ====
        patch_gt = patch_gt * (1 - addback_map) + patch_lq * addback_map

        # ==== LQ 模糊处理 ====
        if self.lq_blur_ratio > 0:
            patch_lq_clean = patch_lq - patch_ns
            blur_ratio = self.lq_blur_ratio
            for i in range(self.recur_frm_num):
                patch_lq_clean[i, 0] = cv2.GaussianBlur(patch_lq_clean[i, 0], (5, 5), 0) * blur_ratio + patch_lq_clean[i, 0] * (1 - blur_ratio)
                patch_lq_clean[i, 1] = cv2.GaussianBlur(patch_lq_clean[i, 1], (5, 5), 1) * blur_ratio + patch_lq_clean[i, 1] * (1 - blur_ratio)
                patch_lq_clean[i, 2] = cv2.GaussianBlur(patch_lq_clean[i, 2], (5, 5), 2) * blur_ratio + patch_lq_clean[i, 2] * (1 - blur_ratio)
                patch_lq_clean[i, 3] = cv2.GaussianBlur(patch_lq_clean[i, 3], (5, 5), 3) * blur_ratio + patch_lq_clean[i, 3] * (1 - blur_ratio)
            patch_lq = patch_lq_clean + patch_ns

        # ==== 缺陷像素处理 ====
        patch_lq, patch_gt = add_defective_pixel(patch_lq, patch_gt, dp_num=100, add_times=self.add_dp_num // 100)

        # ==== Black level offset ====
        # patch_gt = np.clip(patch_gt + 447 / 4095, 0, 1)
        # patch_lq = np.clip(patch_lq + 447 / 4095, 0, 1)
        patch_gt = np.clip(patch_gt , 0, 1)
        patch_lq = np.clip(patch_lq , 0, 1)

        # ==== 转��为 tensor ====
        patch_gt_tr = torch.from_numpy(patch_gt.astype(np.float32))
        patch_lq_tr = torch.from_numpy(patch_lq.astype(np.float32))
        mv_step = torch.from_numpy(mv_step.astype(np.float32))
        wb_gain = torch.from_numpy(wb_gain.astype(np.float32))

        # 返回测试数据
        return {
            'lq': patch_lq_tr,
            'gt': patch_gt_tr,
            'lq_path': f'index_{actual_index}.npy',
            'wbg': wb_gain,
            'mv': mv_step
        }

    def __len__(self):
        return self.length

# 自定义 collate_fn
def linearrawtest_collate_fn(batch):
    """Custom collate function for LinearRawTestDataset"""
    lq_list = []
    gt_list = []
    lq_path_list = []
    wbg_list = []

    for item in batch:
        lq_list.append(item['lq'])
        gt_list.append(item['gt'])
        lq_path_list.append(item.get('lq_path', 'unknown'))
        wbg_list.append(item.get('wbg', torch.ones(4)))

    lq = torch.stack(lq_list, dim=0)
    gt = torch.stack(gt_list, dim=0)

    return {
        'lq': lq,
        'gt': gt,
        'lq_path': lq_path_list,
        'wbg': wbg_list
    }
