import torch
from collections import OrderedDict
from os import path as osp
import os
from tqdm import tqdm
import sys

from archs import build_network
from losses import build_loss
from utils import get_root_logger, imwrite, tensor2img, demosaic, raw2rgb, addnoiseback, blc_for928
from data import raw_process_gpu
from utils.registry import MODEL_REGISTRY
from utils.matlab_functions import imresize
from .base_model import BaseModel
import time
import cv2
import random
import numpy as np

@MODEL_REGISTRY.register()
class LinearRawModel(BaseModel):
    """Base SR model for single image super-resolution."""

    def __init__(self, opt):
        super(LinearRawModel, self).__init__(opt)

        # define network
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)
        self.count = 0
        self.gt = None
        self.detail_map = None
        self.bl_tmp = None
        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        self.in_pre_en = opt['in_pre_en']
        # 新增：是否使用简单的hidden调用方式（2参数），否则使用原来的3参数方式
        self.use_simple_hidden = opt.get('use_simple_hidden', False)
        self.rep_is_removed = opt.get('rep_is_removed', 0)
        if load_path is not None:
            if self.is_train:
                while 1:
                    if osp.exists(load_path):
                        print('load path exist.')
                        break
                    else:
                        print('load path does not exist. sleep 1800s.')
                        time.sleep(1800)
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g, load_path, self.opt['path'].get('strict_load_g', True), param_key)

        if self.is_train:
            self.scheduler_type = self.opt['train']['scheduler'].pop('type')
            self.optim_type = self.opt['train']['optim_g'].pop('type')
            self.init_training_settings()
            self.recur_frm_num = opt['datasets']['train']['recur_frm_num']
            # TBPTT: 每段处理帧数，默认等于recur_frm_num（全量处理，不退火）
            self.slip_frm_num = opt['train'].get('slip_frm_num', self.recur_frm_num)
            self.ngrad_num = opt['train'].get('ngrad_num', 1)
            # 创建与recur_frm_num联动的loss_weight数组，默认值为1
            self.loss_weight = [1.0] * self.recur_frm_num
            # 如果yml中定义了loss_weight，从前往后覆盖默认值
            if 'loss_weight' in opt['train'] and opt['train']['loss_weight']:
                configured_weights = opt['train']['loss_weight']
                for i, w in enumerate(configured_weights):
                    if i < self.recur_frm_num:
                        self.loss_weight[i] = w
            self.rep_is_removed = opt['rep_is_removed']
            # Validation image saving settings
            self.val_save_freq = self.opt['train'].get('val_save_freq', 0)  # 0 means don't save
            if self.val_save_freq > 0:
                # experiments_root is like: experiments/{experiment_name}
                self.val_save_dir = osp.join(self.opt['path']['experiments_root'], 'visualization')
                os.makedirs(self.val_save_dir, exist_ok=True)

            # TBPTT调试选项：验证修改有效性
            self.debug_save_iter = self.opt['train'].get('debug_save_iter', None)
            self.debug_save_batch = self.opt['train'].get('debug_save_batch', 0)

            msgbeta_iters = self.opt['train'].get('debug_msgbeta_gt_map_iters', [])
            if isinstance(msgbeta_iters, int):
                msgbeta_iters = [msgbeta_iters]
            self.debug_msgbeta_gt_map_iters = {int(x) for x in msgbeta_iters}
            self.debug_msgbeta_gt_map_frame = int(
                self.opt['train'].get('debug_msgbeta_gt_map_frame', 1))
            self.debug_msgbeta_gt_map_batch = int(
                self.opt['train'].get('debug_msgbeta_gt_map_batch', 0))

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            # load pretrained model
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if load_path is not None:
                self.load_network(self.net_g_ema, load_path, self.opt['path'].get('strict_load_g', True), 'params_ema')
            else:
                self.model_ema(0)  # copy net_g weight
            self.net_g_ema.eval()

        # define losses
        # if train_opt.get('pixel_opt'):
        #     self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        # else:
        #     self.cri_pix = None

        # non-linear L1

        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = None

        if train_opt.get('logl1_opt'):
            self.cri_logl1 = build_loss(train_opt['logl1_opt']).to(self.device)
        else:
            self.cri_logl1 = None

        if train_opt.get('mean_opt'):
            self.cri_mean = build_loss(train_opt['mean_opt']).to(self.device)
        else:
            self.cri_mean = None

        if train_opt.get('grad_opt'):
            self.cri_grad = build_loss(train_opt['grad_opt']).to(self.device)
        else:
            self.cri_grad = None

        if train_opt.get('map_opt'):
            self.cri_map = build_loss(train_opt['map_opt']).to(self.device)
        else:
            self.cri_map = None

        if train_opt.get('edge_opt'):
            self.cri_edge = build_loss(train_opt['edge_opt']).to(self.device)
        else:
            self.cri_edge = None

        if train_opt.get('ssim_opt'):
            self.cri_ssim = build_loss(train_opt['ssim_opt']).to(self.device)
        else:
            self.cri_ssim = None

        if train_opt.get('cosi_opt'):
            self.cri_cosi = build_loss(train_opt['cosi_opt']).to(self.device)
        else:
            self.cri_cosi = None

        if train_opt.get('color_opt'):
            self.cri_color = build_loss(train_opt['color_opt']).to(self.device)
        else:
            self.cri_color = None

        if train_opt.get('hf_opt'):
            self.cri_hf = build_loss(train_opt['hf_opt']).to(self.device)
        else:
            self.cri_hf = None

        if train_opt.get('lf_opt'):
            self.cri_lf = build_loss(train_opt['lf_opt']).to(self.device)
        else:
            self.cri_lf = None

        if train_opt.get('diff_opt'):
            self.cri_diff = build_loss(train_opt['diff_opt']).to(self.device)
        else:
            self.cri_diff = None

        if train_opt.get('diff_base_opt'):
            self.cri_diffbase = build_loss(train_opt['diff_base_opt']).to(self.device)
            self.diff_skip_thresh = train_opt.get('diff_skip_thresh', None)  # >None时跳过diff过大帧
        else:
            self.cri_diffbase = None
            self.diff_skip_thresh = None

        if train_opt.get('fft_opt'):
            self.cri_fft = build_loss(train_opt['fft_opt']).to(self.device)
        else:
            self.cri_fft = None

        # if train_opt.get('ghost_opt'):
        #     self.cri_ghost = build_loss(train_opt['ghost_opt']).to(self.device)
        # else:
        #     self.cri_ghost = None

        if train_opt.get('nsmean_opt'):
            self.cri_nsmean = build_loss(train_opt['nsmean_opt']).to(self.device)
        else:
            self.cri_nsmean = None

        # if train_opt.get('tv_opt'):
        #     self.cri_tv = build_loss(train_opt['tv_opt']).to(self.device)
        # else:
        #     self.cri_tv = None
        if train_opt.get('vgg_opt'):
            self.cri_vgg = build_loss(train_opt['vgg_opt']).to(self.device)
        else:
            self.cri_vgg = None

        if train_opt.get('avg_opt'):
            self.cri_avg = build_loss(train_opt['avg_opt']).to(self.device)
        else:
            self.cri_avg = None

    def setup_optimizers(self):
        train_opt = self.opt['train']
        train_only_prefixes = tuple(train_opt.get('train_only_prefixes', []))
        optim_params = []
        self.optimizers = []
        logger = get_root_logger()
        for k, v in self.net_g.named_parameters():
            if 'gauss_filter' in k:
                v.requires_grad = False

            if train_only_prefixes and not k.startswith(train_only_prefixes):
                v.requires_grad = False

            if v.requires_grad:
                optim_params.append(v)
            else:
                logger.warning(f'Params {k} will not be optimized.')

        if train_only_prefixes:
            logger.info(f'Train only prefixes: {train_only_prefixes}')

        # optim_type = train_opt['optim_g'].pop('type')
        self.optimizer_g = self.get_optimizer(self.optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)

    def feed_data(self, data):
        if 'lq' in data:
            self.lq = data['lq'].to(self.device)

        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

        if 'lq_st' in data:
            self.lq_st = data['lq_st'].to(self.device)

        if 'gt_st' in data:
            self.gt_st = data['gt_st'].to(self.device)

        if 'mv' in data:
            self.mv_step = data['mv'].to(self.device)

        if 'wbg' in data:
            self.wbg = data['wbg'].to(self.device)

        self.detail_map = (
            data['detail_map'].to(self.device)
            if 'detail_map' in data else None)

        self.bl_tmp = data['bl_tmp'].to(self.device) if 'bl_tmp' in data else None

    def save_validation_image(self, lq_cur, output_cur, gt_cur, wbg, iter_idx):
        """Save validation images: input, output, GT side by side.

        Args:
            lq_cur: Network input, shape (B, 4, H, W), range [0, 1]
            output_cur: Network output, shape (B, 4, H, W), range [0, 1]
            gt_cur: Ground truth, shape (B, 4, H, W), range [0, 1]
            wbg: White balance gains (not used)
            iter_idx: Current iteration number
        """
        # Take the first sample in batch
        lq = lq_cur[0].cpu().detach()  # (4, H, W)
        pred = output_cur[0].cpu().detach()  # (4, H, W)
        gt = gt_cur[0].cpu().detach()  # (4, H, W)

        # RGGB to RGB conversion WITHOUT white balance correction
        def raw_to_rgb_no_wb(raw):
            # raw: (4, H, W) in RGGB order [R, Gr, Gb, B]
            # Data range is [0, 1] after normalization
            # NO white balance correction
            r = raw[0]
            gr = raw[1]
            gb = raw[2]
            b = raw[3]
            # Create RGB image (use average of Gr and Gb for green)
            rgb = torch.stack([r, (gr + gb) / 2, b], dim=0)  # (3, H, W)
            return rgb

        # Convert to RGB
        lq_rgb = raw_to_rgb_no_wb(lq)
        pred_rgb = raw_to_rgb_no_wb(pred)
        gt_rgb = raw_to_rgb_no_wb(gt)

        # Save original mean BEFORE any brightness adjustment
        lq_orig_mean = lq_rgb.mean().item()
        pred_orig_mean = pred_rgb.mean().item()
        gt_orig_mean = gt_rgb.mean().item()

        # Adaptive brightness based on mean value (for visualization)
        def adaptive_brightness(raw_rgb, target_mean=0.3):
            """直接缩放亮度到目标均值，方便人眼查看"""
            mean_val = raw_rgb.mean().item()
            scale = 1.0
            if mean_val > 0.001:
                scale = target_mean / mean_val
                raw_rgb = raw_rgb * scale
                raw_rgb = torch.clamp(raw_rgb, 0, 1)
            return raw_rgb, scale

        lq_rgb, lq_scale = adaptive_brightness(lq_rgb)
        pred_rgb, pred_scale = adaptive_brightness(pred_rgb)
        gt_rgb, gt_scale = adaptive_brightness(gt_rgb)

        # Convert to numpy and scale to 0-255
        lq_np = (lq_rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        pred_np = (pred_rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        gt_np = (gt_rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        # Add white border (extra bottom space for text labels)
        border_size = 15
        bottom_label_space = 55
        lq_np = cv2.copyMakeBorder(lq_np, border_size, bottom_label_space, border_size, border_size,
                                   cv2.BORDER_CONSTANT, value=(255, 255, 255))
        pred_np = cv2.copyMakeBorder(pred_np, border_size, bottom_label_space, border_size, border_size,
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255))
        gt_np = cv2.copyMakeBorder(gt_np, border_size, bottom_label_space, border_size, border_size,
                                   cv2.BORDER_CONSTANT, value=(255, 255, 255))

        # Add labels below each image (in the bottom white border area)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        text_color = (0, 0, 0)

        def add_label_below(img, label, orig_mean, scale):
            h, w = img.shape[:2]
            # Line 1: label
            cv2.putText(img, label, (border_size, h - 40), font, font_scale, text_color, thickness)
            # Line 2: original mean
            cv2.putText(img, f"Original Mean: {orig_mean:.4f}", (border_size, h - 22), font, font_scale, text_color, thickness)
            # Line 3: scale
            cv2.putText(img, f"Scale: {scale:.2f}", (border_size, h - 6), font, font_scale, text_color, thickness)
            return img

        lq_labeled = add_label_below(lq_np, "Input (LQ)", lq_orig_mean, lq_scale)
        pred_labeled = add_label_below(pred_np, "Output (Pred)", pred_orig_mean, pred_scale)
        gt_labeled = add_label_below(gt_np, "GT (Ground Truth)", gt_orig_mean, gt_scale)

        # Add gap between images
        gap_size = 10
        h = lq_labeled.shape[0]
        gap = np.ones((h, gap_size, 3), dtype=np.uint8) * 255

        # Create white canvas and paste images
        total_width = lq_labeled.shape[1] + gap_size + pred_labeled.shape[1] + gap_size + gt_labeled.shape[1]
        canvas = np.ones((h, total_width, 3), dtype=np.uint8) * 255

        # Paste images onto canvas
        x1 = 0
        x2 = x1 + lq_labeled.shape[1] + gap_size
        x3 = x2 + pred_labeled.shape[1] + gap_size
        canvas[:, x1:x1 + lq_labeled.shape[1]] = lq_labeled
        canvas[:, x2:x2 + pred_labeled.shape[1]] = pred_labeled
        canvas[:, x3:x3 + gt_labeled.shape[1]] = gt_labeled

        # Save image
        if isinstance(iter_idx, str):
            # 字符串类型（如 "100_frm77"）
            save_path = osp.join(self.val_save_dir, f'iter{iter_idx}.png')
        else:
            save_path = osp.join(self.val_save_dir, f'iter{iter_idx:08d}.png')
        cv2.imwrite(save_path, canvas)

    def save_debug_frames(self, outputs_dict, iter_idx):
        """Save debug images for TBPTT validation: save all frames as RGB PNG.

        Args:
            outputs_dict: dict with keys 'lq', 'output', 'gt', each is (B, T, C, H, W)
            iter_idx: Current iteration number
        """
        if not self.debug_save_iter:
            return

        batch_idx = self.debug_save_batch

        # Create debug save directory
        debug_dir = osp.join(self.opt['path']['experiments_root'], 'debug_frames')
        os.makedirs(debug_dir, exist_ok=True)

        # RGGB to RGB conversion (reuse from save_validation_image)
        def raw_to_rgb_no_wb(raw):
            # raw: (C, H, W) in RGGB order [R, Gr, Gb, B]
            r = raw[0]
            gr = raw[1]
            gb = raw[2]
            b = raw[3]
            rgb = torch.stack([r, (gr + gb) / 2, b], dim=0)  # (3, H, W)
            return rgb

        # Adaptive brightness for visualization (reuse from save_validation_image)
        def adaptive_brightness(raw_rgb, target_mean=0.3):
            """直接缩放亮度到目标均值，方便人眼查看"""
            mean_val = raw_rgb.mean().item()
            if mean_val > 0.001:
                scale = target_mean / mean_val
                raw_rgb = raw_rgb * scale
                raw_rgb = torch.clamp(raw_rgb, 0, 1)
            return raw_rgb

        # Save each frame type - only save last 3 frames
        for data_type in ['lq', 'output', 'gt']:
            data = outputs_dict[data_type]  # (B, T, C, H, W)
            num_frames = data.shape[1]

            # 只保存最后3帧
            start_frame = max(0, num_frames - 10)
            for t in range(start_frame, num_frames):
                # Get frame: (C, H, W)
                frame = data[batch_idx, t]

                # Convert RGGB to RGB
                rgb = raw_to_rgb_no_wb(frame)

                # Apply adaptive brightness
                rgb_adjusted = adaptive_brightness(rgb)

                # Convert to numpy and scale to 0-255
                rgb_np = (rgb_adjusted.detach().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

                # Save image
                save_path = osp.join(debug_dir, f'iter{iter_idx:08d}_{data_type}_frm{t:03d}.png')
                cv2.imwrite(save_path, rgb_np)

        logger = get_root_logger()
        logger.info(f'Debug frames saved to {debug_dir} for iter {iter_idx}')
    def save_msgbeta_gt_maps(self, gt_img, iter_idx, frame_idx):
        """Save GT finite-difference maps used by MSGBetaLoss."""
        logger = get_root_logger()
        if not hasattr(self.cri_grad, 'get_gt_gradient_maps'):
            logger.warning('Configured gradient loss does not expose MSGBetaLoss GT maps.')
            return

        batch_idx = self.debug_msgbeta_gt_map_batch
        if not 0 <= batch_idx < gt_img.shape[0]:
            logger.warning(
                f'Skip MSGBetaLoss map dump: batch index {batch_idx} is out of range.')
            return

        output_dir = osp.join(self.opt['path']['experiments_root'], 'msgbeta_gt_maps')
        os.makedirs(output_dir, exist_ok=True)
        map_levels = self.cri_grad.get_gt_gradient_maps(gt_img)
        overview_rows = []

        def rggb_mosaic(chw):
            return np.concatenate([
                np.concatenate([chw[0], chw[1]], axis=1),
                np.concatenate([chw[2], chw[3]], axis=1)
            ], axis=0)

        def add_channel_guides(image):
            height, width = image.shape[:2]
            cv2.line(image, (width // 2, 0), (width // 2, height - 1), 255, 1)
            cv2.line(image, (0, height // 2), (width - 1, height // 2), 255, 1)
            return image

        def positive_vis(value):
            limit = max(float(np.percentile(value, 99.5)), 1e-8)
            image = np.clip(value / limit, 0, 1)
            return np.round(image * 255).astype(np.uint8), limit

        def signed_vis(value):
            limit = max(float(np.percentile(np.abs(value), 99.5)), 1e-8)
            image = np.clip(value / limit, -1, 1) * 0.5 + 0.5
            return np.round(image * 255).astype(np.uint8), limit

        def labeled_panel(image, label, size=320):
            panel = cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)
            panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
            panel = cv2.copyMakeBorder(
                panel, 48, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            cv2.putText(panel, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, 'R | Gr / Gb | B', (8, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                        (210, 210, 210), 1, cv2.LINE_AA)
            return panel

        prefix = f'case{iter_idx:02d}_iter{iter_idx:08d}_frm{frame_idx:03d}'
        for level in map_levels:
            scale_index = level['scale_index']
            gamma_gt = level['gamma_gt'][batch_idx].detach().float().cpu().numpy()
            grad_h = level['grad_h'][batch_idx].detach().float().cpu().numpy()
            grad_w = level['grad_w'][batch_idx].detach().float().cpu().numpy()

            grad_h_full = np.zeros_like(gamma_gt)
            grad_w_full = np.zeros_like(gamma_gt)
            grad_h_full[:, :-1, :] = grad_h
            grad_w_full[:, :, :-1] = grad_w
            magnitude = np.abs(grad_h_full) + np.abs(grad_w_full)

            grad_h_mosaic = rggb_mosaic(grad_h_full)
            grad_w_mosaic = rggb_mosaic(grad_w_full)
            magnitude_mosaic = rggb_mosaic(magnitude)

            grad_h_png, grad_h_limit = signed_vis(grad_h_mosaic)
            grad_w_png, grad_w_limit = signed_vis(grad_w_mosaic)
            magnitude_png, magnitude_limit = positive_vis(magnitude_mosaic)
            images = [grad_h_png, grad_w_png, magnitude_png]
            names = ['grad_h_signed', 'grad_w_signed', 'grad_magnitude']
            limits = [grad_h_limit, grad_w_limit, magnitude_limit]
            row = []
            for image, name, limit in zip(images, names, limits):
                image = add_channel_guides(image)
                path = osp.join(
                    output_dir, f'{prefix}_scale{scale_index}_{name}.png')
                if not cv2.imwrite(path, image):
                    raise IOError(f'Failed to save MSGBetaLoss map: {path}')
                row.append(labeled_panel(
                    image, f'scale{scale_index} {name} clip={limit:.5g}'))
            overview_rows.append(np.concatenate(row, axis=1))

            logger.info(
                f'MSGBeta GT case{iter_idx} scale{scale_index}: '
                f'shape={gamma_gt.shape}, '
                f'gamma=[{gamma_gt.min():.6g}, {gamma_gt.max():.6g}], '
                f'grad_h=[{grad_h.min():.6g}, {grad_h.max():.6g}], '
                f'grad_w=[{grad_w.min():.6g}, {grad_w.max():.6g}]')

        overview = np.concatenate(overview_rows, axis=0)
        overview_path = osp.join(output_dir, f'{prefix}_overview.png')
        if not cv2.imwrite(overview_path, overview):
            raise IOError(f'Failed to save MSGBetaLoss overview: {overview_path}')
        logger.info(f'MSGBetaLoss GT maps saved to {output_dir}')

    def optimize_parameters(self, epoch, current_iter, prune=False, steps_per_epoch=None, compression_scheduler=None):

        # TBPTT: 分段反向传播
        # slip_frm_num == recur_frm_num 时退化为原行为（全量处理）
        hidden0 = None  # 初始hidden state

        # 收集所有帧的输出用于debug
        all_outputs = []

        # TBPTT: 获取总chunk数
        total_chunks = (self.recur_frm_num - 1) // self.slip_frm_num  # 从帧1开始，索引0不用
        chunk_idx = 0  # chunk计数器

        output_cur = None
        # 初始化hidden state
        batch, seq, cha, hei, wid = self.lq.shape
        hidden0 = torch.zeros((batch, 32, hei//2, wid//2)).to(self.device)
        output_pre = None
        output_cur = None
        # 外层循环：按slip_frm_num分块处理
        for chunk_start in range(1, self.recur_frm_num, self.slip_frm_num):
            chunk_idx += 1

            l_total = 0

            # 第一个chunk不进行反向传播和权重更新
            if chunk_idx <= self.ngrad_num:
                # 使用no_grad避免保留中间激活，节省显存
                with torch.no_grad():
                    # 仅传递hidden state，不计算loss
                    chunk_end = min(chunk_start + self.slip_frm_num, self.recur_frm_num)
                    for i in range(chunk_start, chunk_end):
                        idx = i
                        output_pre = output_cur
                        if output_pre is None:
                            x_pre_input = self.lq[:, idx - 1] if idx > 1 else self.lq[:, 0]
                        else:
                            x_pre_input = output_pre

                        if self.rep_is_removed:
                            output_cur, hidden0 = self.net_g(self.lq[:, idx], hidden0)
                        else:
                            output_cur, hidden0 = self.net_g(self.lq[:, idx], x_pre_input, hidden0)
                    # 传递hidden state到下一个chunk
                        all_outputs.append(output_cur)
                    if hidden0 is not None:
                        hidden0 = hidden0.detach()
                    if output_cur is not None:
                        output_cur = output_cur.detach()
                continue

            if prune == False:
                self.optimizer_g.zero_grad()

            if compression_scheduler:
                compression_scheduler.on_minibatch_begin(epoch, current_iter, steps_per_epoch, self.optimizer_g)

            loss_dict = OrderedDict()
            batch, seq, cha, hei, wid = self.lq.shape
            subtract_val = 447/4095
            effective_weight = 1

            chunk_end = min(chunk_start + self.slip_frm_num, self.recur_frm_num)

            # 内层循环：处理当前chunk内的每一帧
            for i in range(chunk_start, chunk_end):
                idx = i  # 帧索引（相对于整体）
                output_pre = output_cur

                # # 计算当前帧的有效loss_weight（用于第二个chunk的渐变权重）
                # if is_second_chunk:
                #     # 帧在chunk内的位置（0到1）
                #     frame_pos = (i - chunk_start) / max(chunk_end - chunk_start - 1, 1)
                #     effective_weight = min(1.0, frame_pos)
                # else:
                    # effective_weight = 1
                effective_weight = self.loss_weight[idx]

                # hidden state 初始化：仅在每个chunk开始时（且是第一个chunk）
                if idx == chunk_start and idx == 1:
                    # hidden0 = None  # 首帧时传入None，网络会自动使用零填充
                    hidden0 = torch.zeros((batch, 32, hei//2, wid//2)).to(self.device)
                    hidden1 = torch.zeros((batch, 64, hei//4, wid//4)).to(self.device)
                    hidden_pre = torch.zeros((batch, seq, 16, hei//2, wid//2)).to(self.device)

                # 处理output_pre为None的情况（每个chunk的第一帧）
                # 使用前一帧的LQ作为x_pre输入
                if output_pre is None:
                    x_pre_input = self.lq[:, idx - 1] if idx > 1 else self.lq[:, 0]
                else:
                    x_pre_input = output_pre
                # target_shape = self.lq[:, 0].shape
                # x_pre_input = torch.zeros(target_shape).to(self.device)

                if self.cri_hf:
                    output_cur, hidden0, lf_cur, hf_cur = self.net_g(self.lq[:, idx], hidden0, mode=1)
                    _, _, lf_gt, hf_gt = self.net_g(self.gt[:, idx], hidden0, mode=0)
                else:
                    if self.rep_is_removed:
                        output_cur, hidden0 = self.net_g(self.lq[:, idx], hidden0)
                    else:
                        output_cur, hidden0 = self.net_g(self.lq[:, idx], x_pre_input, hidden0)
                # 注意：不要在这里detach，loss需要梯度链！

                output_pre_wb = x_pre_input
                output_cur_wb = output_cur

                # 确保输出在有效范围内，防止NaN
                if torch.isnan(output_cur_wb).any() or torch.isinf(output_cur_wb).any():
                    logger = get_root_logger()
                    logger.warning(f'NaN/Inf detected in output at iter {current_iter}, frame {idx}')
                    output_cur_wb = torch.nan_to_num(output_cur_wb, nan=0.5)

                # 计算loss（与原逻辑完全一致）
                if self.cri_diffbase and idx > 1:
                    l_diff = 0
                    for j in range(batch):
                        H_step = self.mv_step[j][1].cpu().detach().numpy().astype('int')
                        V_step = self.mv_step[j][0].cpu().detach().numpy().astype('int')

                        # 检查当前帧和前一帧GT差异是否过大，跳过diff loss
                        skip_diff = False
                        if self.diff_skip_thresh is not None:
                            with torch.no_grad():
                                if H_step >= 0 and V_step >= 0:
                                    gt_cur_crop = self.gt[j, idx, :, :int(256-V_step), :int(256-H_step)]
                                    gt_pre_crop = self.gt[j, idx-1, :, int(V_step):, int(H_step):]
                                elif H_step >= 0 and V_step <= 0:
                                    gt_cur_crop = self.gt[j, idx, :, int(-V_step):, :int(256-H_step)]
                                    gt_pre_crop = self.gt[j, idx-1, :, :int(256+V_step), int(H_step):]
                                elif H_step <= 0 and V_step >= 0:
                                    gt_cur_crop = self.gt[j, idx, :, :int(256-V_step), int(-H_step):]
                                    gt_pre_crop = self.gt[j, idx-1, :, int(V_step):, :int(256+H_step)]
                                else:
                                    gt_cur_crop = self.gt[j, idx, :, int(-V_step):, int(-H_step):]
                                    gt_pre_crop = self.gt[j, idx-1, :, :int(256+V_step), :int(256+H_step)]
                                gt_diff = (gt_cur_crop - gt_pre_crop).abs().mean().item()
                                if gt_diff > self.diff_skip_thresh:
                                    skip_diff = True

                        if skip_diff:
                            l_diff_j = torch.tensor(0.0, device=self.device)
                        else:
                            if H_step >= 0 and V_step >= 0:
                                l_diff_j = self.cri_diffbase(output_cur_wb[j,:,:int(256-V_step), :int(256-H_step)], output_pre_wb[j,:,int(V_step):, int(H_step):], self.gt[j,idx,:,:int(256-V_step), :int(256-H_step)], self.gt[j,idx-1,:,int(V_step):, int(H_step):])
                            elif H_step >= 0 and V_step <= 0:
                                l_diff_j = self.cri_diffbase(output_cur_wb[j,:,int(-V_step):, :int(256-H_step)], output_pre_wb[j,:,:int(256+V_step), int(H_step):], self.gt[j,idx,:,int(-V_step):, :int(256-H_step)], self.gt[j,idx-1,:,:int(256+V_step), int(H_step):])
                            elif H_step <= 0 and V_step >= 0:
                                l_diff_j = self.cri_diffbase(output_cur_wb[j,:,:int(256-V_step), int(-H_step):], output_pre_wb[j,:,int(V_step):, :int(256+H_step)], self.gt[j,idx,:,:int(256-V_step), int(-H_step):], self.gt[j,idx-1,:,int(V_step):, :int(256+H_step)])
                            else:
                                l_diff_j = self.cri_diffbase(output_cur_wb[j,:,int(-V_step):, int(-H_step):], output_pre_wb[j,:,:int(256+V_step), :int(256+H_step)], self.gt[j,idx,:,int(-V_step):, int(-H_step):], self.gt[j,idx-1,:,:int(256+V_step), :int(256+H_step)])

                        l_diff += l_diff_j

                    l_diff = l_diff / batch * effective_weight
                    l_total += l_diff
                    loss_dict['l_diff'] = l_diff

                # nonlinear pixel loss
                if self.cri_pix:
                    l_pix = self.cri_pix(output_cur_wb, self.gt[:, idx])
                    l_total += l_pix * effective_weight
                    loss_dict['l_pix'] = l_pix

                # log L1 loss
                if self.cri_logl1:
                    l_logl1 = self.cri_logl1(output_cur_wb - subtract_val, self.gt[:, idx] - subtract_val)
                    l_total += l_logl1 * effective_weight
                    loss_dict['l_logl1'] = l_logl1

                # nonlinear gradient loss
                if self.cri_grad:
                    if (current_iter in self.debug_msgbeta_gt_map_iters and
                            idx == self.debug_msgbeta_gt_map_frame):
                        self.save_msgbeta_gt_maps(
                            self.gt[:, idx], current_iter, idx)
                    l_grad = self.cri_grad(output_cur_wb, self.gt[:, idx])* effective_weight
                    l_total += l_grad 
                    loss_dict['l_grad'] = l_grad

                if self.cri_map:
                    if self.detail_map is None:
                        raise RuntimeError(
                            'map_opt is enabled but the dataset did not return detail_map.')
                    l_map = self.cri_map(
                        output_cur_wb,
                        self.gt[:, idx],
                        self.detail_map[:, idx])
                    l_total += l_map * effective_weight
                    loss_dict['l_map'] = l_map

                # edge detail loss
                if self.cri_edge:
                    l_edge = self.cri_edge(output_cur_wb, self.gt[:, idx])
                    l_total += l_edge * effective_weight
                    loss_dict['l_edge'] = l_edge

                # SSIM loss
                if self.cri_ssim:
                    l_ssim = self.cri_ssim(output_cur_wb, self.gt[:, idx]) * effective_weight
                    l_total += l_ssim
                    loss_dict['l_ssim'] = l_ssim

                if self.cri_cosi:
                    l_cosi = self.cri_cosi(output_cur_wb, self.gt[:, idx])
                    l_total += l_cosi * effective_weight
                    loss_dict['l_cosi'] = l_cosi

                if self.cri_color:
                    if self.bl_tmp is None:
                        raise RuntimeError(
                            'color_opt is enabled but the dataset did not return bl_tmp.')
                    l_color = self.cri_color(
                        output_cur_wb, self.gt[:, idx], black_level=self.bl_tmp)
                    l_total += l_color * effective_weight
                    loss_dict['l_color'] = l_color

                if self.cri_fft:
                    l_fft = self.cri_fft(output_cur_wb, self.gt[:, idx])
                    l_total += l_fft * effective_weight
                    loss_dict['l_fft'] = l_fft

                if self.cri_hf:
                    l_hf = self.cri_hf(hf_cur, hf_gt)
                    l_total += l_hf * effective_weight
                    loss_dict['l_hf'] = l_hf

                if self.cri_lf:
                    l_lf = self.cri_lf(torch.mean(lf_cur[:,0]) - torch.mean(lf_cur[:,1]), torch.mean(lf_gt[:,0]) - torch.mean(lf_gt[:,1])) + self.cri_lf(torch.mean(lf_cur[:,3]) - torch.mean(lf_cur[:,1]), torch.mean(lf_gt[:,3]) - torch.mean(lf_gt[:,1]))
                    l_total += l_lf * effective_weight
                    loss_dict['l_lf'] = l_lf

                if self.cri_vgg:
                    l_vgg = self.cri_vgg(output_cur_wb, self.gt_ori[:, idx])
                    l_total += l_vgg * effective_weight
                    loss_dict['l_vgg'] = l_vgg

                # 收集当前帧输出用于debug
                all_outputs.append(output_cur_wb.detach())

            # 每个chunk独立反向传播
            if compression_scheduler:
                agg_loss = compression_scheduler.before_backward_pass(epoch, current_iter, steps_per_epoch, l_total, self.optimizer_g, return_loss_components=True)
                l_total = agg_loss.overall_loss

            l_total.backward()

            if compression_scheduler:
                compression_scheduler.before_parameter_optimization(epoch, current_iter, steps_per_epoch, self.optimizer_g)

            if prune == False:
                # 梯度裁剪防止NaN
                torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), max_norm=1.0)
                self.optimizer_g.step()

                self.log_dict = self.reduce_loss_dict(loss_dict)

                if self.ema_decay > 0:
                    self.model_ema(decay=self.ema_decay)

            # 关键：截断历史梯度，但保留hidden state传递到下一chunk
            if hidden0 is not None:
                hidden0 = hidden0.detach()
            if output_cur is not None:
                output_cur = output_cur.detach()

            if compression_scheduler:
                compression_scheduler.on_minibatch_end(epoch, current_iter, steps_per_epoch, self.optimizer_g)

        # TBPTT调试：保存指定iteration的所有帧
        if self.debug_save_iter and current_iter == self.debug_save_iter and len(all_outputs) > 0:
            # 将收集的输出转换为tensor: (B, T, C, H, W)
            outputs_tensor = torch.stack(all_outputs, dim=1)  # (B, T, C, H, W)
            self.save_debug_frames({
                'lq': self.lq,  # (B, T, C, H, W)
                'output': outputs_tensor,
                'gt': self.gt  # (B, T, C, H, W)
            }, current_iter)

        # Save validation image (保存中心帧和最后一帧)
        if self.val_save_freq > 0 and current_iter % self.val_save_freq == 0 and len(all_outputs) > 0:
            bl_tmp = self.bl_tmp[0:1].cpu().detach() if self.bl_tmp is not None else 447/4095
            # all_outputs 从第1帧开始保存，frame_idx 对应 all_outputs[frame_idx - 1]
            center_frame_idx = self.recur_frm_num // 2
            last_frame_idx = self.recur_frm_num - 1
            sample_frame_indices = []
            for frame_idx in (center_frame_idx, last_frame_idx):
                if 0 < frame_idx < self.recur_frm_num and frame_idx not in sample_frame_indices:
                    sample_frame_indices.append(frame_idx)

            for frame_idx in sample_frame_indices:
                output_idx = frame_idx - 1
                if output_idx < 0 or output_idx >= len(all_outputs):
                    continue
                lq = self.lq[0, frame_idx, :, :, :]
                output = all_outputs[output_idx]
                gt = self.gt[0, frame_idx, :, :, :]

                # output是(B, C, H, W)，取batch第一个样本
                lq_single = lq.unsqueeze(0).cpu().detach()  # (1, 4, H, W)
                output_single = output[0:1].cpu().detach()  # (1, 4, H, W) - 取第一个样本
                gt_single = gt.unsqueeze(0).cpu().detach()  # (1, 4, H, W)

                # 构造iter_idx，加后缀区分帧
                iter_frame = f"{current_iter}_frm{frame_idx}"

                self.save_validation_image(
                    lq_single - bl_tmp,
                    output_single - bl_tmp,
                    gt_single - bl_tmp,
                    self.wbg,
                    iter_frame
                )

    def test(self):
        """Run one recurrent validation frame with EMA when available."""
        network = self.net_g_ema if hasattr(self, "net_g_ema") else self.net_g
        network.eval()
        with torch.no_grad():
            if self.count == 0:
                self.output = self.lq
                batch, _, height, width = self.lq.shape
                self.hidden0 = torch.zeros(
                    (batch, 32, height // 2, width // 2), device=self.device)
                self.out_pre = torch.zeros_like(self.lq)
            if self.use_simple_hidden or self.rep_is_removed:
                self.output, self.hidden0 = network(self.lq, self.hidden0)
            else:
                self.output, self.hidden0 = network(
                    self.lq, self.out_pre, self.hidden0)
            self.out_pre = self.output
            self.count += 1
        if network is self.net_g and self.is_train:
            self.net_g.train()

    def test_selfensemble(self):
        # TODO: to be tested
        # 8 augmentations
        # modified from https://github.com/thstkdgus35/EDSR-PyTorch

        def _transform(v, op):
            # if self.precision != 'single': v = v.float()
            v2np = v.data.cpu().numpy()
            if op == 'v':
                tfnp = v2np[:, :, :, ::-1].copy()
            elif op == 'h':
                tfnp = v2np[:, :, ::-1, :].copy()
            elif op == 't':
                tfnp = v2np.transpose((0, 1, 3, 2)).copy()

            ret = torch.Tensor(tfnp).to(self.device)
            # if self.precision == 'half': ret = ret.half()

            return ret

        # prepare augmented data
        lq_list = [self.lq]
        for tf in 'v', 'h', 't':
            lq_list.extend([_transform(t, tf) for t in lq_list])

        # inference
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                out_list = [self.net_g_ema(aug) for aug in lq_list]
        else:
            self.net_g.eval()
            with torch.no_grad():
                out_list = [self.net_g_ema(aug) for aug in lq_list]
            self.net_g.train()

        # merge results
        for i in range(len(out_list)):
            if i > 3:
                out_list[i] = _transform(out_list[i], 't')
            if i % 4 > 1:
                out_list[i] = _transform(out_list[i], 'h')
            if (i % 4) % 2 == 1:
                out_list[i] = _transform(out_list[i], 'v')
        output = torch.cat(out_list, dim=0)

        self.output = output.mean(dim=0, keepdim=True)

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        if self.opt['rank'] == 0:
            self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def _validation_frame_losses(self, output, output_pre, frame_idx):
        """Evaluate configured training losses without gradients."""
        losses = OrderedDict()
        weight = self.loss_weight[frame_idx] if hasattr(self, "loss_weight") else 1.0
        target = self.gt[:, frame_idx]
        if getattr(self, "cri_pix", None):
            losses["l_pix"] = self.cri_pix(output, target) * weight
        if getattr(self, "cri_grad", None):
            losses["l_grad"] = self.cri_grad(output, target) * weight
        if getattr(self, "cri_map", None):
            if self.detail_map is None:
                raise RuntimeError("map_opt is enabled but validation data has no detail_map")
            losses["l_map"] = self.cri_map(output, target, self.detail_map[:, frame_idx]) * weight
        if getattr(self, "cri_diffbase", None) and frame_idx > 1:
            h_step = int(self.mv_step[0][1].item())
            v_step = int(self.mv_step[0][0].item())
            height, width = output.shape[-2:]
            y_cur = slice(max(-v_step, 0), height - max(v_step, 0))
            x_cur = slice(max(-h_step, 0), width - max(h_step, 0))
            y_pre = slice(max(v_step, 0), height - max(-v_step, 0))
            x_pre = slice(max(h_step, 0), width - max(-h_step, 0))
            l_diff = 0
            for batch_idx in range(output.shape[0]):
                l_diff = l_diff + self.cri_diffbase(
                    output[batch_idx, :, y_cur, x_cur],
                    output_pre[batch_idx, :, y_pre, x_pre],
                    target[batch_idx, :, y_cur, x_cur],
                    self.gt[batch_idx, frame_idx - 1, :, y_pre, x_pre])
            losses["l_diff"] = l_diff / output.shape[0] * weight
        losses["l_total"] = sum(losses.values())
        return losses

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)
        save_type = dataloader.dataset.opt.get('save_type', self.opt['save_type'])
        out_bl = self.opt['out_bl']
        preview_black_level = self.opt['val'].get(
            'preview_black_level', dataloader.dataset.opt.get('preview_black_level', 447))
        white_level = dataloader.dataset.opt.get('white_level', 4095)
        if save_type not in {'raw', 'rgb'}:
            raise ValueError(f'Unsupported save_type: {save_type}. Expected "raw" or "rgb".')

        if with_metrics:
            if not hasattr(self, 'metric_results'):
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            self._initialize_best_metric_results(dataset_name)
            self.metric_results = {metric: 0 for metric in self.metric_results}

        metric_data = dict()
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit='image')

        dataset_save_dir = osp.join(self.opt['path']['visualization'], dataset_name)
        validation_loss_sums = OrderedDict()
        validation_loss_frames = 0
        if save_img:
            os.makedirs(dataset_save_dir, exist_ok=True)

        for idx, val_data in enumerate(dataloader):
            self.feed_data(val_data)
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            print(img_name)
            self.count = 0
            _, frm_num, _, hei, wid = val_data['lq'].shape
            self.hidden = torch.zeros((1, frm_num, 16, hei // 2, wid // 2)).to(self.device)
            save_stem = self._get_validation_save_stem(img_name, wid * 2, hei * 2)
            raw_frames = []
            rgb_frames = []
            output_pre_for_loss = None

            for i in range(frm_num):
                self.lq = val_data['lq'][0, i].to(self.device).unsqueeze(0)
                self.test()
                visuals = self.get_current_visuals()
                if self.is_train and i > 0:
                    frame_losses = self._validation_frame_losses(
                        self.output, output_pre_for_loss, i)
                    for loss_name, loss_value in frame_losses.items():
                        validation_loss_sums[loss_name] = (
                            validation_loss_sums.get(loss_name, 0.0) + loss_value.item())
                    validation_loss_frames += 1
                output_pre_for_loss = self.output
                nr_np = visuals['result'].cpu().detach().numpy()

                if save_img:
                    if save_type == 'raw':
                        raw_frames.append(self._rggb_tensor_to_raw_frame(nr_np, white_level, out_bl))
                    else:
                        preview_nr_np = nr_np
                        preview_bl = preview_black_level
                        if self.opt['val'].get('subtract_sample_black_level', False):
                            sample_bl = val_data['bl_tmp'][0].cpu().numpy()[None, ...]
                            preview_nr_np = np.clip(nr_np - sample_bl, 0.0, None)
                            preview_bl = 0
                        rgb_frames.append(self._rggb_tensor_to_rgb_frame(
                            preview_nr_np, white_level, preview_bl))

            if save_img:
                if save_type == 'raw':
                    raw_frame_count = min(len(raw_frames), self.opt['val'].get('raw_save_frame_count', 50))
                    if raw_frame_count > 0:
                        raw_save_path = osp.join(dataset_save_dir, f'{save_stem}.raw')
                        np.stack(raw_frames[-raw_frame_count:], axis=0).astype('uint16').reshape(-1).tofile(raw_save_path)

                        raw_preview_png_path = osp.join(dataset_save_dir, f'{save_stem}_last_frame.png')
                        raw_preview_rgb = self._raw_frame_to_rgb_frame(
                            raw_frames[-1], white_level, preview_black_level)
                        cv2.imwrite(
                            raw_preview_png_path,
                            self._build_rgb_preview_png(
                                raw_preview_rgb,
                                white_level,
                                target_mean=self.opt['val'].get('preview_target_mean', 0.18),
                                max_gain=self.opt['val'].get('preview_max_gain', 24.0),
                                gamma=self.opt['val'].get('preview_gamma', 2.2)))
                else:
                    rgb_frame_count = min(len(rgb_frames), self.opt['val'].get('rgb_save_frame_count', 10))
                    if rgb_frame_count > 0:
                        rgb_save_dir = osp.join(dataset_save_dir, save_stem)
                        os.makedirs(rgb_save_dir, exist_ok=True)
                        start_frame_idx = len(rgb_frames) - rgb_frame_count
                        for frame_idx, rgb_frame in enumerate(rgb_frames[-rgb_frame_count:], start=start_frame_idx):
                            frame_path = osp.join(rgb_save_dir, f'frame_{frame_idx:03d}.png')
                            cv2.imwrite(
                                frame_path,
                                self._build_rgb_preview_png(
                                    rgb_frame,
                                    white_level,
                                    target_mean=self.opt['val'].get('preview_target_mean', 0.18),
                                    max_gain=self.opt['val'].get('preview_max_gain', 24.0),
                                    gamma=self.opt['val'].get('preview_gamma', 2.2)))

            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')
        if use_pbar:
            pbar.close()
        if validation_loss_frames:
            logger = get_root_logger()
            averages = {name: value / validation_loss_frames
                        for name, value in validation_loss_sums.items()}
            logger.info("Validation %s losses at iter %s: %s", dataset_name, current_iter,
                        ", ".join(f"{name}={value:.6g}" for name, value in averages.items()))
            if tb_logger:
                for name, value in averages.items():
                    tb_logger.add_scalar(f"validation_loss/{dataset_name}/{name}", value, current_iter)

    def _get_validation_save_stem(self, img_name, out_width, out_height):
        bits = 12
        suffix = self.opt['val'].get('suffix')
        if suffix:
            return f'{out_width}x{out_height}_24_{bits}_yuv400_{suffix}_{img_name}'
        return f'{out_width}x{out_height}_24_{bits}_{img_name}'

    def _rggb_tensor_to_raw_frame(self, rggb_tensor, white_level, black_level):
        _, _, hei, wid = rggb_tensor.shape
        raw_frame = np.zeros((hei * 2, wid * 2), dtype='uint16')
        raw_frame[0::2, 0::2] = np.clip(np.floor(rggb_tensor[0, 0] * white_level - black_level + 0.5), 0, white_level)
        raw_frame[0::2, 1::2] = np.clip(np.floor(rggb_tensor[0, 1] * white_level - black_level + 0.5), 0, white_level)
        raw_frame[1::2, 0::2] = np.clip(np.floor(rggb_tensor[0, 2] * white_level - black_level + 0.5), 0, white_level)
        raw_frame[1::2, 1::2] = np.clip(np.floor(rggb_tensor[0, 3] * white_level - black_level + 0.5), 0, white_level)
        return raw_frame

    def _rggb_tensor_to_rgb_frame(self, rggb_tensor, white_level, black_level):
        rgb_frame = np.zeros((3, rggb_tensor.shape[2] * 2, rggb_tensor.shape[3] * 2), dtype='uint16')
        rgb_frame[0] = np.clip(np.floor(imresize(rggb_tensor[0, 0], 2) * white_level - black_level + 0.5), 0, white_level)
        rgb_frame[1] = np.clip(
            np.floor(((imresize(rggb_tensor[0, 1], 2) + imresize(rggb_tensor[0, 2], 2)) / 2) * white_level - black_level + 0.5),
            0,
            white_level)
        rgb_frame[2] = np.clip(np.floor(imresize(rggb_tensor[0, 3], 2) * white_level - black_level + 0.5), 0, white_level)
        return rgb_frame

    def _raw_frame_to_rgb_frame(self, raw_frame, white_level, black_level=0):
        raw_norm = np.clip(
            (raw_frame.astype(np.float32) - float(black_level)) / float(white_level), 0.0, 1.0)
        r = raw_norm[0::2, 0::2]
        g1 = raw_norm[0::2, 1::2]
        g2 = raw_norm[1::2, 0::2]
        b = raw_norm[1::2, 1::2]
        rgb_frame = np.zeros((3, raw_frame.shape[0], raw_frame.shape[1]), dtype=np.uint16)
        rgb_frame[0] = np.clip(np.floor(imresize(r, 2) * white_level + 0.5), 0, white_level)
        rgb_frame[1] = np.clip(np.floor(((imresize(g1, 2) + imresize(g2, 2)) / 2) * white_level + 0.5), 0, white_level)
        rgb_frame[2] = np.clip(np.floor(imresize(b, 2) * white_level + 0.5), 0, white_level)
        return rgb_frame

    def _build_rgb_preview_png(self, rgb_frame, white_level, target_mean=0.18, max_gain=24.0, gamma=2.2):
        """Convert an RGB frame into a human-viewable PNG with adaptive brightness."""
        rgb = rgb_frame.astype(np.float32) / float(white_level)
        mean_val = float(rgb.mean())
        if mean_val > 1e-8:
            gain = min(max_gain, target_mean / mean_val)
        else:
            gain = 1.0
        rgb = np.clip(rgb * gain, 0.0, 1.0)
        rgb = np.power(rgb, 1.0 / gamma)
        rgb = np.clip(np.floor(rgb * 255.0 + 0.5), 0.0, 255.0).astype(np.uint8)
        return rgb.transpose(1, 2, 0)[:, :, ::-1]

    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
        log_str = f'Validation {dataset_name}\n'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
            if hasattr(self, 'best_metric_results'):
                log_str += (f'\tBest: {self.best_metric_results[dataset_name][metric]["val"]:.4f} @ '
                            f'{self.best_metric_results[dataset_name][metric]["iter"]} iter')
            log_str += '\n'

        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{dataset_name}/{metric}', value, current_iter)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        # if hasattr(self, 'gt'):
        #     out_dict['gt'] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
