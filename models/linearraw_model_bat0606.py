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
        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        self.in_pre_en = opt['in_pre_en']
        # 新增：是否使用简单的hidden调用方式（2参数），否则使用原来的3参数方式
        self.use_simple_hidden = opt.get('use_simple_hidden', False)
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
        optim_params = []
        self.optimizers = []
        for k, v in self.net_g.named_parameters():

            if 'gauss_filter' in k:
                v.requires_grad = False

            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')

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
                    l_grad = self.cri_grad(output_cur_wb, self.gt[:, idx])* effective_weight
                    l_total += l_grad 
                    loss_dict['l_grad'] = l_grad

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

        # Save validation image (保存最后3帧)
        if self.val_save_freq > 0 and current_iter % self.val_save_freq == 0 and len(all_outputs) >= 3:
            bl_tmp = 447/4095
            # 取最后3帧的输出
            output_frames = all_outputs[-3:]
            lq_frames = self.lq[0, -3:, :, :, :]  # (3, 4, H, W)
            gt_frames = self.gt[0, -3:, :, :, :]  # (3, 4, H, W)

            for i, (lq, output, gt) in enumerate(zip(lq_frames, output_frames, gt_frames)):
                # output是(B, C, H, W)，取batch第一个样本
                lq_single = lq.unsqueeze(0).cpu().detach()  # (1, 4, H, W)
                output_single = output[0:1].cpu().detach()  # (1, 4, H, W) - 取第一个样本
                gt_single = gt.unsqueeze(0).cpu().detach()  # (1, 4, H, W)

                # 构造iter_idx，加后缀区分帧
                if i == 0:
                    iter_frame = f"{current_iter}_frm{self.recur_frm_num - 3}"
                elif i == 1:
                    iter_frame = f"{current_iter}_frm{self.recur_frm_num - 2}"
                elif i == 2:
                    iter_frame = f"{current_iter}_frm{self.recur_frm_num - 1}"

                self.save_validation_image(
                    lq_single - bl_tmp,
                    output_single - bl_tmp,
                    gt_single - bl_tmp,
                    self.wbg,
                    iter_frame
                )

    def test(self):
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self.net_g_ema(self.lq)
        else:
            self.net_g.eval()
            with torch.no_grad():

                if self.count == 0:
                    self.output = self.lq
                    self.lq_pre = self.lq
                    batch, cha, hei, wid = self.lq.shape
                    # self.hidden0 = None
                    self.hidden0 = torch.zeros((batch, 32, hei//2, wid//2)).to(self.device)  # 首帧时传入None，网络会自动使用零填充
                    self.hidden_pre = torch.zeros((batch, 16, hei//2, wid//2)).to(self.device)
                    self.hidden_prepre = torch.zeros((batch, 16, hei//2, wid//2)).to(self.device)
                    self.out_pre = torch.zeros((batch, 4, hei, wid)).to(self.device)

                    # self.hidden1 = torch.zeros((batch, 64, hei//4, wid//4)).to(self.device)

                # self.output, self.hidden0, self.hidden1 = self.net_g(self.lq, self.lq_pre, self.hidden0, self.hidden1)
                # self.use_simple_hidden = True

                if self.use_simple_hidden:
                    # 简单模式: (inp, hidden)
                    self.output, self.hidden0 = self.net_g(self.lq, self.hidden0)
                else:
                    # 原有模式: (inp, output_pre, hidden)
                    self.output, self.hidden0 = self.net_g(self.lq, self.out_pre, self.hidden0)

                # self.output, self.hidden_pre, self.hidden_prepre = self.net_g(self.lq, self.output, self.hidden_pre, self.hidden_prepre)
                # self.output, self.hidden[:,self.count] = self.net_g(self.lq, self.output, self.hidden[:,max(self.count - 1, 0)], self.hidden[:,max(self.count - 4, 0)])
                # self.output, self.hidden[:,self.count] = self.net_g(self.lq, self.hidden[:,max(self.count - 1, 0)], self.hidden[:,max(self.count - 4, 0)])
                # self.output = self.net_g(self.lq, self.output)
                self.lq_pre = self.lq
                self.out_pre = self.output
                print(self.count)
                self.count = self.count+1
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

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        # os.mkdir(osp.join(self.opt['path']['visualization'], dataset_name))
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)
        save_type = self.opt['save_type']
        out_bl = self.opt['out_bl']
        if with_metrics:
            if not hasattr(self, 'metric_results'):  # only execute in the first run
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            # initialize the best metric results for each dataset_name (supporting multiple validation datasets)
            self._initialize_best_metric_results(dataset_name)
        # zero self.metric_results
        if with_metrics:
            self.metric_results = {metric: 0 for metric in self.metric_results}

        metric_data = dict()
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit='image')
        os.mkdir(osp.join(self.opt['path']['visualization'], dataset_name))
        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]

            print(img_name)
            self.count = 0
            tmp, frm_num, cha, hei, wid = val_data['lq'].shape
            # frm_num = 50
            raw_arr = np.zeros((frm_num, hei*2, wid*2), dtype='uint16')
            rgb_arr = np.zeros((frm_num, 3, hei*2, wid*2), dtype='uint16')
            lq_arr = np.zeros((frm_num, hei*2, wid*2), dtype='uint16')
            self.hidden = torch.zeros((1, frm_num, 16, hei//2, wid//2)).to(self.device)
            white_level = 4095

            # 格式: 宽x高_帧数_位宽_index.raw
            # 例如: 512x512_60_12_index_5.raw
            out_width = wid * 2
            out_height = hei * 2
            bits = 12  # 12-bit raw
            if self.opt['val']['suffix']:
                save_img_path = osp.join(
                    self.opt['path']['visualization'], dataset_name,
                    f'{out_width}x{out_height}_24_{bits}_yuv400_{self.opt["val"]["suffix"]}_{img_name}.raw'
                )
                save_lq_path = osp.join(
                    self.opt['path']['visualization'], dataset_name,
                    f'{out_width}x{out_height}_24_{bits}_yuv400_{self.opt["val"]["suffix"]}_{img_name}_lq.raw'
                )
            else:
                save_img_path = osp.join(
                    self.opt['path']['visualization'], dataset_name,
                    f'{out_width}x{out_height}_24_{bits}_{img_name}.raw'
                )

            for i in range(frm_num):

                self.lq = val_data['lq'][0,i].to(self.device).unsqueeze(0)
                self.test()
                visuals = self.get_current_visuals()

                nr_np = [visuals['result']][0].cpu().detach().numpy()  #+ 239/65535
                lq_np = [visuals['lq']][0].cpu().detach().numpy()  #+ 239/65535

                if save_type == 'raw':
                    raw_arr[i,0::2,0::2] = np.clip(np.floor(nr_np[0,0]*white_level - out_bl + 0.5), 0, white_level)
                    raw_arr[i,0::2,1::2] = np.clip(np.floor(nr_np[0,1]*white_level - out_bl + 0.5), 0, white_level)
                    raw_arr[i,1::2,0::2] = np.clip(np.floor(nr_np[0,2]*white_level - out_bl + 0.5), 0, white_level)
                    raw_arr[i,1::2,1::2] = np.clip(np.floor(nr_np[0,3]*white_level - out_bl + 0.5), 0, white_level)
                if save_type == 'rgb':
                    rgb_arr[i,0] = np.clip(np.floor(imresize(nr_np[0,0], 2)*white_level + 0.5), 0, white_level)
                    rgb_arr[i,1] = np.clip(np.floor(((imresize(nr_np[0,1], 2) + imresize(nr_np[0,2], 2))/2)*white_level + 0.5), 0, white_level)
                    rgb_arr[i,2] = np.clip(np.floor(imresize(nr_np[0,3], 2)*white_level + 0.5), 0, white_level)

                if save_type == 'raw':
                    lq_arr[i,0::2,0::2] = np.clip(np.floor(lq_np[0,0]*white_level - out_bl + 0.5), 0, white_level)
                    lq_arr[i,0::2,1::2] = np.clip(np.floor(lq_np[0,1]*white_level - out_bl + 0.5), 0, white_level)
                    lq_arr[i,1::2,0::2] = np.clip(np.floor(lq_np[0,2]*white_level - out_bl + 0.5), 0, white_level)
                    lq_arr[i,1::2,1::2] = np.clip(np.floor(lq_np[0,3]*white_level - out_bl + 0.5), 0, white_level)
            
            if save_type == 'raw':
                raw_arr = raw_arr[-50:]
                raw_arr = raw_arr.reshape(hei*2*wid*2*50)
                raw_arr.tofile(save_img_path)
            if save_type == 'rgb':
                # rgb_arr[-10:].tofile(save_img_path)
                np.clip(rgb_arr[-10:].astype('float32') - (out_bl), 0, white_level).astype('uint16') .tofile(save_img_path)

            # if save_type == 'raw':
            #     lq_arr = lq_arr[-50:]
            #     lq_arr = lq_arr.reshape(hei*2*wid*2*50)
            #     lq_arr.tofile(save_lq_path)
                # out_rgb = demosaic([visuals['result']][0])
                # cv2.imwrite('/defaultShare/oritek_datasets/user-fs/h0256/ABNR/dump/pred_test' + str(i)+'.bmp', np.clip(((out_rgb[:,:,::-1] * 1)**0.45) * 255, 0, 255))

            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')
        if use_pbar:
            pbar.close()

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

