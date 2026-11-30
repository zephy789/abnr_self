from os import path as osp
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import torch
import cv2

from data.data_util import paths_from_lmdb, pre_read_lmdb
from utils import FileClient, imfrombytes, img2tensor, rgb2ycbcr, scandir
from data.transforms import augment, raw_seq_random_crop, raw_random_mv_crop, add_local_mv
from data.raw_process import inverse_wbg, pre_gen_gau, quantize, gen_poi_ns, sel_gau_random, inverse_wdr, gaussianblur, bright_decline, pre_read_gau, add_gau_ns, align_luma, wdr_623mode
from utils.registry import DATASET_REGISTRY
import numpy as np
import time, random
from torch.nn import functional as F
import matplotlib.pyplot as plot

@DATASET_REGISTRY.register()
class OptFlowDataset(data.Dataset):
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
        super(OptFlowDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None
        self.gt_folder = opt['dataroot_gt']
        self.has_read = False
        self.debug_en = opt['debug']
        gau_std_sp1h = self.opt['gau_std_sp1h']
        gau_std_sp1l = self.opt['gau_std_sp1l']
        gau_std_sp2h = self.opt['gau_std_sp2h']
        gau_std_sp2l = self.opt['gau_std_sp2l']
        self.gau_ns_mode = self.opt['gau_ns_mode']
        bias_frame_folder = opt['bias_frame']

        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.gt_folder]
            self.io_backend_opt['client_keys'] = ['gt']
            self.paths, self.sizes = paths_from_lmdb(self.gt_folder)
            if self.debug_en:
                self.paths = self.paths[0:15]
                self.sizes = self.sizes[0:15]
            self.data_type = 'lmdb'
            if self.has_read == False:
                if self.file_client is None:
                    self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
                self.raw_set = pre_read_lmdb(self.paths, self.sizes, self.file_client)
                #  = inverse_wdr(wdr_set)
                self.has_read = True
                if 'syn' == self.gau_ns_mode:
                    self.gau_ns_bank_sp1h = pre_gen_gau(self.sizes, gau_std_sp1h)
                    self.gau_ns_bank_sp1l = pre_gen_gau(self.sizes, gau_std_sp1l)
                    self.gau_ns_bank_sp2h = pre_gen_gau(self.sizes, gau_std_sp2h)
                    self.gau_ns_bank_sp2l = pre_gen_gau(self.sizes, gau_std_sp2l)
                elif 'real' == self.gau_ns_mode:
                    self.gau_ns_bank_sp1h = pre_read_gau(bias_frame_folder + '/SP1_HCG/RAW_1936x1552_16bits_RGGB_Linear_SP1_HCG_BL240.raw')
                    self.gau_ns_bank_sp1l = pre_read_gau(bias_frame_folder + '/SP1_LCG/RAW_1936x1552_16bits_RGGB_Linear_SP1_LCG_BL240.raw')
                    self.gau_ns_bank_sp2h = pre_read_gau(bias_frame_folder + '/SP2_HCG/RAW_1936x1552_16bits_RGGB_Linear_SP2_HCG_BL240.raw')
                    self.gau_ns_bank_sp2l = pre_read_gau(bias_frame_folder + '/SP2_LCG/RAW_1936x1552_16bits_RGGB_Linear_SP2_LCG_BL240.raw')

        # elif 'meta_info_file' in self.opt:
        #     with open(self.opt['meta_info_file'], 'r') as fin:
        #         self.paths = [osp.join(self.lq_folder, line.rstrip().split(' ')[0]) for line in fin]
        # else:
        #     self.paths = sorted(list(scandir(self.lq_folder, full_path=True)))
        self.local_mp = np.load('/home/b0250/02_dataset/20230829_local_mv/matte_148_124x124_blur5.npy')
        self.md_map = np.load('/home/b0250/02_dataset/20230901_md_map/lmv_md_map_3635.npy')

    def __getitem__(self, index):

        # if self.file_client is None:
        #     self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
        # str_time = time.time()

        # non uniform data probability
        nonuniform_en = self.opt['nonuniform_en']
        if nonuniform_en and self.debug_en==False:
            if random.random() < self.opt['nonuniform_ratio']:
                index = random.randint(1848, 1905)
                # print('0')
            else:
                index = np.clip(index, 0, 1847)
                # print('1')

        # load raw
        path_raw = self.paths[index]
        raw = self.raw_set[index]
        size_patch = self.opt['gt_size']
        size_raw = self.sizes[index]
        max_raw_level = self.opt['max_raw_level']
        dec_ratio = self.opt['decline_ratio']
        again_sp1h =  np.array(self.opt['again_sp1h']) #*1.1
        again_sp1l =  np.array(self.opt['again_sp1l']) #*0.7
        again_sp2h =  np.array(self.opt['again_sp2h']) #*0.7
        again_sp2l =  np.array(self.opt['again_sp2l'])
        
        black_level = np.array(self.opt['black_level'])
        # sat_enh_ratio = self.opt['sat_enh_ratio']
        blur_en = self.opt['lq_blur_en']
        sensor_no = self.opt['sensor_no']
        recur_frm_num = self.opt['recur_frm_num']
        g_max_step = self.opt['g_max_step']
        g_mv_ratio = self.opt['g_mv_ratio']
        l_max_step = self.opt['l_max_step']
        l_min_step = self.opt['l_min_step']
        l_mv_ratio = self.opt['l_mv_ratio']
        add_local_mv_en = True
        preread_map_en = False
        if random.random() > g_mv_ratio:
            g_max_step = 0
        if random.random() > l_mv_ratio:
            add_local_mv_en = False
        
        pwl_en = True
        if sensor_no == 'es2':
            white_level = 4095 - np.floor(np.mean(black_level)+0.5)
            white_level_sp = white_level
        elif sensor_no == 'es3':
            white_level = 65535 # - np.floor(np.mean(black_level)+0.5)
            white_level_sp = 4095 # - np.floor(np.mean(black_level)+0.5)

        # enlight
        if 'RAW' in path_raw:
            ratio = random.random()*0.15 + 0.05
            raw = raw * ratio
            # pwl_en = False
            dec_ratio = 0

        
        
            
            

        # generate gaussian noise
        ns_gau_sp1h = raw_seq_random_crop(sel_gau_random(self.gau_ns_bank_sp1h, recur_frm_num), size_patch)
        ns_gau_sp1l = raw_seq_random_crop(sel_gau_random(self.gau_ns_bank_sp1l, recur_frm_num), size_patch)
        ns_gau_sp2h = raw_seq_random_crop(sel_gau_random(self.gau_ns_bank_sp2h, recur_frm_num), size_patch)
        ns_gau_sp2l = raw_seq_random_crop(sel_gau_random(self.gau_ns_bank_sp2l, recur_frm_num), size_patch)
        # data augment: flip, rotation
        raw = augment(raw, self.opt['use_hflip'], self.opt['use_rot'])
        
        # random crop
        patch_ori, h_step, w_step = raw_random_mv_crop(raw, size_patch, max_step=g_max_step, frm_num = recur_frm_num, mv_mode=self.opt['mv_mode'])

        if add_local_mv_en:
            index_tmp = random.randint(0, 147)
            raw_loc = self.local_mp[index_tmp]
            raw_loc = augment(raw_loc, self.opt['use_hflip'], self.opt['use_rot'])
            # raw_loc = raw_loc / (np.mean(raw_loc) / np.mean(patch_ori))
            patch_ori = add_local_mv(patch_ori, raw_loc, l_max_step, l_min_step)
        # print(np.mean(patch_ori))
        
        #read md map
        if preread_map_en:
            md_map = np.zeros((recur_frm_num-1, size_patch//2, size_patch//2), dtype=np.float32)
            for i in range(recur_frm_num-1):
                index_tmp = random.randint(0, 3634)
                md_map[i] = self.md_map[index_tmp].astype(np.float32)/255
            md_map_tensor = torch.from_numpy(md_map.astype(np.float32)).unsqueeze(1)
        
        # try sat enhance
        # patch_ori = enhance(patch_ori, sat_enh_ratio)
        # inverse wb, via random a color temperature
        
        patch_ori = inverse_wbg(patch_ori)

        # inverse wdr and quantize

        patch_gt_sp1h, patch_gt_sp1l, patch_gt_sp2h, patch_gt_sp2l = inverse_wdr(patch_ori, pwl_en, sensor_no, max_raw_level, dec_ratio)

        patch_lq_sp1h = patch_gt_sp1h
        patch_lq_sp1l = patch_gt_sp1l
        patch_lq_sp2h = patch_gt_sp2h
        patch_lq_sp2l = patch_gt_sp2l

        # generate poisson noise
        poi_ns_sp1h = gen_poi_ns(patch_lq_sp1h, again_sp1h)
        poi_ns_sp1l = gen_poi_ns(patch_lq_sp1l, again_sp1l)
        poi_ns_sp2h = gen_poi_ns(patch_lq_sp2h, again_sp2h)
        poi_ns_sp2l = gen_poi_ns(patch_lq_sp2l, again_sp2l)

        # poisson + gaussian, add bl
        
        if 'real' == self.gau_ns_mode:
            offset_gau = -240 #-512 
        else:
            offset_gau = 0
        patch_ns_sp1h = add_gau_ns(poi_ns_sp1h, ns_gau_sp1h, offset_gau, white_level_sp, scale_en=True, scale_ratio=1.25)
        patch_ns_sp1l = add_gau_ns(poi_ns_sp1l, ns_gau_sp1l, offset_gau, white_level_sp)
        patch_ns_sp2h = add_gau_ns(poi_ns_sp2h, ns_gau_sp2h, offset_gau, white_level_sp)
        patch_ns_sp2l = add_gau_ns(poi_ns_sp2l, ns_gau_sp2l, offset_gau, white_level_sp)

        # dump patch
        if 0:

            rgb = np.zeros((size_patch*2, size_patch*2, 3), dtype=np.float32)
            tmp = patch_ns_sp1l/white_level
            #demosaic
            rgb[:,:,0] = cv2.resize(tmp[:,:,0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(tmp[:,:,3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(tmp[:,:,1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(tmp[:,:,2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/patch_ns_sp1l.bmp', np.clip(((rgb )**0.45) * 255, 0, 255)[:,:,::-1])
            tmp = patch_ns_sp1h/white_level
            #demosaic
            rgb[:,:,0] = cv2.resize(tmp[:,:,0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(tmp[:,:,3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(tmp[:,:,1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(tmp[:,:,2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/patch_ns_sp1h.bmp', np.clip(((rgb )**0.45) * 255, 0, 255)[:,:,::-1])
            tmp = patch_ns_sp2h/white_level
            #demosaic
            rgb[:,:,0] = cv2.resize(tmp[:,:,0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(tmp[:,:,3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(tmp[:,:,1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(tmp[:,:,2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/patch_ns_sp2h.bmp', np.clip(((rgb )**0.45) * 255, 0, 255)[:,:,::-1])
            tmp = patch_ns_sp2l/white_level
            #demosaic
            rgb[:,:,0] = cv2.resize(tmp[:,:,0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(tmp[:,:,3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(tmp[:,:,1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(tmp[:,:,2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/patch_ns_sp2l.bmp', np.clip(((rgb )**0.45) * 255, 0, 255)[:,:,::-1])

        # align gt black level
        patch_gt_sp1h = align_luma(patch_gt_sp1h, ns_gau_sp1h, offset_gau, white_level_sp)
        patch_gt_sp1l = align_luma(patch_gt_sp1l, ns_gau_sp1l, offset_gau, white_level_sp)
        patch_gt_sp2h = align_luma(patch_gt_sp2h, ns_gau_sp2h, offset_gau, white_level_sp)
        patch_gt_sp2l = align_luma(patch_gt_sp2l, ns_gau_sp2l, offset_gau, white_level_sp)

        # wdr process
        patch_ns_wdr = np.zeros((recur_frm_num, 4, size_patch, size_patch), dtype=np.float32)
        patch_gt_wdr = np.zeros((recur_frm_num, 4, size_patch, size_patch), dtype=np.float32)
        for i in range(recur_frm_num):
            patch_ns_list = np.concatenate((np.expand_dims(patch_ns_sp1h[i], 0),
                                        np.expand_dims(patch_ns_sp1l[i], 0),
                                        np.expand_dims(patch_ns_sp2h[i], 0),
                                        np.expand_dims(patch_ns_sp2l[i], 0)), 0)
            patch_gt_list = np.concatenate((np.expand_dims(patch_gt_sp1h[i], 0),
                                        np.expand_dims(patch_gt_sp1l[i], 0),
                                        np.expand_dims(patch_gt_sp2h[i], 0),
                                        np.expand_dims(patch_gt_sp2l[i], 0)), 0)
            patch_ns_list = patch_ns_list.transpose((0, 3, 1, 2))
            patch_gt_list = patch_gt_list.transpose((0, 3, 1, 2))
            patch_ns_wdr[i] = wdr_623mode(patch_ns_list, black_level, white_level, sensor_no, wi_bl_en=self.opt['wi_bl_en'])
            patch_gt_wdr[i] = wdr_623mode(patch_gt_list, black_level, white_level, sensor_no, wi_bl_en=self.opt['wi_bl_en'])
            # n,bins,patches = plot.hist(patch_ns_wdr[i, 0].reshape(256*256)*65535, bins=np.arange(100, 400, 0.5))
            # plot.show()
        
        # HWC to CHW, numpy to tensor
        
        
        if 'image' == self.opt['train_target']:
            #degrade gt
            # patch_gt_wdr[0] = patch_gt_wdr[0] * 0.5 + patch_ns_wdr[0] * 0.5
            # patch_gt_wdr[1] = patch_gt_wdr[1] * 0.65 + patch_ns_wdr[1] * 0.35
            # patch_gt_wdr = np.clip(patch_gt_wdr, 0, np.max(patch_gt_wdr))
            if 1:
                patch_gt_wdr[1] = patch_gt_wdr[1] * 0.5 + patch_ns_wdr[1] * 0.5
                patch_gt_wdr[2] = patch_gt_wdr[2] * 0.75 + patch_ns_wdr[2] * 0.25
            if 0:
                ns_strength = random.random()*0.8 + 0.2
                gt_strength = ns_strength - 0.2
                patch_gt_wdr_bld = (1 - gt_strength) * patch_gt_wdr + gt_strength * patch_ns_wdr
                patch_ns_wdr_bld = (1 - ns_strength) * patch_gt_wdr + ns_strength * patch_ns_wdr
                patch_gt_wdr[1] = patch_gt_wdr_bld[1]
                patch_ns_wdr[0] = patch_ns_wdr_bld[0]
            img_gt = torch.from_numpy(patch_gt_wdr.astype(np.float32))
            img_ns = torch.from_numpy(patch_ns_wdr.astype(np.float32))
        if 'mamap' == self.opt['train_target']:
            #Pregamma
            patch_ns_wdr = ((patch_ns_wdr*10)**0.45)*1
            patch_gt_wdr = ((patch_gt_wdr*10)**0.45)*1
            # Generate md map of g channel
            patch_gt_diff = patch_gt_wdr[0, 1] - patch_gt_wdr[1, 1]
            patch_gt_diff_neg = np.where(patch_gt_diff < 0, 0-patch_gt_diff, 0)
            patch_gt_diff_pos = np.where(patch_gt_diff >= 0, patch_gt_diff, 0)
            # patch_gt_diff = np.clip(patch_gt_diff+0.5, 0, 1)
            dilate_kenerl = np.array([[0, 0, 0, 1, 1, 1, 0, 0, 0],
                                    [0, 1, 1, 1, 1, 1, 1, 1, 0],
                                    [0, 1, 1, 1, 1, 1, 1, 1, 0],
                                    [1, 1, 1, 1, 1, 1, 1, 1, 1],
                                    [1, 1, 1, 1, 1, 1, 1, 1, 1],
                                    [1, 1, 1, 1, 1, 1, 1, 1, 1],
                                    [0, 1, 1, 1, 1, 1, 1, 1, 0],
                                    [0, 1, 1, 1, 1, 1, 1, 1, 0],
                                    [0, 0, 0, 1, 1, 1, 0, 0, 0]], dtype=np.uint8)
            # dilate_kenerl = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0],
            #                         [0, 0, 0, 1, 1, 1, 0, 0, 0],
            #                         [0, 0, 1, 1, 1, 1, 1, 0, 0],
            #                         [0, 1, 1, 1, 1, 1, 1, 1, 0],
            #                         [0, 1, 1, 1, 1, 1, 1, 1, 0],
            #                         [0, 1, 1, 1, 1, 1, 1, 1, 0],
            #                         [0, 0, 1, 1, 1, 1, 1, 0, 0],
            #                         [0, 0, 0, 1, 1, 1, 0, 0, 0],
            #                         [0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)
            # patch_gt_diff_ds = cv2.resize(patch_gt_diff, (size_patch//2, size_patch//2), interpolation=cv2.INTER_LINEAR)
            # patch_gt_diff_ds = cv2.dilate(patch_gt_diff_ds, dilate_kenerl)
            # patch_gt_diff_ds = cv2.GaussianBlur(patch_gt_diff_ds, (9, 9), 0)
            # patch_gt_diff_ds = patch_gt_diff_ds - 0.5
            patch_gt_diff_neg = cv2.resize(patch_gt_diff_neg, (size_patch//2, size_patch//2), interpolation=cv2.INTER_LINEAR)
            patch_gt_diff_neg = cv2.dilate(patch_gt_diff_neg, dilate_kenerl)
            patch_gt_diff_neg = cv2.GaussianBlur(patch_gt_diff_neg, (9, 9), 0)
            
            patch_gt_diff_pos = cv2.resize(patch_gt_diff_pos, (size_patch//2, size_patch//2), interpolation=cv2.INTER_LINEAR)
            patch_gt_diff_pos = cv2.dilate(patch_gt_diff_pos, dilate_kenerl)
            patch_gt_diff_pos = cv2.GaussianBlur(patch_gt_diff_pos, (9, 9), 0)
            
            # patch_gt_diff_ds = np.where(patch_gt_diff_pos > patch_gt_diff_neg, patch_gt_diff_pos, -patch_gt_diff_neg)
            patch_gt_diff_ds = np.concatenate((np.expand_dims(patch_gt_diff_pos, 0), -np.expand_dims(patch_gt_diff_neg, 0)), 0)
            
            
            patch_ns_diff = patch_ns_wdr[:,1][0] - patch_ns_wdr[:,1][1]
            img_gt = torch.from_numpy(patch_gt_diff_ds.astype(np.float32))
            img_ns = torch.from_numpy(patch_ns_diff.astype(np.float32)).unsqueeze(0)
            
            if 0:
                f0 = patch_ns_wdr[:,1][0] 
                f1 = patch_ns_wdr[:,1][1]
                diff = patch_ns_diff
                # diff_pro = cv2.GaussianBlur(np.clip(patch_ns_diff+0.5, 0, 1), (9, 9), 0)
                # diff_rela = diff / luma_base
                
                # diff = diff * diff_rela
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/f0.bmp', np.clip(f0 * 255, 0, 255))
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/f1.bmp', np.clip(f1  * 255, 0, 255))
                # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/patch_gt_diff_ds.bmp', np.clip((patch_gt_diff_ds +0.5) * 255, 0, 255))                
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/diff.bmp', np.clip((diff+0.5)  * 255, 0, 255))              
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/patch_gt_diff_pos.bmp', np.clip(np.abs(patch_gt_diff_pos)  * 255, 0, 255))
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/patch_gt_diff_neg.bmp', np.clip(np.abs(patch_gt_diff_neg)  * 255, 0, 255))
                # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/diff_rela.bmp', np.clip(diff_rela *64  * 255, 0, 255))
                # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/luma_base.bmp', np.clip(luma_base *64  * 255, 0, 255))

        # Generate move map
        # map_gt = torch.Tensor(2, 16, 16)*0
        # map_gt[0] = map_gt[0] + h_step/max_step
        # map_gt[1] = map_gt[1] + w_step/max_step
        
        # Generate Optical Flow
        # w_step = w_step * 2 / size_patch
        # h_step = h_step * 2 / size_patch
        # theta = torch.tensor([
        #             [1,0,w_step],
        #             [0,1,h_step]
        #         ], dtype=torch.float32)
        # grid = F.affine_grid(theta.unsqueeze(0), (1, 4, size_patch, size_patch))
        # output = F.grid_sample(img_gt[0].unsqueeze(0), grid)
        # dump patch
        if 0:
            rgb = np.zeros((size_patch*2, size_patch*2, 3), dtype=np.float32)
            for i in range(recur_frm_num): 
                #demosaic
                rgb[:,:,0] = cv2.resize(patch_ns_wdr[i, 0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
                rgb[:,:,2] = cv2.resize(patch_ns_wdr[i, 3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
                rgb[:,:,1] = (cv2.resize(patch_ns_wdr[i, 1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(patch_ns_wdr[i, 2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/'+str(i)+'ns.bmp', np.clip(((rgb *16)**0.45) * 255, 0, 255)[:,:,::-1])

                rgb[:,:,0] = cv2.resize(patch_gt_wdr[i, 0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
                rgb[:,:,2] = cv2.resize(patch_gt_wdr[i, 3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
                rgb[:,:,1] = (cv2.resize(patch_gt_wdr[i, 1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(patch_gt_wdr[i, 2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/'+str(i)+'gt.bmp', np.clip(((rgb *16)**0.45) * 255, 0, 255)[:,:,::-1])
            # output = output.numpy()
            # rgb[:,:,0] = cv2.resize(output[0, 0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            # rgb[:,:,2] = cv2.resize(output[0, 3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            # rgb[:,:,1] = (cv2.resize(output[0, 1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(output[0, 2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/'+str(i)+'affine.bmp', np.clip(((rgb *10)**0.45) * 255, 0, 255)[:,:,::-1])
            
            # grid = grid.numpy()
            # grid_x = (grid[0,:,:,0] + 1)/2
            # grid_y = (grid[0,:,:,1] + 1)/2
            # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/'+str(i)+'grid_x.bmp', np.clip(grid_x * 255, 0, 255))
            # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/'+str(i)+'grid_y.bmp', np.clip(grid_y * 255, 0, 255))
            # ma_map = np.clip((np.abs(patch_gt_wdr[0, 1] - patch_gt_wdr[1, 1]) *10)**0.45,0,1)
            # ma_map = np.where(ma_map > 0.1, 1, 0)
            # ma_map = np.clip((patch_gt_diff_ds *10),0,1)
            # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/'+str(i)+'ma_map.bmp', np.clip(ma_map * 255, 0, 255))
            
            # map_mv_h = map_mv_h.numpy()*ma_map
            # map_mv_h = np.abs(map_mv_h[0,0,:,:])
            # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/'+str(i)+'map_mv_h_filtered.bmp', np.clip(map_mv_h * 255, 0, 255))
            # map_mv_w = map_mv_w.numpy()*ma_map
            # map_mv_w = np.abs(map_mv_w[0,0,:,:])
            # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/'+str(i)+'map_mv_w_filtered.bmp', np.clip(map_mv_w * 255, 0, 255))
            
            
        # end_time = time.time()
        # print('data:',end_time - str_time)
        if preread_map_en:
            return {'gt': img_gt, 'lq':img_ns, 'map':md_map_tensor,'gt_path': path_raw}
        else:
            # if np.sqrt(h_step**2 + w_step**2) > 10:
            #     mv_flag = 0
            # else:
            #     mv_flag = 1
            return {'gt': img_gt, 'lq':img_ns,'gt_path': path_raw}

    def __len__(self):
        return len(self.paths)
