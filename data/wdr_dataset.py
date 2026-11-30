from os import path as osp
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import torch
import cv2

from data.data_util import paths_from_lmdb, pre_read_lmdb
from utils import FileClient, imfrombytes, img2tensor, rgb2ycbcr, scandir
from data.transforms import augment, raw_random_crop
from data.raw_process import inverse_wbg, pre_gen_gau, quantize, gen_poi_ns, sel_gau_random, inverse_wdr, gaussianblur, bright_decline, pre_read_gau, add_gau_ns, align_luma, wdr_623mode
from utils.registry import DATASET_REGISTRY
import numpy as np
import time, random

@DATASET_REGISTRY.register()
class WDRDataset(data.Dataset):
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
        super(WDRDataset, self).__init__()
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
                    self.gau_ns_bank_sp1h = pre_read_gau(bias_frame_folder + '/SP1_HCG/sp1h_add512.raw')
                    self.gau_ns_bank_sp1l = pre_read_gau(bias_frame_folder + '/SP1_LCG/sp1l_add512.raw')
                    self.gau_ns_bank_sp2h = pre_read_gau(bias_frame_folder + '/SP2_HCG/sp2h_add512.raw')
                    self.gau_ns_bank_sp2l = pre_read_gau(bias_frame_folder + '/SP2_LCG/sp2l_add512.raw')

        # elif 'meta_info_file' in self.opt:
        #     with open(self.opt['meta_info_file'], 'r') as fin:
        #         self.paths = [osp.join(self.lq_folder, line.rstrip().split(' ')[0]) for line in fin]
        # else:
        #     self.paths = sorted(list(scandir(self.lq_folder, full_path=True)))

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
        again_sp1h =  np.array(self.opt['again_sp1h']) *1.1
        again_sp1l =  np.array(self.opt['again_sp1l']) *0.7
        again_sp2h =  np.array(self.opt['again_sp2h']) *0.7
        again_sp2l =  np.array(self.opt['again_sp2l'])
        
        black_level = np.array(self.opt['black_level'])
        # sat_enh_ratio = self.opt['sat_enh_ratio']
        blur_en = self.opt['lq_blur_en']
        sensor_no = self.opt['sensor_no']
        pwl_en = True
        if sensor_no == 'es2':
            white_level = 4095 - np.floor(np.mean(black_level)+0.5)
            white_level_sp = white_level
        elif sensor_no == 'es3':
            white_level = 65535 - np.floor(np.mean(black_level)+0.5)
            white_level_sp = 4095 - np.floor(np.mean(black_level)+0.5)

        # enlight
        if 'RAW' in path_raw:
            ratio = random.random()*0.15 + 0.05
            raw = raw * ratio
            # pwl_en = False
            dec_ratio = 0

        # generate gaussian noise
        ns_gau_sp1h = raw_random_crop(sel_gau_random(self.gau_ns_bank_sp1h), size_patch)
        ns_gau_sp1l = raw_random_crop(sel_gau_random(self.gau_ns_bank_sp1l), size_patch)
        ns_gau_sp2h = raw_random_crop(sel_gau_random(self.gau_ns_bank_sp2h), size_patch)
        ns_gau_sp2l = raw_random_crop(sel_gau_random(self.gau_ns_bank_sp2l), size_patch)

        # random crop
        patch_ori = raw_random_crop(raw, size_patch)

        # print(np.mean(patch_ori))
        # data augment: flip, rotation
        patch_ori = augment([patch_ori], self.opt['use_hflip'], self.opt['use_rot'])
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
            offset_gau = -512 
        else:
            offset_gau = 0
        patch_ns_sp1h = add_gau_ns(poi_ns_sp1h, ns_gau_sp1h, black_level[:] + offset_gau, white_level_sp)
        patch_ns_sp1l = add_gau_ns(poi_ns_sp1l, ns_gau_sp1l, black_level[:] + offset_gau, white_level_sp)
        patch_ns_sp2h = add_gau_ns(poi_ns_sp2h, ns_gau_sp2h, black_level[:] + offset_gau, white_level_sp)
        patch_ns_sp2l = add_gau_ns(poi_ns_sp2l, ns_gau_sp2l, black_level[:] + offset_gau, white_level_sp)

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
        patch_gt_sp1h = align_luma(patch_gt_sp1h, ns_gau_sp1h, black_level[:] + offset_gau, white_level_sp)
        patch_gt_sp1l = align_luma(patch_gt_sp1l, ns_gau_sp1l, black_level[:] + offset_gau, white_level_sp)
        patch_gt_sp2h = align_luma(patch_gt_sp2h, ns_gau_sp2h, black_level[:] + offset_gau, white_level_sp)
        patch_gt_sp2l = align_luma(patch_gt_sp2l, ns_gau_sp2l, black_level[:] + offset_gau, white_level_sp)

        # wdr process
        patch_ns_list = np.concatenate((np.expand_dims(patch_ns_sp1h, 0),
                                       np.expand_dims(patch_ns_sp1l, 0),
                                       np.expand_dims(patch_ns_sp2h, 0),
                                       np.expand_dims(patch_ns_sp2l, 0)), 0)
        patch_gt_list = np.concatenate((np.expand_dims(patch_gt_sp1h, 0),
                                       np.expand_dims(patch_gt_sp1l, 0),
                                       np.expand_dims(patch_gt_sp2h, 0),
                                       np.expand_dims(patch_gt_sp2l, 0)), 0)
        patch_ns_list = patch_ns_list.transpose((0, 3, 1, 2))
        patch_gt_list = patch_gt_list.transpose((0, 3, 1, 2))
        patch_ns_12b = wdr_623mode(patch_ns_list, black_level, white_level, sensor_no)
        patch_gt_12b = wdr_623mode(patch_gt_list, black_level, white_level, sensor_no)

        # HWC to CHW, numpy to tensor
        img_gt = torch.from_numpy(patch_gt_12b.astype(np.float32))
        img_ns = torch.from_numpy(patch_ns_12b.astype(np.float32))

        # dump patch
        if 0:
            rgb = np.zeros((size_patch*2, size_patch*2, 3), dtype=np.float32)
            #demosaic
            rgb[:,:,0] = cv2.resize(patch_ns_12b[0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(patch_ns_12b[3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(patch_ns_12b[1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(patch_ns_12b[2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/ns.bmp', np.clip(((rgb )**0.15) * 255, 0, 255)[:,:,::-1])

            rgb[:,:,0] = cv2.resize(patch_gt_12b[0], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,2] = cv2.resize(patch_gt_12b[3], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR)
            rgb[:,:,1] = (cv2.resize(patch_gt_12b[1], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(patch_gt_12b[2], (size_patch*2, size_patch*2), interpolation=cv2.INTER_LINEAR))/2
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/gt.bmp', np.clip(((rgb )**0.15) * 255, 0, 255)[:,:,::-1])
        
        
        # end_time = time.time()
        # print('data:',end_time - str_time)
        return {'gt': img_gt, 'lq':img_ns, 'gt_path': path_raw}

    def __len__(self):
        return len(self.paths)
