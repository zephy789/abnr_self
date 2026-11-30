import torch
from collections import OrderedDict
from os import path as osp
from tqdm import tqdm

from archs import build_network
from losses import build_loss
from utils import get_root_logger, imwrite, tensor2img, demosaic, raw2rgb, addnoiseback, blc_for928
from data import raw_process_gpu
from utils.registry import MODEL_REGISTRY
from .base_model import BaseModel
import time
import cv2
import numpy as np

@MODEL_REGISTRY.register()
class BNR3DV3FastModel(BaseModel):
    """Base SR model for single image super-resolution."""

    def __init__(self, opt):
        super(BNR3DV3FastModel, self).__init__(opt)

        # define network
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)
        self.count = 0
        
        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g, load_path, self.opt['path'].get('strict_load_g', True), param_key)
            # self.load_network(self.net_g, '/home/b0250/01_code/Oritek-master/experiments/20230911_load_branch_0_1_2/branch_0_net_g_0.pth', self.opt['path'].get('strict_load_g', True), param_key)
            # self.load_network(self.net_g, '/home/b0250/01_code/Oritek-master/experiments/20230911_load_branch_0_1_2/branch_1_net_g_0.pth', self.opt['path'].get('strict_load_g', True), param_key)
            # self.load_network(self.net_g, '/home/b0250/01_code/Oritek-master/experiments/20230911_load_branch_0_1_2/branch_2_net_g_0.pth', self.opt['path'].get('strict_load_g', True), param_key)
            # self.load_network(self.net_g, '/home/b0250/01_code/Oritek-master/experiments/20230911_load_branch_0_1_2/branch_3_net_g_0.pth', self.opt['path'].get('strict_load_g', True), param_key)
            
        if self.is_train:
            self.init_training_settings()
            self.train_target = opt['datasets']['train']['train_target']
            self.recur_frm_num = opt['datasets']['train']['recur_frm_num']
            if 'image' == self.train_target:
                self.loss_weight = opt['train']['loss_weight']

        if 0:
            self.net_g_b = build_network(opt['network_g'])
            self.net_g_b = self.model_to_device(self.net_g_b)
            load_path = '/home/b0250/01_code/Oritek-master/experiments/20231027_CBD3DV8NetREP_ES3_wdr_MaxAGainx1_gmvRatio1_recur5frm_V3_Ph3_RealGau1026_randomscale1d25/models/net_g_latest.pth'
            if load_path is not None:
                param_key = self.opt['path'].get('param_key_g', 'params')
                self.load_network(self.net_g_b, load_path, self.opt['path'].get('strict_load_g', True), param_key)
            
            net_state = self.net_g.state_dict()
            net_state_b = self.net_g_b.state_dict()
            for k, v in self.net_g.named_parameters():
                v.data = 0.25*net_state[k].data + 0.75*net_state_b[k].data
        
        if 0: #rep process parameters
            net_state = self.net_g.state_dict()
            for k, v in self.net_g.named_parameters():
                if '_a' in k:
                    kb = k.replace('_a', '_b')
                    kc = k.replace('_a', '_c')
                    v.data = net_state[k].data + net_state[kb].data + net_state[kc].data
                    print(k)
                    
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

        if train_opt.get('grad_opt'):
            self.cri_grad = build_loss(train_opt['grad_opt']).to(self.device)
        else:
            self.cri_grad = None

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

        if train_opt.get('ghost_opt'):
            self.cri_ghost = build_loss(train_opt['ghost_opt']).to(self.device)
        else:
            self.cri_ghost = None   
            
        if train_opt.get('nsmean_opt'):
            self.cri_nsmean = build_loss(train_opt['nsmean_opt']).to(self.device)
        else:
            self.cri_nsmean = None
        
        if self.cri_pix is None and self.cri_grad is None:
            raise ValueError('Both pixel and perceptual losses are None.')

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if 0: #pretrain
                branch_name = '_0'
                if 'inc1' in k:
                    if  branch_name not in k:
                        v.requires_grad = False
                
                if 'conv1' in k:
                    if  branch_name not in k:
                        v.requires_grad = False
                        
                if 'conv2' in k:
                    if  branch_name not in k:
                        v.requires_grad = False
            if 0: #retrain
                if 'inc1_' in k:
                    v.requires_grad = False
                if 'conv1_' in k:
                    v.requires_grad = False
                if 'conv2_' in k:
                    v.requires_grad = False
            
            if 'gauss_filter' in k:
                v.requires_grad = False
            # if 'ds' not in k:
            #     v.requires_grad = False
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')

        optim_type = train_opt['optim_g'].pop('type')
        self.optimizer_g = self.get_optimizer(optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)
    def addnosie_gpu(self, patch_ori, ns_gau_sp1h, ns_gau_sp1l, ns_gau_sp2h, ns_gau_sp2l):
        train_opt = self.opt['datasets']['train']
        again_sp1h =  np.array(train_opt['again_sp1h']) #*1.1
        again_sp1l =  np.array(train_opt['again_sp1l']) #*0.7
        again_sp2h =  np.array(train_opt['again_sp2h']) #*0.7
        again_sp2l =  np.array(train_opt['again_sp2l'])
        gau_ns_mode = train_opt['gau_ns_mode']
        size_patch = train_opt['gt_size']
        recur_frm_num = train_opt['recur_frm_num']
        black_level = np.array(train_opt['black_level'])
        white_level_sp = 4095 
        white_level = 65535
        sensor_no = 'es3'
        wi_bl_en = train_opt['wi_bl_en']
        bat_size = train_opt['batch_size_per_gpu'] 
        self.batch = bat_size
        max_raw_level = train_opt['max_raw_level']
        decline_ratio = train_opt['decline_ratio']
        sp1_gain, sp2_gain, sp12_gain = raw_process_gpu.get_composit_gain(sensor_no)
        sp1_gain = sp1_gain.to(self.device)
        sp2_gain = sp2_gain.to(self.device)
        sp12_gain = sp12_gain.to(self.device)
        
        patch_gt_sp1h, patch_gt_sp1l, patch_gt_sp2h, patch_gt_sp2l = raw_process_gpu.inverse_wdr(patch_ori, True, sensor_no, max_raw_level, decline_ratio)
        patch_lq_sp1h = patch_gt_sp1h
        patch_lq_sp1l = patch_gt_sp1l
        patch_lq_sp2h = patch_gt_sp2h
        patch_lq_sp2l = patch_gt_sp2l
        
        # generate poisson noise
        poi_ns_sp1h = raw_process_gpu.gen_poi_ns(patch_lq_sp1h, again_sp1h)
        poi_ns_sp1l = raw_process_gpu.gen_poi_ns(patch_lq_sp1l, again_sp1l)
        poi_ns_sp2h = raw_process_gpu.gen_poi_ns(patch_lq_sp2h, again_sp2h)
        poi_ns_sp2l = raw_process_gpu.gen_poi_ns(patch_lq_sp2l, again_sp2l)
        
        if 'real' == gau_ns_mode:
            offset_gau = -240 #-512 
        else:
            offset_gau = 0
        patch_ns_sp1h = raw_process_gpu.add_gau_ns(poi_ns_sp1h, ns_gau_sp1h, offset_gau, white_level_sp, scale_en=True, scale_ratio=1.25)
        patch_ns_sp1l = raw_process_gpu.add_gau_ns(poi_ns_sp1l, ns_gau_sp1l, offset_gau, white_level_sp)
        patch_ns_sp2h = raw_process_gpu.add_gau_ns(poi_ns_sp2h, ns_gau_sp2h, offset_gau, white_level_sp)
        patch_ns_sp2l = raw_process_gpu.add_gau_ns(poi_ns_sp2l, ns_gau_sp2l, offset_gau, white_level_sp)
        
        # align gt black level
        patch_gt_sp1h = raw_process_gpu.align_luma(patch_gt_sp1h, ns_gau_sp1h, offset_gau, white_level_sp)
        patch_gt_sp1l = raw_process_gpu.align_luma(patch_gt_sp1l, ns_gau_sp1l, offset_gau, white_level_sp)
        patch_gt_sp2h = raw_process_gpu.align_luma(patch_gt_sp2h, ns_gau_sp2h, offset_gau, white_level_sp)
        patch_gt_sp2l = raw_process_gpu.align_luma(patch_gt_sp2l, ns_gau_sp2l, offset_gau, white_level_sp)
        
        # wdr process
        
        patch_ns_wdr = torch.zeros((bat_size, recur_frm_num, 4, size_patch, size_patch)).to(self.device)
        patch_gt_wdr = torch.zeros((bat_size, recur_frm_num, 4, size_patch, size_patch)).to(self.device)
        for j in range(bat_size):
            for i in range(recur_frm_num):
                patch_ns_list = torch.cat((patch_ns_sp1h[j, i].unsqueeze(0),
                                            patch_ns_sp1l[j, i].unsqueeze(0),
                                            patch_ns_sp2h[j, i].unsqueeze(0),
                                            patch_ns_sp2l[j, i].unsqueeze(0)), 0)
                patch_gt_list = torch.cat((patch_gt_sp1h[j, i].unsqueeze(0),
                                            patch_gt_sp1l[j, i].unsqueeze(0),
                                            patch_gt_sp2h[j, i].unsqueeze(0),
                                            patch_gt_sp2l[j, i].unsqueeze(0)), 0)
                patch_ns_list = patch_ns_list.permute(0, 3, 1, 2)
                patch_gt_list = patch_gt_list.permute(0, 3, 1, 2)
                patch_ns_wdr[j, i] = raw_process_gpu.wdr_623mode(patch_ns_list, black_level, white_level, wi_bl_en, sp1_gain, sp2_gain, sp12_gain, sensor_no)
                patch_gt_wdr[j, i] = raw_process_gpu.wdr_623mode(patch_gt_list, black_level, white_level, wi_bl_en, sp1_gain, sp2_gain, sp12_gain, sensor_no)
        
        #addback
        # patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.5 + patch_ns_wdr[:,1] * 0.5
        # patch_gt_wdr[:,2] = patch_gt_wdr[:,2] * 0.75 + patch_ns_wdr[:,2] * 0.25
                
        return patch_gt_wdr, patch_ns_wdr
    
    def feed_data(self, data):
        if 'lq' in data:
            self.lq = data['lq'].to(self.device)
        if 'patch_ori_tr' in data:
            patch_ori = data['patch_ori_tr'].to(self.device)
            ns_gau_sp1h = data['ns_gau_sp1h'].to(self.device)
            ns_gau_sp1l = data['ns_gau_sp1l'].to(self.device)
            ns_gau_sp2h = data['ns_gau_sp2h'].to(self.device)
            ns_gau_sp2l = data['ns_gau_sp2l'].to(self.device)
            self.mv_step = data['mv_step']
            #add noise
            self.gt, self.lq = self.addnosie_gpu(patch_ori, ns_gau_sp1h, ns_gau_sp1l, ns_gau_sp2h, ns_gau_sp2l)
            
         
            # self.mv = data['gt'].to(self.device)
    
    def optimize_parameters(self, current_iter):
        # torch.cuda.synchronize()
        # str_time = time.time()

        self.optimizer_g.zero_grad()
        
        if 'mamap' == self.train_target:        
            if self.cri_hf:
                self.output, self.hf, self.lf = self.net_g(self.lq, mode=1)
                tmp1, self.hf_gt, self.lf_gt = self.net_g(self.gt, mode=0)
            else:
                self.output = self.net_g(self.lq)
                
            l_total = 0
            loss_dict = OrderedDict()
            # nonlinear pixel loss
            if self.cri_pix:
                l_pix = self.cri_pix(self.output, self.gt)
                l_total += l_pix
                loss_dict['l_pix'] = l_pix
            # nonlinear gradient loss
            if self.cri_grad:
                l_grad = self.cri_grad(self.output, self.gt)
                l_total += l_grad
                loss_dict['l_grad'] = l_grad
            if self.cri_hf:
                l_hf = self.cri_hf(self.hf, self.hf_gt)
                l_total += l_hf
                loss_dict['l_hf'] = l_hf
            if self.cri_lf:
                l_lf = self.cri_lf(self.lf, self.lf_gt)
                l_total += l_lf
                loss_dict['l_lf'] = l_lf
        
        if 'image' == self.train_target: 
            l_total = 0
            output_pre = None
            output_cur = None
            loss_dict = OrderedDict()
            
            
            for i in range(self.recur_frm_num-2):
                
                if 0 == i:                    
                    output_cur = self.net_g(self.lq[:,2], self.lq[:,1], self.lq[:,0])
                    output_pre0 = self.lq[:,1]
                    output_pre1 = output_cur
                elif 1 == i:
                    output_cur = self.net_g(self.lq[:,3], output_pre1, output_pre0)
                    output_pre0 = output_pre1
                    output_pre1 = output_cur
                else:
                    
                    output_cur = self.net_g(self.lq[:,i+2], output_pre1, output_pre0)
                    output_pre0 = output_pre1
                    output_pre1 = output_cur
                
                
                
                if self.cri_diff and i > 2:
                    l_diff = 0
                    for j in range(self.batch):
                        H_step = self.mv_step[j][1].cpu().detach().numpy()
                        V_step = self.mv_step[j][0].cpu().detach().numpy()
                        l_diff += self.cri_diff(output_cur[j,:,:int(256-V_step), :int(256-H_step)], output_pre0[j,:,int(V_step):, int(H_step):], self.gt[j,i+2,:,:int(256-V_step), :int(256-H_step)], self.gt[j,i+1,:,int(V_step):, int(H_step):])
                    # l_diff = self.cri_diff(output_cur, output_pre, self.gt[:,i+1], self.gt[:,i])
                    l_diff = l_diff/ self.batch
                    l_total += l_diff * self.loss_weight[i+2]
                    loss_dict['l_diff'] = l_diff
                
                if self.cri_ghost and i > 2:
                    l_ghost = self.cri_ghost(output_cur, output_pre0)
                    l_total += l_ghost * self.loss_weight[i+2]
                    loss_dict['l_ghost'] = l_ghost
                
                # nonlinear pixel loss
                if self.cri_pix:
                    l_pix = self.cri_pix(output_cur, self.gt[:,i+2])
                    l_total += l_pix * self.loss_weight[i+2]
                    loss_dict['l_pix'] = l_pix
                # nonlinear gradient loss
                if self.cri_grad:
                    l_grad = self.cri_grad(output_cur, self.gt[:,i+2])
                    l_total += l_grad * self.loss_weight[i+2]
                    loss_dict['l_grad'] = l_grad
                # if self.cri_hf:
                #     l_hf = self.cri_hf(hf_cur, hf_gt)
                #     l_total += l_hf
                #     loss_dict['l_hf'] = l_hf
                    
                
                if 0:
                    dgain = 10
                    if 'image' == self.train_target: 
                        lq_rgbpre = demosaic(self.lq[:,i])
                        lq_rgb = demosaic(self.lq[:,i+1])
                        out_rgb = demosaic(output_cur) #tensor to numpy
                        gt_rgb = demosaic(self.gt[:,i+1])
                        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/lq_pre' + str(i)+'.bmp', np.clip(((lq_rgbpre * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/pred' + str(i)+'.bmp', np.clip(((out_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/gt' + str(i)+'.bmp', np.clip(((gt_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/lq' + str(i)+'.bmp', np.clip(((lq_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                        if self.cri_hf:
                            
                            hf_G0 = hf_gt[0,i].cpu().detach().numpy()
                            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/hf' + str(i)+'.bmp', np.clip(((hf_G0 * dgain)) * 255, 0, 255))
                        print(np.mean(lq_rgb))  
                if 0:
                    dgain = 10
                    H_step = self.mv_step[0][1].cpu().detach().numpy()
                    V_step = self.mv_step[0][0].cpu().detach().numpy()
                    g_lq_0frm = self.lq[0, 0, 1].cpu().detach().numpy()
                    g_lq_1frm = self.lq[0, 1, 1].cpu().detach().numpy()
                    crop_0frm = g_lq_0frm[int(V_step):, int(H_step):]
                    crop_1frm = g_lq_1frm[:int(256-V_step), :int(256-H_step)]
                    cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/crop_0frm.bmp', np.clip(((g_lq_0frm * dgain)**0.45) * 255, 0, 255))
                    cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/crop_1frm.bmp', np.clip(((g_lq_1frm * dgain)**0.45) * 255, 0, 255))
                    
            # l_total = l_total/ self.recur_frm_num  
                

        #dump
        if 0:
            dgain = 10
            if 'image' == self.train_target: 
                lq_rgb = demosaic(self.lq[:,0])
                out_rgb = demosaic(output_cur) #tensor to numpy
                gt_rgb = demosaic(self.gt[:,0])
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/pred' + str(self.count)+'.bmp', np.clip(((out_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/gt' + str(self.count)+'.bmp', np.clip(((gt_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/lq' + str(self.count)+'.bmp', np.clip(((lq_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                
                print(np.mean(lq_rgb))            
                
                
                
                
            if 'mamap' == self.train_target: 
                dgain = 1
                lq_rgb = self.lq.cpu().detach().numpy()  #tensor to numpy
                lq_diff = lq_rgb[0,0] + 0.5  #abs(lq_rgb[0,0] - lq_rgb[0,1])
                #cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/lq_rgb0' + str(self.count)+'.bmp', np.clip(((lq_rgb[0,0] * dgain)**1) * 255, 0, 255))
                #cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/lq_rgb1' + str(self.count)+'.bmp', np.clip(((lq_rgb[0,1] * dgain)**1) * 255, 0, 255))
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/lq_map' + str(self.count)+'.bmp', np.clip(((lq_diff * dgain)) * 255, 0, 255))
                # out_rgb = self.output.cpu().detach().numpy()[0,0] + 0.5 #tensor to numpy
                out_rgb = self.output.cpu().detach().numpy()[0]
                out_rgb_abs = np.abs(out_rgb[0]) + np.abs(out_rgb[1])
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/pred_map' + str(self.count)+'.bmp', np.clip(((out_rgb_abs * dgain)) * 255, 0, 255))
                gt_rgb = self.gt.cpu().detach().numpy()[0] #tensor to numpy
                gt_rgb_abs = np.abs(gt_rgb[0]) + np.abs(gt_rgb[1])
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/gt_map' + str(self.count)+'.bmp', np.clip(((gt_rgb_abs * dgain)) * 255, 0, 255))
            
            
            
            self.count = self.count+1

        
        l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
        # torch.cuda.synchronize()
        # end_time = time.time()
        # print('train:',end_time - str_time)
    def test(self):
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self.net_g_ema(self.lq)
        else:
            self.net_g.eval()
            with torch.no_grad():
                if 1:
                    if self.count == 0:                        
                        self.output = self.lq #self.output = self.net_g(self.lq, self.lq*0) #
                        self.output0 = self.output
                    elif self.count == 1:   
                        self.output = self.lq
                        self.output1 = self.output
                    else:
                        self.output = self.net_g(self.lq, self.output1, self.output0)
                        self.output0 = self.output1
                        self.output1 = self.lq                        
                    # self.lq_pre = self.lq
                    if 0:
                        # rgb_out = demosaic(self.output) #self.output.cpu().detach().numpy()  #tensor to numpy
                        dgain = 1
                        raw = self.output.cpu().detach().numpy()
                        g0 = raw[0,1]
                        g1 = raw[0,2]
                        hei, wid = g0.shape
                        rgb = np.zeros((hei*2, wid))
                        rgb[0::2, :] = g0
                        rgb[1::2, :] = g1
                        # rgb = rgb**0.45
                        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/res_'+ str(self.count)+'.png', np.clip((rgb * dgain)**(0.45) * 255, 0, 255))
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
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)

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

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            print(img_name)
            self.count = 0
            if self.opt['save_type'] == 'rgb':
                self.feed_data(val_data)
                self.test()
                if 0:
                    visuals = self.get_current_visuals()
                    # ratio = self.opt['param']['addback_ratio']
                    # nr_tenr = addnoiseback([visuals['result']], [visuals['lq']], ratio)

                    nr_img = raw2rgb([visuals['result']], sensor_no=self.opt['sensor_no'])
                    lq_img = raw2rgb([visuals['lq']], sensor_no=self.opt['sensor_no'])

                    # tentative for out of GPU memory
                    del self.lq
                    del self.output
                    torch.cuda.empty_cache()

                    if save_img:
                        if self.opt['is_train']:
                            save_img_path = osp.join(self.opt['path']['visualization'], img_name,
                                                    f'{img_name}_{current_iter}.png')
                            save_lq_path = osp.join(self.opt['path']['visualization'], img_name,
                                                    f'{img_name}_{current_iter}_lq.png')
                        else:
                            if self.opt['val']['suffix']:
                                save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                        f'{img_name}_{self.opt["val"]["suffix"]}.png')
                                save_lq_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                        f'{img_name}_{self.opt["val"]["suffix"]}_lq.png')
                            else:
                                save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                        f'{img_name}_{self.opt["name"]}.png')
                                save_lq_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                        f'{img_name}_{self.opt["name"]}_lq.png')
                        imwrite(nr_img, save_img_path)
                        if self.opt['save_lq_en']:
                            imwrite(lq_img, save_lq_path)
            elif self.opt['save_type'] == 'raw':
                tmp, frm_num, cha, hei, wid = val_data['lq'].shape
                # frm_num = 50
                raw_arr = np.zeros((frm_num, hei*2, wid*2), dtype='uint16')
                lq_arr = np.zeros((frm_num, hei*2, wid*2), dtype='uint16')
                step_x = 3
                step_y = 0
                for i in range(frm_num):
                    
                    if 0:
                        start_v = 114 + i * step_y
                        start_h = 382 + i * step_x
                        # start_v = 195 + i * step_y
                        # start_h = 130 + i * step_x
                        
                        self.lq = val_data['lq'][0,i,:, start_v:start_v+200, start_h:start_h+200].to(self.device).unsqueeze(0)
                    else:
                        self.lq = val_data['lq'][0,i].to(self.device).unsqueeze(0)
                    self.test()
                    visuals = self.get_current_visuals()
                    # ratio = self.opt['param']['addback_ratio']
                    # nr_tenr = addnoiseback([visuals['result']], [visuals['lq']], ratio)
                    
                    
                    
                    if 1:
                        nr_img = raw2rgb([visuals['result']], sensor_no=self.opt['sensor_no'], wi_bl_en=self.opt['wi_bl_en'])
                        lq_img = raw2rgb([visuals['lq']], sensor_no=self.opt['sensor_no'], wi_bl_en=self.opt['wi_bl_en'])
                        if save_img:
                            if self.opt['is_train']:
                                save_img_path = osp.join(self.opt['path']['visualization'], img_name,
                                                        f'{img_name}_{current_iter}.png')
                                save_lq_path = osp.join(self.opt['path']['visualization'], img_name,
                                                        f'{img_name}_{current_iter}_lq.png')
                            else:
                                if self.opt['val']['suffix']:
                                    save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                            f'{img_name}_{self.opt["val"]["suffix"]}',str(i).zfill(2)+'.png')
                                    save_lq_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                            f'{img_name}_{self.opt["val"]["suffix"]}_lq',str(i).zfill(2)+'.png')
                                else:
                                    save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                            f'{img_name}_{self.opt["name"]}',str(i).zfill(2)+'.png')
                                    save_lq_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                            f'{img_name}_{self.opt["name"]}_lq',str(i).zfill(2)+'.png')
                            imwrite(nr_img, save_img_path)
                            if self.opt['save_lq_en']:
                                imwrite(lq_img, save_lq_path)
                    else:
                        nr_np = [visuals['result']][0].cpu().detach().numpy()  #+ 239/65535
                        lq_np = [visuals['lq']][0].cpu().detach().numpy()  #+ 239/65535
                        white_level = 65535
                        raw_arr[i,0::2,0::2] = np.clip(np.floor(nr_np[0,0]*white_level + 0.5), 0, white_level)
                        raw_arr[i,0::2,1::2] = np.clip(np.floor(nr_np[0,1]*white_level + 0.5), 0, white_level)
                        raw_arr[i,1::2,0::2] = np.clip(np.floor(nr_np[0,2]*white_level + 0.5), 0, white_level)
                        raw_arr[i,1::2,1::2] = np.clip(np.floor(nr_np[0,3]*white_level + 0.5), 0, white_level)
                            
                        lq_arr[i,0::2,0::2] = np.clip(np.floor(lq_np[0,0]*white_level + 0.5), 0, white_level)
                        lq_arr[i,0::2,1::2] = np.clip(np.floor(lq_np[0,1]*white_level + 0.5), 0, white_level)
                        lq_arr[i,1::2,0::2] = np.clip(np.floor(lq_np[0,2]*white_level + 0.5), 0, white_level)
                        lq_arr[i,1::2,1::2] = np.clip(np.floor(lq_np[0,3]*white_level + 0.5), 0, white_level)
                if 0:
                    # save_img_path = osp.join(f'{img_name}_{self.opt["name"]}.raw')
                    # blc in 24bits
                    lq_arr = blc_for928(lq_arr, 200)
                    raw_arr = blc_for928(raw_arr, 200)
                    
                    save_img_path = osp.join(f'{img_name}_blc200_add0d05.raw')
                    lq_img_path = osp.join(f'{img_name}_lq_blc200.raw')
                    raw_arr = raw_arr.reshape(hei*2*wid*2*frm_num,)
                    lq_arr = lq_arr.reshape(hei*2*wid*2*frm_num,)
                    raw_arr.tofile(save_img_path)
                    lq_arr.tofile(lq_img_path)
                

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
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)

