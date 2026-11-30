import torch
from collections import OrderedDict
from os import path as osp
from tqdm import tqdm
import sys

from archs import build_network
from losses import build_loss
from utils import get_root_logger, imwrite, tensor2img, demosaic, raw2rgb, addnoiseback, blc_for928
from data import raw_process_gpu
from utils.registry import MODEL_REGISTRY
from .base_model import BaseModel
import time
import cv2
import random
import numpy as np

@MODEL_REGISTRY.register()
class BNR3DV2MixPModel(BaseModel):
    """Base SR model for single image super-resolution."""

    def __init__(self, opt):
        super(BNR3DV2MixPModel, self).__init__(opt)

        # define network
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)
        self.count = 0
        self.gt = None
        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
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
            # self.load_network(self.net_g, '/home/b0250/01_code/Oritek-master/experiments/20231101_CBD3DV8NetREP_ES3_wdr_MaxAGainx1_gmvRatio1_recur5frm_V3_Ph3_RealGau1026_randomscale1d25_mvmode4_Frmdiffx3/models/net_g_25000.pth', self.opt['path'].get('strict_load_g', False), param_key)
            # self.load_network(self.net_g, '/home/b0250/01_code/Oritek-master/experiments/20230911_load_branch_0_1_2/branch_1_net_g_0.pth', self.opt['path'].get('strict_load_g', True), param_key)
            # self.load_network(self.net_g, '/home/b0250/01_code/Oritek-master/experiments/20230911_load_branch_0_1_2/branch_2_net_g_0.pth', self.opt['path'].get('strict_load_g', True), param_key)
            # self.load_network(self.net_g, '/home/b0250/01_code/Oritek-master/experiments/20230911_load_branch_0_1_2/branch_3_net_g_0.pth', self.opt['path'].get('strict_load_g', True), param_key)
            
        if self.is_train:
            self.scheduler_type = self.opt['train']['scheduler'].pop('type')
            self.optim_type = self.opt['train']['optim_g'].pop('type')
            self.init_training_settings()
            
            self.recur_frm_num = opt['datasets']['train']['recur_frm_num']
            self.addback_mode =  opt['datasets']['train']['addback_mode']               
            self.loss_weight = opt['train']['loss_weight']
            
            

                    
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

        if train_opt.get('mean_opt'):
            self.cri_mean = build_loss(train_opt['mean_opt']).to(self.device)
        else:
            self.cri_mean = None
        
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
            
        if train_opt.get('diff_base_opt'):
            self.cri_diffbase = build_loss(train_opt['diff_base_opt']).to(self.device)
        else:
            self.cri_diffbase = None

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
            
        

        #define wdr filter 2d
        self.lumafilter = torch.nn.Conv2d(1, 1, 3, 1, 1).to(self.device)
        kernel = np.array([[1/16, 2/16, 1/16],
                       [2/16, 4/16, 2/16],
                       [1/16, 2/16, 1/16]])
        
        kernel_tensor = torch.from_numpy(np.expand_dims(np.expand_dims(kernel, 0),0).astype(np.float32)).to(self.device)
        self.lumafilter.weight = torch.nn.Parameter(kernel_tensor)
        bias_arr = np.array([0], dtype=np.float32)
        bias_tensor = torch.from_numpy(bias_arr).to(self.device)
        self.lumafilter.bias = torch.nn.Parameter(bias_tensor)
        self.lumafilter.weight.requires_grad = False
        self.lumafilter.bias.requires_grad = False
        # set up optimizers and schedulers
        # self.setup_optimizers()
        # self.setup_schedulers()
    def set_grad_zeros(self):
        
        for k, v in self.net_g_b.named_parameters():
            if ('conv2' in k) or ('conv3' in k):
                o_cha = v.shape[0]
                if 'weight' in k:
                    sum_weight = torch.sum(torch.abs(v), [1,2,3])
                    # for i in range(o_cha):
                    val, indx = torch.topk(sum_weight, o_cha//2)
                # v.data = net_state[k].data * 0
                for i in range(o_cha):
                    if i not in indx:
                        # v.data[i] = net_state[k].data[i] * 0
                        for ka, va in self.net_g.named_parameters():
                            if(ka == k):
                                va.grad[i] = va.grad[i] * 0
                
        
        
    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        self.optimizers = []
        for k, v in self.net_g.named_parameters():
            
            # if 0:
                
            #     if 'conv2' in k:
            #         v.requires_grad = False
                    
            #     if 'conv3' in k:
            #         v.requires_grad = False
                
            #     # if 'dconv' in k:
            #     #     v.requires_grad = True
                    
            #     # if 'conv2' in k:
            #     #     v.requires_grad = True
            # if 0: #pretrain
            #     branch_name = '_0'
            #     if 'inc1' in k:
            #         if  branch_name not in k:
            #             v.requires_grad = False
                
            #     if 'conv1' in k:
            #         if  branch_name not in k:
            #             v.requires_grad = False
                        
            #     if 'conv2' in k:
            #         if  branch_name not in k:
            #             v.requires_grad = False
            
            if 'gauss_filter' in k:
                v.requires_grad = False
            # if 'ds' not in k:
            #     v.requires_grad = False
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')
        
        # optim_type = train_opt['optim_g'].pop('type')
        self.optimizer_g = self.get_optimizer(self.optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)
    def addnoise_gpu_03c(self, patch_ori, ns_gau_sp1h, ns_gau_sp1l, ns_gau_sp2h, ns_gau_sp2l, bat_size):
        train_opt = self.opt['datasets']['train']
        again_hcg =  np.array(train_opt['again_hcg']) #*1.1
        again_lcg =  np.array(train_opt['again_lcg']) #*0.7
        again_spd =  np.array(train_opt['again_spd']) #*0.7
        again_vs =  np.array(train_opt['again_vs'])
        dgain_hcg = 15.984375
        dgain_lcg = 1
        dgain_spd = 1
        dgain_vs = 1
        gau_ns_mode = train_opt['gau_ns_mode']
        size_patch = train_opt['gt_size']
        recur_frm_num = train_opt['recur_frm_num']
        black_level = train_opt['black_level']
        wi_bl_en = train_opt['wi_bl_en']
        white_level_sp = 1023 
        white_level = 65535
        
        
        patch_gt_hcg, patch_gt_lcg, patch_gt_spd, patch_gt_vs = raw_process_gpu.inverse_wdr_03c(patch_ori)

        
        
        # generate poisson noise
        poi_ns_hcg = raw_process_gpu.gen_poi_ns(patch_gt_hcg, again_hcg*dgain_hcg)
        poi_ns_lcg = raw_process_gpu.gen_poi_ns(patch_gt_lcg, again_lcg*dgain_lcg)
        poi_ns_spd = raw_process_gpu.gen_poi_ns(patch_gt_spd, again_spd*dgain_spd)
        poi_ns_vs = raw_process_gpu.gen_poi_ns(patch_gt_vs, again_vs*dgain_vs)
        if 1:
            poi_ns_hcg =  poi_ns_hcg + torch.where(patch_gt_hcg > 0, 0, patch_gt_hcg)
            poi_ns_lcg =  poi_ns_lcg + torch.where(patch_gt_lcg > 0, 0, patch_gt_lcg)
            poi_ns_spd =  poi_ns_spd + torch.where(patch_gt_spd > 0, 0, patch_gt_spd)
            poi_ns_vs  =  poi_ns_vs + torch.where(patch_gt_vs > 0, 0, patch_gt_vs)
        

        offset_gau = -512         
        patch_ns_hcg = raw_process_gpu.add_gau_ns(poi_ns_hcg, ns_gau_sp1h, offset_gau, white_level_sp) #, scale_en=True, scale_ratio=1.25)
        patch_ns_lcg = raw_process_gpu.add_gau_ns(poi_ns_lcg, ns_gau_sp1l, offset_gau, white_level_sp)
        patch_ns_spd = raw_process_gpu.add_gau_ns(poi_ns_spd, ns_gau_sp2h, offset_gau, white_level_sp) 
        patch_ns_vs = raw_process_gpu.add_gau_ns(poi_ns_vs, ns_gau_sp2l, offset_gau, white_level_sp)
        
        
         # align gt black level
        patch_gt_hcg = raw_process_gpu.align_luma(patch_gt_hcg, ns_gau_sp1h, offset_gau, white_level_sp)
        patch_gt_lcg = raw_process_gpu.align_luma(patch_gt_lcg, ns_gau_sp1l, offset_gau, white_level_sp)  
        patch_gt_spd = raw_process_gpu.align_luma(patch_gt_spd, ns_gau_sp2h, offset_gau, white_level_sp)  
        patch_gt_vs = raw_process_gpu.align_luma(patch_gt_vs, ns_gau_sp2l, offset_gau, white_level_sp)  
        
        patch_ns_hcg = torch.clamp(patch_ns_hcg, 0, white_level_sp)
        patch_ns_lcg = torch.clamp(patch_ns_lcg, 0, white_level_sp)
        patch_ns_spd = torch.clamp(patch_ns_spd, 0, white_level_sp)
        patch_ns_vs = torch.clamp(patch_ns_vs, 0, white_level_sp)
        patch_gt_hcg = torch.clamp(patch_gt_hcg, 0, white_level_sp)
        patch_gt_lcg = torch.clamp(patch_gt_lcg, 0, white_level_sp)
        patch_gt_spd = torch.clamp(patch_gt_spd, 0, white_level_sp)
        patch_gt_vs = torch.clamp(patch_gt_vs, 0, white_level_sp)
        
        if 0:
            dgain = 1
            hcg_g0 = patch_gt_hcg[0, 8, :,:,1].cpu().detach().numpy() /1023  
            hcg_g1 = patch_gt_hcg[0, 8, :,:,2].cpu().detach().numpy() /1023  
            hcg_r = patch_gt_hcg[0, 8, :,:,3].cpu().detach().numpy() /1023   
            hcg_b = patch_gt_hcg[0, 8, :,:,0].cpu().detach().numpy() /1023         
            cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/hcg_g0.bmp', np.clip(((hcg_g0 * dgain)**0.45) * 255, 0, 255))
            cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/hcg_b.bmp', np.clip(((hcg_b * dgain)**0.45) * 255, 0, 255))
            cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/hcg_r.bmp', np.clip(((hcg_r * dgain)**0.45) * 255, 0, 255))
            cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/hcg_g1.bmp', np.clip(((hcg_g1 * dgain)**0.45) * 255, 0, 255))
            print(np.mean(hcg_g1))  
        
        # wdr process        
        patch_ns_wdr = torch.zeros((bat_size, recur_frm_num, 4, size_patch, size_patch)).to(self.device)
        patch_gt_wdr = torch.zeros((bat_size, recur_frm_num, 4, size_patch, size_patch)).to(self.device)
        pos_tensor = torch.zeros((4, size_patch, size_patch)).to(self.device)
        weight_tensor = torch.zeros((4, size_patch, size_patch)).to(self.device)
        for j in range(bat_size):
            for i in range(recur_frm_num):
                patch_ns_list = torch.cat((patch_ns_hcg[j, i].unsqueeze(0),
                                            patch_ns_lcg[j, i].unsqueeze(0),
                                            patch_ns_spd[j, i].unsqueeze(0),
                                            patch_ns_vs[j, i].unsqueeze(0)), 0)
                patch_gt_list = torch.cat((patch_gt_hcg[j, i].unsqueeze(0),
                                            patch_gt_lcg[j, i].unsqueeze(0),
                                            patch_gt_spd[j, i].unsqueeze(0),
                                            patch_gt_vs[j, i].unsqueeze(0)), 0)
                
                patch_ns_list = patch_ns_list.permute(0, 3, 1, 2)
                patch_gt_list = patch_gt_list.permute(0, 3, 1, 2)
                pos_tensor = pos_tensor * 0
                weight_tensor = weight_tensor * 0
                patch_ns_wdr[j, i] = raw_process_gpu.wdr_03cmode(patch_ns_list, black_level, white_level, wi_bl_en, pos_tensor, weight_tensor) #, luma_sp1l_ns)
                pos_tensor = pos_tensor * 0
                weight_tensor = weight_tensor * 0
                patch_gt_wdr[j, i] = raw_process_gpu.wdr_03cmode(patch_gt_list, black_level, white_level, wi_bl_en, pos_tensor, weight_tensor) #, luma_sp1l_gt)

                patch_gt_wdr[j, i,0] = patch_gt_wdr[j, i,0] * (torch.mean(patch_ns_wdr[j, i,0])/torch.mean(patch_gt_wdr[j, i,0]))
                patch_gt_wdr[j, i,1] = patch_gt_wdr[j, i,1] * (torch.mean(patch_ns_wdr[j, i,1])/torch.mean(patch_gt_wdr[j, i,1]))
                patch_gt_wdr[j, i,2] = patch_gt_wdr[j, i,2] * (torch.mean(patch_ns_wdr[j, i,2])/torch.mean(patch_gt_wdr[j, i,2]))
                patch_gt_wdr[j, i,3] = patch_gt_wdr[j, i,3] * (torch.mean(patch_ns_wdr[j, i,3])/torch.mean(patch_gt_wdr[j, i,3]))
            
                
        #addback
        patch_gt_ori_wdr = patch_gt_wdr.clone().detach()
        
        if 0 == self.addback_mode:
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.4 + patch_ns_wdr[:,1] * 0.6
            # patch_gt_wdr[:,2] = patch_gt_wdr[:,2] * 0.75 + patch_ns_wdr[:,2] * 0.25
            patch_gt_wdr[:,2:] = patch_gt_wdr[:,2:] * 0.8 + patch_ns_wdr[:,2:] * 0.2
        elif 1 == self.addback_mode: #strength = 0.48
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.45 + patch_ns_wdr[:,1] * 0.55
            patch_gt_wdr[:,2:] = patch_gt_wdr[:,2:] * 0.90 + patch_ns_wdr[:,2:] * 0.10
        elif 2 == self.addback_mode: #strength = 0.48
            # patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.2125 + patch_ns_wdr[:,1] * 0.7875
            # patch_gt_wdr[:,2] = patch_gt_wdr[:,2] * 0.425 + patch_ns_wdr[:,2] * 0.575
            # patch_gt_wdr[:,3] = patch_gt_wdr[:,3] * 0.6375 + patch_ns_wdr[:,3] * 0.3625
            # patch_gt_wdr[:,4:] = patch_gt_wdr[:,4:] * 0.85 + patch_ns_wdr[:,4:] * 0.15                  
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.425 + patch_ns_wdr[:,1] * 0.575
            patch_gt_wdr[:,2:] = patch_gt_wdr[:,2:] * 0.85 + patch_ns_wdr[:,2:] * 0.15                                       
        elif 3 == self.addback_mode: #strength = 0.70
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.35 + patch_ns_wdr[:,1] * 0.65
            patch_gt_wdr[:,2:] = patch_gt_wdr[:,2:] * 0.70 + patch_ns_wdr[:,2:] * 0.30   
        elif 4 == self.addback_mode: #strength = 0.52 
            patch_gt_wdr[:,1:] = patch_gt_wdr[:,1:] * 0.48 + patch_ns_wdr[:,1:] * 0.52   
            
        elif 5 == self.addback_mode:
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.2 + patch_ns_wdr[:,1] * 0.8
            patch_gt_wdr[:,2] = patch_gt_wdr[:,2] * 0.4 + patch_ns_wdr[:,2] * 0.6
            patch_gt_wdr[:,3] = patch_gt_wdr[:,3] * 0.6 + patch_ns_wdr[:,3] * 0.4
            patch_gt_wdr[:,4:] = patch_gt_wdr[:,4:] * 0.8 + patch_ns_wdr[:,4:] * 0.2   
        else:
            print('please set addback_mode [0,5]')
            sys.exit()
        
        if 0:
            dgain = 1
            patch_ns_wdr_dump = np.clip(np.floor(patch_ns_wdr.cpu().detach().numpy() *65535 + 0.5),0 , 65535)
            raw_dump = np.zeros((512, 512), dtype=np.uint16)
            raw_dump[0::2, 0::2] = patch_ns_wdr_dump[0, 8, 0]
            raw_dump[0::2, 1::2] = patch_ns_wdr_dump[0, 8, 1]
            raw_dump[1::2, 0::2] = patch_ns_wdr_dump[0, 8, 2]
            raw_dump[1::2, 1::2] = patch_ns_wdr_dump[0, 8, 3]
            raw_dump.tofile('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/raw_ns_dump.raw')
        
        return patch_gt_wdr, patch_ns_wdr, patch_gt_ori_wdr
        
    def addnosie_gpu(self, patch_ori, ns_gau_sp1h, ns_gau_sp1l, ns_gau_sp2h, ns_gau_sp2l, bat_size):
        train_opt = self.opt['datasets']['train']
        again_sp1h =  np.array(train_opt['again_sp1h']) #*1.1
        again_sp1l =  np.array(train_opt['again_sp1l']) #*0.7
        again_sp2h =  np.array(train_opt['again_sp2h']) #*0.7
        again_sp2l =  np.array(train_opt['again_sp2l'])
        gau_ns_mode = train_opt['gau_ns_mode']
        size_patch = train_opt['gt_size']
        recur_frm_num = train_opt['recur_frm_num']
        black_level = train_opt['black_level']
        wi_bl_en = train_opt['wi_bl_en']
        self.sensor_dgain = train_opt['sensor_dgain'] 
        white_level_sp = 4095 
        white_level = 65535
        sensor_no = 'es3'
        
        
        
        sp1_gain, sp2_gain, sp12_gain = raw_process_gpu.get_composit_gain(sensor_no)
        sp1_gain = sp1_gain.to(self.device)
        sp2_gain = sp2_gain.to(self.device)
        sp12_gain = sp12_gain.to(self.device)
        
        patch_gt_sp1h, patch_gt_sp1l, patch_gt_sp2h, patch_gt_sp2l = raw_process_gpu.inverse_wdr(patch_ori, True, 'es3', sp1_gain, sp2_gain, sp12_gain)
        if 1:
            patch_lq_sp1h = torch.clip(patch_gt_sp1h, 0, 999999)
            patch_lq_sp1l = torch.clip(patch_gt_sp1l, 0, 999999)
            patch_lq_sp2h = torch.clip(patch_gt_sp2h, 0, 999999)
            patch_lq_sp2l = torch.clip(patch_gt_sp2l, 0, 999999)
            
        
        # generate poisson noise
        poi_ns_sp1h = raw_process_gpu.gen_poi_ns(patch_lq_sp1h, again_sp1h)
        poi_ns_sp1l = raw_process_gpu.gen_poi_ns(patch_lq_sp1l, again_sp1l)
        poi_ns_sp2h = raw_process_gpu.gen_poi_ns(patch_lq_sp2h, again_sp2h)
        poi_ns_sp2l = raw_process_gpu.gen_poi_ns(patch_lq_sp2l, again_sp2l)
        if 1:
            poi_ns_sp1h =  poi_ns_sp1h + torch.where(patch_gt_sp1h > 0, 0, patch_gt_sp1h)
            poi_ns_sp1l =  poi_ns_sp1l + torch.where(patch_gt_sp1l > 0, 0, patch_gt_sp1l)
            poi_ns_sp2h =  poi_ns_sp2h + torch.where(patch_gt_sp2h > 0, 0, patch_gt_sp2h)
            poi_ns_sp2l =  poi_ns_sp2l + torch.where(patch_gt_sp2l > 0, 0, patch_gt_sp2l)
    
        
        if 'real' == gau_ns_mode:
            offset_gau = -240 #-512 
        else:
            offset_gau = 0
        patch_ns_sp1h = raw_process_gpu.add_gau_ns(poi_ns_sp1h, ns_gau_sp1h, offset_gau, white_level_sp) #, scale_en=True, scale_ratio=1.25)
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
        sp1l_bayer = torch.zeros((1, 1, size_patch*2, size_patch*2)).to(self.device)
        
        
        for j in range(bat_size):
            sensor_dgain_cur = self.sensor_dgain[0] + random.random()*(self.sensor_dgain[1] - self.sensor_dgain[0])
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
                patch_ns_wdr[j, i] = raw_process_gpu.wdr_623mode(patch_ns_list, black_level, white_level, wi_bl_en, sp1_gain, sp2_gain, sp12_gain, sensor_no, self.lumafilter, sp1l_bayer, sensor_dgain_cur) #, luma_sp1l_ns)
                patch_gt_wdr[j, i] = raw_process_gpu.wdr_623mode(patch_gt_list, black_level, white_level, wi_bl_en, sp1_gain, sp2_gain, sp12_gain, sensor_no, self.lumafilter, sp1l_bayer, sensor_dgain_cur) #, luma_sp1l_gt)
        

        #addback
        patch_gt_ori_wdr = torch.tensor(patch_gt_wdr)
        if 0 == self.addback_mode:
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.4 + patch_ns_wdr[:,1] * 0.6
            # patch_gt_wdr[:,2] = patch_gt_wdr[:,2] * 0.75 + patch_ns_wdr[:,2] * 0.25
            patch_gt_wdr[:,2:] = patch_gt_wdr[:,2:] * 0.8 + patch_ns_wdr[:,2:] * 0.2
        elif 1 == self.addback_mode: #strength = 0.48
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.45 + patch_ns_wdr[:,1] * 0.55
            patch_gt_wdr[:,2:] = patch_gt_wdr[:,2:] * 0.90 + patch_ns_wdr[:,2:] * 0.10
        elif 2 == self.addback_mode: #strength = 0.48
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.4 + patch_ns_wdr[:,1] * 0.6
            patch_gt_wdr[:,2:] = patch_gt_wdr[:,2:] * 0.85 + patch_ns_wdr[:,2:] * 0.15 
        elif 4 == self.addback_mode: #strength = 0.48
            patch_gt_wdr[:,1:] = patch_gt_wdr[:,1:] * 0.48 + patch_ns_wdr[:,1:] * 0.52
        elif 99 == self.addback_mode:
            patch_gt_wdr[:,1] = patch_gt_wdr[:,1] * 0.40 + patch_ns_wdr[:,1] * 0.60
            patch_gt_wdr[:,2:] = patch_gt_wdr[:,2:] * 0.80 + patch_ns_wdr[:,2:] * 0.20
        
        

            
        
        return patch_gt_wdr, patch_ns_wdr, patch_gt_ori_wdr
    
    # def del_zeros(self, data):
    #     batch = data.shape[0]
    #     index = torch.zeros((batch))
    #     count = 0
    #     torch.where(data[:] < 0.000001)
                
                
    def feed_data(self, data):
        if 'lq' in data:
            self.lq = data['lq'].to(self.device)
            
        if 'gt_tr' in data:            
            gt_real = data['gt_tr'].to(self.device)
            ns_real = data['ns_tr'].to(self.device)     
            gt_ori_real = data['gt_ori_tr'].to(self.device)          
            patch_ori = data['patch_ori_tr'].to(self.device)
            ns_gau_sp1h = data['ns_gau_sp1h'].to(self.device)
            ns_gau_sp1l = data['ns_gau_sp1l'].to(self.device)
            ns_gau_sp2h = data['ns_gau_sp2h'].to(self.device)
            ns_gau_sp2l = data['ns_gau_sp2l'].to(self.device)
            data_type = data['data_type']
            self.mv_step = data['mv_step']
            
            # self.gt = gt_real*0
            # self.ns = ns_real*0
            
            batch, seq, hei, wid, cha = gt_real.shape
            count = torch.sum(data_type)
            art_zero_num = batch - count 
            
            if self.gt == None:
                self.gt = torch.zeros((batch, seq, hei, wid, cha)).to(self.device)
                self.lq = torch.zeros((batch, seq, hei, wid, cha)).to(self.device)
                self.gt_ori = torch.zeros((batch, seq, hei, wid, cha)).to(self.device)
            batch, seq, cha, hei, wid = patch_ori.shape
            
            
            if art_zero_num > 0:
                patch_ori_tmp = torch.zeros((art_zero_num, seq, cha, hei, wid)).to(self.device)
                ns_gau_sp1h_tmp = torch.zeros((art_zero_num, seq, cha, hei, wid)).to(self.device)
                ns_gau_sp1l_tmp = torch.zeros((art_zero_num, seq, cha, hei, wid)).to(self.device)
                ns_gau_sp2h_tmp = torch.zeros((art_zero_num, seq, cha, hei, wid)).to(self.device)
                ns_gau_sp2l_tmp = torch.zeros((art_zero_num, seq, cha, hei, wid)).to(self.device)
            
            
            
                #add noise
                count = 0
                for i in range(batch):
                    if data_type[i] < 1:
                        patch_ori_tmp[count] = patch_ori[i]
                        ns_gau_sp1h_tmp[count] = ns_gau_sp1h[i]
                        ns_gau_sp1l_tmp[count] = ns_gau_sp1l[i]
                        ns_gau_sp2h_tmp[count] = ns_gau_sp2h[i]
                        ns_gau_sp2l_tmp[count] = ns_gau_sp2l[i]
                        count = count+1
                
                # gt_art, lq_art, gt_ori_art = self.addnosie_gpu(patch_ori_tmp, ns_gau_sp1h_tmp, ns_gau_sp1l_tmp, ns_gau_sp2h_tmp, ns_gau_sp2l_tmp, art_zero_num)
                gt_art, lq_art, gt_ori_art = self.addnoise_gpu_03c(patch_ori_tmp, ns_gau_sp1h_tmp, ns_gau_sp1l_tmp, ns_gau_sp2h_tmp, ns_gau_sp2l_tmp, art_zero_num)
            else:
                gt_art = None
                lq_art = None
            count_art = 0
            for i in range(batch):
                if data_type[i] > 0:
                    self.gt[i] = gt_real[i]
                    self.lq[i] = ns_real[i]
                    self.gt_ori[i] = gt_ori_real[i]
                else:
                    self.gt[i] = gt_art[count_art]
                    self.lq[i] = lq_art[count_art]
                    self.gt_ori[i] = gt_ori_art[count_art]
                    count_art = count_art+1
    
    def optimize_parameters(self, epoch, current_iter, prune=False, steps_per_epoch=None, compression_scheduler=None):
        # torch.cuda.synchronize()
        # str_time = time.time()
        if prune == False:
            self.optimizer_g.zero_grad()

        if compression_scheduler:
            compression_scheduler.on_minibatch_begin(epoch, current_iter, steps_per_epoch, self.optimizer_g)
        
        l_total = 0
        output_pre = None
        output_cur = None
            
        loss_dict = OrderedDict()
        batch, seq, cha, hei, wid = self.lq.shape
        
        #TNR
        for i in range(self.recur_frm_num-1):
            output_pre = output_cur 
            if 0 == i:
                if ('3n' in self.opt['network_g']['type'] or '3r' in self.opt['network_g']['type'] or '3o' in self.opt['network_g']['type']):
                    hidden0 = torch.zeros((batch, 16, hei//2, wid//2)).to(self.device)
                elif ('3g' in self.opt['network_g']['type']):
                    hidden0 = torch.zeros((batch, 8, hei//2, wid//2)).to(self.device)
                else:
                    hidden0 = torch.zeros((batch, 16, hei//2, wid//2)).to(self.device)
                hidden1 = torch.zeros((batch, 16, hei//4, wid//4)).to(self.device)
                # hidden0 = torch.zeros((batch, 16, hei//4, wid//4)).to(self.device)
                if self.cri_lf or self.cri_hf:
                    if 0:
                        output_cur, hidden0, hidden1, lf_cur = self.net_g(self.lq[:,1],  self.lq[:,0],  hidden0, hidden1, mode=1)
                        tmp, tmp2, tmp3,lf_gt = self.net_g(self.gt[:,1], self.gt[:,0], hidden0, hidden1, mode=0)
                    else:
                        output_cur, hidden0, lf_cur, hf_cur = self.net_g(self.lq[:,1],    hidden0, mode=1)
                        tmp, tmp2, lf_gt, hf_gt = self.net_g(self.gt_ori[:,1],  hidden0, mode=0)
                else:
                    # output_cur = self.net_g(self.lq[:,1], self.lq[:,0])
                    if 1:
                        output_cur, hidden0 = self.net_g(self.lq[:,1],   hidden0)
                    else:
                        output_cur, hidden0 = self.net_g(self.lq[:,1], self.lq[:,0], hidden0)
            else:
                if self.cri_lf or self.cri_hf:  
                    if 0:                  
                        output_cur, hidden0, hidden1, lf_cur = self.net_g(self.lq[:,i+1],  output_pre, hidden0, hidden1, mode=1)
                        tmp, tmp2, tmp3, lf_gt = self.net_g(self.gt[:,i+1], self.gt[:,i], hidden0, hidden1, mode=0)
                    else:
                        output_cur, hidden0, lf_cur, hf_cur = self.net_g(self.lq[:,i+1],   hidden0, mode=1)
                        tmp, tmp2, lf_gt, hf_gt = self.net_g(self.gt_ori[:,i+1],   hidden0, mode=0)
                else:
                    # output_cur = self.net_g(self.lq[:,i+1], output_pre)
                    if 1:
                        output_cur, hidden0 = self.net_g(self.lq[:,i+1],    hidden0)
                    else:
                        output_cur, hidden0 = self.net_g(self.lq[:,i+1],  output_pre, hidden0)
            
                    
            if self.cri_diff and i > 0:
                l_diff = 0
                for j in range(batch):
                    H_step = self.mv_step[j][1].cpu().detach().numpy().astype('int')
                    V_step = self.mv_step[j][0].cpu().detach().numpy().astype('int')
                    
                    # if (abs(H_step) + abs(V_step)) < 20:
                    
                    if H_step >= 0 and V_step >= 0:
                        l_diff_j = self.cri_diff(output_cur[j,:,:int(256-V_step), :int(256-H_step)], output_pre[j,:,int(V_step):, int(H_step):], self.gt[j,i+1,:,:int(256-V_step), :int(256-H_step)], self.gt[j,i,:,int(V_step):, int(H_step):])
                    elif H_step >= 0 and V_step <= 0:
                        l_diff_j = self.cri_diff(output_cur[j,:,int(-V_step):, :int(256-H_step)], output_pre[j,:,:int(256+V_step), int(H_step):], self.gt[j,i+1,:,int(-V_step):, :int(256-H_step)], self.gt[j,i,:,:int(256+V_step), int(H_step):])
                    elif H_step <= 0 and V_step >= 0:
                        l_diff_j = self.cri_diff(output_cur[j,:,:int(256-V_step), int(-H_step):], output_pre[j,:,int(V_step):, :int(256+H_step)], self.gt[j,i+1,:,:int(256-V_step), int(-H_step):], self.gt[j,i,:,int(V_step):, :int(256+H_step)])
                    else:
                        l_diff_j = self.cri_diff(output_cur[j,:,int(-V_step):, int(-H_step):], output_pre[j,:,:int(256+V_step), :int(256+H_step)], self.gt[j,i+1,:,int(-V_step):, int(-H_step):], self.gt[j,i,:,:int(256+V_step), :int(256+H_step)])
                    
                    
                    step_j = abs(H_step) + abs(V_step)

                    if step_j < 10:
                        l_diff += l_diff_j
                    else:
                        l_diff += l_diff_j*0
                    
                l_diff = l_diff/ batch                    
                l_total += l_diff * self.loss_weight[i+1]
                loss_dict['l_diff'] = l_diff

            if self.cri_diffbase and i > 0:
                l_diff = 0
                for j in range(batch):
                    H_step = self.mv_step[j][1].cpu().detach().numpy().astype('int')
                    V_step = self.mv_step[j][0].cpu().detach().numpy().astype('int')
                    
                    # if (abs(H_step) + abs(V_step)) < 20:
                    
                    if H_step >= 0 and V_step >= 0:
                        l_diff_j = self.cri_diffbase(output_cur[j,:,:int(256-V_step), :int(256-H_step)], output_pre[j,:,int(V_step):, int(H_step):], self.gt[j,i+1,:,:int(256-V_step), :int(256-H_step)], self.gt[j,i,:,int(V_step):, int(H_step):])
                    elif H_step >= 0 and V_step <= 0:
                        l_diff_j = self.cri_diffbase(output_cur[j,:,int(-V_step):, :int(256-H_step)], output_pre[j,:,:int(256+V_step), int(H_step):], self.gt[j,i+1,:,int(-V_step):, :int(256-H_step)], self.gt[j,i,:,:int(256+V_step), int(H_step):])
                    elif H_step <= 0 and V_step >= 0:
                        l_diff_j = self.cri_diffbase(output_cur[j,:,:int(256-V_step), int(-H_step):], output_pre[j,:,int(V_step):, :int(256+H_step)], self.gt[j,i+1,:,:int(256-V_step), int(-H_step):], self.gt[j,i,:,int(V_step):, :int(256+H_step)])
                    else:
                        l_diff_j = self.cri_diffbase(output_cur[j,:,int(-V_step):, int(-H_step):], output_pre[j,:,:int(256+V_step), :int(256+H_step)], self.gt[j,i+1,:,int(-V_step):, int(-H_step):], self.gt[j,i,:,:int(256+V_step), :int(256+H_step)])
                    
                    
                    l_diff += l_diff_j
                    
                l_diff = l_diff/ batch                    
                l_total += l_diff * self.loss_weight[i+1]
                loss_dict['l_diff'] = l_diff
                    
            # if self.cri_ghost and i > 0:
            #     l_ghost = self.cri_ghost(output_cur, output_pre)
            #     l_total += l_ghost * self.loss_weight[i+1]
            #     loss_dict['l_ghost'] = l_ghost
                    
            # nonlinear pixel loss
            if self.cri_pix:
                l_pix = self.cri_pix(output_cur, self.gt[:,i+1])
                l_total += l_pix * self.loss_weight[i+1]
                loss_dict['l_pix'] = l_pix
                
            # if self.cri_mean:
            #     l_pix = self.cri_mean(output_cur_ns, self.gt[:,i+1])
            #     l_total += l_pix * self.loss_weight[i+1]
            #     loss_dict['l_mean'] = l_pix
            # nonlinear gradient loss
            if self.cri_grad:
                l_grad = self.cri_grad(output_cur, self.gt[:,i+1])
                l_total += l_grad * self.loss_weight[i+1]
                loss_dict['l_grad'] = l_grad
            
            if self.cri_hf:
                l_hf = self.cri_hf(hf_cur, hf_gt)
                l_total += l_hf * self.loss_weight[i+1]
                loss_dict['l_hf'] = l_hf
            
            if self.cri_lf:
                # l_lf = self.cri_lf(lf_cur, lf_gt)
                l_lf = self.cri_lf(torch.mean(lf_cur[:,0]) - torch.mean(lf_cur[:,1]), torch.mean(lf_gt[:,0]) - torch.mean(lf_gt[:,1])) + self.cri_lf(torch.mean(lf_cur[:,3]) - torch.mean(lf_cur[:,1]), torch.mean(lf_gt[:,3]) - torch.mean(lf_gt[:,1]))
                l_total += l_lf * self.loss_weight[i+1]
                loss_dict['l_lf'] = l_lf
                    
            # if self.cri_tv:
            #     l_tv = self.cri_tv(output_cur)
            #     l_total += l_tv * self.loss_weight[i+1]
            #     loss_dict['l_tv'] = l_tv
            if self.cri_vgg:
                l_vgg = self.cri_vgg(output_cur, self.gt_ori[:,i+1])
                l_total += l_vgg * self.loss_weight[i+1]
                loss_dict['l_vgg'] = l_vgg
        
            # if self.cri_avg:
            #     l_avg = self.cri_avg(avg_cur, torch.mean((self.gt[:,i+1]-self.lq[:, i+1]), (2,3)))
            #     l_total += l_avg * self.loss_weight[i+1]
            #     loss_dict['l_avg'] = l_avg
                
            if 0:
                dgain = 100                
                lq_rgb = demosaic(self.lq[:,i+1])                            
                out_rgb = demosaic(output_cur) #tensor to numpy
                if i > 0:
                    pre_rgb = demosaic(output_pre) #tensor to numpy
                gt_rgb = demosaic(self.gt[:,i+1])
                cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/pred' + str(i)+'.bmp', np.clip(((out_rgb * dgain)**0.45) * 255, 0, 255))
                if i > 0:
                    cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/ref_pre' + str(i)+'.bmp', np.clip(((pre_rgb * dgain)**0.45) * 255, 0, 255))
                cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/gt' + str(i)+'.bmp', np.clip(((gt_rgb * dgain)**0.45) * 255, 0, 255))
                cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/lq' + str(i)+'.bmp', np.clip(((lq_rgb * dgain)**0.45) * 255, 0, 255))
                if self.cri_hf:                                
                    hf_G0 = hf_gt[0,1].cpu().detach().numpy() * dgain + 0.5
                    cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/hfgt' + str(i)+'.bmp', np.clip(((hf_G0)) * 255, 0, 255))
                    hf_pre = hf_cur[0,1].cpu().detach().numpy() * dgain + 0.5
                    cv2.imwrite('//LocalSSD/b0250/01_code/Oritek-master-ABNR/dump/hfpre' + str(i)+'.bmp', np.clip(((hf_pre)) * 255, 0, 255))
                print(np.mean(lq_rgb))  

        if compression_scheduler:
            # Before running the backward phase, we allow the scheduler to modify the loss
            # (e.g. add regularization loss)
            agg_loss = compression_scheduler.before_backward_pass(epoch, current_iter, steps_per_epoch, l_total, self.optimizer_g, return_loss_components=True)
            l_total = agg_loss.overall_loss
        
        l_total.backward()
        # self.set_grad_zeros()

        if compression_scheduler:
            compression_scheduler.before_parameter_optimization(epoch, current_iter, steps_per_epoch, self.optimizer_g)

        if prune== False:
            self.optimizer_g.step()

            self.log_dict = self.reduce_loss_dict(loss_dict)

            if self.ema_decay > 0:
                self.model_ema(decay=self.ema_decay)
        if compression_scheduler:
            compression_scheduler.on_minibatch_end(epoch, current_iter, steps_per_epoch, self.optimizer_g)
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
                #SNR
                if 0:
                    if self.count == 0:
                        self.output = self.lq
                        
                    else:
                        self.output = self.net_g(self.lq, self.lq_pre)
                    self.lq_pre = self.lq
                else:
                #TNR
                    if self.count == 0:
                        
                        self.output = self.lq #self.output = self.net_g(self.lq, self.lq*0) #
                    else:
                        self.output = self.net_g(self.lq, self.output) #self.output) #
                    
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
                    
                    # print(np.mean([visuals['result']][0][0,1].cpu().detach().numpy()))
                    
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

