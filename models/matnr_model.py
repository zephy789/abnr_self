import torch
from collections import OrderedDict
from os import path as osp
from tqdm import tqdm

from archs import build_network
from losses import build_loss
from utils import get_root_logger, imwrite, tensor2img, demosaic, raw2rgb, addnoiseback
from utils.registry import MODEL_REGISTRY
from .base_model import BaseModel
import time
import cv2
import numpy as np
import random

@MODEL_REGISTRY.register()
class MATNRModel(BaseModel):
    """Base SR model for single image super-resolution."""

    def __init__(self, opt):
        super(MATNRModel, self).__init__(opt)

        # define network
        self.net_g_a = build_network(opt['network_g_a'])
        self.net_g_a = self.model_to_device(self.net_g_a)
        self.print_network(self.net_g_a)
        
        self.net_g_b = build_network(opt['network_g_b'])
        self.net_g_b = self.model_to_device(self.net_g_b)
        self.print_network(self.net_g_b)
        
        self.count = 0
        
        # load pretrained models
        load_path_a = self.opt['path'].get('pretrain_network_g_a', None)
        if load_path_a is not None:
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g_a, load_path_a, self.opt['path'].get('strict_load_g', True), param_key)
            
        load_path_b = self.opt['path'].get('pretrain_network_g_b', None)
        if load_path_b is not None:
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g_b, load_path_b, self.opt['path'].get('strict_load_g', True), param_key)

        if self.is_train:
            self.init_training_settings()
            self.train_target = opt['datasets']['train']['train_target']
            self.recur_frm_num = opt['datasets']['train']['recur_frm_num']
            if 'image' == self.train_target:
                self.loss_weight = opt['train']['loss_weight']

        self.md_map = []
        # self.blur = build_network(opt['network_g_c'])
        # self.blur = self.model_to_device(self.blur)
        
    def init_training_settings(self):
        self.net_g_a.train()
        train_opt = self.opt['train']

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_g_ema_a = build_network(self.opt['network_g_a']).to(self.device)
            # load pretrained model
            load_path_a = self.opt['path'].get('pretrain_network_g_a', None)
            if load_path_a is not None:
                self.load_network(self.net_g_ema_a, load_path_a, self.opt['path'].get('strict_load_g', True), 'params_ema')
            else:
                self.model_ema_a(0)  # copy net_g weight
            self.net_g_ema_a.eval()
            
            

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

        
        if self.cri_pix is None and self.cri_grad is None:
            raise ValueError('Both pixel and perceptual losses are None.')

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g_b.named_parameters():
            v.requires_grad = False
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')
        for k, v in self.net_g_a.named_parameters():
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

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)
        if 'map' in data:
            self.md_map_rand = data['map'].to(self.device)
    
    def optimize_parameters(self, current_iter):
        # torch.cuda.synchronize()
        # str_time = time.time()

        self.optimizer_g.zero_grad()
        
        
        l_total = 0
        output_pre = None
        output_cur = None
        loss_dict = OrderedDict()
        for i in range(self.recur_frm_num):
            output_pre = output_cur
            
            if 0 == i:
                if self.cri_hf:
                    output_cur, self.hf, self.lf = self.net_g_a(self.lq[:,0], self.lq[:,0]*0, mode=1)
                    tmp1, self.hf_gt, self.lf_gt = self.net_g_a(self.gt[:,0], self.gt[:,0]*0, mode=0)
                else:
                    output_cur = self.net_g_a(self.lq[:,0], self.lq[:,0]*0)
            else:
                # ma_map_raw = self.net_g_b(torch.cat((self.lq[:,i,1].unsqueeze(0), self.pre_lq), 1))
                # lq_diff = self.lq[:,i,1].unsqueeze(0) - self.pre_lq
                # ma_map = 1 - torch.clamp(ma_map_raw, 0, 1)
                if 0:
                    cur_lq = self.lq[:,i,1].unsqueeze(1) 
                    cur_lq = (cur_lq*10)**0.45
                    pre_lq_tmp = self.pre_lq
                    pre_lq_tmp = (pre_lq_tmp*10)**0.45
                    diff_lq = cur_lq - pre_lq_tmp
                    ma_map = self.net_g_b(diff_lq)
                    ma_map_abs = torch.abs(ma_map[:,0]) + torch.abs(ma_map[:,1]) - 0.035
                    ma_map = 1 - torch.clamp(ma_map_abs*4, 0, 1)
                    ma_map = ma_map.unsqueeze(1)
                    # self.md_map.append(np.uint8(ma_map.cpu().detach().numpy()[0,0]*255))  
                else:
                    ma_map = self.md_map_rand[:,i-1]
                
                ma_map_us = torch.nn.functional.interpolate(ma_map, scale_factor=2, mode='bilinear') 
                
                        
                
                if self.cri_hf:
                    output_cur, self.hf, self.lf = self.net_g_a(self.lq[:,i], output_pre*ma_map_us, mode=1)
                    tmp1, self.hf_gt, self.lf_gt = self.net_g_a(self.gt[:,i], self.gt[:,i]*0, mode=0)
                else:
                    output_cur = self.net_g_a(self.lq[:,i], output_pre*ma_map_us)
            self.pre_lq = self.lq[:,i,1].unsqueeze(1)
                
            if self.cri_diff and i > 0:
                l_diff = self.cri_diff(output_cur, output_pre, self.gt[:,i], self.gt[:,i-1])
                l_total += l_diff * self.loss_weight[i]
                loss_dict['l_diff'] = l_diff
                    
                
                
            # nonlinear pixel loss
            if self.cri_pix:
                l_pix = self.cri_pix(output_cur, self.gt[:,i])
                l_total += l_pix * self.loss_weight[i]
                loss_dict['l_pix'] = l_pix
                # nonlinear gradient loss
            if self.cri_grad:
                l_grad = self.cri_grad(output_cur, self.gt[:,i])
                l_total += l_grad * self.loss_weight[i]
                loss_dict['l_grad'] = l_grad
            if self.cri_hf:
                l_hf = self.cri_hf(self.hf, self.hf_gt)
                l_total += l_hf
                loss_dict['l_hf'] = l_hf
                
            # l_total = l_total/ self.recur_frm_num  
                

        #dump
        if 0:
            dgain = 10
            
            for i in range(3):
                lq_rgb = demosaic(self.lq[:,i])
                gt_rgb = demosaic(self.gt[:,i])
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/gt' + str(i)+'.bmp', np.clip(((gt_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/lq' + str(i)+'.bmp', np.clip(((lq_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
            out_rgb = demosaic(output_cur) #tensor to numpy
                
            filter_rgb = demosaic(output_pre*ma_map_us)
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/pred.bmp', np.clip(((out_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/filterd_lq.bmp', np.clip(((filter_rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
                
            out_rgb = ma_map_us.cpu().detach().numpy()[0,0] #tensor to numpy
            cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/pred_map.bmp', np.clip((out_rgb * 1) * 255, 0, 255))
            # out_rgb = abs(lq_diff.cpu().detach().numpy()[0,0])*64 #tensor to numpy
            # cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/lq_map' + str(self.count)+'.bmp', np.clip((out_rgb * 1) * 255, 0, 255))
            
            if self.cri_hf:
                hf_tmp = self.hf_gt[0,1].cpu().detach().numpy()
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/hf_gt.bmp', np.clip(((hf_tmp * dgain)+0.5) * 255, 0, 255))
                hf_tmp = self.hf[0,1].cpu().detach().numpy()
                cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/hf_pred.bmp', np.clip(((hf_tmp * dgain)+0.5) * 255, 0, 255))
            self.count = self.count+1

        
        l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema_a(decay=self.ema_decay)
        # torch.cuda.synchronize()
        # end_time = time.time()
        # print('train:',end_time - str_time)
    def test(self):
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema_a.eval()
            with torch.no_grad():
                self.output = self.net_g_ema_a(self.lq)
        else:
            self.net_g_a.eval()
            self.net_g_b.eval()
            with torch.no_grad():
                if self.count == 0:
                    self.output = self.net_g_a(self.lq, self.lq*0)
                else:
                    cur_lq = self.lq[:,1]
                    cur_lq = (cur_lq*10)**0.45
                    pre_lq = self.pre_lq[:,1]
                    pre_lq = (pre_lq*10)**0.45
                    diff_lq = (cur_lq - pre_lq)
                    ma_map = self.net_g_b(diff_lq.unsqueeze(0))
                    ma_map_abs = torch.clamp(torch.abs(ma_map[0,0]) + torch.abs(ma_map[0,1]).unsqueeze(0).unsqueeze(0) - 0.035, 0, 1)
                    
                    # ma_map_abs_o = torch.zeros_like(ma_map_abs)
                    # th_0 = 50/255
                    # th_1 = 190/255
                    # top_0 = 180/255
                    # top_1 = 190/255
                    # ma_map_abs_o = torch.where(ma_map_abs < th_0, ma_map_abs*(top_0/th_0), ma_map_abs_o)
                    # ma_map_abs_o = torch.where((ma_map_abs >= th_0)&(ma_map_abs < th_1), ma_map_abs*((top_1 - top_0)/(th_1-th_0)) + (top_0 - th_0*((top_1 - top_0)/(th_1-th_0))), ma_map_abs_o)
                    # ma_map_abs_o = torch.where(ma_map_abs >= th_1, ma_map_abs, ma_map_abs_o)
                    ma_map_abs_o = torch.clamp(ma_map_abs *4, 0, 1)
                    # ma_map_abs_o = torch.where(ma_map_abs_o > 250/255, ma_map_abs, ma_map_abs_o)
                    # gain = torch.zeros_like(ma_map_abs) - 1
                    # th_0 = 50/255
                    # th_1 = 180/255
                    # top_0 = 4
                    # top_1 = 1
                    # gain = torch.where(ma_map_abs < th_0, top_0, gain)
                    # gain = torch.where((ma_map_abs >= th_0)&(ma_map_abs < th_1), (ma_map_abs - th_0)*top_1/(th_1 - th_0) + (th_1 - ma_map_abs)*top_0/(th_1 - th_0), gain)
                    # tmp0 = torch.clamp(gain*ma_map_abs, -1, th_1)   
                     
                    # # gain = gain*0 + 1                
                    # # gain = torch.where(tmp0 > th_1, top_1, gain)
                    
                    # ma_map_abs = torch.where(tmp0 < 0, ma_map_abs, tmp0) # + ma_map_abs
                    
                            
                    
                    
                    if 0:
                        ma_map_abs_tmp_np = ma_map_abs_o.cpu().detach().numpy()[0,0]
                        # diff = np.abs(out_rgb[0])# + np.abs(out_rgb[1])
                        gain_np = ma_map_abs.cpu().detach().numpy()[0,0]
                        gain_np = (np.clip(gain_np*4, 0, 1) + gain_np)/2
                        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/ma_map_abs_tmp_np'+ str(self.count).zfill(4)+'.bmp', np.clip(ma_map_abs_tmp_np * 255, 0, 255))
                        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/ma_map_abs_x4'+ str(self.count).zfill(4)+'.bmp', np.clip(gain_np* 255, 0, 255))
                    
                    
                    # ma_map = self.blur(ma_map_abs*4)
                    ma_map = 1 - ma_map_abs_o
                    
                    ma_map_us = torch.nn.functional.interpolate(ma_map, scale_factor=2, mode='bilinear')
                    
                    
                    
                    if 0:
                        ma_map_us_np = ma_map.cpu().detach().numpy()  #tensor to numpy                            
                        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/ma_map_us_'+ str(self.count).zfill(4)+'.bmp', np.clip((ma_map_us_np[0,0]) * 255, 0, 255))
                    self.output = self.net_g_a(self.lq, self.pre_out* ma_map_us) #  
                    
            
                
                self.pre_lq = self.lq
                self.pre_out = self.output
                
                print(self.count)
                self.count = self.count+1  
            self.net_g_a.train()
        
        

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
                raw_arr = np.zeros((frm_num, hei*2, wid*2), dtype='uint16')
                lq_arr = np.zeros((frm_num, hei*2, wid*2), dtype='uint16')
                for i in range(frm_num):
                    self.lq = val_data['lq'][0,i].to(self.device).unsqueeze(0)
                    self.test()
                    visuals = self.get_current_visuals()
                    # ratio = self.opt['param']['addback_ratio']
                    # nr_tenr = addnoiseback([visuals['result']], [visuals['lq']], ratio)
                    nr_np = [visuals['result']][0].cpu().detach().numpy()
                    # lq_np = [visuals['lq']][0].cpu().detach().numpy()
                    white_level = 65535
                    raw_arr[i,0::2,0::2] = np.clip(np.floor(nr_np[0,0]*white_level + 0.5), 0, white_level)
                    raw_arr[i,0::2,1::2] = np.clip(np.floor(nr_np[0,1]*white_level + 0.5), 0, white_level)
                    raw_arr[i,1::2,0::2] = np.clip(np.floor(nr_np[0,2]*white_level + 0.5), 0, white_level)
                    raw_arr[i,1::2,1::2] = np.clip(np.floor(nr_np[0,3]*white_level + 0.5), 0, white_level)

                    # lq_arr[i,0::2,0::2] = np.clip(np.floor(lq_np[0,0]*white_level + 0.5), 0, white_level)
                    # lq_arr[i,0::2,1::2] = np.clip(np.floor(lq_np[0,1]*white_level + 0.5), 0, white_level)
                    # lq_arr[i,1::2,0::2] = np.clip(np.floor(lq_np[0,2]*white_level + 0.5), 0, white_level)
                    # lq_arr[i,1::2,1::2] = np.clip(np.floor(lq_np[0,3]*white_level + 0.5), 0, white_level)
                    if 1:
                        nr_img = raw2rgb([visuals['result']], sensor_no=self.opt['sensor_no'])
                        lq_img = raw2rgb([visuals['lq']], sensor_no=self.opt['sensor_no'])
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
                if 0:
                    # save_img_path = osp.join(f'{img_name}_{self.opt["name"]}.raw')
                    save_img_path = osp.join(f'{img_name}.raw')
                    raw_arr = raw_arr.reshape(hei*2*wid*2*frm_num,)
                    # lq_arr = lq_arr.reshape(hei*2*wid*2*frm_num,)
                    raw_arr.tofile(save_img_path)
                    # lq_arr.tofile(save_lq_path)
                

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
        if hasattr(self, 'net_g_ema_a'):
            self.save_network([self.net_g_a, self.net_g_ema_a], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g_a, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)

    
