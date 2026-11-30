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
class LinearRawHFModel(BaseModel):
    """Base SR model for single image super-resolution."""

    def __init__(self, opt):
        super(LinearRawHFModel, self).__init__(opt)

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

        if self.is_train:
            self.scheduler_type = self.opt['train']['scheduler'].pop('type')
            self.optim_type = self.opt['train']['optim_g'].pop('type')
            self.init_training_settings()
            self.loss_weight = opt['train']['loss_weight']
            self.recur_frm_num = opt['datasets']['train']['recur_frm_num']
            self.rep_is_removed = opt['rep_is_removed']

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
        else:
            self.cri_diffbase = None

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

        if 'mv' in data:
            self.mv_step = data['mv'].to(self.device)

        if 'wbg' in data:
            self.wbg = data['wbg'].to(self.device)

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
                hidden0 = torch.zeros((batch, 64, hei//2, wid//2)).to(self.device)
                # hidden1 = torch.zeros((batch, 64, hei//4, wid//4)).to(self.device)
                # hidden_pre = torch.zeros((batch, seq, 16, hei//2, wid//2)).to(self.device)
                # hidden_prepre = torch.zeros((batch, 16, hei//2, wid//2)).to(self.device)
                if self.cri_hf:
                    output_cur, hidden0, lf_cur, hf_cur = self.net_g(self.lq[:,1], hidden0, mode=1)
                    _, _, lf_gt, hf_gt = self.net_g(self.gt[:,1], hidden0, mode=0)
                else:
                    if self.rep_is_removed:
                        output_cur, hidden0 = self.net_g(self.lq[:,1], hidden0)
                        # output_cur, hidden_cur = self.net_g(self.lq[:,1], hidden_pre[:,0], hidden_pre[:,0])
                        # hidden_pre[:,1] = hidden_cur

                        # output_cur = self.net_g(self.lq[:,1], self.lq[:,0])
                    else:
                        # output_cur = self.net_g(self.lq[:,1], self.lq[:,0])
                        output_cur, hidden0 = self.net_g(self.lq[:,1], self.lq[:,0], hidden0)
                        # output_cur = self.net_g(self.lq[:,1], self.lq[:,0])
                        # output_cur, hidden_cur = self.net_g(self.lq[:,1], self.lq[:,0], hidden_pre[:,0], hidden_pre[:,0])
                        # hidden_pre[:,1] = hidden_cur

            else:
                if self.cri_hf:
                    output_cur, hidden0, lf_cur, hf_cur = self.net_g(self.lq[:,i+1], hidden0, mode=1)
                    _, _, lf_gt, hf_gt = self.net_g(self.gt[:,1+1], hidden0, mode=0)
                else:
                    if self.rep_is_removed:
                        output_cur, hidden0 = self.net_g(self.lq[:,i+1],  hidden0)
                        # output_cur, hidden_cur = self.net_g(self.lq[:,i+1], hidden_pre[:,i], hidden_pre[:,max(i-3, 0)])
                        # hidden_pre[:,i+1] = hidden_cur
                        # output_cur = self.net_g(self.lq[:,i+1],  output_pre)
                    else:
                        # output_cur = self.net_g(self.lq[:,i+1],  output_pre)
                        output_cur, hidden0 = self.net_g(self.lq[:,i+1],  output_pre, hidden0)
                        # output_cur = self.net_g(self.lq[:,i+1],  output_pre)
                        # output_cur, hidden_cur = self.net_g(self.lq[:,i+1], output_pre, hidden_pre[:,i], hidden_pre[:,max(i-3, 0)])
                        # hidden_pre[:,i+1] = hidden_cur

                output_pre_wb = output_pre * self.wbg[:,0]

            output_cur_wb = output_cur * self.wbg[:,0]

            if self.cri_diffbase and i > 0:
                l_diff = 0
                for j in range(batch):
                    H_step = self.mv_step[j][1].cpu().detach().numpy().astype('int')
                    V_step = self.mv_step[j][0].cpu().detach().numpy().astype('int')

                    # if (abs(H_step) + abs(V_step)) < 20:

                    if H_step >= 0 and V_step >= 0:
                        l_diff_j = self.cri_diffbase(output_cur_wb[j,:,:int(256-V_step), :int(256-H_step)], output_pre_wb[j,:,int(V_step):, int(H_step):], self.gt[j,i+1,:,:int(256-V_step), :int(256-H_step)], self.gt[j,i,:,int(V_step):, int(H_step):])
                    elif H_step >= 0 and V_step <= 0:
                        l_diff_j = self.cri_diffbase(output_cur_wb[j,:,int(-V_step):, :int(256-H_step)], output_pre_wb[j,:,:int(256+V_step), int(H_step):], self.gt[j,i+1,:,int(-V_step):, :int(256-H_step)], self.gt[j,i,:,:int(256+V_step), int(H_step):])
                    elif H_step <= 0 and V_step >= 0:
                        l_diff_j = self.cri_diffbase(output_cur_wb[j,:,:int(256-V_step), int(-H_step):], output_pre_wb[j,:,int(V_step):, :int(256+H_step)], self.gt[j,i+1,:,:int(256-V_step), int(-H_step):], self.gt[j,i,:,int(V_step):, :int(256+H_step)])
                    else:
                        l_diff_j = self.cri_diffbase(output_cur_wb[j,:,int(-V_step):, int(-H_step):], output_pre_wb[j,:,:int(256+V_step), :int(256+H_step)], self.gt[j,i+1,:,int(-V_step):, int(-H_step):], self.gt[j,i,:,:int(256+V_step), :int(256+H_step)])

                    l_diff += l_diff_j

                l_diff = l_diff/ batch
                l_total += l_diff# * self.loss_weight[i+1]
                loss_dict['l_diff'] = l_diff

            # nonlinear pixel loss
            if self.cri_pix:
                l_pix = self.cri_pix(output_cur_wb, self.gt[:,i+1])
                l_total += l_pix # * self.loss_weight[i+1]
                loss_dict['l_pix'] = l_pix

            # nonlinear gradient loss
            if self.cri_grad:
                l_grad = self.cri_grad(output_cur_wb, self.gt[:,i+1])
                l_total += l_grad# * self.loss_weight[i+1]
                loss_dict['l_grad'] = l_grad

            if self.cri_cosi:
                l_cosi = self.cri_cosi(output_cur_wb, self.gt[:,i+1])
                l_total += l_cosi# * self.loss_weight[i+1]
                loss_dict['l_cosi'] = l_cosi

            if self.cri_fft:
                l_fft = self.cri_fft(output_cur_wb, self.gt[:,i+1])
                l_total += l_fft# * self.loss_weight[i+1]
                loss_dict['l_fft'] = l_fft

            if self.cri_hf:
                l_hf = self.cri_hf(hf_cur, hf_gt)
                l_total += l_hf# * self.loss_weight[i+1]
                loss_dict['l_hf'] = l_hf

            if self.cri_lf:
                # l_lf = self.cri_lf(lf_cur, lf_gt)
                l_lf = self.cri_lf(torch.mean(lf_cur[:,0]) - torch.mean(lf_cur[:,1]), torch.mean(lf_gt[:,0]) - torch.mean(lf_gt[:,1])) + self.cri_lf(torch.mean(lf_cur[:,3]) - torch.mean(lf_cur[:,1]), torch.mean(lf_gt[:,3]) - torch.mean(lf_gt[:,1]))
                l_total += l_lf# * self.loss_weight[i+1]
                loss_dict['l_lf'] = l_lf

            # if self.cri_tv:
            #     l_tv = self.cri_tv(output_cur)
            #     l_total += l_tv * self.loss_weight[i+1]
            #     loss_dict['l_tv'] = l_tv
            if self.cri_vgg:
                l_vgg = self.cri_vgg(output_cur_wb, self.gt_ori[:,i+1])
                l_total += l_vgg# * self.loss_weight[i+1]
                loss_dict['l_vgg'] = l_vgg

            # if self.cri_avg:
            #     l_avg = self.cri_avg(avg_cur, torch.mean((self.gt[:,i+1]-self.lq[:, i+1]), (2,3)))
            #     l_total += l_avg * self.loss_weight[i+1]
            #     loss_dict['l_avg'] = l_avg
            if 0:
                dgain = 1
                lq_rgb = demosaic(self.lq[:,i+1])
                lq_rgb[:,:,0] = lq_rgb[:,:,0] * self.wbg[:,0,0].cpu().detach().numpy()
                lq_rgb[:,:,2] = lq_rgb[:,:,2] * self.wbg[:,0,3].cpu().detach().numpy()
                out_rgb = demosaic(output_cur_wb) #tensor to numpy
                if i > 0:
                    pre_rgb = demosaic(output_pre_wb) #tensor to numpy
                gt_rgb = demosaic(self.gt[:,i+1])
                cv2.imwrite('/LocalSSD/h0256/ABNR/dump' + str(i)+'_cur.bmp', np.clip(((out_rgb[:,:,::-1] * dgain)**0.45) * 255, 0, 255))
                if i > 0:
                    cv2.imwrite('/LocalSSD/h0256/ABNR/dump' + str(i)+'_pre.bmp', np.clip(((pre_rgb[:,:,::-1] * dgain)**0.45) * 255, 0, 255))
                cv2.imwrite('/LocalSSD/h0256/ABNR/dump' + str(i)+'_gt.bmp', np.clip(((gt_rgb[:,:,::-1] * dgain)**0.45) * 255, 0, 255))
                cv2.imwrite('/LocalSSD/h0256/ABNR/dump' + str(i)+'_lq.bmp', np.clip(((lq_rgb[:,:,::-1] * dgain)**0.45) * 255, 0, 255))
                if self.cri_hf:
                    hf_G0 = hf_gt[0,1].cpu().detach().numpy() * dgain + 0.5
                    cv2.imwrite('/LocalSSD/h0256/ABNR/dump' + str(i)+'_hfgt.bmp', np.clip(((hf_G0)) * 255, 0, 255))
                    hf_pre = hf_cur[0,1].cpu().detach().numpy() * dgain + 0.5
                    cv2.imwrite('/LocalSSD/h0256/ABNR/dump' + str(i)+'_hfpre.bmp', np.clip(((hf_pre)) * 255, 0, 255))
                print(np.mean(lq_rgb))

        if compression_scheduler:
            # Before running the backward phase, we allow the scheduler to modify the loss
            # (e.g. add regularization loss)
            agg_loss = compression_scheduler.before_backward_pass(epoch, current_iter, steps_per_epoch, l_total, self.optimizer_g, return_loss_components=True)
            l_total = agg_loss.overall_loss

        l_total.backward(retain_graph=True)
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

                if self.count == 0:
                    self.output = self.lq
                    self.lq_pre = self.lq
                    batch, cha, hei, wid = self.lq.shape
                    # self.hidden0 = torch.zeros((batch, 32, hei//2, wid//2)).to(self.device)
                    self.hidden0 = torch.zeros((batch, 64, hei//2, wid//2)).to(self.device)
                    self.hidden_pre = torch.zeros((batch, 16, hei//2, wid//2)).to(self.device)
                    self.hidden_prepre = torch.zeros((batch, 16, hei//2, wid//2)).to(self.device)
                    self.out_pre = torch.zeros((batch, 4, hei, wid)).to(self.device)

                    # self.hidden1 = torch.zeros((batch, 64, hei//4, wid//4)).to(self.device)

                # self.output, self.hidden0, self.hidden1 = self.net_g(self.lq, self.lq_pre, self.hidden0, self.hidden1)
                self.output, self.hidden0 = self.net_g(self.lq, self.out_pre, self.hidden0)
                # self.output, self.hidden0 = self.net_g(self.lq,  self.hidden0)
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

            if self.opt['val']['suffix']:
                save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,f'{img_name}_{self.opt["val"]["suffix"]}'+'.'+save_type)
            else:
                save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,f'{img_name}_{self.opt["name"]}'+'.'+save_type)

            for i in range(frm_num):

                self.lq = val_data['lq'][0,i].to(self.device).unsqueeze(0)
                self.test()
                visuals = self.get_current_visuals()

                nr_np = [visuals['result']][0].cpu().detach().numpy()  #+ 239/65535
                lq_np = [visuals['lq']][0].cpu().detach().numpy()  #+ 239/65535

                if save_type == 'raw':

                    raw_arr[i,0::2,0::2] = np.clip(np.floor(nr_np[0,0]*white_level + 0.5), 0, white_level)
                    raw_arr[i,0::2,1::2] = np.clip(np.floor(nr_np[0,1]*white_level + 0.5), 0, white_level)
                    raw_arr[i,1::2,0::2] = np.clip(np.floor(nr_np[0,2]*white_level + 0.5), 0, white_level)
                    raw_arr[i,1::2,1::2] = np.clip(np.floor(nr_np[0,3]*white_level + 0.5), 0, white_level)
                if save_type == 'rgb':
                    rgb_arr[i,0] = np.clip(np.floor(imresize(nr_np[0,0], 2)*white_level + 0.5), 0, white_level)
                    rgb_arr[i,1] = np.clip(np.floor(((imresize(nr_np[0,1], 2) + imresize(nr_np[0,2], 2))/2)*white_level + 0.5), 0, white_level)
                    rgb_arr[i,2] = np.clip(np.floor(imresize(nr_np[0,3], 2)*white_level + 0.5), 0, white_level)
            if save_type == 'raw':
                raw_arr = raw_arr
                raw_arr = raw_arr.reshape(hei*2*wid*2*frm_num,)
                raw_arr.tofile(save_img_path)
            if save_type == 'rgb':
                rgb_arr[-10:].tofile(save_img_path)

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

