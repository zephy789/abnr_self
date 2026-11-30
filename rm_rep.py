import datetime
import logging
import math
import time
import torch
from os import path as osp
import onnx
import os

if __name__ == '__main__':

    dic = "/LocalSSD/h0256/ABNR/experiments"
    exp = "20260202_TBNRV0d4_fp_IMX385_localmv1_max60_addbackmap_globaladdbackmode0_15f_l1x1_frmdiffx0d3"
    ppath1 = osp.join(dic, exp)
    pth1 = "models/net_g_latest.pth"
    p1 = osp.join(ppath1, pth1)

    if p1 is not None:
        while 1:
            if osp.exists(p1):
                print('load path exist.')
                break
            else:
                print('load path does not exist. sleep 1800s.')
                time.sleep(1800)

    model1 = torch.load(p1)

    model1['params']['inc_c.conv_a.weight'] = model1['params']['inc_c.conv_a.weight'] + model1['params']['inc_c.conv_b.weight'] + model1['params']['inc_c.conv_c.weight']
    model1['params']['inc_c.conv_a.bias'] = model1['params']['inc_c.conv_a.bias'] + model1['params']['inc_c.conv_b.bias'] + model1['params']['inc_c.conv_c.bias']
    model1['params'].pop('inc_c.conv_b.weight')
    model1['params'].pop('inc_c.conv_b.bias')
    model1['params'].pop('inc_c.conv_c.weight')
    model1['params'].pop('inc_c.conv_c.bias')

    model1['params'].pop('inc_p.conv_a.weight')
    model1['params'].pop('inc_p.conv_a.bias')
    model1['params'].pop('inc_p.conv_b.weight')
    model1['params'].pop('inc_p.conv_b.bias')
    model1['params'].pop('inc_p.conv_c.weight')
    model1['params'].pop('inc_p.conv_c.bias')

    model1['params']['dconv0_c.conv_a.weight'] = model1['params']['dconv0_c.conv_a.weight'] + model1['params']['dconv0_c.conv_b.weight'] + model1['params']['dconv0_c.conv_c.weight']
    model1['params']['dconv0_c.conv_a.bias'] = model1['params']['dconv0_c.conv_a.bias'] + model1['params']['dconv0_c.conv_b.bias'] + model1['params']['dconv0_c.conv_c.bias']
    model1['params'].pop('dconv0_c.conv_b.weight')
    model1['params'].pop('dconv0_c.conv_b.bias')
    model1['params'].pop('dconv0_c.conv_c.weight')
    model1['params'].pop('dconv0_c.conv_c.bias')

    model1['params']['dconv1_c.conv_a.weight'] = model1['params']['dconv1_c.conv_a.weight'] + model1['params']['dconv1_c.conv_b.weight'] + model1['params']['dconv1_c.conv_c.weight']
    model1['params']['dconv1_c.conv_a.bias'] = model1['params']['dconv1_c.conv_a.bias'] + model1['params']['dconv1_c.conv_b.bias'] + model1['params']['dconv1_c.conv_c.bias']
    model1['params'].pop('dconv1_c.conv_b.weight')
    model1['params'].pop('dconv1_c.conv_b.bias')
    model1['params'].pop('dconv1_c.conv_c.weight')
    model1['params'].pop('dconv1_c.conv_c.bias')

    model1['params']['conv2.0.conv_a.weight'] = model1['params']['conv2.0.conv_a.weight'] + model1['params']['conv2.0.conv_b.weight'] + model1['params']['conv2.0.conv_c.weight']
    model1['params']['conv2.0.conv_a.bias'] = model1['params']['conv2.0.conv_a.bias'] + model1['params']['conv2.0.conv_b.bias'] + model1['params']['conv2.0.conv_c.bias']
    model1['params'].pop('conv2.0.conv_b.weight')
    model1['params'].pop('conv2.0.conv_b.bias')
    model1['params'].pop('conv2.0.conv_c.weight')
    model1['params'].pop('conv2.0.conv_c.bias')

    model1['params']['conv2.1.conv_a.weight'] = model1['params']['conv2.1.conv_a.weight'] + model1['params']['conv2.1.conv_b.weight'] + model1['params']['conv2.1.conv_c.weight']
    model1['params']['conv2.1.conv_a.bias'] = model1['params']['conv2.1.conv_a.bias'] + model1['params']['conv2.1.conv_b.bias'] + model1['params']['conv2.1.conv_c.bias']
    model1['params'].pop('conv2.1.conv_b.weight')
    model1['params'].pop('conv2.1.conv_b.bias')
    model1['params'].pop('conv2.1.conv_c.weight')
    model1['params'].pop('conv2.1.conv_c.bias')

    model1['params']['conv2.2.conv_a.weight'] = model1['params']['conv2.2.conv_a.weight'] + model1['params']['conv2.2.conv_b.weight'] + model1['params']['conv2.2.conv_c.weight']
    model1['params']['conv2.2.conv_a.bias'] = model1['params']['conv2.2.conv_a.bias'] + model1['params']['conv2.2.conv_b.bias'] + model1['params']['conv2.2.conv_c.bias']
    model1['params'].pop('conv2.2.conv_b.weight')
    model1['params'].pop('conv2.2.conv_b.bias')
    model1['params'].pop('conv2.2.conv_c.weight')
    model1['params'].pop('conv2.2.conv_c.bias')

    if 1:
        model1['params']['conv2.3.conv_a.weight'] = model1['params']['conv2.3.conv_a.weight'] + model1['params']['conv2.3.conv_b.weight'] + model1['params']['conv2.3.conv_c.weight']
        model1['params']['conv2.3.conv_a.bias'] = model1['params']['conv2.3.conv_a.bias'] + model1['params']['conv2.3.conv_b.bias'] + model1['params']['conv2.3.conv_c.bias']
        model1['params'].pop('conv2.3.conv_b.weight')
        model1['params'].pop('conv2.3.conv_b.bias')
        model1['params'].pop('conv2.3.conv_c.weight')
        model1['params'].pop('conv2.3.conv_c.bias')

        model1['params']['conv2.4.conv_a.weight'] = model1['params']['conv2.4.conv_a.weight'] + model1['params']['conv2.4.conv_b.weight'] + model1['params']['conv2.4.conv_c.weight']
        model1['params']['conv2.4.conv_a.bias'] = model1['params']['conv2.4.conv_a.bias'] + model1['params']['conv2.4.conv_b.bias'] + model1['params']['conv2.4.conv_c.bias']
        model1['params'].pop('conv2.4.conv_b.weight')
        model1['params'].pop('conv2.4.conv_b.bias')
        model1['params'].pop('conv2.4.conv_c.weight')
        model1['params'].pop('conv2.4.conv_c.bias')

    model1['params']['conv3.0.conv_a.weight'] = model1['params']['conv3.0.conv_a.weight'] + model1['params']['conv3.0.conv_b.weight'] + model1['params']['conv3.0.conv_c.weight']
    model1['params']['conv3.0.conv_a.bias'] = model1['params']['conv3.0.conv_a.bias'] + model1['params']['conv3.0.conv_b.bias'] + model1['params']['conv3.0.conv_c.bias']
    model1['params'].pop('conv3.0.conv_b.weight')
    model1['params'].pop('conv3.0.conv_b.bias')
    model1['params'].pop('conv3.0.conv_c.weight')
    model1['params'].pop('conv3.0.conv_c.bias')

    model1['params']['conv3.1.conv_a.weight'] = model1['params']['conv3.1.conv_a.weight'] + model1['params']['conv3.1.conv_b.weight'] + model1['params']['conv3.1.conv_c.weight']
    model1['params']['conv3.1.conv_a.bias'] = model1['params']['conv3.1.conv_a.bias'] + model1['params']['conv3.1.conv_b.bias'] + model1['params']['conv3.1.conv_c.bias']
    model1['params'].pop('conv3.1.conv_b.weight')
    model1['params'].pop('conv3.1.conv_b.bias')
    model1['params'].pop('conv3.1.conv_c.weight')
    model1['params'].pop('conv3.1.conv_c.bias')

    model1['params']['conv3.2.conv_a.weight'] = model1['params']['conv3.2.conv_a.weight'] + model1['params']['conv3.2.conv_b.weight'] + model1['params']['conv3.2.conv_c.weight']
    model1['params']['conv3.2.conv_a.bias'] = model1['params']['conv3.2.conv_a.bias'] + model1['params']['conv3.2.conv_b.bias'] + model1['params']['conv3.2.conv_c.bias']
    model1['params'].pop('conv3.2.conv_b.weight')
    model1['params'].pop('conv3.2.conv_b.bias')
    model1['params'].pop('conv3.2.conv_c.weight')
    model1['params'].pop('conv3.2.conv_c.bias')

    model1['params']['conv3.3.conv_a.weight'] = model1['params']['conv3.3.conv_a.weight'] + model1['params']['conv3.3.conv_b.weight'] + model1['params']['conv3.3.conv_c.weight']
    model1['params']['conv3.3.conv_a.bias'] = model1['params']['conv3.3.conv_a.bias'] + model1['params']['conv3.3.conv_b.bias'] + model1['params']['conv3.3.conv_c.bias']
    model1['params'].pop('conv3.3.conv_b.weight')
    model1['params'].pop('conv3.3.conv_b.bias')
    model1['params'].pop('conv3.3.conv_c.weight')
    model1['params'].pop('conv3.3.conv_c.bias')
    if 1:
        model1['params']['conv3.4.conv_a.weight'] = model1['params']['conv3.4.conv_a.weight'] + model1['params']['conv3.4.conv_b.weight'] + model1['params']['conv3.4.conv_c.weight']
        model1['params']['conv3.4.conv_a.bias'] = model1['params']['conv3.4.conv_a.bias'] + model1['params']['conv3.4.conv_b.bias'] + model1['params']['conv3.4.conv_c.bias']
        model1['params'].pop('conv3.4.conv_b.weight')
        model1['params'].pop('conv3.4.conv_b.bias')
        model1['params'].pop('conv3.4.conv_c.weight')
        model1['params'].pop('conv3.4.conv_c.bias')

    model1['params']['conv4.0.conv_a.weight'] = model1['params']['conv4.0.conv_a.weight'] + model1['params']['conv4.0.conv_b.weight'] + model1['params']['conv4.0.conv_c.weight']
    model1['params']['conv4.0.conv_a.bias'] = model1['params']['conv4.0.conv_a.bias'] + model1['params']['conv4.0.conv_b.bias'] + model1['params']['conv4.0.conv_c.bias']
    model1['params'].pop('conv4.0.conv_b.weight')
    model1['params'].pop('conv4.0.conv_b.bias')
    model1['params'].pop('conv4.0.conv_c.weight')
    model1['params'].pop('conv4.0.conv_c.bias')

    model1['params']['conv4.1.conv_a.weight'] = model1['params']['conv4.1.conv_a.weight'] + model1['params']['conv4.1.conv_b.weight'] + model1['params']['conv4.1.conv_c.weight']
    model1['params']['conv4.1.conv_a.bias'] = model1['params']['conv4.1.conv_a.bias'] + model1['params']['conv4.1.conv_b.bias'] + model1['params']['conv4.1.conv_c.bias']
    model1['params'].pop('conv4.1.conv_b.weight')
    model1['params'].pop('conv4.1.conv_b.bias')
    model1['params'].pop('conv4.1.conv_c.weight')
    model1['params'].pop('conv4.1.conv_c.bias')

    if 1:
        model1['params']['conv4.2.conv_a.weight'] = model1['params']['conv4.2.conv_a.weight'] + model1['params']['conv4.2.conv_b.weight'] + model1['params']['conv4.2.conv_c.weight']
        model1['params']['conv4.2.conv_a.bias'] = model1['params']['conv4.2.conv_a.bias'] + model1['params']['conv4.2.conv_b.bias'] + model1['params']['conv4.2.conv_c.bias']
        model1['params'].pop('conv4.2.conv_b.weight')
        model1['params'].pop('conv4.2.conv_b.bias')
        model1['params'].pop('conv4.2.conv_c.weight')
        model1['params'].pop('conv4.2.conv_c.bias')

        model1['params']['conv4.3.conv_a.weight'] = model1['params']['conv4.3.conv_a.weight'] + model1['params']['conv4.3.conv_b.weight'] + model1['params']['conv4.3.conv_c.weight']
        model1['params']['conv4.3.conv_a.bias'] = model1['params']['conv4.3.conv_a.bias'] + model1['params']['conv4.3.conv_b.bias'] + model1['params']['conv4.3.conv_c.bias']
        model1['params'].pop('conv4.3.conv_b.weight')
        model1['params'].pop('conv4.3.conv_b.bias')
        model1['params'].pop('conv4.3.conv_c.weight')
        model1['params'].pop('conv4.3.conv_c.bias')

    if 1:
        weight = model1['params']['conv4.0.conv_a.weight']
        model1['params']['conv4.0.conv_a.weight'] = torch.cat((weight[:, :16], weight[:, 32:]), 1)
    # model1['params']['conv4.0.conv_a.weight'] = torch.cat((weight[:, :4], weight[:, 8:]), 1)

    model1['params_ema'] = model1['params']

    # dic1 = "/home/c0199/PROJ/01_code/Oritek-master-Pruning/experiments"
    opath = osp.join(dic, exp)
    if not os.path.exists(opath):
        os.mkdir(opath)
    opath = osp.join(opath, 'models')
    if not os.path.exists(opath):
        os.mkdir(opath)

    save_pt = osp.join(opath, "net_g_latest_RemoveRep.pth")

    torch.save(model1, save_pt)

    x = 1

