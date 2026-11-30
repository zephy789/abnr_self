import datetime
import logging
import math
import time
import torch
from os import path as osp
import onnx

if __name__ == '__main__':

    dic = "/home/c0199/PROJ/01_code/Oritek-master-Pruning/experiments"
    exp = "20240309_TBNRV3c_ES3_wdr_quant_woBl_sensorx15d8_addback0d64_w8f8_0d25_base0d8"
    ppath1 = osp.join(dic, exp)
    pth1 = "models/net_g_latest.pth"
    p1 = osp.join(ppath1, pth1)
    model1 = torch.load(p1)

    for weight in model1['params']:
        print(weight)
        weight_params = model1['params'][weight]
        wmax = weight_params.max()
        wmin = weight_params.min()
        # weight_quant = (weight - wmin) * 255 / (wmax - wmin)
        print(wmax, wmin)

    # model1['params']['inc.0.conv_a.weight'] = model1['params']['inc.conv_a.weight']
    # model1['params']['inc.0.conv_b.weight'] = model1['params']['inc.conv_b.weight']
    # model1['params']['inc.0.conv_c.weight'] = model1['params']['inc.conv_c.weight']
    # model1['params']['inc.0.conv_a.bias'] = model1['params']['inc.conv_a.bias']
    # model1['params']['inc.0.conv_b.bias'] = model1['params']['inc.conv_b.bias']
    # model1['params']['inc.0.conv_c.bias'] = model1['params']['inc.conv_c.bias']

    # model1['params'].pop('inc.conv_a.weight')
    # model1['params'].pop('inc.conv_b.weight')
    # model1['params'].pop('inc.conv_c.weight')
    # model1['params'].pop('inc.conv_a.bias')
    # model1['params'].pop('inc.conv_b.bias')
    # model1['params'].pop('inc.conv_c.bias')

    # pthname = p1 = osp.join(ppath1, "models/net_g_latest_n.pth")

    # torch.save(model1, pthname)

    exp = "20240308_TBNRV3c_ES3_wdr_quant_woBl_sensorx15d8_addback0d8_w8f8_0d25"
    ppath2 = osp.join(dic, exp)
    pth2 = "models/net_g_latest.pth"
    p2 = osp.join(ppath2, pth2)
    model2 = torch.load(p2)

    for weight in model2['params']:
        if "weight" in weight:
            print(weight)
            onum = model2['params'][weight].size()[0]
            for i in range(onum):
                wmax = model2['params'][weight][i].max()
                wmin = model2['params'][weight][i].min()
                print("onum:", i)
                print("max:", wmax)
                print("min:", wmin)

    x=1

        # weight = model2['params']['inc.0.conv_a.weight'][i]
        # wmax = weight.max()
        # wmin = weight.min()
        # weight_quant = (weight - wmin) * 255 / (wmax - wmin)
        # print(weight_quant)

    # pth2 = "prune_itr_13/models/full_net_g_prune_5000.pth"
    # p2 = osp.join(ppath2, pth2)
    # model2 = torch.load(p2)

    # example_inputs = (torch.randn(1, 4, 776, 968).to('cuda'), torch.randn(1, 4, 776, 968).to('cuda'), 1)
    # torch.onnx.export(model2, example_inputs, "./ainr.onnx")
    # print(model2)

    # model1_param = model1['params']
    # model2_param = model2['params']

    x = 1

    # Oconv41 = pth1['params']['conv4.1.conv_a.weight']
    # Nconv41 = pth2['params']['conv4.1.conv_a.weight']

    # OoutC = pth1['params']['outc.conv.weight']
    # NoutC = pth2['params']['outc.conv.weight']

    # diff = Oconv41[0] - Oconv41[0]

    # img = torch.rand(1, 40, 50, 50).to('cuda')

    # net = torch.nn.conv2d(24, 50, 3, 3)
    # net.weight = torch.nn.Parameter(pth1['params']['outc.conv.weight'])
    # net.bias = torch.nn.Parameter(pth1['params']['outc.conv.bias'])

    # out = net(img)

