import datetime
import logging
import math
import time
import torch
from os import path as osp
import onnx

if __name__ == '__main__':

    dic = "/home/b0250/01_code/Oritek-master/experiments"
    exp = "20231218_CBD3DV8SFNetREPTINY_ES3_wdr_gmvRatio1_mv5_Ph3_ShiftFrmdiffx6_1d2T_bat16_9frm_retrain_skysample"
    ppath1 = osp.join(dic, exp)
    pth1 = "models/net_g_latest_RemoveRep.pth"
    p1 = osp.join(ppath1, pth1)
    model1 = torch.load(p1)

    for weight in model1['params']:
        if "weight" in weight:
            out_max = model1['params'][weight].max()
            out_min = model1['params'][weight].min()

            out = (model1['params'][weight] - out_min) * 255 / (out_max - out_min)

            zp = (0 - out_min) * 255 / (out_max - out_min)

            out = torch.floor(out + 0.5) / 255

            out = out * (out_max - out_min) + out_min

            print("current layer:", weight)
            print("error: ", (out - model1['params'][weight]).abs().max())

            model1['params'][weight] = out
            
        x = 1

    opath = "/home/c0199/PROJ/01_code/Oritek-master-Pruning/experiments/20231223_CBD3DV8SFNetREPTINY_ES3_wdr_quant_w16f16"
    save_pt = osp.join(opath, "models/net_g_latest_RemoveRep_quant_8bit.pth")

    torch.save(model1, save_pt)

    

