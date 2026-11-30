import torch
import torch.nn as nn
import torch.nn.functional as F
from .arch_util import default_init_weights
from utils.registry import ARCH_REGISTRY
import cv2
import numpy as np

class single_conv_rep(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, groups=1, stride=1):
        super(single_conv_rep, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        self.act = nn.ReLU(inplace=True)
        default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)
    def forward(self, x):
        a = self.conv_a(x)
        if 1:
            b = self.conv_b(x)
            c = self.conv_c(x)
            return self.act(a + b + c)
        else:
            return self.act(a)

class single_conv_rep_res(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, groups=1, stride=1):
        super(single_conv_rep_res, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        self.act = nn.ReLU(inplace=True)
        default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)
    def forward(self, x):
        a = self.conv_a(x)
        if 1:
            b = self.conv_b(x)
            c = self.conv_c(x)
            return self.act(a + b + c + x )
        else:
            return self.act(a + x)

class out_conv_rep(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, groups=1, stride=1):
        super(out_conv_rep, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)

        default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)
    def forward(self, x):
        a = self.conv_a(x)
        b = self.conv_b(x)
        c = self.conv_c(x)
        return a + b + c

class up(nn.Module):
    def __init__(self, in_ch, out_ch, groups=1, act_en=1):
        super(up, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, groups=groups)
        if act_en:
            self.act = nn.ReLU(inplace=True)
        self.act_en = act_en
        default_init_weights([self.up], 0.25)
    def forward(self, x1):
        x1 = self.up(x1)

        # input is CHW
        # diffY = x1.size()[2]
        # diffX = x1.size()[3]

        # x1 = F.pad(x1, (diffX // 2, diffX - diffX//2,
        #                 diffY // 2, diffY - diffY//2))
        if self.act_en:
            return self.act(x1)
        else:
            return x1
class outconv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, groups=1, stride=1):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, stride=stride)
        default_init_weights([self.conv], 0.25)
    def forward(self, x):
        x = self.conv(x)
        return x

@ARCH_REGISTRY.register()
class TBNRV0d1_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d1_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 8)
        self.inc_c = single_conv_rep(4, 8)

        self.dconv0_c = single_conv_rep(8, 16, stride=2)

        self.dconv1_c = single_conv_rep(32, 64, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 16)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 32, 1, 0),
            single_conv_rep(32, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 16)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(32, 16),
            single_conv_rep(16, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up1 = up(16,16)
        self.up0 = up(16,16)
    def forward(self, x_cur, x_pre, hidden0):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)

        x_p = self.inc_p(x_pre)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, x_p, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d2_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d2_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(64, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up1 = up(64,64)
        self.up0 = up(32,32)
    def forward(self, x_cur, x_pre, hidden0):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)

        x_p = self.inc_p(x_pre)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, x_p, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d2b_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d2b_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(64, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        # self.up1 = up(64,64)
        # self.up0 = up(32,32)
    def forward(self, x_cur, x_pre, hidden0):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)

        x_p = self.inc_p(x_pre)

        d2_c = self.conv2(d1_c)
        bat, cha, hei, wid = d2_c.shape
        up1 = F.interpolate(input=d2_c, size=(hei*2, wid*2), mode='bilinear')

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        bat, cha, hei, wid = hidden0_cur.shape
        up0 = F.interpolate(input=hidden0_cur, size=(hei*2, wid*2), mode='bilinear')

        conv4 = self.conv4(torch.cat((x_c, x_p, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d3_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d3_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 8)
        self.inc_c = single_conv_rep(4, 8)

        self.dconv0_c = single_conv_rep(8, 16, stride=2)

        self.dconv1_c = single_conv_rep(32, 64, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 32, 1, 0),
            single_conv_rep(32, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 16)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(32, 16),
            single_conv_rep(16, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up1 = up(64,16)
        self.up0 = up(16,16)
    def forward(self, x_cur, x_pre, hidden0, hidden1):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)

        x_p = self.inc_p(x_pre)
        hidden1_cur = self.conv2(torch.cat((d1_c, hidden1),1))
        up1 = self.up1(hidden1_cur)

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, x_p, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur, hidden1_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Res_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d4Res_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep_res(128, 128),
            single_conv_rep_res(128, 128),
            single_conv_rep_res(128, 128),
            single_conv_rep_res(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep_res(64, 64),
            single_conv_rep_res(64, 64),
            single_conv_rep_res(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32),
            single_conv_rep_res(32, 32),
            single_conv_rep_res(32, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        # self.up1 = up(64,64,act_en=0)
        # self.up0 = up(32,32,act_en=0)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
    def forward(self, x_cur, hidden0):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)

        # 处理hidden0为None的情况（首次调用时）
        # if hidden0 is None:
        #     hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)

        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)

        #x_p = self.inc_p(x_pre)

        up1 = self.up(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d4_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(64, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up1 = up(64,64,act_en=1)
        self.up0 = up(32,32,act_en=1)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
    def forward(self, x_cur, x_pre, hidden0):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)
        x_p = self.inc_p(x_pre)
        x_p1 = torch.zeros_like(x_p)
        up1 = self.up(self.conv2(d1_c))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, x_p1, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur
    

@ARCH_REGISTRY.register()
class TBNRV0d4_ct_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d4_ct_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(64, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up1 = up(64,64,act_en=1)
        self.up0 = up(32,32,act_en=1)
    def forward(self, x_cur, x_pre, hidden0):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)
        x_p = self.inc_p(x_pre)
        x_p1 = torch.zeros_like(x_p)
        up1 = self.up1(self.conv2(d1_c))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)
        conv4 = self.conv4(torch.cat((x_c, x_p1, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4_fp_unp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d4_fp_unp, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up1 = up(64,64,act_en=1)
        self.up0 = up(32,32,act_en=1)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
    def forward(self, x_cur,  hidden0):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)

        # x_p = self.inc_p(x_pre)

        up1 = self.up(self.conv2(d1_c))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4_fp_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d4_fp_inf, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(64, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
    def forward(self, x_cur, x_pre, hidden0):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(cat_c)

        x_p = self.inc_p(x_pre)

        up1 = self.up(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, x_p, up0),1))
        out = self.outc(conv4)

        # out = out * 0.8

        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d5_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d5_fp, self).__init__()

        self.inc = single_conv_rep(8, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(32, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(96, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up1 = up(64,64)
        self.up0 = up(32,32)
    def forward(self, x_cur, x_pre):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))

        x_c = self.inc(torch.cat((x_cur, x_pre),1))
        d0_c = self.dconv0_c(x_c)
        # cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(d0_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((d0_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur)

@ARCH_REGISTRY.register()
class TBNRV0d6_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d6_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)

        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 16)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.up = nn.PixelShuffle(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
    def forward(self, x_cur, x_pre, hidden_pre, hidden_prepre):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        cat_c = torch.cat((d0_c, hidden_pre, hidden_prepre),1)
        d1_c = self.dconv1_c(cat_c)

        x_p = self.inc_p(x_pre)

        up1 = self.up(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, x_p, up0),1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur #, hidden_pre

@ARCH_REGISTRY.register()
class TBNRMini_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRMini_fp, self).__init__()

        self.ds = nn.PixelUnshuffle(2)
        # self.ds = single_conv_rep(4, 16, 2, 0, 1, 2)

        self.conv0 = nn.Sequential(
            single_conv_rep(32, 16, 1, 0),
            single_conv_rep(16, 16),
            single_conv_rep(16, 64, 1, 0),
            single_conv_rep(64, 64, 1, 0)
        )

        self.conv1 = nn.Sequential(
            single_conv_rep(16, 8, 1, 0),
            single_conv_rep(8, 8),
            single_conv_rep(8, 8, 1, 0),
            single_conv_rep(8, 8, 1, 0)
        )
        # self.up = up(16,16)
        self.outc = outconv(8, 4, 1, 0)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        self.up = nn.PixelShuffle(2)
        # self.up = nn.Upsample(scale_factor=2, mode='bilinear')
    def forward(self, x_cur, x_pre):

        # for i in range(16):
        #     print(torch.mean(torch.abs(hidden0)[0,i,:,:]))
        x_ds = self.ds(x_cur)
        p_ds = self.ds(x_pre)
        cat_c = torch.cat((x_ds, p_ds),1)
        d0_c = self.conv0(cat_c)
        # hidden0_cur = d0_c
        up0 = self.up(d0_c)

        d1_c = self.conv1(up0)
        out = self.outc(d1_c)
        return self.act(out + x_cur)#, out #, hidden0_cur

class RepResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = single_conv_rep(ch, ch)
        self.conv2 = single_conv_rep(ch, ch)

    def forward(self, x):
        return x + self.conv2(self.conv1(x))

@ARCH_REGISTRY.register()
class TBNRV0d4_hf_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV0d4_hf_fp, self).__init__()

        # ======================
        # Input projection
        # ======================
        self.inc_p = single_conv_rep(4, 32)
        self.inc_c = single_conv_rep(4, 32)

        # ======================
        # Encoder (deeper)
        # ======================
        self.dconv0_c = single_conv_rep(32, 64, stride=2)    # 1/2
        self.dconv1_c = single_conv_rep(128, 128, stride=2) # 1/4
        self.dconv2_c = single_conv_rep(128, 256, stride=2) # 1/8

        # ======================
        # Bottleneck
        # ======================
        self.conv1 = nn.Sequential(
            single_conv_rep(256, 256),
            single_conv_rep(256, 256),
            single_conv_rep(256, 256),
            single_conv_rep(256, 128)
        )

        self.conv2 = nn.Sequential(
            single_conv_rep(256, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128)
        )

        # ======================
        # Decoder / hidden update
        # hidden0: 64 ch
        # ======================
        self.conv3 = nn.Sequential(
            single_conv_rep(256, 128, 1, 0),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        # ======================
        # Final fusion
        # ======================
        self.conv4 = nn.Sequential(
            single_conv_rep(32 + 32 + 64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)

        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        self.up = nn.Upsample(scale_factor=2, mode='bilinear')

    def forward(self, x_cur, x_pre, hidden0):
        """
        x_cur   : [B, 4, H, W]
        x_pre   : [B, 4, H, W]
        hidden0 : [B, 64, H/2, W/2]
        """

        # ======================
        # Current frame encoder
        # ======================
        x_c = self.inc_c(x_cur)            # 32
        d0_c = self.dconv0_c(x_c)          # 64, 1/2

        cat0 = torch.cat((d0_c, hidden0), 1)  # 64 + 64 = 128
        d1_c = self.dconv1_c(cat0)         # 128, 1/4

        d2_c = self.dconv2_c(d1_c)        # 256, 1/8

        # ======================
        # Previous frame
        # ======================
        x_p = self.inc_p(x_pre)            # 32

        # ======================
        # Bottleneck + up
        # ======================
        up2 = self.up(self.conv1(d2_c))    # → 128, 1/4
        # up1 = self.up(up2)                 # → 128, 1/2

        if up2.shape[2:] != d1_c.shape[2:]:
            up2 = up2[:, :, :d1_c.shape[2], :d1_c.shape[3]]
        cat1 = torch.cat((d1_c, up2), 1)  # 128 + 128 = 256
        up1 = self.up(self.conv2(cat1))    # → 128, 1/2

        # ======================
        # Update hidden state
        # ======================
        if up1.shape[2:] != cat0.shape[2:]:
            up1 = up1[:, :, :cat0.shape[2], :cat0.shape[3]]
        hidden0_cur = self.conv3(torch.cat((cat0, up1), 1))      # 128 + 128 = 256,  64
        up0 = self.up(hidden0_cur)          # → full res

        # ======================
        # Final fusion
        # ======================
        conv4 = self.conv4(
            torch.cat((x_c, x_p, up0), 1)  # 32 + 32 + 64
        )

        out = self.outc(conv4)

        return self.act(out + x_cur), hidden0_cur

class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation (SE) channel attention block."""
    def __init__(self, in_channels, reduction=8):
        super(ChannelAttention, self).__init__()
        reduced_channels = max(in_channels // reduction, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # (B, C, 1, 1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, reduced_channels, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, in_channels, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)  # (B, C)
        y = self.fc(y).view(b, c, 1, 1)  # (B, C, 1, 1)
        return x * y.expand_as(x)

class SpatialAttention(nn.Module):
    """Spatial attention module for focusing on important regions."""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)  # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # (B, 1, H, W)
        concat = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)
        attention = self.sigmoid(self.conv(concat))  # (B, 1, H, W)
        return x * attention

class CrossFrameAttention(nn.Module):
    """Lightweight Cross-frame attention using depthwise convolution.

    Captures temporal relationships by fusing current features with previous frame.
    Uses simpler convolutions without BatchNorm to match original network style.
    """
    def __init__(self, channels, num_heads=4):
        super(CrossFrameAttention, self).__init__()
        self.channels = channels

        # Project x_cur from in_channels to channels if needed
        self.proj_cur = nn.Identity()

        # Project x_pre to match channels
        self.proj_pre = nn.Conv2d(16, channels, 1) if channels != 16 else nn.Identity()

        # Lightweight temporal fusion using convolutions (no BatchNorm to save memory)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),  # Depthwise
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )

        # Simple channel attention for gating
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(channels, channels),
            nn.Sigmoid()
        )

    def forward(self, x_cur, x_pre):
        """
        x_cur: current frame features [B, C, H, W]
        x_pre: previous frame features [B, 16, H, W] (after inc_p)
        """
        B, C, H, W = x_cur.shape

        # Project to same channel dimension
        x_cur = self.proj_cur(x_cur)
        x_pre = self.proj_pre(x_pre)

        # Concatenate current and previous features
        concat = torch.cat([x_cur, x_pre], dim=1)  # (B, 2C, H, W)

        # Fusion with depthwise convolution (captures local temporal patterns)
        fused = self.fusion_conv(concat)  # (B, C, H, W)

        # Gating: adaptive weight for current vs previous
        gate_weight = self.gate(fused).view(B, C, 1, 1)  # (B, C, 1, 1)

        # Gated combination: current * gate + previous * (1 - gate)
        out = x_cur * gate_weight + x_pre * (1 - gate_weight)

        return out + fused  # Residual connection

        # Apply attention to V
        out = torch.matmul(attn, v.transpose(-2, -1))  # (B, num_heads, HW, head_dim)
        out = out.transpose(-2, -1).reshape(B, C, H, W)
        out = self.out_proj(out)

        return x_cur + out  # Residual connection

class MixedAttentionBlock(nn.Module):
    """Combined channel and spatial attention block."""
    def __init__(self, channels, reduction=8, spatial_kernel=7):
        super(MixedAttentionBlock, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class MultiScaleFusion(nn.Module):
    """Multi-scale feature fusion module."""
    def __init__(self, channels_list):
        super(MultiScaleFusion, self).__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(c, channels_list[0], 1) for c in channels_list
        ])
        self.fusion_conv = nn.Conv2d(channels_list[0] * len(channels_list), channels_list[0], 3, padding=1)

    def forward(self, features):
        """
        features: list of tensors at different scales
        """
        # Upsample all to the smallest spatial resolution
        target_h, target_w = features[0].shape[2], features[0].shape[3]

        aligned = []
        for i, feat in enumerate(features):
            if feat.shape[2:] != (target_h, target_w):
                feat = F.interpolate(feat, size=(target_h, target_w), mode='bilinear', align_corners=False)
            aligned.append(self.convsi)

        fused = torch.cat(aligned, dim=1)
        return self.fusion_conv(fused)

@ARCH_REGISTRY.register()
class TBNRV0d4_atte_fp(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, reduction=8):
        super(TBNRV0d4_atte_fp, self).__init__()

        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        self.dconv0_c = single_conv_rep(16, 32, stride=2)
        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(64, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')

        # ======
        in_channels_for_ca = 16 + 16 + 32  # = 64
        self.channel_attention = ChannelAttention(in_channels_for_ca, reduction=reduction)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)      # (B, 16, H, W)
        d0_c = self.dconv0_c(x_c)    # (B, 32, H/2, W/2)
        cat_c = torch.cat((d0_c, hidden0), 1)  # (B, 64, H/2, W/2)
        d1_c = self.dconv1_c(cat_c)  # (B, 128, H/4, W/4)

        x_p = self.inc_p(x_pre)      # (B, 16, H, W)

        up1 = self.up(self.conv2(d1_c))  # (B, 64, H/2, W/2)

        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))  # (B, 32, H/2, W/2)
        up0 = self.up(hidden0_cur)   # (B, 32, H, W)

        fused = torch.cat((x_c, x_p, up0), 1)  # (B, 16+16+32=64, H, W)

        #  ======
        attended = self.channel_attention(fused)  # (B, 64, H, W)

        conv4_out = self.conv4(attended)  # (B, 16, H, W)
        out = self.outc(conv4_out)        # (B, 4, H, W)
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Res_Attn_fp(nn.Module):
    """Enhanced TBNR network with comprehensive attention mechanisms.

    Features:
    - SE Channel Attention: adaptively recalibrate channel-wise feature responses
    - Spatial Attention: focus on important spatial regions
    - Cross-frame Attention: model temporal dependencies between frames
    - Multi-scale Fusion: aggregate features from different scales
    - Residual blocks: maintain gradient flow

    Args:
        addback_ratio: Ratio for add-back feature
        skip_en: Enable skip connection
        reduction: Channel reduction ratio for SE attention
        num_heads: Number of attention heads for cross-frame attention
    """
    def __init__(self, addback_ratio=0, skip_en=1, reduction=8, num_heads=4):
        super(TBNRV0d4Res_Attn_fp, self).__init__()

        # ======================
        # Input projection (enhanced)
        # ======================
        self.inc_p = single_conv_rep(4, 16)
        self.inc_c = single_conv_rep(4, 16)

        # ======================
        # Encoder
        # ======================
        self.dconv0_c = single_conv_rep(16, 32, stride=2)
        self.dconv1_c = single_conv_rep(64, 128, stride=2)

        # ======================
        # Bottleneck (keep residual structure)
        # ======================
        self.conv2 = nn.Sequential(
            single_conv_rep_res(128, 128),
            single_conv_rep_res(128, 128),
            single_conv_rep_res(128, 128),
            single_conv_rep_res(128, 128),
            single_conv_rep(128, 64)
        )

        # ======================
        # Hidden state decoder with cross-frame attention
        # ======================
        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep_res(64, 64),
            single_conv_rep_res(64, 64),
            single_conv_rep_res(64, 64),
            single_conv_rep(64, 32)
        )

        # Cross-frame attention for temporal modeling
        self.cross_frame_attn = CrossFrameAttention(channels=32, num_heads=num_heads)

        # ======================
        # Final fusion
        # ======================
        self.conv4 = nn.Sequential(
            single_conv_rep(64, 32),
            single_conv_rep_res(32, 32),
            single_conv_rep_res(32, 32),
            single_conv_rep(32, 16)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')

        # ======================
        # Final attention before output
        # ======================
        # Lightweight final gating instead of full attention
        self.final_gate = nn.Sequential(
            nn.Linear(16, 4),
            nn.ReLU(inplace=True),
            nn.Linear(4, 16),
            nn.Sigmoid()
        )

    def forward(self, x_cur, x_pre, hidden0):
        """
        Args:
            x_cur: Current frame [B, 4, H, W]
            x_pre: Previous frame [B, 4, H, W]
            hidden0: Hidden state from previous frame [B, 32, H/2, W/2]

        Returns:
            output: Denoised frame [B, 4, H, W]
            hidden0_cur: Updated hidden state [B, 32, H/2, W/2]
        """
        # ======================
        # Current frame encoding
        # ======================
        x_c = self.inc_c(x_cur)          # (B, 16, H, W)
        d0_c = self.dconv0_c(x_c)         # (B, 32, H/2, W/2)

        # ======================
        # Merge with hidden state (temporal memory)
        # ======================
        cat_c = torch.cat((d0_c, hidden0), 1)  # (B, 64, H/2, W/2)
        d1_c = self.dconv1_c(cat_c)       # (B, 128, H/4, W/4)

        # ======================
        # Previous frame encoding
        # ======================
        x_p = self.inc_p(x_pre)           # (B, 16, H, W)

        # ======================
        # Bottleneck with attention
        # ======================
        up1 = self.up(self.conv2(d1_c))   # (B, 64, H/2, W/2)

        # ======================
        # Hidden state decoder
        # ======================
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))  # (B, 32, H/2, W/2)
        up0 = self.up(hidden0_cur)         # (B, 32, H, W)

        # ======================
        # Cross-frame attention (temporal modeling)
        # ======================
        # Apply cross-frame attention between current frame features and previous frame
        up0_attended = self.cross_frame_attn(up0, x_p)  # Use current hidden and previous frame features

        # ======================
        # Final fusion
        # ======================
        fused = torch.cat((x_c, x_p, up0_attended), 1)  # (B, 16+16+32=64, H, W)

        conv4_out = self.conv4(fused)       # (B, 16, H, W)

        # ======================
        # Simple channel attention before output (lightweight)
        # ======================
        # Removed final_attention to save memory, use simple SE instead
        b, c, h, w = conv4_out.shape
        avg_pool = F.adaptive_avg_pool2d(conv4_out, 1).view(b, c)
        gate = torch.sigmoid(self.final_gate(avg_pool)).view(b, c, 1, 1)
        conv4_out = conv4_out * gate

        out = self.outc(conv4_out)          # (B, 4, H, W)

        return self.act(out + x_cur), hidden0_cur

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        # modify
        self.norm1 = torch.nn.LayerNorm(c)
        self.norm2 = torch.nn.LayerNorm(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = torch.permute(x, (0, 3, 2, 1))
        x = self.norm1(x)
        
        x = torch.permute(x, (0, 3, 2, 1))

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        ################################
        yy = torch.permute(y, (0, 3, 2, 1))
        yy = self.norm2(yy)
        x = torch.permute(yy, (0, 3, 2, 1))
        x = self.conv4(x)
        ################################

        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma
    
    
@ARCH_REGISTRY.register()
class NAFNetDeployDDTemporal(nn.Module):
    """
    NAFNet with temporal optimization (参考 YUVNR_V01_x4):
    1. 在编码器第一层之后，将前一帧的hidden特征与当前帧特征在通道维度拼接
    2. 使用解码器中间层(dec2)的特征作为hidden state传递给下一帧

    支持4通道RGGB RAW图像输入 (R, Gr, Gb, B)
    """
    def __init__(self,
                 img_channel=4,  # 默认4通道 RGGB
                 width=16,
                 middle_blk_num=1,
                 enc_blk_nums=[],
                 dec_blk_nums=[],
                 hidden_feat_chls=64,
                 hidden_feat_stage_ind=2,
                 is_quant=None,
                 pretrain_model=None,
                 use_simple_hidden=None):  # 忽略此参数，由LinearRawModel使用
        super(NAFNetDeployDDTemporal, self).__init__()

        # 量化相关：输入输出量化器
        self.is_quant = is_quant
        if is_quant is not None and is_quant > 0:
            from torch.quantization import QuantStub, DequantStub
            self.quant = QuantStub()
            self.dequant = DequantStub()
        else:
            self.quant = None
            self.dequant = None

        self.intro = nn.Conv2d(in_channels=img_channel,
                               out_channels=width,
                               kernel_size=3,
                               padding=1,
                               stride=1,
                               groups=1,
                               bias=True)

        # 输入投影层：用于残差连接，将输入变换到与特征相同通道数
        self.input_proj = nn.Conv2d(in_channels=img_channel,
                                     out_channels=width,
                                     kernel_size=3,
                                     padding=1,
                                     stride=1,
                                     bias=True)

        # 细节增强卷积层
        self.detail_conv1 = nn.Conv2d(in_channels=width,
                                       out_channels=width,
                                       kernel_size=3,
                                       padding=1,
                                       stride=1,
                                       bias=True)
        self.detail_conv2 = nn.Conv2d(in_channels=width,
                                       out_channels=width,
                                       kernel_size=3,
                                       padding=1,
                                       stride=1,
                                       bias=True)

        self.ending = nn.Conv2d(in_channels=width,
                                out_channels=img_channel,
                                kernel_size=3,
                                padding=1,
                                stride=1,
                                groups=1,
                                bias=True)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.hidden_feat_stage_ind = hidden_feat_stage_ind
        self.hidden_feat_chls = hidden_feat_chls  # 保存hidden特征通道数

        chan = width
        enc_channels = []  # 保存每层编码器的通道数
        for ind, num in enumerate(enc_blk_nums):
            if ind == hidden_feat_stage_ind:
                self.encoders.append(
                    nn.Sequential(
                        *[NAFBlock(chan + hidden_feat_chls) for _ in range(num)],
                        nn.Conv2d(chan + hidden_feat_chls, chan, 3, 1, 1)
                    )
                )
            else:
                self.encoders.append(
                    nn.Sequential(
                        *[NAFBlock(chan) for _ in range(num)]
                    )
                )
            enc_channels.append(chan)
            self.downs.append(
                nn.Conv2d(chan, 2 * chan, 2, 2)
            )
            chan = chan * 2
                

        self.middle_blks = \
            nn.Sequential(
                *[NAFBlock(chan) for _ in range(middle_blk_num)]
            )

        dec_channels = []  # 保存每层解码器的通道数（用于skip connection）
        for ind, num in enumerate(dec_blk_nums):
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan = chan // 2
            dec_channels.append(chan)
            self.decoders.append(
                nn.Sequential(
                    *[NAFBlock(chan) for _ in range(num)]
                )
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, inp, h_pre=None, ignore_arg=None):
        """
        Args:
            inp: 当前帧输入 [B, C, H, W]
            h_pre: 上一帧的hidden特征 (解码器中间层特征)，可以是:
                   - None: 首帧，无时域信息
                   - Tensor: [B, dec_mid_chan, H, W] 来自上一帧的解码器中间层特征
            ignore_arg: 兼容参数，会被忽略（原网络使用output_pre）
        Returns:
            oup: 输出 [B, C, H, W]
            hidden_feat: 当前帧的hidden特征，传递给下一帧 (解码器中间层特征)
        """
        x = self.intro(inp)

        encs = []
        # ========== 编码器部分 ==========
        for idx, (encoder, down) in enumerate(zip(self.encoders, self.downs)):
            # 在指定层进行时域融合，融合在encoder之前
            if idx == self.hidden_feat_stage_ind:
                if h_pre is None:
                    # 首帧：使用零填充代替hidden特征
                    h_pre = torch.zeros((x.shape[0], self.hidden_feat_chls, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
                else:
                    # 对hidden特征进行插值，使其空间尺寸匹配当前x
                    h_pre = torch.nn.functional.interpolate(
                        h_pre, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)
                x = torch.cat([x, h_pre], dim=1)
            x = encoder(x)
            encs.append(x)
            x = down(x)

        # ========== 中间层 ==========
        x = self.middle_blks(x)

        # ========== 解码器部分 ==========
        # 保存解码器中间层的特征用于下一帧
        hidden_feat_idx = len(self.decoders) - self.hidden_feat_stage_ind - 1  # 取中间层
        # 保存第一层上采样前的特征，用于残差连接
        residual = None
        for idx, (decoder, up, enc_skip) in enumerate(zip(self.decoders, self.ups, encs[::-1])):
            x = up(x)
            if idx == hidden_feat_idx:
                hidden_feat = x.detach()
            x = x + enc_skip
            x = decoder(x)
            # 保存最后一层decoder之前的特征作为残差
            if idx == len(self.decoders) - 1:
                residual = x

        # 残差连接：将输入通过一层卷积后与特征相加
        # 输入和输出尺寸相同，无需插值
        # if residual is not None:
        #     # 输入卷积变换通道数
        #     inp_conv = self.input_proj(inp)
        #     x = x + inp_conv

        # # 两层额外卷积以保留更多细节
        # x = self.detail_conv1(x)
        # x = torch.relu(x)
        # x = self.detail_conv2(x)

        x = self.ending(x)
        # 使用ReLU确保输出非负，与输入数据范围[0,1]匹配
        x = torch.relu(x)

        return x, hidden_feat
