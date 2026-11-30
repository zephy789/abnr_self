import numpy as np
import torch
from torch import nn as nn

from archs.tbnr_arch import outconv, single_conv_rep_qdq, up_qdq
from utils.registry import ARCH_REGISTRY

class single_conv_rep_qdq_split4(nn.Module):
    """Four-branch split conv, summed before activation QDQ."""

    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1, bits=8, clip_val=0.25):
        super(single_conv_rep_qdq_split4, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.conv_d = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val
        self.bits = 2 ** bits - 1
        self.scale = (np.round((self.clip_val / self.bits) * 65535) / 65535).astype("float32")
        self.clip_bits = 2 ** (bits - 1)
        self.quant_en = quant

    def forward(self, x):
        a = self.conv_a(x) + self.conv_b(x) + self.conv_c(x) + self.conv_d(x)
        if self.quant_en:
            a = torch.floor((a / self.scale) + 0.5 - self.clip_bits)
            a = torch.clamp(a, -self.clip_bits, self.clip_bits - 1)
            a = (a + self.clip_bits) * self.scale

            b = self.act(a)
            b = torch.floor((b / self.scale) + 0.5 - self.clip_bits)
            b = torch.clamp(b, -self.clip_bits, self.clip_bits - 1)
            b = (b + self.clip_bits) * self.scale
        else:
            b = self.act(a)

        return b

class outconv_split4(nn.Module):
    """Four-branch split outconv summed before output QDQ."""

    def __init__(self, in_ch, out_ch, padding=1):
        super(outconv_split4, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, 3, 1, padding=padding)
        self.conv_b = nn.Conv2d(in_ch, out_ch, 3, 1, padding=padding)
        self.conv_c = nn.Conv2d(in_ch, out_ch, 3, 1, padding=padding)
        self.conv_d = nn.Conv2d(in_ch, out_ch, 3, 1, padding=padding)

    def forward(self, x):
        return self.conv_a(x) + self.conv_b(x) + self.conv_c(x) + self.conv_d(x)

SPLIT4_LAYER_NAMES = {"conv4_3", "outc"}

def make_split4_single_conv(name, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1, bits=8, clip_val=0.25):
    conv_cls = single_conv_rep_qdq_split4 if name in SPLIT4_LAYER_NAMES else single_conv_rep_qdq
    return conv_cls(in_ch, out_ch, kernel=kernel, padding=padding, stride=stride, quant=quant, bits=bits, clip_val=clip_val)

def make_split4_outconv(name, in_ch, out_ch, padding=1):
    conv_cls = outconv_split4 if name in SPLIT4_LAYER_NAMES else outconv
    return conv_cls(in_ch, out_ch, padding=padding)

@ARCH_REGISTRY.register()
class TBNRV0d4_qdq_sim_conv43_outcsplit4(nn.Module):
    """TBNRV0d4_qdq_sim with four parallel split branches on conv4.3 and outc."""

    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1):
        super(TBNRV0d4_qdq_sim_conv43_outcsplit4, self).__init__()

        self.inc_c = make_split4_single_conv("inc_c", 4, 16, quant=quant, bits=bits, clip_val=1.0)
        self.dconv0_c = make_split4_single_conv("dconv0_c", 16, 32, stride=2, quant=quant, bits=16, clip_val=clip_val)
        self.dconv1_c = make_split4_single_conv("dconv1_c", 64, 128, stride=2, quant=quant, bits=8, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            make_split4_single_conv("conv2_0", 128, 128, quant=quant, bits=8, clip_val=clip_val),
            make_split4_single_conv("conv2_1", 128, 128, quant=quant, bits=8, clip_val=clip_val),
            make_split4_single_conv("conv2_2", 128, 128, quant=quant, bits=8, clip_val=clip_val),
            make_split4_single_conv("conv2_3", 128, 128, quant=quant, bits=8, clip_val=clip_val),
            make_split4_single_conv("conv2_4", 128, 64, quant=1, bits=16, clip_val=clip_val),
        )

        self.conv3 = nn.Sequential(
            make_split4_single_conv("conv3_0", 128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            make_split4_single_conv("conv3_1", 64, 64, quant=quant, bits=8, clip_val=clip_val),
            make_split4_single_conv("conv3_2", 64, 64, quant=quant, bits=8, clip_val=clip_val),
            make_split4_single_conv("conv3_3", 64, 64, quant=quant, bits=8, clip_val=clip_val),
            make_split4_single_conv("conv3_4", 64, 32, quant=1, bits=16, clip_val=clip_val),
        )

        self.conv4 = nn.Sequential(
            make_split4_single_conv("conv4_0", 48, 32, quant=quant, bits=16, clip_val=1.0),
            make_split4_single_conv("conv4_1", 32, 32, quant=quant, bits=16, clip_val=1.0),
            make_split4_single_conv("conv4_2", 32, 32, quant=quant, bits=16, clip_val=1.0),
            make_split4_single_conv("conv4_3", 32, 16, quant=quant, bits=bits, clip_val=1.0),
        )

        self.up0 = up_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0)
        self.up1 = up_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = make_split4_outconv("outc", 16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

    def forward(self, x_cur, hidden):
        scale_a = (np.round((1 / 65535) * 65535) / 65535).astype("float32")

        ratio_b = 1.0
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)

        d0_c = torch.cat((d0_c, hidden), 1)
        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        d0_c = torch.cat((d0_c, up1), 1)
        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d0_c = self.conv3(d0_c)
        hidden_cur = d0_c

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0), 1)
        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)
        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out * ratio_b
        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur
        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)
        return out, hidden_cur
