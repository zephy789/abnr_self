import numpy as np
import torch
from torch import nn as nn

from archs.tbnr_arch import outconv, single_conv_rep_qdq, up_qdq
from utils.registry import ARCH_REGISTRY

class linear_factor_conv_qdq(nn.Module):
    """Linear 3x3 + 1x1 factorized conv with activation/qdq only after the second conv."""

    def __init__(self, in_ch, mid_ch, out_ch, kernel=3, padding=1, stride=1, quant=1, bits=8, clip_val=1.0):
        super(linear_factor_conv_qdq, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, mid_ch, kernel, stride=stride, padding=padding)
        self.conv_b = nn.Conv2d(mid_ch, out_ch, 1, 1, padding=0)
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val
        self.bits = 2 ** bits - 1
        self.scale = (np.round((self.clip_val / self.bits) * 65535) / 65535).astype('float32')
        self.clip_bits = 2 ** (bits - 1)
        self.quant_en = quant

    def forward(self, x):
        a = self.conv_b(self.conv_a(x))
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

class linear_factor_outconv(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, padding=1):
        super(linear_factor_outconv, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, mid_ch, 3, 1, padding=padding)
        self.conv_b = nn.Conv2d(mid_ch, out_ch, 1, 1, padding=0)

    def forward(self, x):
        return self.conv_b(self.conv_a(x))

@ARCH_REGISTRY.register()
class TBNRV0d4_qdq_sim_tailsvd(nn.Module):
    """TBNRV0d4_qdq_sim with low-overhead linear factorization on conv4.3 and outc."""

    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1):
        super(TBNRV0d4_qdq_sim_tailsvd, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=bits, clip_val=1.0)
        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=16, clip_val=clip_val)
        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=8, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=1, bits=16, clip_val=clip_val),
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=1, bits=16, clip_val=clip_val),
        )

        self.conv4_0 = single_conv_rep_qdq(48, 32, quant=quant, bits=16, clip_val=1.0)
        self.conv4_1 = single_conv_rep_qdq(32, 32, quant=quant, bits=16, clip_val=1.0)
        self.conv4_2 = single_conv_rep_qdq(32, 32, quant=quant, bits=16, clip_val=1.0)
        self.conv4_3 = linear_factor_conv_qdq(32, 16, 16, quant=quant, bits=bits, clip_val=1.0)

        self.up0 = up_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0)
        self.up1 = up_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = linear_factor_outconv(16, 4, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

    def forward(self, x_cur, hidden):
        scale_a = (np.round((1 / 65535) * 65535) / 65535).astype('float32')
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

        conv4 = self.conv4_0(x_c)
        conv4 = self.conv4_1(conv4)
        conv4 = self.conv4_2(conv4)
        conv4 = self.conv4_3(conv4)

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
