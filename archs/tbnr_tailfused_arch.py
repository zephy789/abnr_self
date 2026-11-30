import numpy as np
import torch
import torch.nn as nn

from archs.tbnr_arch import single_conv_rep_qdq, up_qdq
from utils.registry import ARCH_REGISTRY

class tailconv11(nn.Module):
    def __init__(self, in_ch=48, out_ch=4, padding=5):
        super(tailconv11, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 11, 1, padding=padding)

    def forward(self, x):
        return self.conv(x)

class tailconv11_split2(nn.Module):
    def __init__(self, in_ch=48, out_ch=4, padding=5):
        super(tailconv11_split2, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, 11, 1, padding=padding)
        self.conv_b = nn.Conv2d(in_ch, out_ch, 11, 1, padding=padding)

    def forward(self, x):
        return self.conv_a(x) + self.conv_b(x)

class tailconv11_split4(nn.Module):
    def __init__(self, in_ch=48, out_ch=4, padding=5):
        super(tailconv11_split4, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, 11, 1, padding=padding)
        self.conv_b = nn.Conv2d(in_ch, out_ch, 11, 1, padding=padding)
        self.conv_c = nn.Conv2d(in_ch, out_ch, 11, 1, padding=padding)
        self.conv_d = nn.Conv2d(in_ch, out_ch, 11, 1, padding=padding)

    def forward(self, x):
        return self.conv_a(x) + self.conv_b(x) + self.conv_c(x) + self.conv_d(x)

@ARCH_REGISTRY.register()
class TBNRV0d4_qdq_sim_tailfused11(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1, split_branches=1):
        super(TBNRV0d4_qdq_sim_tailfused11, self).__init__()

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

        self.up0 = up_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0)
        self.up1 = up_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        if split_branches == 1:
            self.tail = tailconv11(48, 4)
        elif split_branches == 2:
            self.tail = tailconv11_split2(48, 4)
        elif split_branches == 4:
            self.tail = tailconv11_split4(48, 4)
        else:
            raise ValueError(f'Unsupported split_branches={split_branches}')

        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        self.split_branches = split_branches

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

        out = self.tail(x_c)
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
