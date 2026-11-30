import numpy as np
import torch
import torch.nn as nn

from archs.tbnr_arch import outconv, single_conv_rep_qdq, up_qdq
from utils.registry import ARCH_REGISTRY

class single_conv_rep_qdq_optionalact(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1, bits=8, clip_val=0.25, act_enabled=True):
        super(single_conv_rep_qdq_optionalact, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.act_enabled = act_enabled
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val
        self.bits = 2 ** bits - 1
        self.scale = (np.round((self.clip_val / self.bits) * 65535) / 65535).astype('float32')
        self.clip_bits = 2 ** (bits - 1)
        self.quant_en = quant

    def forward(self, x):
        a = self.conv_a(x)
        if self.quant_en:
            a = torch.floor((a / self.scale) + 0.5 - self.clip_bits)
            a = torch.clamp(a, -self.clip_bits, self.clip_bits - 1)
            a = (a + self.clip_bits) * self.scale
            if self.act_enabled:
                b = self.act(a)
                b = torch.floor((b / self.scale) + 0.5 - self.clip_bits)
                b = torch.clamp(b, -self.clip_bits, self.clip_bits - 1)
                b = (b + self.clip_bits) * self.scale
            else:
                b = a
        else:
            b = self.act(a) if self.act_enabled else a
        return b

@ARCH_REGISTRY.register()
class TBNRV0d4_qdq_sim_conv4reluablation(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1,
                 conv4_relu_upto=3, output_relu=True):
        super(TBNRV0d4_qdq_sim_conv4reluablation, self).__init__()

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

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq_optionalact(48, 32, quant=quant, bits=16, clip_val=1.0, act_enabled=conv4_relu_upto >= 0),
            single_conv_rep_qdq_optionalact(32, 32, quant=quant, bits=16, clip_val=1.0, act_enabled=conv4_relu_upto >= 1),
            single_conv_rep_qdq_optionalact(32, 32, quant=quant, bits=16, clip_val=1.0, act_enabled=conv4_relu_upto >= 2),
            single_conv_rep_qdq_optionalact(32, 16, quant=quant, bits=16, clip_val=1.0, act_enabled=conv4_relu_upto >= 3),
        )

        self.up0 = up_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0)
        self.up1 = up_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val)
        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.output_relu = output_relu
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

        if self.output_relu:
            out = self.act(out)
        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d4_qdq_conv4norelu_export(TBNRV0d4_qdq_sim_conv4reluablation):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1,
                 conv4_relu_upto=-1, output_relu=True):
        super(TBNRV0d4_qdq_conv4norelu_export, self).__init__(
            addback_ratio=addback_ratio,
            skip_en=skip_en,
            quant=quant,
            bits=bits,
            clip_val=clip_val,
            conv4_relu_upto=conv4_relu_upto,
            output_relu=output_relu)

    def forward(self, x_cur, hidden, ratio):
        scale_a = (np.round((1 / 65535) * 65535) / 65535).astype('float32')
        scale_c = (np.round((1 / 255) * 65535) / 65535).astype('float32')
        ratio_b = ratio * scale_c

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

        ratio_b = torch.floor((ratio_b / scale_a) + 0.5 - 32768)
        ratio_b = torch.clamp(ratio_b, -32768, 32767)
        ratio_b = (ratio_b + 32768) * scale_a

        out = out * ratio_b
        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur
        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        if self.output_relu:
            out = self.act(out)
        out = out * 4095
        return out, hidden_cur
