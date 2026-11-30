import torch
import torch.nn as nn
import torch.nn.functional as F
from ..arch_util import default_init_weights
from utils.registry import ARCH_REGISTRY
import cv2
import numpy as np
from archs.arch_util import qdq

class HotPixelFix(nn.Module):
    def __init__(self, channels=4, center_thr=0.98, neighbor_thr=0.2):
        super(HotPixelFix, self).__init__()
        self.center_thr = center_thr
        self.neighbor_thr = neighbor_thr
        kernel = torch.zeros(channels, channels, 3, 3, dtype=torch.float32)
        for i in range(channels):
            kernel[i, i, :, :] = 1.0 / 8.0
            kernel[i, i, 1, 1] = 0.0
        self.register_buffer('neighbor_kernel', kernel, persistent=False)

    def forward(self, x):
        neighbor_kernel = self.neighbor_kernel.to(dtype=x.dtype, device=x.device)
        neighbor_avg = F.conv2d(x, neighbor_kernel, padding=1)
        bad_pixel = (x >= self.center_thr) & (neighbor_avg < self.neighbor_thr)
        return torch.where(bad_pixel, neighbor_avg, x)

class HotPixelFixNPU(nn.Module):
    """NPU-friendly hot-pixel suppressor using Conv/elementwise/ReLU ops.

    It approximates the hard rule by suppressing pixels whose same-channel
    center value is much larger than the 8-neighbor average:
        y = ReLU(x - gain * ReLU(x - neighbor_avg - gap_thr))
    """
    def __init__(self, channels=4, gap_thr=0.6, correction_gain=3.0, trainable=False):
        super(HotPixelFixNPU, self).__init__()
        self.detect = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.out_act = nn.ReLU(inplace=True)
        self.correction_gain = float(correction_gain)

        detect_kernel = torch.zeros(channels, channels, 3, 3, dtype=torch.float32)
        detect_bias = torch.full((channels,), -float(gap_thr), dtype=torch.float32)
        for i in range(channels):
            detect_kernel[i, i, 1, 1] = 1.0
            detect_kernel[i, i, :, :] -= 1.0 / 8.0
            detect_kernel[i, i, 1, 1] = 1.0

        with torch.no_grad():
            self.detect.weight.copy_(detect_kernel)
            self.detect.bias.copy_(detect_bias)

        for param in self.parameters():
            param.requires_grad = trainable

    def forward(self, x):
        correction = self.act(self.detect(x))
        return self.out_act(x - self.correction_gain * correction)

class EdgePixelReplace(nn.Module):
    """Replace the output border with the nearest valid inner pixels."""
    def __init__(self, border=1):
        super(EdgePixelReplace, self).__init__()
        self.border = border

    def forward(self, x):
        if self.border <= 0:
            return x
        center = x[:, :, self.border:-self.border, self.border:-self.border]
        return F.pad(center, (self.border, self.border, self.border, self.border), mode='replicate')

class HotPixelFixNPUQDQ(HotPixelFixNPU):
    """HotPixelFixNPU with 16-bit QDQ at each internal tensor boundary."""
    def __init__(self, channels=4, gap_thr=0.6, correction_gain=3.0, trainable=False):
        super(HotPixelFixNPUQDQ, self).__init__(
            channels, gap_thr, correction_gain, trainable
        )
        self.register_buffer(
            'activation_scale', torch.tensor(1.0 / 65535.0, dtype=torch.float32),
            persistent=False
        )
        self.register_buffer(
            'activation_zero_point', torch.tensor(-32768, dtype=torch.int16),
            persistent=False
        )

    def qdq16(self, x):
        return qdq(
            x, self.activation_scale, self.activation_zero_point,
            bits=16, signed=True
        )

    def forward(self, x):
        x = self.qdq16(x)
        correction = self.qdq16(self.detect(x))
        correction = self.qdq16(self.act(correction))
        out = self.qdq16(x - self.correction_gain * correction)
        return self.qdq16(self.out_act(out))

class EdgePixelReplaceQDQ(EdgePixelReplace):
    """EdgePixelReplace with 16-bit QDQ around Slice and Pad."""
    def __init__(self, border=1):
        super(EdgePixelReplaceQDQ, self).__init__(border)
        self.register_buffer(
            'activation_scale', torch.tensor(1.0 / 65535.0, dtype=torch.float32),
            persistent=False
        )
        self.register_buffer(
            'activation_zero_point', torch.tensor(-32768, dtype=torch.int16),
            persistent=False
        )

    def qdq16(self, x):
        return qdq(
            x, self.activation_scale, self.activation_zero_point,
            bits=16, signed=True
        )

    def forward(self, x):
        x = self.qdq16(x)
        if self.border <= 0:
            return x
        center = x[:, :, self.border:-self.border, self.border:-self.border]
        center = self.qdq16(center)
        out = F.pad(
            center,
            (self.border, self.border, self.border, self.border),
            mode='replicate'
        )
        return self.qdq16(out)
# class single_conv(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super(single_conv, self).__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(in_ch, out_ch, 3, padding=1),
#             nn.ReLU(inplace=True)
#         )
#         default_init_weights([self.conv], 0.25)
#     def forward(self, x):
#         return self.conv(x)

# class single_conv_rep(nn.Module):
#     def __init__(self, in_ch, out_ch, kernel=3, padding=1, groups=1, stride=1, quant=0):
#         super(single_conv_rep, self).__init__()
#         self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride,padding=padding, groups=groups)
#         self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, groups=groups)
#         self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, groups=groups)
#         self.act = nn.ReLU(inplace=True)
#         default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)
#     def forward(self, x):
#         a = self.conv_a(x)
#         if 1:
#             b = self.conv_b(x)
#             c = self.conv_c(x)
#             return self.act(a + b + c)
#         else:
#             return self.act(a)

class act_quant(nn.Module):
    def __init__(self, bits=16, clip_val=1.0):
        super(act_quant, self).__init__()
        self.bits = (2 ** bits) - 1
        self.clip_val = clip_val
    def forward(self, x):
        y = x * self.bits / self.clip_val

        y = torch.clamp(y, 0, self.bits)

        y = torch.floor(y + 0.5)

        y = y * self.clip_val / self.bits
        return y

class f_shape(nn.Module):
    def __init__(self, type=0):
        super(f_shape, self).__init__()
        self.type = type
        if self.type == 0:
            self.convf1 = nn.Conv2d(16, 8, 1, 1)
            self.convf2 = nn.Conv2d(8, 4, 1, 1)
            for k, v in self.named_parameters():
                if 'convf1' in k:
                    # self.upT._parameters['weight'].data.fill_(0)
                    v.data.fill_(0)
                    if 'weight' in k:
                        v.data[0, 0] = 2 ** 24
                        v.data[0, 1] = 2 ** 16
                        v.data[1, 2] = 2 ** 8
                        v.data[1, 3] = 1
                        v.data[2, 4] = 2 ** 24
                        v.data[2, 5] = 2 ** 16
                        v.data[3, 6] = 2 ** 8
                        v.data[3, 7] = 1
                        v.data[4, 8] = 2 ** 24
                        v.data[4, 9] = 2 ** 16
                        v.data[5, 10] = 2 ** 8
                        v.data[5, 11] = 1
                        v.data[6, 12] = 2 ** 24
                        v.data[6, 13] = 2 ** 16
                        v.data[7, 14] = 2 ** 8
                        v.data[7, 15] = 1
                    v.requires_grad = False
                if 'convf2' in k:
                    v.data.fill_(0)
                    if 'weight' in k:
                        v.data[0, 0] = 1
                        v.data[0, 1] = 1
                        v.data[1, 2] = 1
                        v.data[1, 3] = 1
                        v.data[2, 4] = 1
                        v.data[2, 5] = 1
                        v.data[3, 6] = 1
                        v.data[3, 7] = 1

    def forward(self, x):
        if self.type == 0: #16->4
            y = self.convf1(x)
            z = self.convf2(y)
        else: #4->16
            y = x
        return y

class single_conv_rep(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=0, bits=8, clip_val=0.25,
                 padding_mode='zeros'):
        super(single_conv_rep, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, padding_mode=padding_mode)
        self.quant = quant
        if self.quant == 0:
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = act_quant(bits, clip_val)
        default_init_weights([self.conv_a], 0.25)
    def forward(self, x):
        a = self.conv_a(x)
        b = self.act(a)

        return b

class single_conv_rep_res(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=0, bits=8, clip_val=0.25):
        super(single_conv_rep_res, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.quant = quant
        if self.quant == 0:
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = act_quant(bits, clip_val)
        default_init_weights([self.conv_a], 0.25)
    def forward(self, x):
        a = self.conv_a(x)
        b = self.act(a)+x

        return b

class single_conv_rep_res1(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=0, bits=8, clip_val=0.25):
        super(single_conv_rep_res1, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.quant = quant
        if self.quant == 0:
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = act_quant(bits, clip_val)
        default_init_weights([self.conv_a], 0.25)
    def forward(self, x):
        a = self.conv_a(x)
        a = a + x
        b = self.act(a)

        return b

class single_conv_rep_qdq(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1, bits=8, clip_val=0.25,
                 padding_mode='zeros'):
        super(single_conv_rep_qdq, self).__init__()
        self.conv_a = nn.Conv2d(
            in_ch, out_ch, kernel, stride=stride,
            padding=padding, padding_mode=padding_mode)
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val

        self.bits = 2 ** bits - 1

        self.scale = (np.round((self.clip_val / self.bits)*65535)/65535).astype('float32')

        self.clip_bits = 2 ** (bits - 1)

        self.quant_en = quant

        default_init_weights([self.conv_a], 0.25)
    def forward(self, x):

        a = self.conv_a(x)
        if self.quant_en:
            a = torch.floor((a / self.scale) + 0.5 - self.clip_bits)
            a = torch.clamp(a, -self.clip_bits, self.clip_bits-1)
            a = (a + self.clip_bits) * self.scale

            b = self.act(a)

            b = torch.floor((b / self.scale) + 0.5 - self.clip_bits)
            b = torch.clamp(b, -self.clip_bits, self.clip_bits-1)
            b = (b + self.clip_bits) * self.scale
        else:
            b = self.act(a)

        return b

class single_conv_rep_res_qdq(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1, bits=8, clip_val=0.25):
        super(single_conv_rep_res_qdq, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val

        self.bits = 2 ** bits - 1

        self.scale = (np.round((self.clip_val / self.bits)*65535)/65535).astype('float32')

        self.clip_bits = 2 ** (bits - 1)

        self.quant_en = quant

        default_init_weights([self.conv_a], 0.25)
    def forward(self, x):

        a = self.conv_a(x)
        if self.quant_en:
            a = torch.floor((a / self.scale) + 0.5 - self.clip_bits)
            a = torch.clamp(a, -self.clip_bits, self.clip_bits-1)
            a = (a + self.clip_bits) * self.scale

            b = self.act(a)

            b = torch.floor((b / self.scale) + 0.5 - self.clip_bits)
            b = torch.clamp(b, -self.clip_bits, self.clip_bits-1)
            b = (b + self.clip_bits) * self.scale
            
            b = b+x
            b = torch.floor((b / self.scale) + 0.5 - self.clip_bits)
            b = torch.clamp(b, -self.clip_bits, self.clip_bits-1)
            b = (b + self.clip_bits) * self.scale
            
        else:
            b = self.act(a)

        return b

class single_conv_rep_res1_qdq(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1, bits=8, clip_val=0.25):
        super(single_conv_rep_res1_qdq, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val

        self.bits = 2 ** bits - 1

        self.scale = (np.round((self.clip_val / self.bits)*65535)/65535).astype('float32')

        self.clip_bits = 2 ** (bits - 1)

        self.quant_en = quant

        default_init_weights([self.conv_a], 0.25)
    def forward(self, x):

        a = self.conv_a(x)
        if self.quant_en:
            a = torch.floor((a / self.scale) + 0.5 - self.clip_bits)
            a = torch.clamp(a, -self.clip_bits, self.clip_bits-1)
            a = (a + self.clip_bits) * self.scale

            a = a + x
            a = torch.floor((a / self.scale) + 0.5 - self.clip_bits)
            a = torch.clamp(a, -self.clip_bits, self.clip_bits-1)
            a = (a + self.clip_bits) * self.scale

            b = self.act(a)

            b = torch.floor((b / self.scale) + 0.5 - self.clip_bits)
            b = torch.clamp(b, -self.clip_bits, self.clip_bits-1)
            b = (b + self.clip_bits) * self.scale
            
        else:
            b = self.act(a)

        return b   

class single_conv_rep_res_qdq_fuse(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1,bits=8, clip_val=0.25):
        super(single_conv_rep_res_qdq_fuse, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val
        self.bits = bits

        levels = (2 ** bits) - 1
        self.scale = (np.round((self.clip_val / levels)*65535)/65535).astype('float32')

        self.zero_point = -2 ** (bits - 1)

        self.quant_en = quant

        default_init_weights([self.conv_a], 0.25)
    def forward(self, x):

        a = self.conv_a(x)

        if self.quant_en:
            a = qdq(a, self.scale, self.zero_point, bits=self.bits, signed=True)
            b = self.act(a)+x
            b = qdq(b, self.scale, self.zero_point, bits=self.bits, signed=True)
        else:
            b = self.act(a)

        return b

class single_conv_rep_qdq_fuse(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1,bits=8, clip_val=0.25):
        super(single_conv_rep_qdq_fuse, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding)
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val
        self.bits = bits

        levels = (2 ** bits) - 1
        self.scale = (np.round((self.clip_val / levels)*65535)/65535).astype('float32')

        self.zero_point = -2 ** (bits - 1)

        self.quant_en = quant

        default_init_weights([self.conv_a], 0.25)
    def forward(self, x):

        a = self.conv_a(x)

        if self.quant_en:
            a = qdq(a, self.scale, self.zero_point, bits=self.bits, signed=True)
            b = self.act(a)
            b = qdq(b, self.scale, self.zero_point, bits=self.bits, signed=True)
        else:
            b = self.act(a)

        return b

class single_conv_rep_qdq_fuse_reppad(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, quant=1, bits=8, clip_val=0.25,
                 padding_mode='replicate'):
        super(single_conv_rep_qdq_fuse_reppad, self).__init__()
        self.conv_a = nn.Conv2d(
            in_ch, out_ch, kernel, stride=stride,
            padding=padding, padding_mode=padding_mode)
        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val
        self.bits = bits

        levels = (2 ** bits) - 1
        self.scale = (np.round((self.clip_val / levels)*65535)/65535).astype('float32')

        self.zero_point = -2 ** (bits - 1)

        self.quant_en = quant

        default_init_weights([self.conv_a], 0.25)

    def forward(self, x):
        a = self.conv_a(x)

        if self.quant_en:
            a = qdq(a, self.scale, self.zero_point, bits=self.bits, signed=True)
            b = self.act(a)
            b = qdq(b, self.scale, self.zero_point, bits=self.bits, signed=True)
        else:
            b = self.act(a)

        return b

class up(nn.Module):
    def __init__(self, in_ch, out_ch, groups=1, quant=0, bits=8, clip_val=0.25):
        super(up, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, groups=groups)
        self.quant = quant
        if self.quant == 0:
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = act_quant(bits, clip_val)
        # self.act = nn.ReLU(inplace=True)
        default_init_weights([self.up], 0.25)
    def forward(self, x):
        y = self.up(x)
        y = self.act(y)

        # input is CHW
        # diffY = x1.size()[2]
        # diffX = x1.size()[3]

        # x1 = F.pad(x1, (diffX // 2, diffX - diffX//2,
        #                 diffY // 2, diffY - diffY//2))

        return y

class upsample_qdq_fuse(nn.Module):
    def __init__(self, scale_factor=2, mode='bilinear', scale=1/256, bits=8):
        super(upsample_qdq_fuse, self).__init__()
        self.up = nn.Upsample(scale_factor=scale_factor, mode=mode, align_corners=False)
        self.scale = scale
        self.bits = bits

    def forward(self, x):
        x = qdq(x, self.scale, 0, bits=self.bits, signed=True)
        x = self.up(x)
        x = qdq(x, self.scale, 0, bits=self.bits, signed=True)

        return x

class up_qdq(nn.Module):
    def __init__(self, in_ch, out_ch, groups=1, quant=0, bits=8, clip_val=0.25):
        super(up_qdq, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, groups=groups)

        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val

        self.bits = 2 ** bits - 1

        self.scale = (np.round((self.clip_val / self.bits)*65535)/65535).astype('float32')

        self.clip_bits = 2 ** (bits - 1)

        self.zero_point = - self.clip_bits
        # self.act = nn.ReLU(inplace=True)
        default_init_weights([self.up], 0.25)
    def forward(self, x):
        a = self.up(x)

        # b = qdq(a, self.scale, self.zero_point, bits=self.bits, signed=True)
        a = torch.floor((a / self.scale) + 0.5 - self.clip_bits)
        a = torch.clamp(a, -self.clip_bits, self.clip_bits-1)
        b = (a + self.clip_bits) * self.scale

        b = self.act(b)

        # b = qdq(b, self.scale, self.zero_point, bits=self.bits, signed=True)
        b = torch.floor((b / self.scale) + 0.5 - self.clip_bits)
        b = torch.clamp(b, -self.clip_bits, self.clip_bits-1)
        b = (b + self.clip_bits) * self.scale

            # input is CHW
            # diffY = x1.size()[2]
            # diffX = x1.size()[3]

            # x1 = F.pad(x1, (diffX // 2, diffX - diffX//2,
            #                 diffY // 2, diffY - diffY//2))

        return b

class up_qdq_fuse(nn.Module):
    def __init__(self, in_ch, out_ch, groups=1, quant=0, bits=8, clip_val=0.25):
        super(up_qdq_fuse, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, groups=groups)

        self.act = nn.ReLU(inplace=True)

        self.clip_val = clip_val

        self.bits = bits
        levels = (2 ** bits) - 1

        self.scale = (np.round((self.clip_val / levels)*65535)/65535).astype('float32')

        self.clip_bits = 2 ** (bits - 1)

        self.zero_point = - self.clip_bits
        # self.act = nn.ReLU(inplace=True)
        default_init_weights([self.up], 0.25)
    def forward(self, x):
        a = self.up(x)

        b = qdq(a, self.scale, self.zero_point, bits=self.bits, signed=True)
        # a = torch.floor((a / self.scale) + 0.5 - self.clip_bits)
        # a = torch.clamp(a, -self.clip_bits, self.clip_bits-1)
        # b = (a + self.clip_bits) * self.scale

        b = self.act(b)

        b = qdq(b, self.scale, self.zero_point, bits=self.bits, signed=True)
        # b = torch.floor((b / self.scale) + 0.5 - self.clip_bits)
        # b = torch.clamp(b, -self.clip_bits, self.clip_bits-1)
        # b = (b + self.clip_bits) * self.scale

            # input is CHW
            # diffY = x1.size()[2]
            # diffX = x1.size()[3]

            # x1 = F.pad(x1, (diffX // 2, diffX - diffX//2,
            #                 diffY // 2, diffY - diffY//2))

        return b

class up_qdq_wocat(nn.Module):
    def __init__(self, in_ch, out_ch, groups=1):
        super(up_qdq_wocat, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, groups=groups)

        default_init_weights([self.up], 0.25)
    def forward(self, x):
        a = self.up(x)

        return a

class upconv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(upconv, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)

        # self.act = nn.ReLU(inplace=True)
        default_init_weights([self.up], 0.25)
    def forward(self, x):
        a = self.up(x)
        return a

class outconv(nn.Module):
    def __init__(self, in_ch, out_ch, padding=1, padding_mode='zeros'):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, 1, padding=padding, padding_mode=padding_mode)
        default_init_weights([self.conv], 0.25)
    def forward(self, x):
        x = self.conv(x)
        return x

