import torch
import torch.nn as nn
import torch.nn.functional as F
from .arch_util import default_init_weights
from utils.registry import ARCH_REGISTRY
import cv2
import numpy as np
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
#     def __init__(self, in_ch, out_ch, kernel=3, padding=1, quant=0):
#         super(single_conv_rep, self).__init__()
#         self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, padding=padding)
#         self.quant = quant
#         if self.quant == 0:
#             self.act = nn.ReLU(inplace=True)
#         default_init_weights([self.conv_a], 0.25)
#     def forward(self, x):
#         a = self.conv_a(x)
#         if self.quant == 0:
#             return self.act(a)
#         else:
#             return torch.clamp(a, 0, 0.25)

class single_conv_rep(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, groups=1, stride=1, quant=0):
        super(single_conv_rep, self).__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride=stride,padding=padding, groups=groups)
        self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, groups=groups)
        self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, groups=groups)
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

class single_conv_rep_up(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3):
        super(single_conv_rep_up, self).__init__()
        self.conv_a = nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=2)
        self.conv_b = nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=2)
        self.conv_c = nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=2)
        self.act = nn.ReLU(inplace=True)
        default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)
    def forward(self, x):
        a = self.conv_a(x)
        if 1:
            b = self.conv_b(x)
            c = self.conv_c(x)
            x1 = a + b + c
        else:
            x1 = a

        y = self.act(x1)

        diffY = x.size()[2]*2 - y.size()[2]
        diffX = x.size()[3]*2 - y.size()[3]

        if diffX >= 0:
            y = F.pad(y, (diffX // 2, diffX - diffX//2,
                          0, 0))
        else:
            y = y[:,:, :-1]
            
        if diffY >= 0:
            y = F.pad(y, (0, 0,
                          diffY // 2, diffY - diffY//2))
        else:
            y = y[:, :, :, :-1]

        return y
        

class outconv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        default_init_weights([self.conv], 0.25)
    def forward(self, x):
        x = self.conv(x)
        return x
    

@ARCH_REGISTRY.register()
class TBNRV2bsnqSFNetREP(nn.Module):
    def __init__(self, addback_ratio=0):
        super(TBNRV2bsnqSFNetREP, self).__init__()

        self.inc = nn.Sequential(
            single_conv_rep(8, 16)
        )
            

        self.down1 = nn.AvgPool2d(2)
        self.conv1 = nn.Sequential(
            single_conv_rep(16, 28),
            single_conv_rep(28, 28)
        )

        self.down2 = nn.AvgPool2d(2)
        self.conv2 = nn.Sequential(
            single_conv_rep(28, 52),
            single_conv_rep(52, 52),
            single_conv_rep(52, 52),
            # single_conv_rep(128, 64)
            single_conv_rep(52, 28)
        )

        
        self.conv3 = nn.Sequential(
            single_conv_rep(56, 28, 1, 0),
            # single_conv_rep(64, 64),
            single_conv_rep(28, 16)
        )

        
        self.conv4 = nn.Sequential(
            single_conv_rep(32, 16, 1, 0)
        )

        self.outc = outconv(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        
        #Gaussian Filter layer
        num_out_ch = 4
        self.gauss_filter = nn.Conv2d(num_out_ch, num_out_ch, 5, 1, 2, groups=num_out_ch)
        kernel = cv2.getGaussianKernel(5, 0)
        kernel = kernel*np.transpose(kernel)
        kernel_tensor = torch.from_numpy(np.expand_dims(np.expand_dims(kernel, 0),0).repeat(4, axis=0).astype(np.float32))
        self.gauss_filter.weight = nn.Parameter(kernel_tensor)
        bias_arr = np.array([0, 0, 0, 0], dtype=np.float32)
        bias_tensor = torch.from_numpy(bias_arr)
        self.gauss_filter.bias = nn.Parameter(bias_tensor)
    def forward(self, x_cur, x_pre, mode):
        if mode == 1:
            x = torch.cat((x_cur, x_pre), 1)
            inx = self.inc(x)

            down1 = self.down1(inx)
            conv1 = self.conv1(down1)

            down2 = self.down2(conv1)
            conv2 = self.conv2(down2)

            up1 = torch.cat((self.up(conv2), conv1),1)
            conv3 = self.conv3(up1)

            up2 = torch.cat((self.up(conv3), inx),1)
            conv4 = self.conv4(up2)

            out = self.outc(conv4)
            x_out2 = self.act(out + x_cur)
            NL_x_out2 = (x_out2*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x_out2)
            x_hf = NL_x_out2 - x_lf
        elif mode == 0:
            x = x_cur
            NL_x = (x*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x)
            x_hf = NL_x - x_lf
            x_out2 = x

        return x_out2, x_hf, x_lf

    def forward_dumy_single_input(self, x):
        inx = self.inc(x)

        down1 = self.down1(inx)
        conv1 = self.conv1(down1)

        down2 = self.down2(conv1)
        conv2 = self.conv2(down2)

        up1 = torch.cat((self.up(conv2), conv1),1)
        conv3 = self.conv3(up1)

        up2 = torch.cat((self.up(conv3), inx),1)
        conv4 = self.conv4(up2)

        out = self.outc(conv4)

        return out
    

@ARCH_REGISTRY.register()
class TBNRV2bsnq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0):
        super(TBNRV2bsnq, self).__init__()

        self.inc = nn.Sequential(
            single_conv_rep(8, 16, quant=0)
        )

        self.down1 = nn.AvgPool2d(2)
        self.conv1 = nn.Sequential(
            single_conv_rep(16, 28, quant=quant),
            single_conv_rep(28, 28, quant=quant)
        )

        self.down2 = nn.AvgPool2d(2)
        self.conv2 = nn.Sequential(
            single_conv_rep(28, 52, quant=quant),
            single_conv_rep(52, 52, quant=quant),
            single_conv_rep(52, 52, quant=quant),
            single_conv_rep(52, 28, quant=quant)
        )

        
        self.conv3 = nn.Sequential(
            single_conv_rep(56, 28, 1, 0, quant=quant),
            # single_conv_rep(28, 28),
            single_conv_rep(28, 16, quant=quant)
        )

        
        self.conv4 = nn.Sequential(
            single_conv_rep(32, 16, 1, 0, quant=0)
        )

        self.outc = outconv(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.conut = 0
        # self.mask = None
    def forward(self, x_cur, x_pre):
        x = torch.cat((x_cur, x_pre), 1)
        inx = self.inc(x)
        
        down1 = self.down1(inx)
        conv1 = self.conv1(down1)
        down2 = self.down2(conv1)
        conv2 = self.conv2(down2)
        
            
        up1 = torch.cat((self.up(conv2), conv1),1)
        conv3 = self.conv3(up1)

        up2 = torch.cat((self.up(conv3), inx),1)
        conv4 = self.conv4(up2)
        out = self.outc(conv4)
        # self.conut += 1
        if self.skip_en:
            return self.act(out * (1-self.addback_ratio) + x_cur)
        else:
            return self.act(out) * (1-self.addback_ratio) + x_cur*self.addback_ratio
    
