from .common import *

@ARCH_REGISTRY.register()
class TBNRV2(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV2, self).__init__()

        self.inc = single_conv_rep(8, 32)

        self.down1 = nn.AvgPool2d(2)
        self.conv1 = nn.Sequential(
            single_conv_rep(32, 64),
            single_conv_rep(64, 64)
        )

        self.down2 = nn.AvgPool2d(2)
        self.conv2 = nn.Sequential(
            single_conv_rep(64, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(64, 24)
        )

        self.outc = outconv(24, 4)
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

@ARCH_REGISTRY.register()
class TBNRV2b(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1):
        super(TBNRV2b, self).__init__()

        self.inc = single_conv_rep(8, 32)

        # self.down1 = nn.AvgPool2d(2)
        self.conv1 = nn.Sequential(
            single_conv_rep(32, 64, stride=2),
            # single_conv_rep(64, 64)
        )

        # self.down2 = nn.AvgPool2d(2)
        self.conv2 = nn.Sequential(
            single_conv_rep(64, 128, stride=2),
            single_conv_rep(128, 128),
            single_conv_rep(128, 128),
            single_conv_rep(128, 64)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0),
            single_conv_rep(64, 64),
            single_conv_rep(64, 32)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(64, 24, 1, 0)
        )

        self.outc = outconv(24, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.conut = 0
        # self.mask = None
    def forward(self, x_cur, x_pre):

        x = torch.cat((x_cur, x_pre), 1)

        inx = self.inc(x)

        # down1 = self.down1(inx)
        conv1 = self.conv1(inx)
        # down2 = self.down2(conv1)
        conv2 = self.conv2(conv1)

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

@ARCH_REGISTRY.register()
class TBNRV2bsSFNetREP(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16):
        super(TBNRV2bsSFNetREP, self).__init__()

        self.inc = nn.Sequential(
            single_conv_rep(8, 16)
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
            single_conv_rep(28, 16, quant=quant)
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
class TBNRV2bs(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=0.25):
        super(TBNRV2bs, self).__init__()

        self.inc = nn.Sequential(
            single_conv_rep(8, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        self.down1 = nn.AvgPool2d(2)
        self.conv1 = nn.Sequential(
            single_conv_rep(16, 28, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(28, 28, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.down2 = nn.AvgPool2d(2)
        self.conv2 = nn.Sequential(
            single_conv_rep(28, 52, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(52, 52, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(52, 52, quant=quant, bits=bits, clip_val=clip_val),
            # single_conv_rep(128, 64)
            single_conv_rep(52, 28, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(56, 28, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            # single_conv_rep(64, 64),
            single_conv_rep(28, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(32, 16, 1, 0, quant=quant, bits=bits, clip_val=1.0)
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

        out = self.act(out * (1-self.addback_ratio) + x_cur)
        # out1 = out * 65535

        return out #

@ARCH_REGISTRY.register()
class TBNRV2bs_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1.0):
        super(TBNRV2bs_qdq, self).__init__()

        self.inc = nn.Sequential(
            single_conv_rep_qdq(8, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        self.down1 = nn.AvgPool2d(2)
        self.conv1 = nn.Sequential(
            single_conv_rep_qdq(16, 28, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(28, 28, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.down2 = nn.AvgPool2d(2)
        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(28, 52, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(52, 52, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(52, 52, quant=quant, bits=bits, clip_val=clip_val),
            # single_conv_rep(128, 64)
            single_conv_rep_qdq(52, 28, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(56, 28, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            # single_conv_rep(64, 64),
            single_conv_rep_qdq(28, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(32, 16, 1, 0, quant=quant, bits=bits, clip_val=1.0)
        )

        self.outc = outconv(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        # self.conut = 0
        # self.mask = None
    def forward(self, x_cur, x_pre):

        x_cur = torch.floor((x_cur / (1/65535)) - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * (1/65535)

        x_pre = torch.floor((x_pre / (1/65535)) - 32768)
        x_pre = torch.clamp(x_pre, -32768, 32767)
        x_pre = (x_pre + 32768) * (1/65535)

        x = torch.cat((x_cur, x_pre), 1)

        x = torch.floor((x / (1/65535)) - 32768)
        x = torch.clamp(x, -32768, 32767)
        x = (x + 32768) * (1/65535)

        inx = self.inc(x)

        down1 = self.down1(inx)

        down1 = torch.floor((down1 / (0.25/65535)) - 32768)
        down1 = torch.clamp(down1, -32768, 32767)
        down1 = (down1 + 32768) * (0.25/65535)

        conv1 = self.conv1(down1)

        down2 = self.down2(conv1)

        down2 = torch.floor((down2 / (0.25/65535)) - 32768)
        down2 = torch.clamp(down2, -32768, 32767)
        down2 = (down2 + 32768) * (0.25/65535)

        conv2 = self.conv2(down2)

        up1 = self.up(conv2)
        up1 = torch.floor((up1 / (0.25/65535)) - 32768)
        up1 = torch.clamp(up1, -32768, 32767)
        up1 = (up1 + 32768) * (0.25/65535)

        up1 = torch.cat((up1, conv1),1)

        up1 = torch.floor((up1 / (0.25/65535)) - 32768)
        up1 = torch.clamp(up1, -32768, 32767)
        up1 = (up1 + 32768) * (0.25/65535)

        conv3 = self.conv3(up1)

        up2 = self.up(conv3)
        up2 = torch.floor((up2 / (1/65535)) - 32768)
        up2 = torch.clamp(up2, -32768, 32767)
        up2 = (up2 + 32768) * (1/65535)

        up2 = torch.cat((up2, inx),1)

        up2 = torch.floor((up2 / (1/65535)) - 32768)
        up2 = torch.clamp(up2, -32768, 32767)
        up2 = (up2 + 32768) * (1/65535)

        conv4 = self.conv4(up2)

        out = self.outc(conv4)

        out = torch.floor((out / (1/65535)) - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * (1/65535)

        out = self.act(out * (1-self.addback_ratio) + x_cur)

        out = torch.floor((out / (1/65535)) - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * (1/65535)

        out1 = out * 65535

        return out, out1

@ARCH_REGISTRY.register()
class TBNRV2j(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV2j, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(16, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(16, 16, quant=quant, bits=16, clip_val=1.0)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.up = nn.PixelShuffle(2)
        self.down = nn.AvgPool2d(2)
        self.up = nn.ConvTranspose2d(64, 16, 2, stride=2)
        # self.down = nn.Conv2d(16, 16, 2, stride=2)
        for k, v in self.named_parameters():
            if 'up' in k:
                # self.upT._parameters['weight'].data.fill_(0)
                v.data.fill_(0)
                if 'weight' in k:
                    for i in range(16):
                        v.data[i*4, i, 0, 0] = 1
                        v.data[i*4+1, i, 0, 1] = 1
                        v.data[i*4+2, i, 1, 0] = 1
                        v.data[i*4+3, i, 1, 1] = 1
                # v.requires_grad = False
            # if 'down' in k:
            #     v.data.fill_(0)
            #     if 'weight' in k:
            #         for i in range(16):
            #             v.data[i, i, 0, 0] = 0.25
            #             v.data[i, i, 0, 1] = 0.25
            #             v.data[i, i, 1, 0] = 0.25
            #             v.data[i, i, 1, 1] = 0.25
            #     v.requires_grad = False

        if quant == 0:
            self.downact2 = nn.ReLU(inplace=True)
            self.downact3 = nn.ReLU(inplace=True)
        else:
            self.downact2 = act_quant(bits=bits, clip_val=clip_val)
            self.downact3 = act_quant(bits=bits, clip_val=clip_val)

        # self.conut = 0
        # self.mask = None
    def forward(self, x_cur, hidden0, hidden1):

        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        d1_c = self.dconv1_c(d0_c)

        up1 = self.conv2(torch.cat((d1_c, hidden1),1))
        up1 = self.up(up1)

        hidden1_cur = self.downact2(self.down(up1))

        up0 = self.up(self.conv3(torch.cat((d0_c, up1, hidden0),1)))
        hidden0_cur = self.downact3(self.down(up0))

        conv4 = self.conv4(torch.cat((x_c, up0),1))

        out = self.outc(conv4)

        # self.conut += 1
        # return self.act(out * addback_ratio + x_cur), hidden0_cur, hidden1_cur
        if self.skip_en:
            return self.act(out * (1-self.addback_ratio) + x_cur), hidden0_cur, hidden1_cur
        else:
            return self.act(out) * (1-self.addback_ratio) + x_cur*self.addback_ratio, hidden0_cur, hidden1_cur

    def forward_dumy_single_input(self, x_cur, hidden0, hidden1):
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        d1_c = self.dconv1_c(d0_c)

        up1 = self.conv2(torch.cat((d1_c, hidden1),1))
        up1 = self.up(up1)

        hidden1_cur = self.downact2(self.down(up1))

        up0 = self.up(self.conv3(torch.cat((d0_c, up1, hidden0),1)))
        hidden0_cur = self.downact3(self.down(up0))

        conv4 = self.conv4(torch.cat((x_c, up0),1))

        out = self.outc(conv4)

        return out

@ARCH_REGISTRY.register()
class TBNRV2j_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV2j_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(16, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 32, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, quant=quant, bits=16, clip_val=1.0)
        )

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        self.upT = nn.ConvTranspose2d(16, 16, 2, stride=2)
        self.downC = nn.Conv2d(16, 16, 2, stride=2)
        for k, v in self.named_parameters():
            # if 'upT' in k:
            #     # self.upT._parameters['weight'].data.fill_(0)
            #     v.data.fill_(0)
            #     if 'weight' in k:
            #         for i in range(16):
            #             v.data[i*4, i, 0, 0] = 1
            #             v.data[i*4+1, i, 0, 1] = 1
            #             v.data[i*4+2, i, 1, 0] = 1
            #             v.data[i*4+3, i, 1, 1] = 1
            #     v.requires_grad = False
            if 'downC' in k:
                v.data.fill_(0)
                if 'weight' in k:
                    for i in range(16):
                        v.data[i, i, 0, 0] = 0.25
                        v.data[i, i, 0, 1] = 0.25
                        v.data[i, i, 1, 0] = 0.25
                        v.data[i, i, 1, 1] = 0.25
                v.requires_grad = False

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden0, hidden1, addback_ratio):

        x_cur = torch.floor((x_cur / (1/65535)) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * (1/65535)

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)
        d1_c = self.dconv1_c(d0_c)

        ## conv2  concat

        hidden1 = hidden1 * (0.25/255)
        d1_c = torch.cat((d1_c, hidden1),1)

        d1_c = torch.floor((d1_c / (0.25/255)) + 0.5 - 128)
        d1_c = torch.clamp(d1_c, -128, 127)
        d1_c = (d1_c + 128) * (0.25/255)

        up1 = self.upT(self.conv2(d1_c))

        up1 = torch.floor((up1 / (0.25/255)) + 0.5 - 128)
        up1 = torch.clamp(up1, -128, 127)
        up1 = (up1 + 128) * (0.25/255)

        hidden1_cur = self.downC(up1)
        hidden1_cur = hidden1_cur / (0.25/255)

        ## conv3  concat

        hidden0 = hidden0 * (0.25/255)

        hidden0 = torch.cat((up1, hidden0),1)

        hidden0 = torch.floor((hidden0 / (0.25/255)) + 0.5 - 128)
        hidden0 = torch.clamp(hidden0, -128, 127)
        hidden0 = (hidden0 + 128) * (0.25/255)

        d0_c = torch.cat((d0_c, hidden0),1)

        d0_c = torch.floor((d0_c / (0.25/255)) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * (0.25/255)

        up0 = self.upT(self.conv3(d0_c))

        up0 = torch.floor((up0 / (0.25/255)) + 0.5 - 128)
        up0 = torch.clamp(up0, -128, 127)
        up0 = (up0 + 128) * (0.25/255)

        hidden0_cur = self.downC(up0)
        hidden0_cur = hidden0_cur / (0.25/255)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / (1/65535)) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * (1/65535)

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        # out = self.outc(x_c)

        out = torch.floor((out / (1/65535)) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * (1/65535)

        addback_ratio = torch.floor((addback_ratio / (1/65535)) + 0.5 - 32768)
        addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        addback_ratio = (addback_ratio + 32768) * (1/65535)

        out = out * addback_ratio

        out = torch.floor((out / (1/65535)) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * (1/65535)

        out = out + x_cur

        out = torch.floor((out / (1/65535)) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * (1/65535)

        out = self.act(out)

        out = out * 65535

        return out, hidden0_cur, hidden1_cur

@ARCH_REGISTRY.register()
class TBNRV2p(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV2p, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 32, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.inf = nn.Upsample(scale_factor=2, mode='bilinear')
        # self.outf = nn.AvgPool2d(2)

        # self.fsqueeze = f_shape(type=0)
        # self.funsqueeze = f_shape(type=1)

    def forward(self, x_cur, hidden):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        d0_c = torch.cat((d0_c, hidden), 1)

        d1_c = self.dconv1_c(d0_c)

        d1_c = self.conv2(d1_c)
        up1 = self.up1(d1_c)

        d0_c = self.conv3(torch.cat((d0_c, up1),1))
        hidden_cur = d0_c
        up0 = self.up0(d0_c)

        conv4 = self.conv4(torch.cat((x_c, up0),1))

        out = self.outc(conv4)

        # return self.act(out * addback_ratio + x_cur), hidden0_cur, hidden1_cur
        if self.skip_en:
            return self.act(out * (1-self.addback_ratio) + x_cur), hidden_cur
        else:
            return self.act(out) * (1-self.addback_ratio) + x_cur*self.addback_ratio, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV2p_ds(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV2p_ds, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 32, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        self.inf = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.outf = nn.AvgPool2d(2)
        if quant == 0:
            self.downact = nn.ReLU(inplace=True)
        else:
            self.downact = act_quant(bits=bits, clip_val=clip_val)

    def forward(self, x_cur, hidden):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden = self.inf(hidden)
        d0_c = torch.cat((d0_c, hidden), 1)

        d1_c = self.dconv1_c(d0_c)

        d1_c = self.conv2(d1_c)
        up1 = self.up1(d1_c)

        d0_c = self.conv3(torch.cat((d0_c, up1),1))

        hidden_cur = self.outf(d0_c)
        hidden_cur = self.downact(hidden_cur)

        up0 = self.up0(d0_c)

        conv4 = self.conv4(torch.cat((x_c, up0),1))

        out = self.outc(conv4)

        # self.conut += 1
        # return self.act(out * addback_ratio + x_cur), hidden0_cur, hidden1_cur
        if self.skip_en:
            return self.act(out * (1-self.addback_ratio) + x_cur), hidden_cur
        else:
            return self.act(out) * (1-self.addback_ratio) + x_cur*self.addback_ratio, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV2p_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV2p_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 32, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden): #, addback_ratio):

        x_cur = torch.floor((x_cur / (1/65535)) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * (1/65535)

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * (0.25/255)

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / (0.25/255)) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * (0.25/255)

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / (0.25/255)) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * (0.25/255)

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / (0.25/255)

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / (1/65535)) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * (1/65535)

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / (1/65535)) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * (1/65535)

        # addback_ratio = torch.floor((addback_ratio / (1/65535)) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * (1/65535)

        out = out * 1.0

        out = torch.floor((out / (1/65535)) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * (1/65535)

        out = out + x_cur

        out = torch.floor((out / (1/65535)) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * (1/65535)

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3c(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3c, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 32, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

        for k, v in self.named_parameters():
            if 'conv4.0' not in k:
                v.requires_grad = False

    def forward(self, x_cur, hidden):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        d0_c = torch.cat((d0_c, hidden), 1)

        d1_c = self.dconv1_c(d0_c)

        d1_c = self.conv2(d1_c)
        up1 = self.up1(d1_c)

        d0_c = self.conv3(torch.cat((d0_c, up1),1))
        hidden_cur = d0_c
        up0 = self.up0(d0_c)

        conv4 = self.conv4(torch.cat((x_c, up0),1))

        out = self.outc(conv4)

        return self.act(out), hidden_cur

        # return self.act(out * addback_ratio + x_cur), hidden0_cur, hidden1_cur
        # if self.skip_en:
        #     return self.act(out * (1-self.addback_ratio) + x_cur), hidden_cur
        # else:
        #     return self.act(out) * (1-self.addback_ratio) + x_cur*self.addback_ratio, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3c_qdq(nn.Module):
    def __init__(self, quant=0, bits=16, clip_val=1):
        super(TBNRV3c_qdq, self).__init__()

        self.clip_val = clip_val

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 32, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, hidden): #, addback_ratio):

        x_cur = torch.floor((x_cur / (1/65535)) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * (1/65535)

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * (self.clip_val/255)

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / (self.clip_val/255)) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * (self.clip_val/255)

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / (self.clip_val/255)) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * (self.clip_val/255)

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / (self.clip_val/255)

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / (1/65535)) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * (1/65535)

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / (1/65535)) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * (1/65535)

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV2w(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV2w, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        out = self.act(out * (1 - self.addback_ratio) + x_cur)

        return out, hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV2w_qsf(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV2w_qsf, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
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
    def forward(self, x_cur, hidden0, mode):
        if mode == 1:
            x_c = self.inc_c(x_cur)

            d0_c = self.dconv0_c(x_c)

            cat_c = torch.cat((d0_c, hidden0),1)

            d1_c = self.dconv1_c(cat_c)

            up1 = self.up1(self.conv2(d1_c))

            hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
            up0 = self.up0(hidden0_cur)

            conv4 = self.conv4(torch.cat((x_c, up0),1))
            out = self.outc(conv4)

            out2 = self.act(out + x_cur)

            NL_x_out2 = (out2*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x_out2)
            x_hf = NL_x_out2 - x_lf
        elif mode == 0:
            x = x_cur
            NL_x = (x*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x)
            x_hf = NL_x - x_lf
            out2 = x_cur
            hidden0_cur = hidden0
        return out2, hidden0_cur, x_lf, x_hf

@ARCH_REGISTRY.register()
class TBNRV2w_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV2w_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     # scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # addback_ratio = (addback_ratio + 32768) * scale_a

    #     out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out# * 65535

    #     return out, hidden_cur

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV2w_bl(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV2w_bl, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):
        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3a_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3a_qdq, self).__init__()

        # self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(8, 8, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 4, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(8, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        # x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_cur)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_cur, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3d(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3d, self).__init__()

        # self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(8, 8, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 4, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(8, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        # x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_cur)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_cur, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3d_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3d_qdq, self).__init__()

        # self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(8, 8, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 4, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(8, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        # x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_cur)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_cur, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out

        return out, hidden_cur
    # def forward(self, x_cur, hidden, ratio): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     # x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_cur)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_cur, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # addback_ratio = (addback_ratio + 32768) * scale_a

    #     out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out * 65535

    #     return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3e_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3e_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 8, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 8, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(8, 8, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(8, 4, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(8, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3f_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3f_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 8, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(16, 24, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(24, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(32, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 8, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(8, 8, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3g(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3g, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 8, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 8, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(8, 8, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 8, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3g_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3g_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 8, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(24, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 8, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(8, 8, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 8, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out# * 65535

        return out, hidden_cur

# def forward(self, x_cur, hidden, ratio): #, addback_ratio):
#         scale_a = np.round((1/65535)*65535)/65535
#         scale_b = np.round((0.25/255)*65535)/65535
#         scale_c = np.round((1/255)*65535)/65535
#         ratio_b = ratio * scale_c
#         x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
#         x_cur = torch.clamp(x_cur, -32768, 32767)
#         x_cur = (x_cur + 32768) * scale_a

#         x_c = self.inc_c(x_cur)

#         d0_c = self.dconv0_c(x_c)

#         hidden_c = hidden * scale_b

#         d0_c = torch.cat((d0_c, hidden_c), 1)

#         d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
#         d0_c = torch.clamp(d0_c, -128, 127)
#         d0_c = (d0_c + 128) * scale_b

#         d1_c = self.dconv1_c(d0_c)
#         d1_c = self.conv2(d1_c)

#         up1 = self.up1(d1_c)

#         ## conv3  concat

#         d0_c = torch.cat((d0_c, up1),1)

#         d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
#         d0_c = torch.clamp(d0_c, -128, 127)
#         d0_c = (d0_c + 128) * scale_b

#         d0_c = self.conv3(d0_c)

#         hidden_cur = d0_c / scale_b

#         up0 = self.up0(d0_c)

#         x_c = torch.cat((x_c, up0),1)

#         x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
#         x_c = torch.clamp(x_c, -32768, 32767)
#         x_c = (x_c + 32768) * scale_a

#         conv4 = self.conv4(x_c)

#         out = self.outc(conv4)

#         out = torch.floor((out / scale_a) + 0.5 - 0)
#         out = torch.clamp(out, -32768, 32767)
#         out = (out + 0) * scale_a

#         # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
#         # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
#         # addback_ratio = (addback_ratio + 32768) * scale_a

#         out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

#         out = torch.floor((out / scale_a) + 0.5 - 0)
#         out = torch.clamp(out, -32768, 32767)
#         out = (out + 0) * scale_a

#         out = out + x_cur

#         out = torch.floor((out / scale_a) + 0.5 - 32768)
#         out = torch.clamp(out, -32768, 32767)
#         out = (out + 32768) * scale_a

#         out = self.act(out)

#         out = out# * 65535

#         return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3k(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3k, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4) #single_conv_rep(16, 4, quant=quant, bits=16, clip_val=1.0)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3k_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3k_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None
    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     # out = torch.floor((out / scale_a) + 0.5 - 0)
    #     # out = torch.clamp(out, -32768, 32767)
    #     # out = (out + 0) * scale_a

    #     # # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # # addback_ratio = (addback_ratio + 32768) * scale_a

    #     # out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     # out = torch.floor((out / scale_a) + 0.5 - 0)
    #     # out = torch.clamp(out, -32768, 32767)
    #     # out = (out + 0) * scale_a

    #     # out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out

    #     return out, hidden_cur
    def forward(self, x_cur, hidden): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # # addback_ratio = (addback_ratio + 32768) * scale_a

        # out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3ka_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3ka_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(24, 16, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None
    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     # out = torch.floor((out / scale_a) + 0.5 - 0)
    #     # out = torch.clamp(out, -32768, 32767)
    #     # out = (out + 0) * scale_a

    #     # # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # # addback_ratio = (addback_ratio + 32768) * scale_a

    #     # out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     # out = torch.floor((out / scale_a) + 0.5 - 0)
    #     # out = torch.clamp(out, -32768, 32767)
    #     # out = (out + 0) * scale_a

    #     # out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out

    #     return out, hidden_cur
    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # # addback_ratio = (addback_ratio + 32768) * scale_a

        # out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3l_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3l_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(8, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = upconv(16, 8)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None
    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     # out = torch.floor((out / scale_a) + 0.5 - 0)
    #     # out = torch.clamp(out, -32768, 32767)
    #     # out = (out + 0) * scale_a

    #     # # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # # addback_ratio = (addback_ratio + 32768) * scale_a

    #     # out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     # out = torch.floor((out / scale_a) + 0.5 - 0)
    #     # out = torch.clamp(out, -32768, 32767)
    #     # out = (out + 0) * scale_a

    #     # out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out

    #     return out, hidden_cur
    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        up0 = torch.floor((up0 / scale_a) + 0.5 - 0)
        up0 = torch.clamp(up0, -32768, 32767)
        up0 = (up0 + 0) * scale_a

        x_c = x_c + up0

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # # addback_ratio = (addback_ratio + 32768) * scale_a

        # out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3m(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3m, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv3 = nn.Sequential(
            single_conv_rep(32, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        hidden0_cur = self.conv3(cat_c)
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3m_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3m_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        # self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        # self.conv2 = nn.Sequential(
        #     single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
        #     single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
        #     single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        # )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(32, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        # self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        # scale_c = np.round((1/255)*65535)/65535
        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        # d1_c = self.dconv1_c(d0_c)
        # d1_c = self.conv2(d1_c)

        # up1 = self.up1(d1_c)

        ## conv3  concat

        # d0_c = torch.cat((d0_c, up1),1)

        # d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        # d0_c = torch.clamp(d0_c, -128, 127)
        # d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out# * 65535

        return out, hidden_cur

    # def forward(self, x_cur, hidden, ratio): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     # d1_c = self.dconv1_c(d0_c)
    #     # d1_c = self.conv2(d1_c)

    #     # up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     # d0_c = torch.cat((d0_c, up1),1)

    #     # d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     # d0_c = torch.clamp(d0_c, -128, 127)
    #     # d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # addback_ratio = (addback_ratio + 32768) * scale_a

    #     out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out * 65535

    #     return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3r_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3r_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     # scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1*0),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # addback_ratio = (addback_ratio + 32768) * scale_a

    #     out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out# * 65535

    #     return out, hidden_cur

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3o(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3o, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv3 = nn.Sequential(
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=16, clip_val=1.0)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        hidden0_cur = self.conv3(cat_c)
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3o_qsf(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3o_qsf, self).__init__()

        self.inc_c = single_conv_rep(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv3 = nn.Sequential(
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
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

    def forward(self, x_cur, hidden0, mode):
        if mode == 1:
            x_c = self.inc_c(x_cur)

            d0_c = self.dconv0_c(x_c)

            cat_c = torch.cat((d0_c, hidden0),1)

            hidden0_cur = self.conv3(cat_c)
            up0 = self.up0(hidden0_cur)

            conv4 = self.conv4(torch.cat((x_c, up0),1))
            out = self.outc(conv4)

            out2 = self.act(out + x_cur)

            NL_x_out2 = (out2*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x_out2)
            x_hf = NL_x_out2 - x_lf
        elif mode == 0:
            x = x_cur
            NL_x = (x*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x)
            x_hf = NL_x - x_lf
            out2 = x_cur
            hidden0_cur = hidden0
        return out2, hidden0_cur, x_lf, x_hf

@ARCH_REGISTRY.register()
class TBNRV3o_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3o_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        # self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        # self.conv2 = nn.Sequential(
        #     single_conv_rep_qdq(32, 48, quant=quant, bits=bits, clip_val=clip_val),
        #     single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
        #     single_conv_rep_qdq(48, 16, quant=quant, bits=bits, clip_val=clip_val)
        # )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(24, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 16, quant=quant, bits=16, clip_val=1.0)
        # self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     # scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     # d1_c = self.dconv1_c(d0_c)
    #     # d1_c = self.conv2(d1_c)

    #     # up1 = self.up1(d1_c)

    #     # ## conv3  concat

    #     # d0_c = torch.cat((d0_c, up1),1)

    #     # d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     # d0_c = torch.clamp(d0_c, -128, 127)
    #     # d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # addback_ratio = (addback_ratio + 32768) * scale_a

    #     out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out# * 65535

    #     return out, hidden_cur

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        # d1_c = self.dconv1_c(d0_c)
        # d1_c = self.conv2(d1_c)

        # up1 = self.up1(d1_c)

        ## conv3  concat

        # d0_c = torch.cat((d0_c, up1),1)

        # d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        # d0_c = torch.clamp(d0_c, -128, 127)
        # d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3p_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3p_qdq, self).__init__()

        # self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 48, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(48, 48, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(32, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 8, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3c = single_conv_rep_qdq(32, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val)

        self.conv4 = single_conv_rep_qdq(8, 8, quant=quant, bits=16, clip_val=1.0)

        self.up0 = up_qdq(16, 4, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(48, 8, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = single_conv_rep_qdq(8, 4, quant=quant, bits=16, clip_val=1.0)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     # scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # addback_ratio = (addback_ratio + 32768) * scale_a

    #     out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out# * 65535

    #     return out, hidden_cur

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        # x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_cur)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = self.conv3(d0_c)

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        # up0 = torch.floor((up0 / scale_a) + 0.5 - 0)
        # up0 = torch.clamp(up0, -32768, 32767)
        # up0 = (up0 + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        up0 = up0 * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        up0 = torch.floor((up0 / scale_a) + 0.5 - 32768)
        up0 = torch.clamp(up0, -32768, 32767)
        up0 = (up0 + 32768) * scale_a

        # add_out = up0 + x_cur
        add_out = torch.cat((up0, x_cur),1)

        add_out = torch.floor((add_out / scale_a) + 0.5 - 32768)
        add_out = torch.clamp(add_out, -32768, 32767)
        add_out = (add_out + 32768) * scale_a

        # add_out = self.act(add_out)

        conv4_out = self.conv4(add_out)

        final_out = self.outc(conv4_out)

        final_out = final_out * 65535

        return final_out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3r(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3r, self).__init__()

        self.inc_c = single_conv_rep(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3rb(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3rb, self).__init__()

        self.inc_c = single_conv_rep(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3rc(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3rc, self).__init__()

        self.inc_c = single_conv_rep(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(16, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(up1)
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3rd(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3rd, self).__init__()

        self.inc_c = single_conv_rep(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(up1)
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3re(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3re, self).__init__()

        self.inc_c = single_conv_rep(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3a = single_conv_rep(32, 8, 1, 0, quant=quant, bits=bits, clip_val=clip_val)
        self.conv3b = nn.Sequential(
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up(16, 8, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        d0_d = self.conv3a(cat_c)
        hidden0_cur = self.conv3b(torch.cat((d0_d, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3ti(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3ti, self).__init__()

        self.dconv0_c = single_conv_rep(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.addback_ratio = addback_ratio
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, hidden0):

        d0_c = self.dconv0_c(x_cur)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_cur, up0),1))
        out = self.outc(conv4)

        return self.act(out), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV3rb_qsf(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV3rb_qsf, self).__init__()

        self.inc_c = single_conv_rep(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        #Gaussian Filter layer
        num_out_ch = 4
        self.gauss_filter = nn.Conv2d(num_out_ch, num_out_ch, 9, 1, 4, groups=num_out_ch)
        kernel = cv2.getGaussianKernel(9, 0)
        kernel = kernel*np.transpose(kernel)
        kernel_tensor = torch.from_numpy(np.expand_dims(np.expand_dims(kernel, 0),0).repeat(4, axis=0).astype(np.float32))
        self.gauss_filter.weight = nn.Parameter(kernel_tensor)
        bias_arr = np.array([0, 0, 0, 0], dtype=np.float32)
        bias_tensor = torch.from_numpy(bias_arr)
        self.gauss_filter.bias = nn.Parameter(bias_tensor)
    def forward(self, x_cur, hidden0, mode):
        if mode == 1:
            x_c = self.inc_c(x_cur)

            d0_c = self.dconv0_c(x_c)

            cat_c = torch.cat((d0_c, hidden0),1)

            d1_c = self.dconv1_c(cat_c)

            up1 = self.up1(self.conv2(d1_c))

            hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
            up0 = self.up0(hidden0_cur)

            conv4 = self.conv4(torch.cat((x_c, up0),1))
            out = self.outc(conv4)

            out2 = self.act(out + x_cur)

            NL_x_out2 = (out2*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x_out2)
            x_hf = NL_x_out2 - x_lf
        elif mode == 0:
            x = x_cur
            NL_x = (x*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x)
            x_hf = NL_x - x_lf
            out2 = x_cur
            hidden0_cur = hidden0
        return out2, hidden0_cur, x_lf, x_hf

@ARCH_REGISTRY.register()
class TBNRV3rb_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3rb_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # addback_ratio = (addback_ratio + 32768) * scale_a

    #     out = out * 1 #ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out #* 65535

    #     return out, hidden_cur

    # def forward(self, x_cur, hidden, ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     # scale_d = 1.0173872545
    #     ratio_b = ratio * scale_c
    #     # x_cur = x_cur * scale_d
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     hidden_cur = hidden * ratio_b

    #     out = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out * 65535

    #     return out, hidden_cur

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3rb_pad_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3rb_pad_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, quant=quant, bits=16, clip_val=1.0, padding=0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val, padding=0)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val, padding=0)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val, padding=0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val, padding=0)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val, padding=0),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val, padding=0)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4, padding=0)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        # x_cur_p = self.pad_1(x_cur)
        p_h_1 = (0, 0, 1, 1)
        x_cur_p = F.pad(x_cur, p_h_1, "constant", 0)

        x_c = self.inc_c(x_cur_p)

        x_c_p = F.pad(x_c, p_h_1, "constant", 0)

        d0_c = self.dconv0_c(x_c_p)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c_p = F.pad(d0_c, p_h_1, "constant", 0)

        d1_c = self.dconv1_c(d0_c_p)
        p_h_2 = (0, 0, 2, 2)
        d1_c_p = F.pad(d1_c, p_h_2, "constant", 0)
        d1_c = self.conv2(d1_c_p)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c[:,:,:,5:-5], up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b
        d0_c_p = F.pad(d0_c, p_h_2, "constant", 0)
        d0_c = self.conv3(d0_c_p)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c[:,:,:,15:-15], up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        conv4_p = F.pad(conv4, p_h_1, "constant", 0)
        out = self.outc(conv4_p)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur[:,:,:,17:-17]

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3rc_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3rc_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur,  hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        # d0_c = torch.cat((d0_c, up1),1)

        # d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        # d0_c = torch.clamp(d0_c, -128, 127)
        # d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(up1)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3rc_qdq_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3rc_qdq_inf, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur,  hidden): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        # d0_c = torch.cat((d0_c, up1),1)

        # d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        # d0_c = torch.clamp(d0_c, -128, 127)
        # d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(up1)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out #* 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3re_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3re_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3a = single_conv_rep_qdq(32, 8, 1, 0, quant=quant, bits=bits, clip_val=clip_val)

        self.conv3b = nn.Sequential(
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 8, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_d = self.conv3a(d0_c)

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_d, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3b(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3t_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3t_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = single_conv_rep_qdq(16, 4, quant=quant, bits=16, clip_val=1.0)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    # def forward(self, x_cur, hidden): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
    #     # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
    #     # addback_ratio = (addback_ratio + 32768) * scale_a

    #     out = out * 1 #ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

    #     out = torch.floor((out / scale_a) + 0.5 - 0)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 0) * scale_a

    #     out = out + x_cur

    #     out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     out = torch.clamp(out, -32768, 32767)
    #     out = (out + 32768) * scale_a

    #     out = self.act(out)

    #     out = out #* 65535

    #     return out, hidden_cur

    def forward(self, x_cur, hidden): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # # addback_ratio = (addback_ratio + 32768) * scale_a

        # out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # out = out + x_cur

        # out = torch.floor((out / scale_a) + 0.5 - 32768)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 32768) * scale_a

        # out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3ti_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3ti_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, 1, 0, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = single_conv_rep_qdq(16, 4, quant=quant, bits=16, clip_val=1.0)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None
        inc_kernel = np.zeros((4,4,1,1), dtype='float32')
        inc_kernel[0,0] = 1
        inc_kernel[1,1] = 1
        inc_kernel[2,2] = 1
        inc_kernel[3,3] = 1
        kernel_tensor = torch.from_numpy(inc_kernel)
        self.inc_c.conv_a.weight = nn.Parameter(kernel_tensor)
        bias_arr = np.array([0, 0, 0, 0], dtype=np.float32)
        bias_tensor = torch.from_numpy(bias_arr)
        self.inc_c.conv_a.bias = nn.Parameter(bias_tensor)
    # def forward(self, x_cur, hidden ): #, addback_ratio):
    #     scale_a = np.round((1/65535)*65535)/65535
    #     scale_b = np.round((0.25/255)*65535)/65535
    #     scale_c = np.round((1/255)*65535)/65535
    #     # ratio_b = ratio * scale_c
    #     x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
    #     x_cur = torch.clamp(x_cur, -32768, 32767)
    #     x_cur = (x_cur + 32768) * scale_a

    #     x_c = self.inc_c(x_cur)

    #     d0_c = self.dconv0_c(x_c)

    #     hidden_c = hidden * scale_b

    #     d0_c = torch.cat((d0_c, hidden_c), 1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d1_c = self.dconv1_c(d0_c)
    #     d1_c = self.conv2(d1_c)

    #     up1 = self.up1(d1_c)

    #     ## conv3  concat

    #     d0_c = torch.cat((d0_c, up1),1)

    #     d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
    #     d0_c = torch.clamp(d0_c, -128, 127)
    #     d0_c = (d0_c + 128) * scale_b

    #     d0_c = self.conv3(d0_c)

    #     hidden_cur = d0_c / scale_b

    #     up0 = self.up0(d0_c)

    #     x_c = torch.cat((x_c, up0),1)

    #     x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
    #     x_c = torch.clamp(x_c, -32768, 32767)
    #     x_c = (x_c + 32768) * scale_a

    #     conv4 = self.conv4(x_c)

    #     out = self.outc(conv4)

    #     # out = ratio_b * 1

    #     # out = torch.floor((out / scale_a) + 0.5 - 32768)
    #     # out = torch.clamp(out, -32768, 32767)
    #     # out = (out + 32768) * scale_a

    #     out = out

    #     return out, hidden_cur

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        hidden_c = hidden_c * ratio_b
        hidden_c = torch.floor((hidden_c / scale_b) + 0.5 - 128)
        hidden_c = torch.clamp(hidden_c, -128, 127)
        hidden_c = (hidden_c + 128) * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3ti_qdq_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3ti_qdq_inf, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 4, 1, 0, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(4, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(12, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
            # single_conv_rep_qdq(16, 16, 1, 0, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = single_conv_rep_qdq(16, 4, quant=quant, bits=16, clip_val=1.0)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None
        inc_kernel = np.zeros((4,4,1,1), dtype='float32')
        inc_kernel[0,0] = 1
        inc_kernel[1,1] = 1
        inc_kernel[2,2] = 1
        inc_kernel[3,3] = 1
        kernel_tensor = torch.from_numpy(inc_kernel)
        self.inc_c.conv_a.weight = nn.Parameter(kernel_tensor)
        bias_arr = np.array([0, 0, 0, 0], dtype=np.float32)
        bias_tensor = torch.from_numpy(bias_arr)
        self.inc_c.conv_a.bias = nn.Parameter(bias_tensor)
    def forward(self, x_cur, hidden ): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        # out = ratio_b * 1

        # out = torch.floor((out / scale_a) + 0.5 - 32768)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 32768) * scale_a

        out = out

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV3th_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=16, clip_val=1):
        super(TBNRV3th_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 8, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv0_c = single_conv_rep_qdq(8, 16, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(32, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(48, 16, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.up0 = up_qdq(16, 8, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(16, 16, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(8, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = np.round((1/65535)*65535)/65535
        scale_b = np.round((0.25/255)*65535)/65535
        scale_c = np.round((1/255)*65535)/65535
        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c0 = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c0)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        ns = self.outc(up0)

        # x_c = torch.cat((x_cur, up0),1)

        # x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        # x_c = torch.clamp(x_c, -32768, 32767)
        # x_c = (x_c + 32768) * scale_a

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a

        # # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # # addback_ratio = (addback_ratio + 32768) * scale_a

        ns = ns * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        ns = torch.floor((ns / scale_a) + 0.5 - 0)
        ns = torch.clamp(ns, -32768, 32767)
        ns = (ns + 0) * scale_a

        out = ns + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 65535

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d2(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV0d2, self).__init__()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(32, 32, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):
        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)
        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d2b(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV0d2b, self).__init__()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0)
        )

        # self.up0 = up(32, 32, quant=quant, bits=bits, clip_val=clip_val)
        # self.up1 = up(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):
        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        d2_c = self.conv2(d1_c)
        bat, cha, hei, wid = d2_c.shape
        up1 = F.interpolate(input=d2_c, size=(hei*2, wid*2), mode='bilinear')

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        bat, cha, hei, wid = hidden0_cur.shape
        up0 = F.interpolate(input=hidden0_cur, size=(hei*2, wid*2), mode='bilinear')

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)
        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d2_sf(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV0d2_sf, self).__init__()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0)
        )

        self.up0 = up(32, 32, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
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

    def forward(self, x_cur, hidden0, mode):
        if mode == 1:
            x_c = self.inc_c(x_cur)

            d0_c = self.dconv0_c(x_c)

            cat_c = torch.cat((d0_c, hidden0),1)

            d1_c = self.dconv1_c(cat_c)

            up1 = self.up1(self.conv2(d1_c))

            hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
            up0 = self.up0(hidden0_cur)

            conv4 = self.conv4(torch.cat((x_c, up0),1))
            out = self.outc(conv4)
            out2 = self.act(out + x_cur)
            NL_x_out2 = (out2*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x_out2)
            x_hf = NL_x_out2 - x_lf
        elif mode == 0:
            x = x_cur
            NL_x = (x*10)**(1/2.2)
            x_lf = self.gauss_filter(NL_x)
            x_hf = NL_x - x_lf
            out2 = x_cur
            hidden0_cur = hidden0
        return out2, hidden0_cur, x_lf, x_hf

@ARCH_REGISTRY.register()
class TBNRV0d2_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=8, clip_val=1):
        super(TBNRV0d2_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=bits, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        self.up0 = up_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0)
        self.up1 = up_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        # 12-bit 量化范围: [-2048, 2047]
        bits = 12
        qmin = -2 ** (bits - 1)  # -2048
        qmax = 2 ** (bits - 1) - 1  # 2047

        scale_a = 1.0 / 4095.0  # 12-bit归一化
        scale_b = 1.0 / 255.0
        scale_c = 1.0 / 255.0

        ratio_b = ratio * scale_c

        # 12-bit 量化
        x_cur = torch.floor((x_cur / scale_a) + 0.5 + qmin)
        x_cur = torch.clamp(x_cur, qmin, qmax)
        x_cur = (x_cur - qmin) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_b) + 0.5 - 128)
        x_c = torch.clamp(x_c, -128, 127)
        x_c = (x_c + 128) * scale_b

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 4095

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d2_qdq_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=8, clip_val=1):
        super(TBNRV0d2_qdq_inf, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=bits, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        self.up0 = up_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0)
        self.up1 = up_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden): #, addback_ratio):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_b = (np.round((1/255)*65535)/65535).astype('float32')
        scale_c = (np.round((1/255)*65535)/65535).astype('float32')

        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_b) + 0.5 - 128)
        x_c = torch.clamp(x_c, -128, 127)
        x_c = (x_c + 128) * scale_b

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out #* 4095

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d2b_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=8, clip_val=1):
        super(TBNRV0d2b_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=bits, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        # self.up0 = up_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0)
        # self.up1 = up_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        # 12-bit 量化范围: [-2048, 2047]
        bits = 12
        qmin = -2 ** (bits - 1)  # -2048
        qmax = 2 ** (bits - 1) - 1  # 2047

        scale_a = 1.0 / 4095.0  # 12-bit归一化
        scale_b = 1.0 / 255.0
        scale_c = 1.0 / 255.0

        ratio_b = ratio * scale_c

        # 12-bit 量化
        x_cur = torch.floor((x_cur / scale_a) + 0.5 + qmin)
        x_cur = torch.clamp(x_cur, qmin, qmax)
        x_cur = (x_cur - qmin) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        bat, cha, hei, wid = d1_c.shape
        up1 = F.interpolate(input=d1_c, size=(hei*2, wid*2), mode='bilinear')

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        bat, cha, hei, wid = d0_c.shape
        up0 = F.interpolate(input=d0_c, size=(hei*2, wid*2), mode='bilinear')

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_b) + 0.5 - 128)
        x_c = torch.clamp(x_c, -128, 127)
        x_c = (x_c + 128) * scale_b

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out * 4095

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d2b_qdq_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=8, clip_val=1):
        super(TBNRV0d2b_qdq_inf, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=bits, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        # self.up0 = up_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0)
        # self.up1 = up_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden): #, addback_ratio):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_b = (np.round((1/255)*65535)/65535).astype('float32')
        scale_c = (np.round((1/255)*65535)/65535).astype('float32')

        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_c = hidden * scale_b

        d0_c = torch.cat((d0_c, hidden_c), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        bat, cha, hei, wid = d1_c.shape
        up1 = F.interpolate(input=d1_c, size=(hei*2, wid*2), mode='bilinear')

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        # up0 = self.up0(d0_c)
        bat, cha, hei, wid = d0_c.shape
        up0 = F.interpolate(input=d0_c, size=(hei*2, wid*2), mode='bilinear')

        x_c = torch.cat((x_c, up0),1)

        x_c = torch.floor((x_c / scale_b) + 0.5 - 128)
        x_c = torch.clamp(x_c, -128, 127)
        x_c = (x_c + 128) * scale_b

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        out = out * 1 #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)

        out = out #* 4095

        return out, hidden_cur

