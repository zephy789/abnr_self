from .common import *

@ARCH_REGISTRY.register()
class TBNRV0d4(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1, hot_pixel_fix=False,
                 hot_pixel_center_thr=0.98, hot_pixel_neighbor_thr=0.2,
                 hot_pixel_gap_thr=0.6, hot_pixel_correction_gain=3.0, hot_pixel_trainable=False,
                 edge_pixel_fix=False, edge_pixel_border=1):
        super(TBNRV0d4, self).__init__()

        padding_mode = 'zeros'
        self.hot_pixel_fix = HotPixelFixNPU(
            4, hot_pixel_gap_thr, hot_pixel_correction_gain, hot_pixel_trainable
        ) if hot_pixel_fix else nn.Identity()

        self.edge_pixel_fix = EdgePixelReplace(edge_pixel_border) if edge_pixel_fix else nn.Identity()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=16, clip_val=clip_val, padding_mode=padding_mode)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128, quant=quant, bits=16, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(128, 64, quant=quant, bits=16, clip_val=clip_val, padding_mode=padding_mode)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(64, 32, quant=quant, bits=16, clip_val=clip_val, padding_mode=padding_mode)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.up0 = up(32, 32, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4, padding_mode=padding_mode)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        # x_cur = self.hot_pixel_fix(x_cur)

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
        # out = self.edge_pixel_fix(out)

        return out, hidden0_cur
    
@ARCH_REGISTRY.register()
class TBNRV0d4_bl(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1, hot_pixel_fix=False,
                 hot_pixel_center_thr=0.98, hot_pixel_neighbor_thr=0.2,
                 hot_pixel_gap_thr=0.6, hot_pixel_correction_gain=3.0, hot_pixel_trainable=False,
                 edge_pixel_fix=False, edge_pixel_border=1):
        super(TBNRV0d4, self).__init__()

        padding_mode = 'replicate'
        self.hot_pixel_fix = HotPixelFixNPU(
            4, hot_pixel_gap_thr, hot_pixel_correction_gain, hot_pixel_trainable
        ) if hot_pixel_fix else nn.Identity()

        self.edge_pixel_fix = EdgePixelReplace(edge_pixel_border) if edge_pixel_fix else nn.Identity()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep(64, 32, quant=quant, bits=bits, clip_val=clip_val, padding_mode=padding_mode)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.up0 = up(32, 32, quant=quant, bits=bits, clip_val=clip_val)
        self.up1 = up(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4, padding_mode=padding_mode)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden0):

        # x_cur = self.hot_pixel_fix(x_cur)

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        cat_c = torch.cat((d0_c, hidden0),1)

        d1_c = self.dconv1_c(cat_c)

        up1 = self.up(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        out = self.act(out * (1 - self.addback_ratio) + x_cur)
        # out = self.edge_pixel_fix(out)

        return out, hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Res(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV0d4Res, self).__init__()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_res(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_res(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_res(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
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
        c2 = self.conv2(d1_c)

        up1 = self.up(c2)
        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Res1(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV0d4Res1, self).__init__()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_res1(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res1(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res1(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res1(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res1(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res1(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res1(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_res1(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_res1(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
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
        c2 = self.conv2(d1_c)

        up1 = self.up(c2)
        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Res_qdq_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1):
        super(TBNRV0d4Res_qdq_inf, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=bits, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_res_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_res_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_res_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear')

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

    def forward(self, x_cur, hidden):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')

        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)

        hidden = torch.floor((hidden / scale_a) + 0.5 - 32768)
        hidden = torch.clamp(hidden, -32768, 32767)
        hidden = (hidden + 32768) * scale_a

        d0_c = torch.cat((d0_c, hidden), 1)
        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)
        up1 = self.up(d1_c)

        d0_c = torch.cat((d0_c, up1), 1)
        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d0_c = self.conv3(d0_c)
        hidden_cur = d0_c
        up0 = self.up(d0_c)

        x_c = torch.cat((x_c, up0), 1)
        x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        x_c = torch.clamp(x_c, -32768, 32767)
        x_c = (x_c + 32768) * scale_a

        conv4 = self.conv4(x_c)
        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)
        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Res_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1):
        super(TBNRV0d4Res_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=16, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=16, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=8, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_res_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=quant, bits=8, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_res_qdq(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_res_qdq(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=16, clip_val=1.0)
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear')

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

    def forward(self, x_cur, hidden, ratio):
        scale_a = 1.0 / 65535.0
        scale_b = 1.0 / 255.0
        scale_c = 1.0 / 255.0

        ratio_b = ratio * scale_c

        # 12-bit 量化 - 直接使用标量让PyTorch正确导出为Constant
        qmin = -32768.0
        qmax = 32767.0
        offset = 32768.0

        x_cur = torch.floor((x_cur / scale_a) + 0.5 - offset)
        x_cur = torch.clamp(x_cur, qmin, qmax)
        x_cur = (x_cur + offset) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        d0_c = torch.cat((d0_c, hidden), 1)
        d0_c = torch.floor((d0_c / scale_a) + 0.5 - offset)
        d0_c = torch.clamp(d0_c, qmin, qmax)
        d0_c = (d0_c + offset) * scale_a

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up(d1_c)
        up1 = torch.floor((up1 / scale_b) + 0.5 - 128)
        up1 = torch.clamp(up1, -128, 127)
        up1 = (up1 + 128) * scale_b

        d0_c = torch.cat((d0_c, up1), 1)
        d0_c = torch.floor((d0_c / scale_a) + 0.5 - offset)
        d0_c = torch.clamp(d0_c, qmin, qmax)
        d0_c = (d0_c + offset) * scale_a

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c

        up0 = self.up(d0_c)
        up0 = torch.floor((up0 / scale_b) + 0.5 - 128)
        up0 = torch.clamp(up0, -128, 127)
        up0 = (up0 + 128) * scale_b

        x_c = torch.cat((x_c, up0), 1)
        x_c = torch.floor((x_c / scale_a) + 0.5 - offset)
        x_c = torch.clamp(x_c, qmin, qmax)
        x_c = (x_c + offset) * scale_a

        conv4 = self.conv4(x_c)
        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5)
        out = torch.clamp(out, qmin, qmax)
        out = out * scale_a

        # ratio_b = torch.floor((ratio_b / scale_a) + 0.5 - offset)
        # ratio_b = torch.clamp(ratio_b, qmin, qmax)
        # ratio_b = (ratio_b + offset) * scale_a

        out = out * ratio_b

        out = torch.floor((out / scale_a) + 0.5)
        out = torch.clamp(out, qmin, qmax)
        out = out * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - offset)
        out = torch.clamp(out, qmin, qmax)
        out = (out + offset) * scale_a

        out = self.act(out)

        out = out * 4095

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Res1_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1):
        super(TBNRV0d4Res1_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=16, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=8, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_res1_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res1_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res1_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=8, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_res1_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res1_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res1_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=quant, bits=8, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_res1_qdq(32, 32, quant=quant, bits=8, clip_val=1.0),
            single_conv_rep_res1_qdq(32, 32, quant=quant, bits=8, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=16, clip_val=1.0)
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        # self.up0 = up_qdq(32, 32, quant=quant, bits=16, clip_val=clip_val)
        # self.up1 = up_qdq(64, 64, quant=quant, bits=16, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

    def forward(self, x_cur, hidden, ratio):
        scale_a = 1.0 / 65535.0
        scale_b = 1.0 / 255.0
        scale_c = 1.0 / 255.0

        ratio_b = ratio * scale_c

        # 12-bit 量化 - 直接使用标量让PyTorch正确导出为Constant
        qmin = -32768.0
        qmax = 32767.0
        offset = 32768.0

        x_cur = torch.floor((x_cur / scale_a) + 0.5 - offset)
        x_cur = torch.clamp(x_cur, qmin, qmax)
        x_cur = (x_cur + offset) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        d0_c = torch.cat((d0_c, hidden), 1)
        d0_c = torch.floor((d0_c / scale_a) + 0.5 - offset)
        d0_c = torch.clamp(d0_c, qmin, qmax)
        d0_c = (d0_c + offset) * scale_a

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up(d1_c)
        up1 = torch.floor((up1 / scale_b) + 0.5 - 128)
        up1 = torch.clamp(up1, -128, 127)
        up1 = (up1 + 128) * scale_b

        d0_c = torch.cat((d0_c, up1), 1)
        d0_c = torch.floor((d0_c / scale_a) + 0.5 - offset)
        d0_c = torch.clamp(d0_c, qmin, qmax)
        d0_c = (d0_c + offset) * scale_a

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c

        up0 = self.up(d0_c)
        up0 = torch.floor((up0 / scale_b) + 0.5 - 128)
        up0 = torch.clamp(up0, -128, 127)
        up0 = (up0 + 128) * scale_b

        x_c = torch.cat((x_c, up0), 1)
        x_c = torch.floor((x_c / scale_a) + 0.5 - offset)
        x_c = torch.clamp(x_c, qmin, qmax)
        x_c = (x_c + offset) * scale_a

        conv4 = self.conv4(x_c)
        out = self.outc(conv4)

        out = torch.floor((out / scale_a) + 0.5)
        out = torch.clamp(out, qmin, qmax)
        out = out * scale_a

        # ratio_b = torch.floor((ratio_b / scale_a) + 0.5 - offset)
        # ratio_b = torch.clamp(ratio_b, qmin, qmax)
        # ratio_b = (ratio_b + offset) * scale_a

        out = out * ratio_b

        out = torch.floor((out / scale_a) + 0.5)
        out = torch.clamp(out, qmin, qmax)
        out = out * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - offset)
        out = torch.clamp(out, qmin, qmax)
        out = (out + offset) * scale_a

        out = self.act(out)

        out = out * 4095

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Res_qdq_fuse(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1):
        super(TBNRV0d4Res_qdq_fuse, self).__init__()

        self.inc_c = single_conv_rep_qdq_fuse(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq_fuse(16, 32, quant=quant, stride=2, bits=16, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq_fuse(64, 128, quant=quant, stride=2, bits=8, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_res_qdq_fuse(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq_fuse(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq_fuse(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq_fuse(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq_fuse(128, 64, quant=0, bits=16, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq_fuse(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_res_qdq_fuse(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq_fuse(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_res_qdq_fuse(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq_fuse(64, 32, quant=0, bits=16, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq_fuse(48, 32, bits=8, clip_val=1.0),
            single_conv_rep_res_qdq_fuse(32, 32, bits=8, clip_val=1.0),
            single_conv_rep_res_qdq_fuse(32, 32, bits=8, clip_val=1.0),
            single_conv_rep_qdq_fuse(32, 16, bits=16, clip_val=1.0)
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        # self.up = upsample_qdq_fuse(scale_factor=2, mode='bilinear')

        # self.up0 = up_qdq(32, 32, bits=bits, clip_val=1.0)
        # self.up1 = up_qdq(64, 64, bits=bits, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_b = (np.round((1/255)*65535)/65535).astype('float32')
        scale_c = (np.round((1/255)*65535)/65535).astype('float32')

        ratio_b = ratio * scale_c
        x_cur = qdq(x_cur, scale_a, -2 ** (16 - 1), 16, signed=True)
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        # hidden_c = hidden * scale_a
        d0_c = torch.cat((d0_c, hidden), 1)
        d0_c = qdq(d0_c, scale_a, -2 ** (16 - 1), 16, signed=True)

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)
        up1 = self.up(d1_c)

        d0_c = torch.cat((d0_c, up1),1)
        d0_c = qdq(d0_c, scale_a, -2 ** (16 - 1), 16, signed=True)
        d0_c = self.conv3(d0_c)
        hidden_cur = d0_c #  / scale_a

        up0 = self.up(d0_c)
        x_c = torch.cat((x_c, up0),1)
        x_c = qdq(x_c, scale_a, -2 ** (16 - 1), 16, signed=True)
        conv4 = self.conv4(x_c)
        out = self.outc(conv4)
        out = qdq(out, scale_a, 0, 16, signed=True)
        ratio_b = qdq(ratio_b, scale_a, -2 ** (16 - 1), 16, signed=True)

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #
        out = qdq(out, scale_a, 0, 16, signed=True)
        out = out + x_cur
        out = qdq(out, scale_a, -2 ** (16 - 1), 16, signed=True)

        out = self.act(out)
        out = out * 4095
        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d4_sf(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV0d4_sf, self).__init__()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        # self.up0 = up(32, 32, quant=quant, bits=bits, clip_val=clip_val)
        # self.up1 = up(64, 64, quant=quant, bits=bits, clip_val=clip_val)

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

            up1 = self.up(self.conv2(d1_c))

            hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
            up0 = self.up(hidden0_cur)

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
class TBNRV0d4_qdq_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1):
        super(TBNRV0d4_qdq_inf, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=bits, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear')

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

        # hidden_c = hidden * scale_b

        hidden = torch.floor((hidden / scale_a) + 0.5 - 32768)
        hidden = torch.clamp(hidden, -32768, 32767)
        hidden = (hidden + 32768) * scale_a

        d0_c = torch.cat((d0_c, hidden), 1)

        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c # / scale_b

        up0 = self.up(d0_c)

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

        # ratio_b = torch.floor((ratio_b / scale_a) + 0.5 - 32768)
        # ratio_b = torch.clamp(ratio_b, -32768, 32767)
        # ratio_b = (ratio_b + 32768) * scale_a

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
class TBNRV0d4_qdq(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1):
        super(TBNRV0d4_qdq, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=16, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=8, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=1, bits=16, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq(64, 32, quant=1, bits=16, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_qdq(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_qdq(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=16, clip_val=1.0)
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear')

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
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_b = (np.round((1/255)*65535)/65535).astype('float32')
        scale_c = (np.round((1/255)*65535)/65535).astype('float32')

        ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        # hidden_c = hidden * scale_a

        d0_c = torch.cat((d0_c, hidden), 1)

        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c #  / scale_a

        up0 = self.up(d0_c)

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

        ratio_b = torch.floor((ratio_b / scale_a) + 0.5 - 32768)
        ratio_b = torch.clamp(ratio_b, -32768, 32767)
        ratio_b = (ratio_b + 32768) * scale_a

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

class FixedBilinearConvTranspose2d(nn.Module):
    """Exact bilinear x2 resize using a fixed depthwise transposed convolution."""

    def __init__(self, channels):
        super(FixedBilinearConvTranspose2d, self).__init__()
        kernel_1d = torch.tensor([0.25, 0.75, 0.75, 0.25], dtype=torch.float32)
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        weight = kernel_2d.view(1, 1, 4, 4).repeat(channels, 1, 1, 1)
        self.channels = channels
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, x):
        x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        return F.conv_transpose2d(
            x, self.weight.to(dtype=x.dtype), stride=2, padding=3,
            groups=self.channels)

class FixedBilinearConvTranspose2d_qdq(nn.Module):
    """Fixed bilinear deconvolution with 16-bit QDQ before and after it."""

    def __init__(self, channels):
        super(FixedBilinearConvTranspose2d_qdq, self).__init__()
        kernel_1d = torch.tensor([0.25, 0.75, 0.75, 0.25], dtype=torch.float32)
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        weight = kernel_2d.view(1, 1, 4, 4).repeat(channels, 1, 1, 1)
        self.channels = channels
        self.scale = np.float32(1.0 / 65535.0)
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, x):
        x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        x = qdq(x, self.scale, -32768, bits=16, signed=True)
        x = F.conv_transpose2d(
            x, self.weight.to(dtype=x.dtype), stride=2, padding=3,
            groups=self.channels)
        return qdq(x, self.scale, -32768, bits=16, signed=True)

@ARCH_REGISTRY.register()
class TBNRV0d4_qdq_sim(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1, hot_pixel_fix=False,
                 hot_pixel_center_thr=0.98, hot_pixel_neighbor_thr=0.2,
                 hot_pixel_gap_thr=0.6, hot_pixel_correction_gain=3.0, hot_pixel_trainable=False,
                 edge_pixel_fix=False, edge_pixel_border=1):
        
        super(TBNRV0d4_qdq_sim, self).__init__()
        padding_mode = 'replicate'

        self.hot_pixel_fix = HotPixelFixNPU(
            4, hot_pixel_gap_thr, hot_pixel_correction_gain, hot_pixel_trainable
        ) if hot_pixel_fix else nn.Identity()

        self.edge_pixel_fix = EdgePixelReplace(edge_pixel_border) if edge_pixel_fix else nn.Identity()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=16, clip_val=clip_val, padding_mode=padding_mode)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=16, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq(128, 64, quant=1, bits=16, clip_val=clip_val, padding_mode=padding_mode)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq(64, 32, quant=1, bits=16, clip_val=clip_val, padding_mode=padding_mode)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(48, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep_qdq(32, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep_qdq(32, 32, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep_qdq(32, 16, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode)
        )

        # self.up1 = FixedBilinearConvTranspose2d_qdq(64)
        # self.up0 = FixedBilinearConvTranspose2d_qdq(32)

        self.up0 = up_qdq(32, 32, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq(64, 64, quant=quant, bits=16, clip_val=clip_val)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4, padding_mode=padding_mode)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden): #, addback_ratio):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_b = (np.round((1/255)*65535)/65535).astype('float32')
        scale_c = (np.round((1/2)*65535)/65535).astype('float32')

        # ratio_b = np.array(255).astype('float32') * scale_c
        ratio_b = 1.0
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_cur = self.hot_pixel_fix(x_cur)

        # x_cur = torch.floor((x_cur / scale_c) + 0.5 - 1)
        # x_cur = torch.clamp(x_cur, -1, 0)
        # x_cur = (x_cur + 1) * scale_c

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        # hidden_c = hidden * scale_a

        d0_c = torch.cat((d0_c, hidden), 1)

        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        d0_c = torch.clamp(d0_c, -32768, 32767)
        d0_c = (d0_c + 32768) * scale_a

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c #  / scale_a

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

        # ratio_b = torch.floor((ratio_b / scale_a) + 0.5 - 32768)
        # ratio_b = torch.clamp(ratio_b, -32768, 32767)
        # ratio_b = (ratio_b + 32768) * scale_a

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        out = torch.floor((out / scale_a) + 0.5 - 0)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 0) * scale_a

        out = out + x_cur

        out = torch.floor((out / scale_a) + 0.5 - 32768)
        out = torch.clamp(out, -32768, 32767)
        out = (out + 32768) * scale_a

        out = self.act(out)
        out = self.edge_pixel_fix(out)

        # out = out * 4095

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d4_qdq_fuse(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1, hot_pixel_fix=False,
                 hot_pixel_center_thr=0.98, hot_pixel_neighbor_thr=0.2,
                 hot_pixel_gap_thr=0.99, hot_pixel_correction_gain=3.0, hot_pixel_trainable=False,
                 edge_pixel_fix=False, edge_pixel_border=1):
        super(TBNRV0d4_qdq_fuse, self).__init__()

        self.hot_pixel_fix = HotPixelFixNPUQDQ(
            4, hot_pixel_gap_thr, hot_pixel_correction_gain, hot_pixel_trainable
        ) if hot_pixel_fix else nn.Identity()

        self.edge_pixel_fix = EdgePixelReplaceQDQ(edge_pixel_border) if edge_pixel_fix else nn.Identity()

        self.inc_c = single_conv_rep_qdq_fuse(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq_fuse(16, 32, quant=quant, stride=2, bits=16, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq_fuse(64, 128, quant=quant, stride=2, bits=16, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq_fuse(128, 128, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_qdq_fuse(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq_fuse(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq_fuse(128, 128, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq_fuse(128, 64, quant=1, bits=16, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq_fuse(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_qdq_fuse(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq_fuse(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq_fuse(64, 64, quant=quant, bits=8, clip_val=clip_val),
            single_conv_rep_qdq_fuse(64, 32, quant=1, bits=16, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq_fuse(48, 32, bits=16, clip_val=1.0),
            single_conv_rep_qdq_fuse(32, 32, bits=16, clip_val=1.0),
            single_conv_rep_qdq_fuse(32, 32, bits=16, clip_val=1.0),
            single_conv_rep_qdq_fuse(32, 16, bits=16, clip_val=1.0)
        )

        # self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        # self.up = upsample_qdq_fuse(scale_factor=2, mode='bilinear')

        # self.up0 = FixedBilinearConvTranspose2d_qdq(32)
        # self.up1 = FixedBilinearConvTranspose2d_qdq(64)
        self.up0 = up_qdq_fuse(32, 32, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq_fuse(64, 64, quant=quant, bits=16, clip_val=1.0)

        # self.inf = nn.ConvTranspose2d(16, 16, 2, stride=2)
        # self.outf = nn.Conv2d(16, 16, 2, stride=2)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

        # self.conut = 0
        # self.mask = None

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_b = (np.round((1/255)*65535)/65535).astype('float32')
        scale_c = (np.round((1/255)*65535)/65535).astype('float32')

        ratio_b = ratio * scale_c

        # x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        # x_cur = torch.clamp(x_cur, -32768, 32767)
        # x_cur = (x_cur + 32768) * scale_a
        x_cur = qdq(x_cur, scale_a, -2 ** (16 - 1), 16, signed=True)

        x_cur = self.hot_pixel_fix(x_cur)

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        # hidden_c = hidden * scale_a

        d0_c = torch.cat((d0_c, hidden), 1)

        # d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        # d0_c = torch.clamp(d0_c, -32768, 32767)
        # d0_c = (d0_c + 32768) * scale_a
        d0_c = qdq(d0_c, scale_a, -2 ** (16 - 1), 16, signed=True)

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        # d0_c = torch.floor((d0_c / scale_a) + 0.5 - 32768)
        # d0_c = torch.clamp(d0_c, -32768, 32767)
        # d0_c = (d0_c + 32768) * scale_a
        d0_c = qdq(d0_c, scale_a, -2 ** (16 - 1), 16, signed=True)

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c #  / scale_a

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        # x_c = torch.floor((x_c / scale_a) + 0.5 - 32768)
        # x_c = torch.clamp(x_c, -32768, 32767)
        # x_c = (x_c + 32768) * scale_a
        x_c = qdq(x_c, scale_a, -2 ** (16 - 1), 16, signed=True)

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a
        out = qdq(out, scale_a, 0, 16, signed=True)

        # addback_ratio = torch.floor((addback_ratio / scale_a) + 0.5 - 32768)
        # addback_ratio = torch.clamp(addback_ratio, -32768, 32767)
        # addback_ratio = (addback_ratio + 32768) * scale_a

        # ratio_b = torch.floor((ratio_b / scale_a) + 0.5 - 32768)
        # ratio_b = torch.clamp(ratio_b, -32768, 32767)
        # ratio_b = (ratio_b + 32768) * scale_a
        ratio_b = qdq(ratio_b, scale_a, -2 ** (16 - 1), 16, signed=True)

        out = out * ratio_b #0.847 ##0.565 #1 #1 #0.9 # 1 #

        # out = torch.floor((out / scale_a) + 0.5 - 0)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 0) * scale_a
        out = qdq(out, scale_a, 0, 16, signed=True)

        out = out + x_cur

        # out = torch.floor((out / scale_a) + 0.5 - 32768)
        # out = torch.clamp(out, -32768, 32767)
        # out = (out + 32768) * scale_a
        out = qdq(out, scale_a, -2 ** (16 - 1), 16, signed=True)

        out = self.act(out)
        out = self.edge_pixel_fix(out)

        out = out * 4095

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d4_qdq_fuse_reppad(TBNRV0d4_qdq_fuse):
    def __init__(self, addback_ratio=0, skip_en=1, quant=1, bits=16, clip_val=1, hot_pixel_fix=False,
                 hot_pixel_center_thr=0.98, hot_pixel_neighbor_thr=0.2,
                 hot_pixel_gap_thr=0.99, hot_pixel_correction_gain=3.0, hot_pixel_trainable=False,
                 edge_pixel_fix=False, edge_pixel_border=1):
        nn.Module.__init__(self)
        padding_mode = 'replicate'

        self.hot_pixel_fix = HotPixelFixNPUQDQ(
            4, hot_pixel_gap_thr, hot_pixel_correction_gain, hot_pixel_trainable
        ) if hot_pixel_fix else nn.Identity()

        self.edge_pixel_fix = EdgePixelReplaceQDQ(edge_pixel_border) if edge_pixel_fix else nn.Identity()

        self.inc_c = single_conv_rep_qdq_fuse_reppad(
            4, 16, quant=quant, bits=16, clip_val=1.0, padding_mode=padding_mode)

        self.dconv0_c = single_conv_rep_qdq_fuse_reppad(
            16, 32, quant=quant, stride=2, bits=16, clip_val=clip_val, padding_mode=padding_mode)

        self.dconv1_c = single_conv_rep_qdq_fuse_reppad(
            64, 128, quant=quant, stride=2, bits=8, clip_val=clip_val, padding_mode=padding_mode)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq_fuse_reppad(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(128, 128, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(128, 64, quant=1, bits=16, clip_val=clip_val, padding_mode=padding_mode)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq_fuse(128, 64, 1, 0, quant=quant, bits=16, clip_val=clip_val),
            single_conv_rep_qdq_fuse_reppad(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(64, 64, quant=quant, bits=8, clip_val=clip_val, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(64, 32, quant=1, bits=16, clip_val=clip_val, padding_mode=padding_mode)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq_fuse_reppad(48, 32, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(32, 32, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(32, 32, bits=16, clip_val=1.0, padding_mode=padding_mode),
            single_conv_rep_qdq_fuse_reppad(32, 16, bits=16, clip_val=1.0, padding_mode=padding_mode)
        )

        self.up0 = up_qdq_fuse(32, 32, quant=quant, bits=16, clip_val=1.0)
        self.up1 = up_qdq_fuse(64, 64, quant=quant, bits=16, clip_val=1.0)

        self.outc = outconv(16, 4, padding_mode=padding_mode)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en

    def forward(self, x_cur, hidden, ratio): #, addback_ratio):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_c = (np.round((1/255)*65535)/65535).astype('float32')

        ratio_b = ratio * scale_c

        x_cur = qdq(x_cur, scale_a, -2 ** (16 - 1), 16, signed=True)
        x_cur = self.hot_pixel_fix(x_cur)

        # Keep the residual-add input and the replicate-pad/first-conv input as
        # different ONNX tensors. The extra S16 QDQ is numerically idempotent
        # here, but avoids the NPU converter assigning conflicting quant params
        # to one shared tensor when Pad(edge) is inserted for replicate padding.
        x_cur_for_inc = x_cur * 1.0
        x_cur_for_inc = qdq(x_cur_for_inc, scale_a, -2 ** (16 - 1), 16, signed=True)

        x_c = self.inc_c(x_cur_for_inc)

        d0_c = self.dconv0_c(x_c)

        d0_c = torch.cat((d0_c, hidden), 1)

        d0_c = qdq(d0_c, scale_a, -2 ** (16 - 1), 16, signed=True)

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up1(d1_c)

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = qdq(d0_c, scale_a, -2 ** (16 - 1), 16, signed=True)

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c

        up0 = self.up0(d0_c)

        x_c = torch.cat((x_c, up0),1)

        x_c = qdq(x_c, scale_a, -2 ** (16 - 1), 16, signed=True)

        conv4 = self.conv4(x_c)

        out = self.outc(conv4)

        out = qdq(out, scale_a, 0, 16, signed=True)

        ratio_b = qdq(ratio_b, scale_a, -2 ** (16 - 1), 16, signed=True)

        out = out * ratio_b

        out = qdq(out, scale_a, 0, 16, signed=True)

        out = out + x_cur

        out = qdq(out, scale_a, -2 ** (16 - 1), 16, signed=True)

        out = self.act(out)
        out = self.edge_pixel_fix(out)

        out = out * 4095

        return out, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d5(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV0d5, self).__init__()

        self.inc = single_conv_rep(8, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(32, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(96, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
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

    def forward(self, x_cur, x_pre):
        x_c = self.inc(torch.cat((x_cur, x_pre),1))
        d0_c = self.dconv0_c(x_c)
        # cat_c = torch.cat((d0_c, hidden0),1)
        d1_c = self.dconv1_c(d0_c)

        up1 = self.up1(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((d0_c, up1),1))
        up0 = self.up0(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)
        return self.act(out * (1 - self.addback_ratio) + x_cur)

@ARCH_REGISTRY.register()
class TBNRV0d5_qdq_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=8, clip_val=1):
        super(TBNRV0d5_qdq_inf, self).__init__()

        self.inc = single_conv_rep_qdq(8, 16, quant=quant, bits=bits, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(32, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(96, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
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

    def forward(self, x_cur, x_pre): #, addback_ratio):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_b = (np.round((1/255)*65535)/65535).astype('float32')
        scale_c = (np.round((1/255)*65535)/65535).astype('float32')

        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_pre = torch.floor((x_pre / scale_a) + 0.5 - 32768)
        x_pre = torch.clamp(x_pre, -32768, 32767)
        x_pre = (x_pre + 32768) * scale_a

        x_c = self.inc(torch.cat((x_cur, x_pre),1))

        # x_c = self.inc(x_cur)

        d0_c = self.dconv0_c(x_c)

        # hidden_c = hidden * scale_b

        # d0_c = torch.cat((d0_c, hidden_c), 1)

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

        return out#, hidden_cur

@ARCH_REGISTRY.register()
class TBNRV0d6(nn.Module):
    def __init__(self, addback_ratio=0, quant=0, bits=16, clip_val=1):
        super(TBNRV0d6, self).__init__()

        self.inc_c = single_conv_rep(4, 16, quant=quant, bits=16, clip_val=1.0)

        self.dconv0_c = single_conv_rep(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep(64, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 32, quant=quant, bits=16, clip_val=1.0),
            single_conv_rep(32, 16, quant=quant, bits=16, clip_val=1.0)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        # self.up0 = up(32, 32, quant=quant, bits=bits, clip_val=clip_val)
        # self.up1 = up(64, 64, quant=quant, bits=bits, clip_val=clip_val)

        self.outc = outconv(16, 4)
        self.act = nn.ReLU(inplace=True)
        self.addback_ratio = addback_ratio

    def forward(self, x_cur, hidden_pre, hidden_prepre):

        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        cat_c = torch.cat((d0_c, hidden_pre, hidden_prepre),1)
        d1_c = self.dconv1_c(cat_c)

        up1 = self.up(self.conv2(d1_c))

        hidden0_cur = self.conv3(torch.cat((cat_c, up1),1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, up0),1))
        out = self.outc(conv4)

        return self.act(out * (1 - self.addback_ratio) + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d6_qdq_inf(nn.Module):
    def __init__(self, addback_ratio=0, skip_en=1, quant=0, bits=8, clip_val=1):
        super(TBNRV0d6_qdq_inf, self).__init__()

        self.inc_c = single_conv_rep_qdq(4, 16, quant=quant, bits=bits, clip_val=1.0)

        self.dconv0_c = single_conv_rep_qdq(16, 32, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.dconv1_c = single_conv_rep_qdq(64, 128, stride=2, quant=quant, bits=bits, clip_val=clip_val)

        self.conv2 = nn.Sequential(
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 128, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(128, 64, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv3 = nn.Sequential(
            single_conv_rep_qdq(128, 64, 1, 0, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 64, quant=quant, bits=bits, clip_val=clip_val),
            single_conv_rep_qdq(64, 16, quant=quant, bits=bits, clip_val=clip_val)
        )

        self.conv4 = nn.Sequential(
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 32, quant=quant, bits=bits, clip_val=1.0),
            single_conv_rep_qdq(32, 16, quant=quant, bits=bits, clip_val=1.0)
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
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

    def forward(self, x_cur, hidden_pre, hidden_prepre): #, addback_ratio):
        scale_a = (np.round((1/65535)*65535)/65535).astype('float32')
        scale_b = (np.round((1/255)*65535)/65535).astype('float32')
        scale_c = (np.round((1/255)*65535)/65535).astype('float32')

        # ratio_b = ratio * scale_c
        x_cur = torch.floor((x_cur / scale_a) + 0.5 - 32768)
        x_cur = torch.clamp(x_cur, -32768, 32767)
        x_cur = (x_cur + 32768) * scale_a

        x_c = self.inc_c(x_cur)

        d0_c = self.dconv0_c(x_c)

        hidden_pre = hidden_pre * scale_b
        hidden_prepre = hidden_prepre * scale_b

        d0_c = torch.cat((d0_c, hidden_pre, hidden_prepre), 1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d1_c = self.dconv1_c(d0_c)
        d1_c = self.conv2(d1_c)

        up1 = self.up(d1_c)

        ## conv3  concat

        d0_c = torch.cat((d0_c, up1),1)

        d0_c = torch.floor((d0_c / scale_b) + 0.5 - 128)
        d0_c = torch.clamp(d0_c, -128, 127)
        d0_c = (d0_c + 128) * scale_b

        d0_c = self.conv3(d0_c)

        hidden_cur = d0_c / scale_b

        up0 = self.up(d0_c)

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

