import torch
import torch.nn as nn
import torch.nn.functional as F
from .arch_util import default_init_weights
from utils.registry import ARCH_REGISTRY
import cv2
import numpy as np

class RepConvPlus_All3x3(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, deploy=False, padding_mode='zeros'):
        super().__init__()
        # 入参合法性校验
        assert stride in (1, 2), "stride only support 1 or 2"
        assert in_channels > 0 and out_channels > 0, "channel number must > 0"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding_mode = padding_mode
        self.deploy = deploy

        self.reparam_conv = None
        self.conv3x3_1 = None
        self.conv3x3_2 = None
        self.conv3x3_3 = None

        if deploy:
            self.reparam_conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1,
                bias=True, padding_mode=padding_mode
            )
        else:
            self.reparam_conv = None
            self.conv3x3_1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False, padding_mode=padding_mode),
                nn.BatchNorm2d(out_channels),
            )
            self.conv3x3_2 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False, padding_mode=padding_mode),
                nn.BatchNorm2d(out_channels),
            )
            self.conv3x3_3 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False, padding_mode=padding_mode),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入维度校验
        assert x.dim() == 4, f"input need 4D tensor [B,C,H,W], get {x.dim()}D"
        assert x.size(1) == self.in_channels, f"input channel {x.size(1)} != in_channels {self.in_channels}"

        if self.reparam_conv is not None:
            self.reparam_conv = self.reparam_conv.to(x.device)
            return self.reparam_conv(x)

        if self.conv3x3_1 is None or self.conv3x3_2 is None or self.conv3x3_3 is None:
            raise RuntimeError("Module already reparameterized, training branches destroyed")

        out1 = self.conv3x3_1(x)
        out2 = self.conv3x3_2(x)
        out3 = self.conv3x3_3(x)
        # 除以3稳定激活幅值，防止窄通道特征塌陷，数学可等价融合
        return (out1 + out2 + out3)

    @staticmethod
    def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
        w = conv.weight
        gamma = bn.weight.view(-1, 1, 1, 1)
        beta = bn.bias
        mean = bn.running_mean
        var = bn.running_var
        eps = bn.eps

        # 防止除0溢出，下界截断
        std = torch.sqrt(torch.clamp(var + eps, min=1e-6)).view(-1, 1, 1, 1)
        w_fused = w * gamma / std
        scale = (gamma / std).squeeze()
        b_fused = beta - mean * scale
        return w_fused.detach(), b_fused.detach()

    def reparameterize(self):
        """
        加载多分支训练权重后调用，合并三路3x3 Conv+BN为单3x3卷积
        调用前置条件：model.eval()、未执行过重参数化、分支完整
        """
        # 多重防护锁，禁止重复/非法调用
        if self.deploy or self.reparam_conv is not None:
            print("Skip reparameterize: already deployed")
            return

        if self.training:
            raise RuntimeError("Must run model.eval() before reparameterize, BN train stats invalid")

        if self.conv3x3_1 is None or self.conv3x3_2 is None or self.conv3x3_3 is None:
            raise RuntimeError("Training branches missing, cannot reparameterize again")

        with torch.no_grad():
            w1, b1 = self.fuse_conv_bn(self.conv3x3_1[0], self.conv3x3_1[1])
            w2, b2 = self.fuse_conv_bn(self.conv3x3_2[0], self.conv3x3_2[1])
            w3, b3 = self.fuse_conv_bn(self.conv3x3_3[0], self.conv3x3_3[1])

            # forward 是三路直接相加（无 /3），保持数学等价
            fused_w = w1 + w2 + w3
            fused_b = b1 + b2 + b3

            device = fused_w.device
            self.reparam_conv = nn.Conv2d(
                self.in_channels, self.out_channels,
                kernel_size=3, stride=self.stride, padding=1,
                bias=True, padding_mode=self.padding_mode
            ).to(device)

            self.reparam_conv.weight.copy_(fused_w)
            self.reparam_conv.bias.copy_(fused_b)

        # 保留分支引用（可选：若不需要再训练可置None释放显存）
        self.conv3x3_1 = self.conv3x3_2 = self.conv3x3_3 = None

class ECA_SampleMean_Hard(nn.Module):
    def __init__(self, c=3, k=3, sample_stride=8):
        super().__init__()
        self.stride = sample_stride
        pad = k // 2
        self.conv2d = nn.Conv2d(1, 1, kernel_size=(1, k), padding=(0, pad),bias=False)
        self.act = nn.Hardsigmoid()

    def forward(self, x):
        y = x[:, :, ::self.stride, ::self.stride]
        # print(x.shape, y.shape)
        y = y.mean(dim=[2, 3], keepdim=True).permute(0,2,3,1) # [B,1,1,C]
        y = self.conv2d(y)
        y = self.act(y).permute(0,3,1,2) # [B,C,1,1]
        return x * y

class ECA_SampleMean_Hard_BN(nn.Module):
    def __init__(self, c=3, k=3, sample_stride=8):
        super().__init__()
        self.stride = sample_stride
        pad = k // 2
        self.conv2d = nn.Conv2d(1, 1, kernel_size=(1, k), padding=(0, pad), bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.act = nn.Hardsigmoid()

    def forward(self, x):
        y = x[:, :, ::self.stride, ::self.stride]
        y = y.mean(dim=[2, 3], keepdim=True).permute(0, 2, 3, 1)
        y = self.bn(self.conv2d(y))
        y = self.act(y).permute(0, 3, 1, 2)
        return x * y

class ResidualSpatialAttentionLite(nn.Module):
    """Lightweight full-resolution spatial attention with a small residual scale."""

    def __init__(self, scale=0.1, kernel=3):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Conv2d(2, 1, kernel, padding=pad, bias=False)
        self.act = nn.Hardsigmoid()
        self.scale = scale

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.max(dim=1, keepdim=True)[0]
        mask = self.act(self.conv(torch.cat((avg, mx), dim=1)))
        return x + x * mask * self.scale

class BigRepOriteckBlockPlus_SampleMean(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, deploy=False, sample_stride=8, padding_mode='zeros'):
        super().__init__()
        self.repconv1 = RepConvPlus_All3x3(in_ch, out_ch, stride, deploy=deploy, padding_mode=padding_mode)
        self.act1 = nn.ReLU(inplace=True)
        self.attn1 = ECA_SampleMean_Hard(c=in_ch, sample_stride=sample_stride)

    def forward(self, inp):
        x = inp
        x = self.repconv1(x)
        x = self.act1(x)
        x = self.attn1(x)
        y = inp + x

        return y

    def reparameterize(self):
        self.repconv1.reparameterize()

class BigRepOriteckBlockPlus_SampleMean_BN(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, deploy=False, sample_stride=8, padding_mode='zeros'):
        super().__init__()
        self.repconv1 = RepConvPlus_All3x3(in_ch, out_ch, stride, deploy=deploy, padding_mode=padding_mode)
        self.act1 = nn.ReLU(inplace=True)
        self.attn1 = ECA_SampleMean_Hard_BN(c=in_ch, sample_stride=sample_stride)

    def forward(self, inp):
        x = self.repconv1(inp)
        x = self.act1(x)
        x = self.attn1(x)
        return inp + x

    def reparameterize(self):
        self.repconv1.reparameterize()

class RepConvBlock(nn.Module):
    """Train-time re-parameterizable conv block.

    This keeps the original multi-branch training behavior while staying close to
    the deployment target: pure conv + ReLU, no normalization, no attention.
    """

    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, groups=1):
        super().__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride, groups=groups)
        self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride, groups=groups)
        self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride, groups=groups)
        self.act = nn.ReLU(inplace=True)
        default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)

    def forward(self, x):
        return self.act(self.conv_a(x) + self.conv_b(x) + self.conv_c(x))

class RepConvBNBlock(nn.Module):
    """Three-branch conv block with BatchNorm after every branch convolution."""

    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1, groups=1):
        super().__init__()
        self.conv_a = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.conv_b = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.conv_c = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.ReLU(inplace=True)
        default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)

    def forward(self, x):
        return self.act(self.conv_a(x) + self.conv_b(x) + self.conv_c(x))

class RepConvResBlock(nn.Module):
    """Residual version of RepConvBlock."""

    def __init__(self, ch):
        super().__init__()
        self.block = RepConvBlock(ch, ch)

    def forward(self, x):
        return x + self.block(x)

class DSConvBlock(nn.Module):
    """Depthwise-separable conv block for NPU-friendly low-MAC variants."""

    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel, padding=padding, stride=stride, groups=in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1)
        self.act = nn.ReLU(inplace=True)
        default_init_weights([self.depthwise, self.pointwise], 0.25)

    def forward(self, x):
        return self.act(self.pointwise(self.depthwise(x)))

class DSConvResBlock(nn.Module):
    """Residual depthwise-separable block."""

    def __init__(self, ch):
        super().__init__()
        self.block = DSConvBlock(ch, ch)

    def forward(self, x):
        return x + self.block(x)

class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride)
        default_init_weights([self.conv], 0.25)

    def forward(self, x):
        return self.conv(x)

class ConvBN(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=1, padding=0, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        default_init_weights([self.conv, self.bn], 0.25)

    def forward(self, x):
        return self.bn(self.conv(x))

class OutConvBN(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=padding, stride=stride, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        default_init_weights([self.conv, self.bn], 0.25)

    def forward(self, x):
        return self.bn(self.conv(x))

class TemporalDenoiseCore(nn.Module):
    """Focused temporal denoising backbone for RAW video denoising.

    Interface:
        x_cur, x_pre, hidden0 -> output, hidden0_cur

    Design goals:
    - Only use ops that are easy to deploy on automotive NPUs.
    - Keep one hidden state with fixed 32 channels at H/2 x W/2 so the current
      training loop stays unchanged.
    - Avoid attention, LayerNorm, MLP, large multi-branch cross-scale logic.
    """

    def __init__(
        self,
        stem_ch=16,
        hidden_ch=32,
        bottleneck_ch=128,
        bottleneck_blocks=4,
        hidden_blocks=4,
        fusion_mid_ch=32,
        fusion_out_ch=16,
        block_type='rep',
        residual=False,
        addback_ratio=0,
        skip_en=1,
    ):
        super().__init__()
        self.hidden_ch = hidden_ch
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

        block_cls = RepConvBlock if block_type == 'rep' else DSConvBlock
        res_cls = RepConvResBlock if block_type == 'rep' else DSConvResBlock
        seq_block = res_cls if residual else block_cls

        self.inc_p = block_cls(4, stem_ch)
        self.inc_c = block_cls(4, stem_ch)

        self.dconv0_c = block_cls(stem_ch, hidden_ch, stride=2)
        self.dconv1_c = block_cls(hidden_ch * 2, bottleneck_ch, stride=2)

        conv2_layers = []
        for _ in range(bottleneck_blocks):
            conv2_layers.append(seq_block(bottleneck_ch) if residual else block_cls(bottleneck_ch, bottleneck_ch))
        conv2_layers.append(block_cls(bottleneck_ch, 64))
        self.conv2 = nn.Sequential(*conv2_layers)

        conv3_layers = [block_cls(hidden_ch * 2 + 64, 64, kernel=1, padding=0)]
        for _ in range(hidden_blocks - 1):
            conv3_layers.append(seq_block(64) if residual else block_cls(64, 64))
        conv3_layers.append(block_cls(64, hidden_ch))
        self.conv3 = nn.Sequential(*conv3_layers)

        conv4_layers = [block_cls(stem_ch * 2 + hidden_ch, fusion_mid_ch)]
        conv4_layers.append(seq_block(fusion_mid_ch) if residual else block_cls(fusion_mid_ch, fusion_mid_ch))
        conv4_layers.append(block_cls(fusion_mid_ch, fusion_out_ch))
        self.conv4 = nn.Sequential(*conv4_layers)

        self.outc = OutConv(fusion_out_ch, 4)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)

        if hidden0 is None:
            hidden0 = torch.zeros(
                (d0_c.shape[0], self.hidden_ch, d0_c.shape[2], d0_c.shape[3]),
                device=d0_c.device,
                dtype=d0_c.dtype)

        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)

        x_p = self.inc_p(x_pre)

        up1 = self.up(self.conv2(d1_c))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden0_cur)

        conv4 = self.conv4(torch.cat((x_c, x_p, up0), 1))
        out = self.outc(conv4)
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register(suffix='new')
class TBNRV0d4_fp(TemporalDenoiseCore):
    """Baseline temporal RAW denoiser.

    Design:
    - Re-parameterizable convolution backbone.
    - Single temporal hidden state at H/2 x W/2.
    - Simple current/previous frame fusion through concatenation.

    Characteristics:
    - Best starting point for all experiments.
    - Stable, simple, and deployment-friendly.
    - Suitable as the control group for later architecture comparisons.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            stem_ch=16,
            hidden_ch=32,
            bottleneck_ch=128,
            bottleneck_blocks=4,
            hidden_blocks=4,
            fusion_mid_ch=32,
            fusion_out_ch=16,
            block_type='rep',
            residual=False,
            addback_ratio=addback_ratio,
            skip_en=skip_en,
        )

class TemporalDenoiseHalfCore(nn.Module):
    """Configurable reduced-width TBNRV0d4_fp core with a 32-channel hidden interface."""

    def __init__(
        self,
        use_bigrep_samplemean=False,
        spatial_attention_position=None,
        spatial_attention_scale=0.1,
        addback_ratio=0,
        skip_en=1,
        stem_ch=8,
        hidden_ch=16,
        external_hidden_ch=32,
        bottleneck_ch=64,
        conv2_out_ch=32,
        conv3_mid_ch=32,
        fusion_mid_ch=16,
        fusion_out_ch=8,
        conv4_mid_blocks=1,
    ):
        super().__init__()
        if spatial_attention_position not in (None, 'xc', 'conv4'):
            raise ValueError(f'Unsupported spatial_attention_position: {spatial_attention_position}')
        self.hidden_ch = hidden_ch
        self.external_hidden_ch = external_hidden_ch
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        self.spatial_attention_position = spatial_attention_position
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

        if self.hidden_ch == self.external_hidden_ch:
            self.hidden_in = nn.Identity()
            self.hidden_out = nn.Identity()
        else:
            self.hidden_in = nn.Conv2d(self.external_hidden_ch, self.hidden_ch, 1)
            self.hidden_out = nn.Conv2d(self.hidden_ch, self.external_hidden_ch, 1)
            default_init_weights([self.hidden_in, self.hidden_out], 0.25)

        self.inc_p = RepConvBlock(4, stem_ch)
        self.inc_c = RepConvBlock(4, stem_ch)
        self.dconv0_c = RepConvBlock(stem_ch, hidden_ch, stride=2)
        self.dconv1_c = RepConvBlock(hidden_ch * 2, bottleneck_ch, stride=2)

        conv2_mid = (
            BigRepOriteckBlockPlus_SampleMean(bottleneck_ch, bottleneck_ch)
            if use_bigrep_samplemean else RepConvBlock(bottleneck_ch, bottleneck_ch)
        )
        self.conv2 = nn.Sequential(
            RepConvBlock(bottleneck_ch, bottleneck_ch),
            conv2_mid,
            RepConvBlock(bottleneck_ch, bottleneck_ch),
            RepConvBlock(bottleneck_ch, bottleneck_ch),
            RepConvBlock(bottleneck_ch, conv2_out_ch),
        )

        conv3_mid = (
            BigRepOriteckBlockPlus_SampleMean(conv3_mid_ch, conv3_mid_ch)
            if use_bigrep_samplemean else RepConvBlock(conv3_mid_ch, conv3_mid_ch)
        )
        self.conv3 = nn.Sequential(
            RepConvBlock(hidden_ch * 2 + conv2_out_ch, conv3_mid_ch, kernel=1, padding=0),
            conv3_mid,
            RepConvBlock(conv3_mid_ch, conv3_mid_ch),
            RepConvBlock(conv3_mid_ch, conv3_mid_ch),
            RepConvBlock(conv3_mid_ch, hidden_ch),
        )

        conv4_layers = [RepConvBlock(stem_ch * 2 + hidden_ch, fusion_mid_ch)]
        for _ in range(conv4_mid_blocks):
            conv4_layers.append(RepConvBlock(fusion_mid_ch, fusion_mid_ch))
        conv4_layers.append(RepConvBlock(fusion_mid_ch, fusion_out_ch))
        self.conv4 = nn.Sequential(*conv4_layers)
        self.fullres_spatial_attn = (
            ResidualSpatialAttentionLite(scale=spatial_attention_scale)
            if spatial_attention_position is not None else None
        )
        self.outc = OutConv(fusion_out_ch, 4)

    def _to_internal_hidden(self, hidden0, d0_c):
        if hidden0 is None:
            return torch.zeros(
                (d0_c.shape[0], self.hidden_ch, d0_c.shape[2], d0_c.shape[3]),
                device=d0_c.device,
                dtype=d0_c.dtype)
        if hidden0.shape[1] == self.hidden_ch:
            return hidden0
        return self.hidden_in(hidden0)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        x_c_for_conv4 = x_c
        if self.spatial_attention_position == 'xc':
            x_c_for_conv4 = self.fullres_spatial_attn(x_c)
        d0_c = self.dconv0_c(x_c)
        hidden_int = self._to_internal_hidden(hidden0, d0_c)

        cat_c = torch.cat((d0_c, hidden_int), 1)
        d1_c = self.dconv1_c(cat_c)
        x_p = self.inc_p(x_pre)

        up1 = self.up(self.conv2(d1_c))
        hidden_int_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden_int_cur)

        conv4 = self.conv4(torch.cat((x_c_for_conv4, x_p, up0), 1))
        if self.spatial_attention_position == 'conv4':
            conv4 = self.fullres_spatial_attn(conv4)
        out = self.outc(conv4)
        return self.act(out + x_cur), self.hidden_out(hidden_int_cur)

@ARCH_REGISTRY.register()
class TBNRV0d4Half_fp(TemporalDenoiseHalfCore):
    """Half-channel version of TBNRV0d4_fp."""

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            use_bigrep_samplemean=False,
            addback_ratio=addback_ratio,
            skip_en=skip_en,
        )

@ARCH_REGISTRY.register()
class TBNRV0d4HalfBigRepSM_fp(TemporalDenoiseHalfCore):
    """Half-channel TBNRV0d4_fp with one BigRep SampleMean block in conv2 and conv3."""

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            use_bigrep_samplemean=True,
            addback_ratio=addback_ratio,
            skip_en=skip_en,
        )

@ARCH_REGISTRY.register()
class TBNRV0d4HalfBigRepSMXcSA_fp(TemporalDenoiseHalfCore):
    """BigRepSM + XcSA variant with channels aligned to TBNRV0d4_fp."""

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            use_bigrep_samplemean=True,
            spatial_attention_position='xc',
            addback_ratio=addback_ratio,
            skip_en=skip_en,
            stem_ch=16,
            hidden_ch=32,
            external_hidden_ch=32,
            bottleneck_ch=128,
            conv2_out_ch=64,
            conv3_mid_ch=64,
            fusion_mid_ch=32,
            fusion_out_ch=16,
            conv4_mid_blocks=2,
        )

@ARCH_REGISTRY.register()
class TBNRV0d4HalfBigRepSMConv4SA_fp(TemporalDenoiseHalfCore):
    """Half BigRepSM variant with equivalent full-res spatial attention after conv4."""

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            use_bigrep_samplemean=True,
            spatial_attention_position='conv4',
            addback_ratio=addback_ratio,
            skip_en=skip_en,
        )

class TemporalDenoiseHalfAllBNCore(nn.Module):
    """Half-width BigRep SampleMean core with BatchNorm after every convolution."""

    def __init__(
        self,
        addback_ratio=0,
        skip_en=1,
    ):
        super().__init__()
        self.hidden_ch = 16
        self.external_hidden_ch = 32
        self.addback_ratio = addback_ratio
        self.skip_en = skip_en
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

        self.hidden_in = ConvBN(self.external_hidden_ch, self.hidden_ch, 1, padding=0)
        self.hidden_out = ConvBN(self.hidden_ch, self.external_hidden_ch, 1, padding=0)

        self.inc_p = RepConvBNBlock(4, 8)
        self.inc_c = RepConvBNBlock(4, 8)
        self.dconv0_c = RepConvBNBlock(8, 16, stride=2)
        self.dconv1_c = RepConvBNBlock(32, 64, stride=2)

        self.conv2 = nn.Sequential(
            RepConvBNBlock(64, 64),
            BigRepOriteckBlockPlus_SampleMean_BN(64, 64),
            RepConvBNBlock(64, 64),
            RepConvBNBlock(64, 64),
            RepConvBNBlock(64, 32),
        )

        self.conv3 = nn.Sequential(
            RepConvBNBlock(64, 32, kernel=1, padding=0),
            BigRepOriteckBlockPlus_SampleMean_BN(32, 32),
            RepConvBNBlock(32, 32),
            RepConvBNBlock(32, 32),
            RepConvBNBlock(32, 16),
        )

        self.conv4 = nn.Sequential(
            RepConvBNBlock(32, 16),
            RepConvBNBlock(16, 16),
            RepConvBNBlock(16, 8),
        )
        self.outc = OutConvBN(8, 4)

    def _to_internal_hidden(self, hidden0, d0_c):
        if hidden0 is None:
            return torch.zeros(
                (d0_c.shape[0], self.hidden_ch, d0_c.shape[2], d0_c.shape[3]),
                device=d0_c.device,
                dtype=d0_c.dtype)
        if hidden0.shape[1] == self.hidden_ch:
            return hidden0
        return self.hidden_in(hidden0)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        hidden_int = self._to_internal_hidden(hidden0, d0_c)

        cat_c = torch.cat((d0_c, hidden_int), 1)
        d1_c = self.dconv1_c(cat_c)
        x_p = self.inc_p(x_pre)

        up1 = self.up(self.conv2(d1_c))
        hidden_int_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden_int_cur)

        conv4 = self.conv4(torch.cat((x_c, x_p, up0), 1))
        out = self.outc(conv4)
        return self.act(out + x_cur), self.hidden_out(hidden_int_cur)

@ARCH_REGISTRY.register()
class TBNRV0d4HalfBigRepSMAllBN_fp(TemporalDenoiseHalfAllBNCore):
    """Half BigRep SampleMean variant with BatchNorm after every convolution."""

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            addback_ratio=addback_ratio,
            skip_en=skip_en,
        )

@ARCH_REGISTRY.register(suffix='new')
class TBNRV0d4Res_fp(TemporalDenoiseCore):
    """Residual-enhanced baseline temporal denoiser.

    Design:
    - Same temporal pipeline as TBNRV0d4_fp.
    - Replaces plain stacked blocks with residual-style blocks.

    Characteristics:
    - Usually easier to optimize in deeper settings.
    - Good candidate when the baseline converges but saturates early.
    - Still close to NPU-friendly convolutional deployment.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            stem_ch=16,
            hidden_ch=32,
            bottleneck_ch=128,
            bottleneck_blocks=4,
            hidden_blocks=4,
            fusion_mid_ch=32,
            fusion_out_ch=16,
            block_type='rep',
            residual=True,
            addback_ratio=addback_ratio,
            skip_en=skip_en,
        )

@ARCH_REGISTRY.register()
class TBNRV0d4Lite_fp(TemporalDenoiseCore):
    """Lightweight temporal denoiser.

    Design:
    - Keeps the same temporal hidden-state framework as the baseline.
    - Reduces channel widths and block counts.

    Characteristics:
    - Lower compute and memory cost.
    - Useful for early real-time feasibility checks.
    - Recommended when baseline quality is acceptable but throughput is tight.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            stem_ch=12,
            hidden_ch=32,
            bottleneck_ch=96,
            bottleneck_blocks=3,
            hidden_blocks=3,
            fusion_mid_ch=24,
            fusion_out_ch=16,
            block_type='rep',
            residual=False,
            addback_ratio=addback_ratio,
            skip_en=skip_en,
        )

@ARCH_REGISTRY.register()
class TBNRV0d4DW_fp(TemporalDenoiseCore):
    """Depthwise-separable temporal denoiser.

    Design:
    - Uses depthwise-separable convolution in the main backbone.
    - Keeps the same hidden-state interface as the baseline family.

    Characteristics:
    - Strong deployment-oriented candidate.
    - Lower MAC count than the standard baseline.
    - Good choice for automotive NPU profiling and model compression work.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__(
            stem_ch=12,
            hidden_ch=32,
            bottleneck_ch=96,
            bottleneck_blocks=3,
            hidden_blocks=3,
            fusion_mid_ch=24,
            fusion_out_ch=16,
            block_type='ds',
            residual=True,
            addback_ratio=addback_ratio,
            skip_en=skip_en,
        )

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        self.act = nn.ReLU(inplace=True)
        self.gate = nn.Sigmoid()
        default_init_weights([self.fc1, self.fc2], 0.25)

    def forward(self, x):
        w = self.pool(x)
        w = self.act(self.fc1(w))
        w = self.gate(self.fc2(w))
        return x * w

class WHAttention(nn.Module):
    """Coordinate-style global H/W attention.

    This borrows the spirit of global spatial modeling without the cost of full
    2D self-attention. It is much friendlier to deployment than ViT-style dense
    attention and still gives a clearly different architectural flavor.
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.shared = nn.Conv2d(channels, hidden, 1)
        self.attn_h = nn.Conv2d(hidden, channels, 1)
        self.attn_w = nn.Conv2d(hidden, channels, 1)
        self.act = nn.ReLU(inplace=True)
        self.gate = nn.Sigmoid()
        default_init_weights([self.shared, self.attn_h, self.attn_w], 0.25)

    def forward(self, x):
        h_ctx = torch.mean(x, dim=3, keepdim=True)
        w_ctx = torch.mean(x, dim=2, keepdim=True).transpose(2, 3)
        ctx = torch.cat([h_ctx, w_ctx], dim=2)
        ctx = self.act(self.shared(ctx))
        h_part, w_part = torch.split(ctx, [h_ctx.shape[2], w_ctx.shape[2]], dim=2)
        w_part = w_part.transpose(2, 3)
        ah = self.gate(self.attn_h(h_part))
        aw = self.gate(self.attn_w(w_part))
        return x * ah * aw

class NAFSimpleBlock(nn.Module):
    """NAF-inspired block without LayerNorm.

    Keeps the gated depthwise mixing idea from NAFNet, but removes LN to stay
    closer to hardware-friendly deployment.
    """

    def __init__(self, channels, expand=2):
        super().__init__()
        mid = channels * expand
        self.pw1 = nn.Conv2d(channels, mid, 1)
        self.dw = nn.Conv2d(mid, mid, 3, padding=1, groups=mid)
        self.pw2 = nn.Conv2d(mid // 2, channels, 1)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid // 2, mid // 2, 1),
            nn.Sigmoid(),
        )
        self.ffn1 = nn.Conv2d(channels, mid, 1)
        self.ffn2 = nn.Conv2d(mid // 2, channels, 1)
        self.beta = nn.Parameter(torch.zeros((1, channels, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, channels, 1, 1)))
        default_init_weights([self.pw1, self.dw, self.pw2, self.ffn1, self.ffn2], 0.25)

    def _gate(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

    def forward(self, inp):
        x = self.pw1(inp)
        x = self.dw(x)
        x = self._gate(x)
        x = x * self.sca(x)
        x = self.pw2(x)
        y = inp + x * self.beta

        x = self.ffn1(y)
        x = self._gate(x)
        x = self.ffn2(x)
        return y + x * self.gamma

class GlobalTokenMixer(nn.Module):
    """ViT-inspired global mixer on pooled low-resolution tokens.

    Instead of doing full-resolution attention, we pool to a small grid, apply
    multi-head attention there, then upsample back. This preserves a transformer
    flavor while keeping memory and deployment cost under control.
    """

    def __init__(self, channels, heads=4, token_hw=8):
        super().__init__()
        assert channels % heads == 0, 'channels must be divisible by heads'
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.token_hw = token_hw
        self.pool = nn.AdaptiveAvgPool2d((token_hw, token_hw))
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = self.head_dim ** -0.5
        default_init_weights([self.qkv, self.proj], 0.25)

    def forward(self, x):
        b, c, h, w = x.shape
        pooled = self.pool(x)
        q, k, v = torch.chunk(self.qkv(pooled), 3, dim=1)

        def reshape_heads(t):
            return t.reshape(b, self.heads, self.head_dim, -1).permute(0, 1, 3, 2)

        q = reshape_heads(q)
        k = reshape_heads(k)
        v = reshape_heads(v)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).reshape(b, c, self.token_hw, self.token_hw)
        out = self.proj(out)
        out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
        return x + out

@ARCH_REGISTRY.register()
class TBNRV0d4CA_fp(nn.Module):
    """Channel-attention temporal denoiser.

    Design:
    - Baseline temporal backbone plus SE-style channel attention.
    - Attention is applied at bottleneck, hidden decoder, and final fusion.

    Characteristics:
    - Tests whether channel reweighting helps RAW denoising.
    - Usually low-risk compared with heavier attention styles.
    - Good first attention-based variant to benchmark.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        self.inc_p = RepConvBlock(4, 16)
        self.inc_c = RepConvBlock(4, 16)
        self.dconv0_c = RepConvBlock(16, 32, stride=2)
        self.dconv1_c = RepConvBlock(64, 128, stride=2)
        self.conv2 = nn.Sequential(
            RepConvBlock(128, 128),
            RepConvBlock(128, 128),
            RepConvBlock(128, 128),
            SEBlock(128),
            RepConvBlock(128, 64),
        )
        self.conv3 = nn.Sequential(
            RepConvBlock(128, 64, kernel=1, padding=0),
            RepConvBlock(64, 64),
            SEBlock(64),
            RepConvBlock(64, 64),
            RepConvBlock(64, 32),
        )
        self.fusion_attn = SEBlock(64)
        self.conv4 = nn.Sequential(
            RepConvBlock(64, 32),
            RepConvBlock(32, 32),
            RepConvBlock(32, 16),
        )
        self.outc = OutConv(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)
        x_p = self.inc_p(x_pre)
        up1 = self.up(self.conv2(d1_c))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden0_cur)
        fused = self.fusion_attn(torch.cat((x_c, x_p, up0), 1))
        out = self.outc(self.conv4(fused))
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4WHA_fp(nn.Module):
    """Height/width global-attention temporal denoiser.

    Design:
    - Baseline temporal backbone plus coordinate-style H/W attention.
    - Emphasizes long-range row/column dependency modeling.

    Characteristics:
    - Useful when fixed-pattern noise or structured noise is important.
    - More global than channel attention, but lighter than full self-attention.
    - A good compromise between locality and global context.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        self.inc_p = RepConvBlock(4, 16)
        self.inc_c = RepConvBlock(4, 16)
        self.dconv0_c = RepConvBlock(16, 32, stride=2)
        self.dconv1_c = RepConvBlock(64, 128, stride=2)
        self.conv2 = nn.Sequential(
            RepConvBlock(128, 128),
            RepConvBlock(128, 128),
            RepConvBlock(128, 128),
            RepConvBlock(128, 64),
        )
        self.conv3 = nn.Sequential(
            RepConvBlock(128, 64, kernel=1, padding=0),
            RepConvBlock(64, 64),
            RepConvBlock(64, 64),
            RepConvBlock(64, 32),
        )
        self.wh_attn = WHAttention(64)
        self.conv4 = nn.Sequential(
            RepConvBlock(64, 32),
            RepConvBlock(32, 32),
            RepConvBlock(32, 16),
        )
        self.outc = OutConv(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)
        x_p = self.inc_p(x_pre)
        up1 = self.up(self.conv2(d1_c))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden0_cur)
        fused = self.wh_attn(torch.cat((x_c, x_p, up0), 1))
        out = self.outc(self.conv4(fused))
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4NAF_fp(nn.Module):
    """NAF-inspired temporal denoiser.

    Design:
    - Uses gated depthwise mixing blocks inspired by NAFNet.
    - Avoids LayerNorm to stay closer to deployment-friendly operators.

    Characteristics:
    - Strong modern CNN-style alternative to plain RepConv stacks.
    - Often a good upgrade path when baseline capacity is not enough.
    - Worth testing before heavier transformer-style variants.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        self.inc_p = DSConvBlock(4, 16)
        self.inc_c = DSConvBlock(4, 16)
        self.dconv0_c = DSConvBlock(16, 32, stride=2)
        self.dconv1_c = DSConvBlock(64, 128, stride=2)
        self.conv2_proj = DSConvBlock(128, 128)
        self.conv2 = nn.Sequential(NAFSimpleBlock(128), NAFSimpleBlock(128), NAFSimpleBlock(128), DSConvBlock(128, 64))
        self.conv3_proj = DSConvBlock(128, 64, kernel=1, padding=0)
        self.conv3 = nn.Sequential(NAFSimpleBlock(64), NAFSimpleBlock(64), DSConvBlock(64, 32))
        self.conv4_proj = DSConvBlock(64, 32)
        self.conv4 = nn.Sequential(NAFSimpleBlock(32), DSConvBlock(32, 16))
        self.outc = OutConv(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)
        x_p = self.inc_p(x_pre)
        up1 = self.up(self.conv2(self.conv2_proj(d1_c)))
        hidden0_cur = self.conv3(self.conv3_proj(torch.cat((cat_c, up1), 1)))
        up0 = self.up(hidden0_cur)
        out = self.outc(self.conv4(self.conv4_proj(torch.cat((x_c, x_p, up0), 1))))
        return self.act(out + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4TokenMixer_fp(nn.Module):
    """Token-mixer temporal denoiser.

    Design:
    - Introduces ViT-inspired global token mixing only at low resolution.
    - Keeps the rest of the network convolutional.

    Characteristics:
    - Tests whether limited global context improves denoising quality.
    - More experimental than the baseline / NAF branches.
    - Better suited for research comparison than immediate deployment.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        self.inc_p = RepConvBlock(4, 16)
        self.inc_c = RepConvBlock(4, 16)
        self.dconv0_c = RepConvBlock(16, 32, stride=2)
        self.dconv1_c = RepConvBlock(64, 128, stride=2)
        self.local_bottleneck = nn.Sequential(
            RepConvBlock(128, 128),
            RepConvBlock(128, 128),
        )
        self.token_mixer = GlobalTokenMixer(128, heads=4, token_hw=8)
        self.conv2_tail = nn.Sequential(
            RepConvBlock(128, 128),
            RepConvBlock(128, 64),
        )
        self.conv3 = nn.Sequential(
            RepConvBlock(128, 64, kernel=1, padding=0),
            RepConvBlock(64, 64),
            RepConvBlock(64, 64),
            RepConvBlock(64, 32),
        )
        self.conv4 = nn.Sequential(
            RepConvBlock(64, 32),
            RepConvBlock(32, 32),
            RepConvBlock(32, 16),
        )
        self.outc = OutConv(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)
        x_p = self.inc_p(x_pre)
        bottleneck = self.local_bottleneck(d1_c)
        bottleneck = self.token_mixer(bottleneck)
        up1 = self.up(self.conv2_tail(bottleneck))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden0_cur)
        out = self.outc(self.conv4(torch.cat((x_c, x_p, up0), 1)))
        return self.act(out + x_cur), hidden0_cur

class LocalAlignmentLite(nn.Module):
    """Lightweight alignment surrogate.

    Instead of deformable sampling, predict a local residual correction on the
    previous-frame feature. This is much easier to deploy on NPU while still
    giving the network a learned temporal alignment path.
    """

    def __init__(self, channels):
        super().__init__()
        self.align = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, groups=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )
        default_init_weights([self.align[0], self.align[2], self.align[4]], 0.25)

    def forward(self, x_cur, x_pre):
        return x_pre + self.align(torch.cat((x_cur, x_pre), 1))

class TemporalGateFusion(nn.Module):
    """Learned gating over current / previous / hidden-upsampled branches."""

    def __init__(self, cur_ch, prev_ch, hid_ch, out_ch):
        super().__init__()
        self.cur_proj = nn.Conv2d(cur_ch, out_ch, 1)
        self.prev_proj = nn.Conv2d(prev_ch, out_ch, 1)
        self.hid_proj = nn.Conv2d(hid_ch, out_ch, 1)
        self.gate = nn.Conv2d(out_ch * 3, 3, 1)
        default_init_weights([self.cur_proj, self.prev_proj, self.hid_proj, self.gate], 0.25)

    def forward(self, x_cur, x_pre, x_hid):
        cur = self.cur_proj(x_cur)
        pre = self.prev_proj(x_pre)
        hid = self.hid_proj(x_hid)
        weights = torch.softmax(self.gate(torch.cat((cur, pre, hid), 1)), dim=1)
        return cur * weights[:, 0:1] + pre * weights[:, 1:2] + hid * weights[:, 2:3]

class NoisePriorModulator(nn.Module):
    """Noise-aware feature modulation using RAW priors.

    Priors used:
    - current frame signal
    - previous frame signal
    - absolute frame difference (temporal uncertainty)
    """

    def __init__(self, feat_ch, hidden=16):
        super().__init__()
        self.prior_encoder = nn.Sequential(
            nn.Conv2d(12, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.scale = nn.Conv2d(hidden, feat_ch, 1)
        self.shift = nn.Conv2d(hidden, feat_ch, 1)
        default_init_weights([
            self.prior_encoder[0], self.prior_encoder[2], self.scale, self.shift
        ], 0.25)

    def forward(self, feat, x_cur, x_pre):
        prior = torch.cat((x_cur, x_pre, torch.abs(x_cur - x_pre)), 1)
        prior = self.prior_encoder(prior)
        prior = F.interpolate(prior, size=feat.shape[2:], mode='bilinear', align_corners=False)
        scale = 0.1 * torch.tanh(self.scale(prior))
        shift = 0.1 * torch.tanh(self.shift(prior))
        return feat * (1.0 + scale) + shift

class DetailLowFreqFusion(nn.Module):
    """Split high-frequency and low-frequency branches before final prediction."""

    def __init__(self, channels):
        super().__init__()
        self.low_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.high_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.fuse = nn.Conv2d(channels * 2, channels, 1)
        default_init_weights([
            self.low_branch[0], self.low_branch[2],
            self.high_branch[0], self.high_branch[2],
            self.fuse
        ], 0.25)

    def forward(self, x):
        low = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high = x - low
        low = self.low_branch(low)
        high = self.high_branch(high)
        return self.fuse(torch.cat((low, high), 1))

class CoarseToFineHead(nn.Module):
    """Two-stage output head: coarse denoise then detail refinement."""

    def __init__(self, feat_ch, refine_ch=16):
        super().__init__()
        self.coarse = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            OutConv(feat_ch, 4),
        )
        self.refine_feat = nn.Sequential(
            nn.Conv2d(feat_ch + 4, refine_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(refine_ch, refine_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.refine_out = OutConv(refine_ch, 4)
        default_init_weights([
            self.coarse[0], self.refine_feat[0], self.refine_feat[2]
        ], 0.25)

    def forward(self, feat, x_cur):
        coarse = self.coarse(feat)
        refine_feat = self.refine_feat(torch.cat((feat, coarse), 1))
        refined = coarse + self.refine_out(refine_feat)
        return refined + x_cur

@ARCH_REGISTRY.register()
class TBNRV0d4Hybrid_fp(nn.Module):
    """Hybrid effect-priority temporal denoiser.

    Design:
    - Lightweight temporal alignment for previous-frame feature correction.
    - Noise-prior modulation using current/previous frame and frame difference.
    - Temporal gate to adaptively fuse current, previous, and hidden branches.
    - High/low-frequency split before output.
    - Coarse-to-fine output head for refinement.

    Characteristics:
    - One of the strongest quality-oriented candidates in this file.
    - Recommended when the goal is final denoising effect rather than minimum cost.
    - Good first hybrid model to compare against the baseline.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        self.inc_p = RepConvBlock(4, 16)
        self.inc_c = RepConvBlock(4, 16)
        self.align = LocalAlignmentLite(16)
        self.dconv0_c = RepConvBlock(16, 32, stride=2)
        self.dconv1_c = RepConvBlock(64, 128, stride=2)
        self.noise_mod = NoisePriorModulator(128)
        self.conv2 = nn.Sequential(
            RepConvBlock(128, 128),
            RepConvBlock(128, 128),
            SEBlock(128),
            RepConvBlock(128, 64),
        )
        self.conv3 = nn.Sequential(
            RepConvBlock(128, 64, kernel=1, padding=0),
            RepConvBlock(64, 64),
            RepConvBlock(64, 32),
        )
        self.temporal_gate = TemporalGateFusion(16, 16, 32, 32)
        self.detail_fusion = DetailLowFreqFusion(32)
        self.head = CoarseToFineHead(32, refine_ch=16)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        x_p = self.align(x_c, self.inc_p(x_pre))
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)
        d1_c = self.noise_mod(d1_c, x_cur, x_pre)
        up1 = self.up(self.conv2(d1_c))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden0_cur)
        fused = self.temporal_gate(x_c, x_p, up0)
        fused = self.detail_fusion(fused)
        out = self.head(fused, x_cur)
        return self.act(out), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4HybridGlobal_fp(nn.Module):
    """Hybrid global-context temporal denoiser.

    Design:
    - Inherits the hybrid alignment / gating / prior-modulation pipeline.
    - Adds token-mixer global context at the bottleneck.
    - Adds H/W spatial attention before detail fusion.

    Characteristics:
    - Strong research candidate when image content and scene context matter.
    - More expressive than TBNRV0d4Hybrid_fp, but also heavier.
    - Recommended for effect-oriented ablation against simpler hybrids.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        self.inc_p = RepConvBlock(4, 16)
        self.inc_c = RepConvBlock(4, 16)
        self.align = LocalAlignmentLite(16)
        self.dconv0_c = RepConvBlock(16, 32, stride=2)
        self.dconv1_c = RepConvBlock(64, 128, stride=2)
        self.noise_mod = NoisePriorModulator(128)
        self.local_bottleneck = nn.Sequential(
            RepConvBlock(128, 128),
            RepConvBlock(128, 128),
        )
        self.token_mixer = GlobalTokenMixer(128, heads=4, token_hw=8)
        self.conv2_tail = nn.Sequential(
            RepConvBlock(128, 128),
            RepConvBlock(128, 64),
        )
        self.conv3 = nn.Sequential(
            RepConvBlock(128, 64, kernel=1, padding=0),
            RepConvBlock(64, 64),
            RepConvBlock(64, 32),
        )
        self.temporal_gate = TemporalGateFusion(16, 16, 32, 32)
        self.wh_attn = WHAttention(32)
        self.detail_fusion = DetailLowFreqFusion(32)
        self.head = CoarseToFineHead(32, refine_ch=16)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        x_p = self.align(x_c, self.inc_p(x_pre))
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)
        d1_c = self.noise_mod(d1_c, x_cur, x_pre)
        bottleneck = self.local_bottleneck(d1_c)
        bottleneck = self.token_mixer(bottleneck)
        up1 = self.up(self.conv2_tail(bottleneck))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden0_cur)
        fused = self.temporal_gate(x_c, x_p, up0)
        fused = self.wh_attn(fused)
        fused = self.detail_fusion(fused)
        out = self.head(fused, x_cur)
        return self.act(out), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4HybridDWGlobal_fp(nn.Module):
    """Deployment-oriented hybrid global denoiser.

    Design:
    - Keeps the hybrid multi-mechanism design.
    - Replaces most heavy convolutions with depthwise-separable blocks.
    - Preserves global token mixing and H/W attention in a lighter backbone.

    Characteristics:
    - Best compromise between hybrid modeling strength and deployment cost.
    - High-priority candidate for later automotive NPU evaluation.
    - Recommended if TBNRV0d4HybridGlobal_fp works well but is too heavy.
    """

    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        self.inc_p = DSConvBlock(4, 12)
        self.inc_c = DSConvBlock(4, 12)
        self.align = LocalAlignmentLite(12)
        self.dconv0_c = DSConvBlock(12, 32, stride=2)
        self.dconv1_c = DSConvBlock(64, 96, stride=2)
        self.noise_mod = NoisePriorModulator(96)
        self.local_bottleneck = nn.Sequential(
            DSConvBlock(96, 96),
            DSConvBlock(96, 96),
        )
        self.token_mixer = GlobalTokenMixer(96, heads=4, token_hw=8)
        self.conv2_tail = nn.Sequential(
            DSConvBlock(96, 96),
            DSConvBlock(96, 64),
        )
        self.conv3 = nn.Sequential(
            DSConvBlock(128, 64, kernel=1, padding=0),
            DSConvBlock(64, 64),
            DSConvBlock(64, 32),
        )
        self.temporal_gate = TemporalGateFusion(12, 12, 32, 32)
        self.wh_attn = WHAttention(32)
        self.detail_fusion = DetailLowFreqFusion(32)
        self.head = CoarseToFineHead(32, refine_ch=16)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        x_p = self.align(x_c, self.inc_p(x_pre))
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros((d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]), device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)
        d1_c = self.noise_mod(d1_c, x_cur, x_pre)
        bottleneck = self.local_bottleneck(d1_c)
        bottleneck = self.token_mixer(bottleneck)
        up1 = self.up(self.conv2_tail(bottleneck))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden0_cur)
        fused = self.temporal_gate(x_c, x_p, up0)
        fused = self.wh_attn(fused)
        fused = self.detail_fusion(fused)
        out = self.head(fused, x_cur)
        return self.act(out), hidden0_cur
